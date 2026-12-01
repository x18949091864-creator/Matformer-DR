"""Deterministic projection from the exact published archives."""
from contextlib import ExitStack
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import shutil
import tempfile
import zipfile

from .interface import config, refuse, sha, write, read

PARTS = ("train", "validation", "test")
ZIP_DATA = {
    "jarvis_fe": ("jdft_3d-8-18-2021.json.zip", "jdft_3d-8-18-2021.json", "jid"),
    "jarvis_opt": ("jdft_3d-8-18-2021.json.zip", "jdft_3d-8-18-2021.json", "jid"),
    "mp_fe": ("megnet.json.zip", "megnet.json", "id"),
}

def ordered_split(dataset):
    lock = config(dataset, "ORDERED_SPLIT_LOCK")
    n_train, n_val, n_test = lock["counts"]
    indices = list(range(lock["raw_count"]))
    random.Random(lock["seed"]).shuffle(indices)
    parts = dict(zip(PARTS, (indices[:n_train], indices[-n_val-n_test:-n_test], indices[-n_test:])))
    for part, rows in parts.items():
        payload = json.dumps(rows, separators=(",", ":")).encode()
        refuse(hashlib.sha256(payload).hexdigest() == lock["ordered_raw_position_SHA256"][part],
               "Frozen partition order did not regenerate for " + part)
    return parts

def archive_rows(file, member):
    """Read the JSON array a record at a time, dropping large unused features."""
    decoder = json.JSONDecoder()
    with zipfile.ZipFile(file) as zipped, io.TextIOWrapper(zipped.open(member), encoding="utf-8") as stream:
        buffer = stream.read(1024 * 1024).lstrip()
        refuse(buffer.startswith("["), "Expected a JSON array")
        cursor = 1
        first = True

        def peek():
            nonlocal cursor, buffer
            while True:
                while cursor < len(buffer) and buffer[cursor].isspace():
                    cursor += 1
                if cursor < len(buffer):
                    return buffer[cursor]
                buffer = stream.read(1024 * 1024)
                cursor = 0
                refuse(bool(buffer), "Truncated JSON array")

        while True:
            token = peek()
            if token == "]":
                refuse(not buffer[cursor + 1:].strip(), "Trailing bytes in archive member")
                refuse(not stream.read().strip(), "Trailing bytes in archive member")
                return
            if not first:
                refuse(token == ",", "Missing array separator")
                cursor += 1
                refuse(peek() == "{", "Missing material after array separator")
            first = False
            while True:
                try:
                    row, end = decoder.raw_decode(buffer, cursor)
                    break
                except json.JSONDecodeError:
                    more = stream.read(1024 * 1024)
                    if not more:
                        raise
                    buffer = buffer[cursor:] + more
                    cursor = 0
            refuse(isinstance(row, dict), "Expected a material record")
            yield row
            cursor = end


def raw_archive(dataset, root):
    name = ZIP_DATA[dataset][0]
    source = Path(root) / "raw" / name
    expected = config(dataset)["artifacts"]["archive"]["SHA256"]
    refuse(source.is_file() and sha(source) == expected, "Missing or unrecognized raw archive: " + str(source))
    return source, expected

def projected_row(dataset, raw_position, record):
    plan = config(dataset)
    key = ZIP_DATA[dataset][2]
    return project(record, raw_position, key, plan["target"])

def project(record, raw_position, key, target):
    value = float(record[target])
    refuse(math.isfinite(value), "Nonfinite historical label")
    return dict(id=record[key], raw_pos=raw_position, atoms=record["atoms"], target=value)

def material_rows(dataset, root, partition):
    parts = ordered_split(dataset)
    plan = config(dataset)
    source, _ = raw_archive(dataset, root)
    member, key = ZIP_DATA[dataset][1:]
    positions = parts[partition]
    wanted = set(positions)
    held = {}
    count = 0
    for i, record in enumerate(archive_rows(source, member)):
        count += 1
        if i in wanted:
            held[i] = project(record, i, key, plan["target"])
    refuse(count == config(dataset, "ORDERED_SPLIT_LOCK")["raw_count"] and wanted == set(held), "Incomplete source archive")
    for index, i in enumerate(positions):
        row = held.pop(i)
        yield index, i, row["id"], row["atoms"], row["target"]

def jarvis_graph_record(partition, row, norm):
    import torch
    from matformer_public.evaluate import crystallographic_graph
    graph = crystallographic_graph(row["atoms"], row["raw_pos"])
    return dict(partition=partition, jid=row["id"], raw_pos=row["raw_pos"], x=graph.x.tolist(),
                edge_index=graph.edge_index.tolist(), edge_attr=graph.edge_attr.tolist(),
                origin=graph.pilot_origin.tolist(), raw_label=row["target"],
                label=float((torch.tensor(row["target"], dtype=torch.float32) - norm["mean"]) / norm["std"]))

def build(dataset, root, graphs=False):
    root = Path(root).resolve()
    source, original_hash = raw_archive(dataset, root)
    parts = ordered_split(dataset)
    plan = config(dataset)
    frozen = config(dataset, "ORDERED_SPLIT_LOCK")
    member, key = ZIP_DATA[dataset][1:]
    parent = root / "prepared"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / dataset
    refuse(not destination.exists(), "Prepared dataset already exists")
    if dataset == "mp_fe":
        refuse(not graphs, "MP FE builds exact graphs on demand through its original graph adapter")
    else:
        if graphs:
            import torch
            torch.set_num_threads(1)
            torch.cuda.is_available = lambda: False
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=parent) as tmp:
        tmp = Path(tmp)
        out = tmp / dataset
        out.mkdir()
        # Keep only offset indices in memory; discard CFID arrays and other unused raw properties.
        used = set(parts["train"]) | set(parts["validation"])
        offsets = {}
        count = 0
        with (tmp / "rows.bin").open("w+b") as stream:
            for i, record in enumerate(archive_rows(source, member)):
                count += 1
                if i in used:
                    row = project(record, i, key, plan["target"])
                    offsets[i] = stream.tell()
                    stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
            refuse(count == frozen["raw_count"] and set(offsets) == used, "Raw row count or order mismatch")
            names = []
            if dataset == "mp_fe":
                input_lock = config("mp_fe", "PORTABLE_TRAIN_INPUTS")["input_SHA256"]
                for part in PARTS[:2]:
                    path = out / ("FE_" + part + ".jsonl")
                    with path.open("xb") as dest:
                        for i in parts[part]:
                            stream.seek(offsets[i])
                            dest.write(stream.readline())
                    refuse(sha(path) == input_lock[part], "Projected MP FE " + part + " bytes differ from the historical input")
                    names.append(path.name)
            else:
                path = out / ("graphs.jsonl.gz" if graphs else "train_validation_raw.jsonl.gz")
                with gzip.open(path, "wt", encoding="utf-8") as dest:
                    for part in PARTS[:2]:
                        for i in parts[part]:
                            stream.seek(offsets[i])
                            row = json.loads(stream.readline())
                            entry = jarvis_graph_record(part, row, plan["normalization"]) if graphs else dict(partition=part, **row)
                            dest.write(json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n")
                names.append(path.name)
        write(out / "split.json", parts)
        names.append("split.json")
        refuse(sha(source) == original_hash, "Raw source changed during preparation")
        write(out / "PREPARED.json", dict(dataset=dataset, raw_SHA256=original_hash, counts=plan["counts"],
              split_lock=frozen, normalization=plan["normalization"], graph_cache=bool(graphs),
              held_out_targets_exported=False, files={name: sha(out / name) for name in names}))
        refuse(not destination.exists(), "Prepared dataset appeared during preparation")
        out.rename(destination)
    return destination
