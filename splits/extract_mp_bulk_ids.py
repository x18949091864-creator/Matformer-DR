"""Extract material IDs from the official fixed MP Bulk modulus partitions.

The MP Bulk benchmark ships three official pickle files (train/validation/test)
from the author-designated Figshare project (see docs/DATASETS.md).  Those files
ARE the fixed split; this script only reads their row order and material IDs so
that the membership can be archived as plain JSON.  It does NOT reshuffle,
deduplicate, or alter the partitions in any way.

Usage:
    python splits/extract_mp_bulk_ids.py \
        --train bulk_megnet_train.pkl --val bulk_megnet_val.pkl \
        --test bulk_megnet_test.pkl --output splits/mp_bulk/ids_train_val_test.json

Checks performed before writing:
  * counts equal the frozen 4,664 / 393 / 393 (configs/mp_bulk/DATA_AND_PROTOCOL.json)
  * no ID is shared between partitions
  * the training-target mean and population standard deviation of the
    'bulk modulus' column (already log10(GPa)) equal the frozen normalization
    1.9352313585523846 / 0.36424715045168876 recorded in the protocol config
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

COUNTS = {"train": 4664, "val": 393, "test": 393}
PINNED = {"mean": 1.9352313585523846, "std": 0.36424715045168876}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    import pickle
    with open(path, "rb") as stream:
        rows = pickle.load(stream)
    assert isinstance(rows, list) and rows and isinstance(rows[0], dict), "Unexpected pickle layout"
    ids = [row["id"] for row in rows]
    labels = [float(row["bulk modulus"]) for row in rows]
    assert len(ids) == len(labels)
    return ids, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = {}
    labels = {}
    for part, path in (("train", args.train), ("val", args.val), ("test", args.test)):
        ids, part_labels = load(path)
        assert len(ids) == COUNTS[part], f"{part}: expected {COUNTS[part]} rows, got {len(ids)}"
        assert len(set(ids)) == len(ids), f"{part}: duplicate material IDs"
        payload["id_" + part] = ids
        labels[part] = part_labels

    sets = {p: set(payload["id_" + p]) for p in ("train", "val", "test")}
    assert not sets["train"] & sets["val"] and not sets["train"] & sets["test"] and not sets["val"] & sets["test"], \
        "Partitions overlap"

    tr = labels["train"]
    mean = math.fsum(tr) / len(tr)
    std = math.sqrt(math.fsum((x - mean) ** 2 for x in tr) / len(tr))
    assert abs(mean - PINNED["mean"]) < 1e-12 and abs(std - PINNED["std"]) < 1e-12, \
        "Training labels do not reproduce the frozen normalization"

    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit("Refusing to overwrite " + str(out))
    with out.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False)
    print(json.dumps({
        "status": "MP_BULK_SPLIT_IDS_WRITTEN",
        "output": str(out),
        "counts": {p: len(payload["id_" + p]) for p in ("train", "val", "test")},
        "train_label_mean": mean, "train_label_pop_std": std,
        "sources": {"train": sha(args.train), "val": sha(args.val), "test": sha(args.test)},
    }, indent=2))


if __name__ == "__main__":
    main()
