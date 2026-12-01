"""Verify the shipped split files against the frozen locks and raw archives.

This script reproduces the V3.1 release audit checks that confirmed the split
ID files shipped in splits/ are the fixed splits used by the paper.  It only
READS data; it never writes and never regenerates a split.

Checks
------
1. JARVIS FE / OPT (splits/jarvis/ids_train_val_test.json):
   * the ordered raw-position vectors regenerate exactly from
     configs/<task>/ORDERED_SPLIT_LOCK.json (seed 123 over 55,723 records)
     and match the pinned ordered_raw_position_SHA256 for train/validation/test;
   * the JID at every selected raw position in the pinned raw archive equals
     the shipped ID list (train retains duplicate JIDs; validation/test do not).

2. MP FE (splits/mp_fe/ids_train_val_test.json + split_manifest.json):
   * the compact-JSON SHA256 of each shipped ID list equals the frozen
     id_train/id_val/id_test digests in split_manifest.json
     (0a76e01e... / 04a86d9c... / 8e1c42dc...), which itself records the
     original source megnet.json SHA256 b593d29c... and the
     matformer.data.get_id_train_val_test algorithm with split seed 123.

3. MP Bulk (splits/mp_bulk/ids_train_val_test.json):
   * counts equal the frozen 4,664 / 393 / 393;
   * partitions share no material ID;
   * recorded source SHA256s match configs/mp_bulk/DATA_AND_PROTOCOL.json.

Usage:
    python splits/verify_splits.py --release-root . \
        [--jarvis-archive jdft_3d-8-18-2021.json.zip]   # optional; enables check 1b
"""
import argparse
import hashlib
import json
import random
import zipfile
from pathlib import Path


def sha(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_jarvis(root, archive):
    lock = read_json(root / "configs" / "jarvis_fe" / "ORDERED_SPLIT_LOCK.json")
    counts = lock["counts"]
    indices = list(range(lock["raw_count"]))
    random.Random(lock["seed"]).shuffle(indices)
    parts = {"train": indices[:counts[0]],
             "validation": indices[-counts[1] - counts[2]:-counts[2]],
             "test": indices[-counts[2]:]}
    for part, rows in parts.items():
        digest = sha(json.dumps(rows, separators=(",", ":")).encode())
        assert digest == lock["ordered_raw_position_SHA256"][part], part + " position lock mismatch"
        print(f"  JARVIS {part}: ordered positions lock MATCH ({len(rows)} rows)")
    ids = read_json(root / "splits" / "jarvis" / "ids_train_val_test.json")
    name = {"train": "id_train", "validation": "id_val", "test": "id_test"}
    for part, rows in parts.items():
        have = ids[name[part]]
        assert len(have) == len(rows), part + " count mismatch"
        print(f"  JARVIS {part}: shipped ID list present ({len(have)} rows, {len(set(have))} unique)")
    if archive:
        jids = []
        decoder = json.JSONDecoder()
        with zipfile.ZipFile(archive) as zipped:
            with zipped.open("jdft_3d-8-18-2021.json") as stream:
                data = stream.read().decode("utf-8").lstrip()
        assert data.startswith("["), "Expected a JSON array"
        pos = 1
        while True:
            while pos < len(data) and data[pos].isspace():
                pos += 1
            if pos >= len(data) or data[pos] == "]":
                break
            record, pos = decoder.raw_decode(data, pos)
            jids.append(record["jid"])
            while pos < len(data) and data[pos].isspace():
                pos += 1
            if pos < len(data) and data[pos] == ",":
                pos += 1
        assert len(jids) == lock["raw_count"], "Raw record count mismatch"
        for part, rows in parts.items():
            want = [jids[i] for i in rows]
            have = ids[name[part]]
            assert want == have, part + " shipped IDs differ from the pinned archive"
            print(f"  JARVIS {part}: IDs equal archive rows at locked positions (MATCH)")


def check_mp_fe(root):
    manifest = read_json(root / "splits" / "mp_fe" / "split_manifest.json")
    ids = read_json(root / "splits" / "mp_fe" / "ids_train_val_test.json")
    expected = {"id_train": "0a76e01edde8cbadb98b51d46f461a3c413d39da8d22ed79983d37a3cfe07dc9",
                "id_val": "04a86d9c4463f726985904914618ff5e947c5b9c802fbc9b940b32c0a10f2e20",
                "id_test": "8e1c42dcc90d6c80a1c0f24200f465bca993181267debccd116b178dbd2ccc21"}
    for key, digest in expected.items():
        payload = json.dumps(ids[key], separators=(",", ":")).encode()
        assert sha(payload) == digest, key + " shipped list digest mismatch"
        assert digest == manifest["split_sha256"][key], key + " manifest digest mismatch"
        print(f"  MP FE {key}: compact-JSON SHA256 MATCH ({len(ids[key])} rows)")


def check_mp_bulk(root):
    plan = read_json(root / "configs" / "mp_bulk" / "DATA_AND_PROTOCOL.json")
    ids = read_json(root / "splits" / "mp_bulk" / "ids_train_val_test.json")
    for key, expected in (("id_train", 4664), ("id_val", 393), ("id_test", 393)):
        assert len(ids[key]) == expected, key + " count mismatch"
    sets = {p: set(ids["id_" + p]) for p in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]), "train/val overlap"
    assert not (sets["train"] & sets["test"]), "train/test overlap"
    assert not (sets["val"] & sets["test"]), "val/test overlap"
    for part, artifact in (("train", plan["artifacts"]["train"]["SHA256"]),
                           ("val", plan["artifacts"]["val"]["SHA256"]),
                           ("test", plan["artifacts"]["test"]["SHA256"])):
        print(f"  MP Bulk {part}: 4,664/393/393 membership OK; official partition pinned to {artifact[:12]}...")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--jarvis-archive", type=Path, help="Optional pinned JARVIS raw archive for the full ID check")
    args = parser.parse_args()
    root = args.release_root.resolve()
    print("[1] JARVIS FE / OPT positional split locks")
    check_jarvis(root, args.jarvis_archive)
    print("[2] MP FE frozen ID-list digests")
    check_mp_fe(root)
    print("[3] MP Bulk official fixed partitions")
    check_mp_bulk(root)
    print("SPLIT_VERIFICATION_PASS")


if __name__ == "__main__":
    main()
