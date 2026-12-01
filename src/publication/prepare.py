import argparse
from pathlib import Path
import os
import json

from .data import ZIP_DATA, raw_archive, ordered_split, build
from .interface import DATASETS, config, quiet_cpu, sha, refuse, invoke

def main():
    parser = argparse.ArgumentParser(description="Build frozen training inputs or check their source")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Only verify source files and split identity")
    parser.add_argument("--graphs", action="store_true", help="Also build the JARVIS training and validation graphs")
    args = parser.parse_args()
    quiet_cpu()
    root = args.data_root.resolve()
    plan = config(args.dataset)
    if args.dataset in ZIP_DATA:
        raw_archive(args.dataset, root)
        ordered_split(args.dataset)
        if not args.check:
            print(build(args.dataset, root, args.graphs))
    else:
        for row in plan["artifacts"].values():
            source = root / "raw" / row["name"]
            refuse(source.is_file() and sha(source) == row["SHA256"], "Missing or changed official bulk partition: " + source.name)
        if not args.check:
            prepared = root / "prepared"
            prepared.mkdir(exist_ok=True)
            os.environ["MATFORMER_OUTPUT_ROOT"] = str(prepared)
            invoke("mp_bulk_portable.prepare_graphs", ["--raw-dir", root / "raw", "--output", prepared / "mp_bulk"])
    print(json.dumps(dict(status="RAW_AND_SPLIT_CHECKED" if args.check else "PREPARED", dataset=args.dataset, counts=plan["counts"])))
