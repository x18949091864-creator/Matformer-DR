#!/usr/bin/env python3
"""Check a small projection against frozen historical training rows. Never run Test."""
import argparse
from pathlib import Path
import gzip
import itertools
import json
import hashlib

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _publication_bootstrap
from publication.data import archive_rows, project, ordered_split, jarvis_graph_record, ZIP_DATA
from publication.interface import config, quiet_cpu, read, sha

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--dataset", choices=("mp_fe", "jarvis_fe", "jarvis_opt"), required=True)
    parser.add_argument("--historical-training-file", type=Path, required=True)
    args = parser.parse_args()
    quiet_cpu()
    plan = config(args.dataset)
    assert sha(args.raw) == plan["artifacts"]["archive"]["SHA256"]
    positions = set(ordered_split(args.dataset)["train"])
    _, member, key = ZIP_DATA[args.dataset]
    count = 0
    if args.dataset == "mp_fe":
        # Scan a small raw prefix then match the corresponding projected historical lines.
        actual = {i: project(row, i, key, plan["target"])
                  for i, row in enumerate(itertools.islice(archive_rows(args.raw, member), 8)) if i in positions}
        expected = {}
        needles = {('"raw_pos": ' + str(i) + ',').encode(): i for i in actual}
        with args.historical_training_file.open("rb") as f:
            for line in f:
                for needle, i in needles.items():
                    if needle in line[:160]:
                        expected[i] = line
                if len(expected) == len(actual):
                    break
        encoded = {i: (json.dumps(row, allow_nan=False) + "\n").encode() for i, row in actual.items()}
        assert encoded and encoded == expected, (list(actual), list(expected))
        count = len(actual)
    else:
        import torch
        torch.set_num_threads(1)
        torch.cuda.is_available = lambda: False
        with gzip.open(args.historical_training_file, "rt") as stream:
            stream.readline()
            reference = json.loads(stream.readline())
        pos = reference["raw_pos"]
        assert pos in positions
        record = next(itertools.islice(archive_rows(args.raw,member), pos, pos+1))
        row = project(record, pos, key, plan["target"])
        generated = jarvis_graph_record("train", row, plan["normalization"])
        if args.dataset == "jarvis_fe":
            assert generated == reference
        else:
            for k in ("jid", "raw_pos", "x", "edge_index", "edge_attr", "origin"):
                assert generated[k] == reference[k]
            assert generated["raw_label"] == float(record["optb88vdw_bandgap"])
        assert not torch.cuda.is_initialized()
        count = 1
    print(json.dumps(dict(dataset=args.dataset, tested_train_rows=count, status="BITWISE_PROJECTION_MATCH",
                          true_test_inference=False)))
if __name__ == "__main__":
    main()
