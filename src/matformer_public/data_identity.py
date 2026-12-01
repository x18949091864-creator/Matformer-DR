"""Audit exact external datasets and referenced split files without changing them."""
import argparse
import csv
import json
from pathlib import Path
from .checkpoint import digest

TASKS = ("jarvis_fe","jarvis_opt","mp_fe","mp_bulk")
def protocol(dataset):
    if dataset not in TASKS:
        raise ValueError("Unknown dataset")
    return json.loads((Path(__file__).resolve().parents[2] / "configs" / dataset / "DATA_AND_PROTOCOL.json").read_text())

def checked_files(dataset, mapping):
    plan = protocol(dataset)
    artifacts = plan["artifacts"]
    if set(mapping) != set(artifacts):
        raise ValueError("Specify exactly these roles: " + ", ".join(artifacts))
    for role, expected in artifacts.items():
        if digest(mapping[role]) != expected["SHA256"]:
            raise ValueError("Historical identity mismatch: " + role)
    if dataset.startswith("jarvis"):
        split = json.loads(mapping["split"].read_text())
        keys = ("train_raw_positions", "validation_raw_positions")
        parts = [split[k] for k in keys]
        if dataset == "jarvis_fe":
            with mapping["test_order"].open(newline="") as f:
                test = list(csv.DictReader(f))
            if [r["jid"] for r in test] != split["test_jids"]:
                raise ValueError("Wrong JARVIS FE ordered identities")
            parts.append([int(x["raw_pos"]) for x in test])
        else:
            parts.append(split["test_raw_positions"])
        if [len(x) for x in parts] != plan["counts"] or len(set(sum(parts, []))) != sum(plan["counts"]):
            raise ValueError("Unexpected positions, overlap or dimensions")
    elif dataset == "mp_fe":
        with mapping["split"].open(newline="") as stream:
            identities = list(csv.DictReader(stream))
        counts = [sum(r["partition"] == x for r in identities) for x in ("train","validation","test")]
        if counts != plan["counts"]:
            raise ValueError("Wrong fixed row counts")
    return plan

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=TASKS, required=True)
    p.add_argument("--file", action="append", default=[], type=lambda x:x.split("=",1),
        metavar="ROLE=FILE", help="Exactly one path for each artifact role")
    p.add_argument("--describe", action="store_true", help="Print expected roles and frozen identity")
    args = p.parse_args()
    if args.describe:
        print(json.dumps(protocol(args.dataset),indent=2));return
    mapping = {k:Path(v) for k,v in args.file}
    if len(mapping) != len(args.file):
        p.error("Duplicate file role")
    result = checked_files(args.dataset,mapping)
    print(json.dumps({"status":"FROZEN_IDENTITY_VERIFIED","dataset":args.dataset,"counts":result["counts"],
        "unit":result["unit"],"selection":result["test_checkpoint"],"model_forward":False}))
if __name__=="__main__":
    main()
