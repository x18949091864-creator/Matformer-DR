"""Single-task dispatcher to the accepted training engines."""
import argparse
from pathlib import Path
import os
import json

from .data import ordered_split, raw_archive
from .interface import BULK, MPFE, DATASETS, bulk_data_root, config, device_binding, invoke, local_mp_inputs, quiet_cpu, read, refuse, sha, write, verified_release

JARVIS_BLOCK = ("BLOCKED: JARVIS native training needs a relocated full-run preflight and cache receipt. "
                "Public data preparation and historical checkpoint inspection are available independently.")

def choose(args):
    if args.dataset == "mp_bulk":
        refuse(args.model in BULK and args.seed in (123, 42, 2025), "Unsupported MP Bulk model or seed.")
        return BULK[args.model], bulk_data_root(args.data_root)
    if args.dataset == "mp_fe":
        refuse(args.model in MPFE, "Unsupported MP FE model.")
        role = MPFE[args.model]
        refuse(args.seed in config("mp_fe", "PORTABLE_TRAIN_INPUTS")["seeds"][role], "Unsupported MP FE seed.")
        raw_archive("mp_fe", args.data_root)
        ordered_split("mp_fe")
        rows = local_mp_inputs(args.data_root)
        return role, ["--model", role, "--seed", args.seed, "--train", rows["train"], "--validation", rows["validation"]]
    raw_archive(args.dataset, args.data_root)
    ordered_split(args.dataset)
    raise ValueError(JARVIS_BLOCK)

def bind_bulk(root, data):
    raw, manifest = data
    receipt = root / "LAUNCH_PLAN.json"
    if receipt.is_file():
        plan = read(receipt)
        refuse(Path(plan["cache_manifest"]) == manifest and plan["cache_manifest_SHA256"] == sha(manifest),
               "Existing output is bound to different prepared data.")
    else:
        invoke("mp_bulk_portable.prepare", ["--raw-dir", raw, "--cache-manifest", manifest])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        quiet_cpu()
    try:
        role, data = choose(args)
    except ValueError as exc:
        parser.error(str(exc))
    release_hash = verified_release()
    out = args.output_dir.resolve()
    if args.output_dir.is_symlink():
        parser.error("Symlink output directory refused.")
    os.environ["MATFORMER_OUTPUT_ROOT"] = str(out if args.dataset == "mp_bulk" else out.parent)
    if args.dataset == "mp_bulk":
        bind_bulk(out, data)
        invoke("mp_bulk_portable.entry", ["--check"])
    else:
        invoke("matformer_public.train_mp_fe", ["--check", *data])
    if args.check:
        return
    index, uuid = device_binding(args.device)
    from .interface import configure_shared_lock
    configure_shared_lock(uuid)
    device = ["--gpu-index", index, "--gpu-uuid", uuid]
    if args.dataset == "mp_bulk":
        invoke("mp_bulk_portable.entry", ["--train", "--arm", role, "--seed", args.seed, *device,
                                          "--approve", "TRAIN_MP_BULK_PORTABLE"])
        candidates = list((out / "runs").glob(f"{role}_seed{args.seed}_*"))
        refuse(len(candidates) == 1, "Ambiguous training run.")
        run = candidates[0]
        completion = run / "TRAINING_COMPLETE.json"
        checkpoint = run / "checkpoints" / "epoch_500" / "state.pt"
    else:
        invoke("matformer_public.train_mp_fe", ["--train-single", *data, "--run-dir", out, *device,
                                                "--approve", "START_FROZEN_MP_FE_SINGLE_TASK"])
        run = out
        checkpoint = run / "checkpoints" / f"FE_{role}_seed{args.seed}" / "last.pt"
        completion = checkpoint.with_name("TRAINING_COMPLETE.json")
    refuse(completion.is_file() and checkpoint.is_file(), "Training has no complete final checkpoint.")
    refuse(verified_release() == release_hash, "Release identity changed during training.")
    receipt = dict(dataset=args.dataset, model=args.model, seed=args.seed, checkpoint=str(checkpoint.relative_to(run)),
                   completion=str(completion.relative_to(run)), checkpoint_SHA256=sha(checkpoint),
                   completion_SHA256=sha(completion), selection="FINAL_EPOCH500",
                   release_manifest_SHA256=release_hash)
    write(run / "PUBLICATION_RUN.json", receipt)
    print(run)
