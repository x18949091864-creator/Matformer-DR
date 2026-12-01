"""Evaluate a local Final checkpoint or a hash-registered historical model."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .data import material_rows, ordered_split, raw_archive
from .interface import (DATASETS, BULK, MPFE, REPO, bulk_data_root, config, configure_shared_lock,
                        device_binding, local_mp_inputs, quiet_cpu, read, refuse, sha, write, verified_release)

def within_run(run, name):
    path = (run / name).resolve()
    refuse(run in path.parents, "Artifact path escapes the run directory.")
    return path

def completion(run, dataset, release_hash):
    receipt = read(run / "PUBLICATION_RUN.json")
    refuse(receipt["dataset"] == dataset and receipt["release_manifest_SHA256"] == release_hash
           and receipt["selection"] == "FINAL_EPOCH500", "Run identity, release or selection does not match.")
    path = within_run(run, receipt["checkpoint"])
    done = within_run(run, receipt["completion"])
    refuse(sha(path) == receipt["checkpoint_SHA256"] and sha(done) == receipt["completion_SHA256"],
           "Final checkpoint or completion receipt changed.")
    return receipt, path, read(done)

def matched_mp_config(state, identity, receipt, done, frozen):
    model = MPFE[receipt["model"]]
    job = dict(task="FE", model=model, seed=receipt["seed"])
    cfg = state["config"]
    c = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":"),
                                              allow_nan=False).encode()).hexdigest()
    refuse(state["schema"] == "MP_FE_TRUE_BATCH32_EPOCH_V1" and not cfg["fixture"]
           and state["epoch"] == done["epoch"] == cfg["epochs"] == 500
           and cfg["steps_per_epoch"] == 1875 and state["global_step"] == 937500
           and state["scheduler_state_dict"]["last_epoch"] == 937500
           and state["job"] == done["job"] == identity["task"] == cfg["job"] == job
           and cfg["effective_training_seed"] == receipt["seed"]
           and done["sha256"] == receipt["checkpoint_SHA256"]
           and state["config_sha256"] == done["config_sha256"] == c
           and identity["numeric_config"] == frozen
           and cfg["shared"] == frozen["task_configs"]["FE"]
           and cfg["model_config"] == frozen["model_config"]
           and state["normalization"] == cfg["normalization"] == frozen["normalization"]["FE"]
           and state["split_identity"] == cfg["split_identity"] == frozen["split_source_hashes"]["FE"]
           and state["source_hashes"] == cfg["source_hashes"] == identity["source_SHA256"]
           and cfg["execution"] == {"physical_batch_size":32, "gradient_accumulation_steps":1, "effective_batch_size":32},
           "Checkpoint does not preserve frozen MP FE training identity.")

def own_model(dataset, run, data_root, release_hash):
    import torch
    from matformer_public.models import make
    receipt, checkpoint, done = completion(run, dataset, release_hash)
    arm, seed = receipt["model"], receipt["seed"]
    if dataset == "mp_bulk":
        from mp_bulk_portable.common import load_plan, verify_plan, configuration, stable
        from mp_bulk_portable.state import receipt_chain, validate_resume
        raw, manifest = bulk_data_root(data_root)
        from mp_bulk_portable.prepare import verify_cache
        verify_cache(raw, manifest)
        plan = load_plan()
        refuse(Path(plan["cache_manifest"]) == manifest, "Different bulk cache than the training data.")
        cache = verify_plan(plan)
        role = BULK[arm]
        cfg = configuration(plan, role, seed, cache)
        h = stable(cfg)
        bind = read(run / "RUN_IDENTITY.json")
        refuse(bind["arm"] == role and bind["seed"] == seed and bind["config_SHA256"] == h
               and bind["plan_SHA256"] == sha(run.parent.parent / "LAUNCH_PLAN.json")
               and done["status"] == "TRAINING_COMPLETE" and done["epoch"] == 500
               and done["global_step"] == 36000 and Path(done["checkpoint"]) == checkpoint
               and done["SHA256"] == receipt["checkpoint_SHA256"] and done["config_SHA256"] == h
               and len(receipt_chain(run)) == 500, "Unbound bulk completion.")
        state = validate_resume(run, checkpoint, h, role, seed)
        recipe = "bulk_" + role
        model = make(recipe, cfg.get("model", {}), seed)
        model.load_state_dict(state["model"], strict=True)
        return model, recipe, receipt, checkpoint, cache
    refuse(dataset == "mp_fe", "Ordinary Test requires a dataset with a public training route.")
    raw_archive(dataset, data_root)
    ordered_split(dataset)
    frozen = config(dataset, "PORTABLE_TRAIN_INPUTS")
    paths = local_mp_inputs(data_root)
    for part, digest in frozen["input_SHA256"].items():
        refuse(sha(paths[part]) == digest, "Training data identity changed.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = read(run / "TASK_IDENTITY.json")
    matched_mp_config(state, identity, receipt, done, frozen)
    commits = [read(p) for p in checkpoint.parent.joinpath("receipts").glob("*.json")]
    refuse(any(r["epoch"] == 500 and r["sha256"] == receipt["checkpoint_SHA256"]
               and r["config_sha256"] == done["config_sha256"] for r in commits), "Missing final MP FE commit.")
    recipe = "mp_standard" if arm == "standard" else ("mp_dr2025" if seed == 2025 else "multiseed_dr")
    model = make(recipe, frozen["model_config"], seed)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model, recipe, receipt, checkpoint, None

def historical_model(dataset, local_id, checkpoint, data_root, allow_legacy):
    from matformer_public.checkpoint import bindings, checked_model
    rows = [r for r in bindings(dataset) if r["id"] == local_id]
    refuse(len(rows) == 1, "Unknown historical checkpoint binding.")
    row = rows[0]
    cache = None
    if dataset == "mp_bulk":
        from mp_bulk_portable.prepare import verify_cache
        cache = verify_cache(*bulk_data_root(data_root))
    else:
        raw_archive(dataset, data_root)
        ordered_split(dataset)
    model = checked_model(row, checkpoint, allow_legacy)
    return model, row["recipe"], dict(model=row["arm"], seed=row["seed"], selection=row["selection"],
           checkpoint_SHA256=row["checkpoint_SHA256"], historical_id=local_id), checkpoint, cache

def write_predictions(dataset, model, recipe, receipt, checkpoint, root, out, cache, uuid):
    model = model.to("cuda:0").eval()
    if dataset == "mp_bulk":
        from mp_bulk_portable.test_worker import infer
        from mp_bulk_portable.contracts import export, validate_export
        identity, predictions = infer(model, cache, "cuda:0")
        binding = dict(arm=recipe.removeprefix("bulk_"), seed=receipt["seed"],
                       checkpoint=str(checkpoint), checkpoint_SHA256=receipt["checkpoint_SHA256"])
        origin = "historical" if "historical_id" in receipt else "publication"
        export(out, identity, predictions, binding, cache["normalization"], dict(GPU_UUID=uuid, mode=origin))
        validate_export(out, binding, identity, cache["normalization"])
        return
    from matformer_public.evaluate import SIZES, metrics, predicted
    plan = config(dataset)
    rows = list(predicted(material_rows(dataset, root, "test"), model, recipe, plan["normalization"], SIZES[dataset], "cuda:0"))
    refuse(len(rows) == plan["counts"][2] and [r["test_row_id"] for r in rows] == list(range(len(rows))),
           "Incomplete ordered held-out coverage.")
    out.mkdir(exist_ok=False)
    path = out / "predictions.csv"
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out / "TEST_COMPLETE.json", dict(status="TEST_COMPLETE", dataset=dataset,
          model=receipt["model"], seed=receipt["seed"], checkpoint_SHA256=receipt["checkpoint_SHA256"],
          selection=receipt["selection"], mode="historical" if "historical_id" in receipt else "publication",
          count=len(rows), unit=plan["unit"], predictions_SHA256=sha(path),
          **metrics(dataset, rows, plan["normalization"])))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--historical-id")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--allow-legacy-state", action="store_true")
    parser.add_argument("--check", action="store_true", help="Verify model and data without Test inference.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.run_dir:
        if args.historical_id or args.checkpoint or args.allow_legacy_state:
            parser.error("Use either a publication run or a registered historical checkpoint.")
        if args.dataset not in ("mp_bulk", "mp_fe"):
            parser.error("No released ordinary training route for this dataset.")
        run = args.run_dir.resolve()
        if args.dataset == "mp_bulk" and not (run / "PUBLICATION_RUN.json").is_file():
            found = [p.parent for p in (run / "runs").glob("*/PUBLICATION_RUN.json")]
            if len(found) != 1:
                parser.error("Specify the completed run directory if the bulk output root has zero or several runs.")
            run = found[0]
    elif not (args.historical_id and args.checkpoint):
        parser.error("Provide --run-dir or both --historical-id and --checkpoint.")
    else:
        run = None
    if not args.check and args.dataset == "jarvis_opt" and args.historical_id:
        from matformer_public.checkpoint import bindings
        rows = [r for r in bindings("jarvis_opt") if r["id"] == args.historical_id and r["arm"] == "Standard"]
        if rows:
            row = rows[0]
            verified = (row.get("prediction_provenance") == "V3_RECONSTRUCTED_EXPORT_BINDING"
                        and bool(row.get("prediction_SHA256")))
            if not verified:
                parser.error("OPT Standard historical prediction requires the registered export binding "
                             "(prediction_SHA256 + prediction_provenance). Only --check is supported without it.")
            import sys
            print("NOTE: OPT Standard prediction provenance is V3-reconstructed (configs/jarvis_opt/"
                  "V3_OPT_STANDARD_BINDINGS.json); the contemporaneous checkpoint->export receipt is absent.",
                  file=sys.stderr)
    release_hash = verified_release()
    out = args.output_dir.resolve() if args.output_dir else (run / "test_results" if run else None)
    if not args.check and (out is None or out.exists() or not out.parent.is_dir()):
        parser.error("Use a new output directory under an existing parent.")
    if run and args.dataset == "mp_bulk":
        process_root = run.parent.parent
        if out is not None:
            refuse(process_root in out.parents, "Local bulk Test output must remain in the bound run root.")
    else:
        process_root = out.parent if out is not None else None

    def load():
        if run:
            return own_model(args.dataset, run, args.data_root, release_hash)
        return historical_model(args.dataset, args.historical_id, args.checkpoint.resolve(),
                                args.data_root, args.allow_legacy_state)

    with tempfile.TemporaryDirectory(prefix="matformer-evaluate-") as scratch:
        os.environ["MATFORMER_OUTPUT_ROOT"] = str(process_root or scratch)
        if args.check:
            quiet_cpu()
            import torch
            torch.set_num_threads(1)
            torch.cuda.is_available = lambda: False
            _, _, receipt, _, _ = load()
            refuse(not torch.cuda.is_initialized(), "Unexpected CUDA initialization")
            print(json.dumps(dict(status="CPU_MODEL_AND_DATA_VERIFIED", test_inference=False,
                                  dataset=args.dataset, model=receipt["model"], seed=receipt["seed"],
                                  selection=receipt["selection"])))
            return
        index, uuid = device_binding(args.device)
        configure_shared_lock(uuid)
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                          TMPDIR=scratch, TEMP=scratch, TMP=scratch)
        tempfile.tempdir = scratch
        try:
            from mp_bulk_portable.gpu import selected_device
            with selected_device(index, uuid):
                import torch
                torch.set_num_threads(1)
                refuse(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Bound CUDA device unavailable.")
                model, recipe, receipt, checkpoint, cache = load()
                write_predictions(args.dataset, model, recipe, receipt, checkpoint, args.data_root, out, cache, uuid)
        finally:
            tempfile.tempdir = None
    print(out)
