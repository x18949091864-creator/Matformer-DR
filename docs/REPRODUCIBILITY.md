# Reproducibility

Model mathematics and the original task engines are supplied alongside the public wrappers. Checkpoint hashes in configs/<task>/HISTORICAL_MODEL_BINDINGS.json identify old states. A fresh ordinary run receives a separate PUBLICATION_RUN.json receipt only after the winning protocol's final epoch is committed. The evaluator binds that receipt to the release manifest, model identity, optimizer schedule, committed checkpoint and frozen data. Historical replay uses the registered hash instead.

The repository includes data locks, graph preparation for JARVIS and MP Bulk, and the on-demand original MP FE graph path. It generates local input/preflight records rather than requiring a server pathname. See [workflow coverage](PUBLICATION_WORKFLOWS.md) for historical receipt boundaries and [environment details](UPSTREAM_PROVENANCE.md) for the original source identity.

## Fixed splits

The fixed train/validation/test material-ID lists are shipped under `splits/`
with their verification report (`splits/README.md`) and the verification
script (`splits/verify_splits.py`). The authoritative regeneration rules are
the seeded positional locks in `configs/<task>/ORDERED_SPLIT_LOCK.json`
(JARVIS FE/OPT, MP FE) and the official fixed pickle partitions (MP Bulk).
The training seed is separate from the split seed.

## Experiments vs archived materials

The paper experiments are recorded as completed (see
[final paper results](FINAL_PAPER_RESULTS.md) and
[REPRODUCIBILITY_MATRIX.csv](../REPRODUCIBILITY_MATRIX.csv)).  Availability
of archived artifacts is tracked separately from experiment completion:
training logs, checkpoints and per-material predictions for several arms
reside on the original research hosts, with their SHA256s pinned in the
local binding files where preserved (e.g.
[docs/MP_BULK_DRALL_VERIFICATION.md](MP_BULK_DRALL_VERIFICATION.md)).  An
independent GPU reproduction has NOT been executed for this release and is
not claimed anywhere in this repository.

## Analysis

- MP Bulk saved prediction pairs use the frozen structure-cluster bootstrap in analysis/paired.py. Supply a private, authorized binding JSON referencing the saved prediction exports. See the module help for options.
- FE performance, paired statistics and mechanism reviewer analyses run against the separately distributed reviewer data bundle. It must carry its own SHA256SUMS and data directory.
- Full distance, layer and coordination replays require the original residual/graph captures and the pinned mechanism dependencies. Their original scripts are under analysis/historical/dr_cms/. They are provided for matched inputs rather than as an automatic recomputation job.

```bash
PYTHONPATH="$PWD/src" python analysis/paired.py --input-manifest "$PAIR_INPUT" --output "$REPORTS/bulk-pair"
python3 -S -B analysis/reproduce_review.py --package "$REVIEWER_ROOT" --output "$REPORTS/reviewer.json"
```

Bootstrap intervals describe material sampling conditional on the trained seeds. Keep the documented overlaps and compare results in the native target unit. The paper tables retain known protocol boundaries.

## Frozen final results

The [publication results manifest](../manifests/PUBLICATION_RESULTS_PROVENANCE.json) binds the final tables to formal statistics and receipts. Registered DR-All checkpoints can be inspected on CPU with the existing checker. Mount the authorized checkpoint locally and use:

```bash
PYTHONPATH="$PWD/src" python -m matformer_public.checkpoint --dataset mp_bulk --id mp_bulk_DRAll_123 --checkpoint "$DRALL_123_CHECKPOINT" --allow-legacy-state
```
