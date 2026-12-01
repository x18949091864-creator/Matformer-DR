# Results summaries

The archived tables contain the final paper results and status records.
Per-structure predictions, raw data, graph caches and complete checkpoints
remain external to this repository (see docs/REPRODUCIBILITY.md).

## Final tables

* [PROJECT_FINAL_MODEL_RESULTS.csv](PROJECT_FINAL_MODEL_RESULTS.csv) — final
  per-task model results in the native metric units, with per-seed evidence
  status.  All four main tasks and all paper controls are COMPLETE; no paper
  experiment is pending.
* [PROJECT_PAIRED_STATISTICS.csv](PROJECT_PAIRED_STATISTICS.csv) — fixed
  training-seed effects and formal material-level intervals.
* [PROJECT_EXPERIMENT_COVERAGE.csv](PROJECT_EXPERIMENT_COVERAGE.csv) — frozen
  per-task data locks and audit boundaries.

## MP Bulk

* [MP_BULK_FIVE_MODEL_SUMMARY.csv](MP_BULK_FIVE_MODEL_SUMMARY.csv) — the four
  paper models (Standard, Active-MLP, DR-All, DR) with verified three-seed
  MAE/RMSE/R²; the discontinued Stage20 CoupledDR study carries no result.
* [MP_BULK_PAIRED_COMPARISON.csv](MP_BULK_PAIRED_COMPARISON.csv) — the four
  paper paired contrasts (paper Table 6) with material-cluster bootstrap
  95% intervals, win rates and trimmed means.
* [MP_BULK_FOUR_MODEL_SUMMARY.csv](MP_BULK_FOUR_MODEL_SUMMARY.csv) — the
  earlier four-model summary retained for history.
* Independent recomputation source: [verification/output/mp_bulk_recompute.json](../verification/output/mp_bulk_recompute.json)
  (bit-level agreement with the paper at reported precision).

## JARVIS / MP formation energy and OPT

* [JARVIS_FE_FINAL500_MODEL_SUMMARY.csv](JARVIS_FE_FINAL500_MODEL_SUMMARY.csv),
  [JARVIS_FE_ACTIVEMLP_FINAL500.csv](JARVIS_FE_ACTIVEMLP_FINAL500.csv) —
  JARVIS FE Final500 results (Standard, DR, EP, Mask, TRAIN_SHUFFLE,
  Active-MLP).
* [MP_FE_FINAL500_SUMMARY.csv](MP_FE_FINAL500_SUMMARY.csv) — MP FE results
  (Standard/DR paired seeds 123/42/2025; DR3407 supplemental; Standard3407
  collapsed at epoch 177 and has no final checkpoint).
* [JARVIS_OPT_FINAL300_AUXILIARY.csv](JARVIS_OPT_FINAL300_AUXILIARY.csv) —
  OPT Final300 means; BG_A0 (Standard) is `NORMAL_TRAINING_VERIFIED_V3`, the
  other arms are `HISTORICAL_FINAL300`.
* [JARVIS_OPT_BANDGAP_CONDITIONAL.csv](JARVIS_OPT_BANDGAP_CONDITIONAL.csv) —
  OPT DR / Mask / inference-time radial shuffle per-seed metrics.

The historical three-model MP Bulk table
([MP_BULK_THREE_MODEL_SUMMARY.csv](MP_BULK_THREE_MODEL_SUMMARY.csv)) and the
historical three-contrast paired table are preserved as source history; the
final MP Bulk numbers use the four-model tables above.
