# MP Bulk DR-All Verification Report (Public Release V3, retained in V3.1)

**Date:** 2026-12-01 (audit performed in V3 preparation)
**Scope:** Phase B — replace the obsolete DR-All "PENDING" status with verified formal results.
**Policy:** Original research directories were read-only during this audit. No training, no
checkpoint modification, no prediction modification. All numbers below were re-derived from
the actual per-material prediction files (or, where noted, from the SHA-pinned archived
per-material error files) by an independent script:
`verification/mp_bulk_recompute.py` (output: `verification/output/mp_bulk_recompute.json`).
**Path note:** machine-specific research-tree locations were abstracted to
`<RESEARCH_TREE>` / `<ORIGINAL_LINUX_HOST>` for the public copy; all hashes,
row counts and recomputed metrics are unchanged from the original report.

## 1. Official DR-All training runs (all three seeds found and verified)

| Seed | Run directory (original research tree, read-only) | Final500 state.pt | SHA256 verified on disk | Parameters |
|------|---------------------------------------------------|-------------------|-------------------------|-----------|
| 123  | `<RESEARCH_TREE>\DR_BulkModulus_MP_CoreAblations_OfficialStrict_v1\runs\DRAll_seed123_20261124T104312_441481Z` | checkpoints/epoch_500/state.pt (35,741,380 B) | `dc3037978aff955d80b764f3ca3b4ad22f5894b329a1c1d625a7a541d46ef122` (matches receipt) | 3,026,881 (state field + config) |
| 42   | `...\runs\DRAll_seed42_20261124T122311_856743Z` | epoch_500/state.pt (35,741,188 B) | `aa996d8ebd1327368852b2688a36fd623f371db577a0ea27bbbee977fd32902a` | 3,026,881 |
| 2025 | `...\runs\DRAll_seed2025_20261124T133125_857279Z` | epoch_500/state.pt (35,741,508 B) | `ebc28bfbaa189d49793f8e0ce03848d5b17274b058bfb04bc209728686ea701c` | 3,026,881 |

Each run carries: `config.json` (arm DRAll, lr 0.001, batch 64, 500 epochs, AdamW wd 1e-5,
OneCycleLR, MSE, normalization mean 1.9352313585523846 / std 0.36424715045168876 ddof 0,
selection FINAL_EPOCH500), `RUN_IDENTITY.json` (config_SHA256, plan_SHA256, explicit GPU
index/UUID), `TRAINING_COMPLETE.json` (epoch 500, global_step 36000, best-validation
recorded separately — e.g. seed 123: epoch 481, val MAE 0.03855424779900635), `train.log`
(473 KB class; ends `TRAINING_COMPLETE_NO_AUTOMATIC_TEST_OR_NEXT_TASK`), and a full
per-epoch COMMIT.json receipt chain (`checkpoints/epoch_*/COMMIT.json`, epochs 1–500 with
`state_SHA256`, `order_SHA256`, metrics, `previous_receipt_SHA256` chaining).

The state.pt files were loaded on CPU (torch 2.13.0+cpu, weights_only) in this audit;
SHA256s re-verified and the recorded `parameters: 3026881` field read back.

## 2. Fixed test set (393 rows) per-seed predictions

| Seed | predictions.csv (evaluation) | Lines | SHA256 (disk) | SHA256 (official receipt) |
|------|------------------------------|-------|---------------|---------------------------|
| 123  | `...\CoreAblations_OfficialStrict_v1\unified_test\stage19_evaluation_20261125T022534_444638Z\results\DRAll_seed123\predictions.csv` | 394 (=393+header) | `4bd6b89e...f1ac0c` | matches |
| 42   | `...\results\DRAll_seed42\predictions.csv` | 394 | `8085582b...2b6e4d` | matches |
| 2025 | `...\results\DRAll_seed2025\predictions.csv` | 394 | `8365bd4a...13e763b` | matches |

Columns: test_index, material_id, structure_SHA256, raw_label_log10_GPa, normalized_target,
normalized_prediction, y_true_log10_GPa, y_pred_log10_GPa, absolute_error, squared_error,
arm, seed, checkpoint, checkpoint_SHA256. Test identity hash: `4a9d60a669ddefd0bcf6b905f34e75d3ba63a8d45273ca42ee1ee1318bfe0e91`
(same for all four arms — the four arms share one fixed 393-row test set).

## 3. Data and graph-cache identity

- `data_manifest_SHA256`: `051d300d85ecd34bac717748189db1c5d61d26aae3927a203328e1c617a22460` (identical across DR-All and Active-MLP runs)
- ordered data identity source: `.../full5450_graph_cache/FULL_DATA_IDENTITY.csv`, SHA256 `9997c9771011c10e950cca08e63d1c6f3dcd7747c134cbec792df99d3646eda1`
- code_manifest_SHA256 (DR-All): `1970f8f11500f43d77b4171e373b742cf9909f63ded7ebe83753b08e064efd69`; protocol_SHA256 `d1c50af8ad75605356fcc3b8e4f8ef452a5e380bd2693c1e7ee8c9ce190ff644`

## 4. DR vs DR-All sampling order

- `BINDINGS.json` (stage19): `order_matches_DRPhysical: 500` for all three seeds.
- `DR_Final_Publication_Evidence_20261125T024245_691753Z\MP_BULK_ORDER_EVIDENCE_1500.csv`:
  1500 rows = 3 seeds × 500 epochs; every row has `DR_All_order_SHA256 == DR_Physical_order_SHA256` (0 mismatches).
Conclusion: the realized per-epoch minibatch sampling order matches between DR-All and DR
for every epoch of every seed, as stated in the manuscript (Section 5.2).

## 5. Independently recomputed statistics (this audit)

Tier A = recomputed from raw local predictions; Tier B = recomputed from SHA-pinned
archived per-material errors (Standard/DR raw prediction CSVs are stored on the original
Linux research machine; their SHA256s are pinned locally).

| Arm | Tier | MAE (mean ± ddof1) | RMSE (mean ± ddof1) | R² (mean ± ddof1) | Paper (Table 5 / S6) match |
|-----|------|--------------------|---------------------|-------------------|----------------------------|
| Standard | B | 0.043749 ± 0.001306 | 0.080500 ± 0.001983 | 0.950878 ± 0.002405* | OK (6 dp) |
| Active-MLP | A | 0.043365 ± 0.001542 | 0.076673 ± 0.003115 | 0.955406 ± 0.003591 | OK (6 dp) |
| DR-All | A | 0.042579 ± 0.001686 | 0.078290 ± 0.006188 | 0.953364 ± 0.007504 | OK (6 dp) |
| DR | B | 0.038728 ± 0.001573 | 0.067181 ± 0.001132 | 0.965795 ± 0.001157* | OK (6 dp) |

* R² for Standard/DR derived from the pinned per-seed RMSE and the test-target variance of
the fixed 393-row test set (obtained from the local DR-All predictions).

Material-cluster bootstrap (materials = structure clusters; 10,000 resamples;
`numpy.random.default_rng(20261122)`; percentile 2.5/97.5; each contrast in a fresh RNG
stream, matching the historical per-process layout):

| Contrast | ΔMAE | 95% CI (independent) | 95% CI (historical) | Paper (Table 6) |
|----------|------|----------------------|---------------------|-----------------|
| Standard − DR | 0.005021002738524997 | [0.002555199529749754, 0.007608959129809187] | [0.0025551995297497555, 0.007608959129809188] | 0.005021 [0.002555, 0.007609] OK |
| Active-MLP − DR | 0.004636261645893562 | [0.002188258418608315, 0.007160543306623864] | [0.002188258418608313, 0.007160543306623871] | 0.004636 [0.002188, 0.007161] OK |
| DR-All − DR | 0.003850786120409599 | [0.001834389373893001, 0.006106620945846203] | [0.0018343893738930017, 0.006106620945846203] | 0.003851 [0.001834, 0.006107] OK |
| Standard − Active-MLP | 0.000384741092631438 | [−0.001780052800849676, 0.002579242920978043] | [−0.0017800528008496761, 0.002579242920978043] | 0.000385 [−0.001780, 0.002579] OK |

Per-seed DR-All − DR (Table S2): seed 123 Δ 0.003759 CI [0.001039, 0.006498] rel 9.22%;
seed 42 Δ 0.003786 CI [0.000864, 0.006870] rel 8.83%; seed 2025 Δ 0.004008 CI [0.000326,
0.008674] rel 9.09% — all reproduced exactly at paper precision.

Fig. S2/S5 descriptors (recomputed): win rates 0.534351 (Std−DR), 0.539440 (Active−DR),
0.529262 (DRAll−DR); medians 0.000869, 0.000621, 0.000542; means excluding the 20 largest
|Δ| 0.001685, 0.001805, 0.001384 — all match the manuscript at reported precision.

## 6. V3 document updates applied

- README (V3): DR-All results VERIFIED; PENDING removed.
- results/MP_BULK_FIVE_MODEL_SUMMARY.csv and results/MP_BULK_PAIRED_COMPARISON.csv written
  from the independent recomputation (CoupledDR is the discontinued Stage20 direct-attention
  study; it is NOT part of the paper and carries no formal result).
- REPRODUCIBILITY_MATRIX.csv updated accordingly.

## 7. Verification level reached

| Level | Status |
|-------|--------|
| SOURCE_PRESENT (training/evaluation/analysis code) | PASS (V2 portable code + original packages) |
| STATIC_CHECK_PASS (structure/param counts) | PASS (audited separately, see Phase E report) |
| CPU_FIXTURE_PASS | PASS (recorded in original packages: cpu_fixture/synthetic_exports; V2 smoke tests) |
| CHECKPOINT_VERIFIED (SHA256 identity) | PASS for all 3 DR-All seeds (disk hash == receipts) |
| SAVED_RESULT_REPRODUCED (statistics from real prediction files) | PASS (this report; bit-level agreement at 1e-15) |
| GPU_REPRODUCTION_VERIFIED (retraining from scratch) | NOT_RUN (GPU training not authorized in this task) |

Outstanding (researcher to provide for a complete archive): the raw per-material
`predictions.csv` and run directories for MP Bulk Standard and DR (currently on the
original Linux machine `<ORIGINAL_LINUX_HOST>/DR_BulkModulus_MP_OfficialStrict_v1`);
their per-seed metrics, checkpoint SHA256s and prediction SHA256s are already pinned in the
local evidence files and were cross-checked here.
