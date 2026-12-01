# JARVIS OPT "normal training" verification report (Public Release V3, retained in V3.1)

**Date:** 2026-12-01 (V3 audit; original research trees read-only).
**Researcher statement (per task brief):** OPT Standard and DR are both normal training results.
**Audit policy:** statuses may be updated ONLY where the local evidence supports them; no
authentication check was removed and nothing was forced to PASS.
**Path note:** machine-specific research-tree locations were abstracted to
`<RESEARCH_TREE>` / `<ORIGINAL_LINUX_HOST>` for the public copy; all hashes,
row counts and recomputed metrics are unchanged from the original report.

## 1. What the V2 package said (obsolete wording checked)

- `results/JARVIS_OPT_FINAL300_AUXILIARY.csv` labels BG_A0 `CONDITIONAL_STANDARD_SOURCE` and
  the other arms `HISTORICAL_FINAL300`; the filename itself calls the table "AUXILIARY".
- `results/bg_provenance_audit.json`: `BG_STANDARD_CONDITIONAL_UNCHANGED`; "do not elevate
  conditional Standard-BG evidence to fully verified main claim".
- `docs/EXPERIMENT_COMPLETENESS_MATRIX.csv`: OPT row `SOURCE_PRESENT_NOT_FULLY_VERIFIED`,
  "Standard auxiliary evidence remains conditional".
- `configs/jarvis_opt/HISTORICAL_MODEL_BINDINGS.json`: Standard selection
  `FINAL_EPOCH300_HISTORICAL_EXPORT_CHAIN`, `prediction_SHA256: null` for all bindings.

## 2. OPT Standard (BG_A0) — evidence found in this audit (all three seeds)

For each seed 123 / 42 / 3407:

| Item | Seed 123 | Seed 42 | Seed 3407 |
|------|----------|---------|-----------|
| Run directory (local) | `<RESEARCH_TREE>\matformer_bandgap_official_seed123_300epoch_20261017_180731_resume_20261018_114415` | `...\matformer_bandgap_official_seed42_300epoch_20261017_123313` | `...\matformer_bandgap_official_seed3407_300epoch` |
| config.json | target optb88vdw_bandgap; epochs 300; batch 64; lr 0.0008; wd 1e-5; adamw; onecycle; split 0.8/0.1/0.1 | same | same |
| checkpoint_300.pt SHA256 (disk) | `872e49e5...` matches binding registry | `9e7930a4...` matches | `d5d0ab15...` matches |
| history_val.json | loss/mae/neg_mae × 300 epochs (0.4964 → 0.1421) | 300 epochs (0.4806 → 0.1407) | 300 epochs (0.4780 → 0.1369) |
| Test export | `..._sample_export_20261019_175704\test_predictions_verified.csv`, 5,572 rows, SHA256 `2bf0b366...` | 5,572 rows, `ec20bab4...` | 5,572 rows, `a0bbdb22...` |
| MAE recomputed from export | 0.140947803299639 | 0.139990979315426 | 0.134929173050995 |

Three-seed mean 0.138622651889 ± 0.0032342259472 — identical to the paper's
0.138623 ± 0.003234. Note: the seed-123 run name contains `resume_20261018_114415`; the
validation history covers the full 300-epoch trajectory, consistent with the Ignite
resume protocol used by this project.

### Verdict for Standard
The training-side evidence is a normal, completed 3-seed × 300-epoch training
(checkpoints SHA-bound in the registry, complete validation trajectories, fixed 5,572-row
test exports whose metrics match the manuscript). The obsolete wording
`CONDITIONAL_STANDARD_SOURCE` / "auxiliary evidence" is therefore REPLACED in the V3
documentation by: **`NORMAL_TRAINING_VERIFIED_V3`**, with one explicit, retained caveat:
the *contemporaneous* receipt binding checkpoint-SHA → export-SHA inside the export
directory is absent (Stage17 `BG_TARGETED_PROVENANCE_SEARCH.json`,
`contemporaneous_hash_link: false`). The V3 audit reconstructs that binding
(`configs/jarvis_opt/V3_OPT_STANDARD_BINDINGS.json`) and marks it as V3-reconstructed.
The registry gate and the evaluator's binding checks are NOT removed.

## 3. OPT DR / EP / Mask / Train Shuffle

- Run directories and per-material prediction exports are stored on the original Linux
  machine only. Local (Windows) artifacts: per-seed checkpoint SHA256s and export SHA256s
  in Stage13 `FINAL_CHECKPOINT_TEST_PROVENANCE.csv` (`FINAL300_TEST_VERIFIED` per seed),
  the protocol config `configs/jarvis_opt/protocol_bgopt3_dr_seed3407_20261028_115647.json`
  (epochs 300, batch 64, lr 0.0008, wd 1e-5, split_seed 123, 44,578/5,572/5,572, steps
  208,800, Ignite DeterministicEngine, FINAL_EPOCH300_ONLY), and the pinned three-seed
  means (DR 0.136863387197 ± 0.00249349608264, matching the paper).
- Status: **HISTORICAL_FINAL300** retained (not downgraded, not forced to PASS). The
  researcher statement that these were normal training runs is consistent with the pinned
  records but cannot be re-verified locally without the run directories.
- Missing files (researcher to provide for full closure) are listed in
  `V3_OPT_STANDARD_BINDINGS.json` and in the reproducibility matrix.

## 4. Documentation updates applied in V3

- README / results / experiment matrix: OPT Standard described as normal training with the
  reconstructed V3 binding and the contemporaneous-receipt caveat; the "AUXILIARY" and
  "CONDITIONAL_STANDARD_SOURCE" labels are retired and replaced by
  `NORMAL_TRAINING_VERIFIED_V3 (export-binding receipt gap documented)`.
- The JARVIS OPT data protocol (target, unit, epochs, normalization, split counts) is
  recorded verbatim in `configs/jarvis_opt/DATA_AND_PROTOCOL.json` (V3 copy).
