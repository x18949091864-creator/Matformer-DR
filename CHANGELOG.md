# Changelog

All dates are in UTC unless noted.  Version numbers follow the internal
public-release series (V1, V2, V3, V3.1, GitHub Final); this file is
maintained for the GitHub release.

## GitHub Final (2026-12)

Restructured repository for the formal GitHub release and CMS-manuscript
reproduction; all scientific content unchanged from V3.1.

Upstream separation:

* Confirmed the upstream Matformer commit used by the formal experiments:
  `9fd30550829b313ff6a1bf819ebe6bcaaeb72b52` (verified against the original
  local clone of <https://github.com/YKQ98/Matformer>).
* Classified every source file (A unmodified-upstream / B modified-upstream /
  C new research code / D configs-data-docs) in `CODE_PROVENANCE.csv`.
  `src/matformer/` = upstream at the pinned commit with **two** modified
  files (`config.py`, `graphs.py`); all other vendored files are
  byte-identical to upstream.
* Added `patches/` (exact unified diffs of the two modifications) and
  `scripts/vendor_matformer.py` (verifies, or rebuilds, the vendored package
  from an upstream checkout at the pinned commit + the patches; verified both
  against the local upstream clone and a fresh `git clone`).
* Kept the vendored package (not a plain external install): the two
  modifications are part of the frozen graph/input semantics, and the
  `matformer` package must be importable as a unit for exact checkpoint
  compatibility.  Unmodified originals of the modified files remain under
  `src/official_source_snapshot/` (frozen configs bind to them at runtime).

Repository slim-down (removed from the upload tree; all content remains in
the V3.1 archive):

* Superseded OPT engine iterations `src/experiments/bandgap_opt_dr/` (v1
  `bg300`, v2 `bgopt2`; the final protocol is the Ignite v3 engine
  `bgopt3` + the EP adapter `epbg3`, both retained).
* Superseded unified-test package `src/experiments/DR_Stage18_Unified_Final500_Test_v1/`.
* Duplicated legacy snapshots `experiments/legacy_reference/` (identical
  files live in the retained `DR_Bandgap_Mask_v1`, `DR_Bandgap_Training_RadialShuffle_v1`,
  `epbg3` and the MP FE shuffle analysis).
* MP FE batch-orchestration/audit scripts (`fe_queue.py`, `acceptance.py`,
  `audit.py`, `cpu_evidence.py`, `performance.py`, `prepare.py`,
  `recovery_checks.py`, `seed123_audit_v1/`, `manual_tasks_v1/`,
  `dr3407_manual_v1/`, and the non-model `seed2025_supplement_v1/` scripts);
  the single-task engine used by the public route (`train.py`, `common.py`,
  `models.py`, `data.py`, `checkpoint.py`, `engine_state.py`,
  `runtime_env.py`, `gpu_guard.py`, `finite_check.py`,
  `seed2025_dr_model.py`, `official_snapshot/`) is retained.
* Intermediate pilot-stage scripts with no importers in the retained code
  (`ppaic_s1_pilot/{cpu_tests,run_pilot,selection_tests,training}.py`,
  `ppaic_s1_followup/{cpu_checks,run_control,training}.py`, and the
  `ppaic_s1_full` parent-level engine superseded by
  `original_protocol`/`multiseed`/`radial_ablation`).
* Internal audit metadata (`RELEASE_AUDIT.md`,
  `manifests/SOURCE_PROVENANCE_MAP.json`,
  `manifests/MODEL_ENVIRONMENT_ALL_DISTRIBUTION_VERSIONS.json`) — retained in
  the V3.1 archive; the release checks are in `FINAL_RELEASE_CHECK.md`
  (outside the upload) and `CODE_PROVENANCE.csv` (in the upload).

Verification executed on the final tree: 319-file syntax compile; JSON
parse; `tests/publication_fixtures.py` and `tests/smoke.py` PASS in a fresh
pinned Python 3.10 environment (torch 2.2.1 CPU, PyG 2.5.2, pydantic
1.10.15); import sweep (zero imports of removed modules); `prepare_data.py
--check` PASS for jarvis_fe/jarvis_opt/mp_bulk; JARVIS FE full projection
build PASS; real DR-All Final500 checkpoint strict-loads with the paper
parameter count (3,026,881); `vendor_matformer.py --verify` PASS (local clone
and fresh GitHub clone).

License: upstream MIT retained (`LICENSE`, `LICENSE.upstream`); no license
granted for the new research code (`NOTICE`).

## V3.1 (GitHub release candidate, 2026-12)

Finalization for the GitHub public release accompanying the manuscript
"Matformer-DR: Selective radial residual message correction for crystal
property prediction" (Computational Materials Science, in preparation).

Status unification (paper-consistent):

* DR-All: obsolete `PENDING` / "results pending" wording removed everywhere
  (`experiments/MP_BULK_PROTOCOL.md`,
  `docs/EXPERIMENT_COMPLETENESS_MATRIX.csv`).  The three-seed Final500
  results are VERIFIED; see `docs/MP_BULK_DRALL_VERIFICATION.md` and the
  independent recomputation in `verification/output/mp_bulk_recompute.json`.
* JARVIS OPT Standard: obsolete `CONDITIONAL_STANDARD_SOURCE` /
  "conditional export lineage" wording retired.  OPT Standard is recorded as
  a normal completed training (`NORMAL_TRAINING_VERIFIED_V3`): checkpoint
  SHAs and the 5,572-row per-seed exports were verified on disk, and the
  recomputed three-seed MAE equals the paper value at full precision.  The
  contemporaneous checkpoint→export receipt is absent and was reconstructed
  in the V3 audit (`configs/jarvis_opt/V3_OPT_STANDARD_BINDINGS.json`);
  historical OPT Standard inference now requires the registered export
  binding and prints the provenance caveat
  (`src/publication/evaluate.py`, `src/matformer_public/evaluate.py`).
* `results/PROJECT_FINAL_MODEL_RESULTS.csv`,
  `results/PROJECT_EXPERIMENT_COVERAGE.csv`,
  `results/JARVIS_OPT_FINAL300_AUXILIARY.csv`, `results/bg_provenance_audit.json`,
  `docs/FINAL_PAPER_RESULTS.md`, `docs/LIMITATIONS.md`,
  `docs/PUBLICATION_WORKFLOWS.md`, `configs/jarvis_opt/DATA_AND_PROTOCOL.json`,
  `configs/jarvis_opt/HISTORICAL_MODEL_BINDINGS.json` updated accordingly.

Fixed splits:

* New `splits/` directory with the fixed material-ID lists for JARVIS FE/OPT
  (shared), MP FE and MP Bulk, plus `splits/verify_splits.py` and
  `splits/extract_mp_bulk_ids.py`.  All shipped ID lists were verified in
  this release against the pinned raw archives/digests (JARVIS IDs equal the
  locked positional rows of the SHA-pinned 2021 archive; MP FE ID lists match
  the frozen split-manifest digests; MP Bulk IDs were transcribed from the
  official fixed pickles, which reproduce the frozen normalization to 1e-12).
* `docs/DATASETS.md` rewritten with the full official link set (JARVIS-DFT
  2021 `dft_3d_2021`, Materials Project, MP Bulk Figshare project, ALIGNN /
  Matformer repositories) and an explicit statement that the current MP
  database is not treated as identical to the historical benchmark.

Results tables:

* `results/MP_BULK_FIVE_MODEL_SUMMARY.csv` and
  `results/MP_BULK_PAIRED_COMPARISON.csv` now carry the final four-model /
  four-contrast paper tables (the discontinued Stage20 CoupledDR study is
  marked `DISCONTINUED_NOT_EVALUATED` and carries no result).
* `results/README.md` and `experiments/MP_BULK_PROTOCOL.md` updated.

Documentation and packaging:

* New root `README.md` with the final paper status, architecture (edge
  provenance Origins 1–3), installation, datasets, splits, real training /
  evaluation commands with per-command verification status, results,
  ablations, reproducibility, upstream acknowledgements, citation and
  license sections.
* New `LICENSE` (upstream MIT text with an explicit scope preamble),
  updated `NOTICE` and `CITATION.cff` (Matformer-DR manuscript entry with no
  DOI/status fabricated).  `LICENSE.upstream` retained verbatim.
* New `figures/` with the final-manuscript Figs. 1, 2, 3, 5, 6.
* New `verification/README.md`; V3 audit scripts
  (`mp_bulk_recompute.py`, `opt_standard_evidence.py`) included with
  machine-specific paths abstracted to environment variables; frozen audit
  output retained.
* New root `RELEASE_AUDIT.md`, `REPRODUCIBILITY_MATRIX.csv`,
  `CHANGELOG.md`.
* `manifests/SOURCE_HASHES.json` and `SHA256SUMS` regenerated for the
  release tree; `manifests/PUBLICATION_RESULTS_PROVENANCE.json` extended
  with a V3.1 section.

Release verification executed in this environment:

* `python -B tests/publication_fixtures.py` → PASS (fresh pinned Python 3.10
  environment: torch 2.2.1 CPU, PyG 2.5.2, pydantic 1.10.15).
* `python -B tests/smoke.py` → PASS (four models, parameter counts equal the
  paper Table 5 values, zero-init equivalence, synthetic gradients,
  bootstrap fixture).
* `prepare_data.py --check` → PASS for `jarvis_fe`, `jarvis_opt`,
  `mp_bulk` against the SHA-pinned raw archives.
* `prepare_data.py --dataset jarvis_fe` (full projection build) → PASS.
* `splits/verify_splits.py` (full, with the pinned JARVIS archive) → PASS.
* Syntax compile of all 319 Python files and JSON parse of all config
  files → PASS.

Not executed (recorded, not hidden): GPU training / GPU Test inference
(NOT_RUN by task policy), MP FE data build (pinned `megnet.json.zip` not
present on the release machine), MP Bulk graph-cache build (jarvis-tools not
installed in the check environment).

## V3 (internal release, 2026-11/12)

* MP Bulk DR-All verification phase: three-seed Final500 checkpoints
  SHA-bound, 393-row per-seed predictions found, statistics independently
  recomputed with bit-level agreement to the paper (see
  `docs/MP_BULK_DRALL_VERIFICATION.md`).
* JARVIS OPT Standard verification phase: checkpoint/export evidence
  collected for all three seeds; reconstructed export bindings recorded
  (`docs/OPT_VERIFICATION.md`, `configs/jarvis_opt/V3_OPT_STANDARD_BINDINGS.json`).

## V2 (publication release, 2026-11-25)

* Portable public entry points (`train.py`, `evaluate.py`,
  `prepare_data.py`), publication bootstrap, per-task
  `DATA_AND_PROTOCOL.json` / `ORDERED_SPLIT_LOCK.json` /
  `HISTORICAL_MODEL_BINDINGS.json`, MP Bulk portable package, CPU fixtures,
  results tables and manifests.  See the V2 archive
  (`Matformer-DR_Publication_Release_v2_20261125T024245_691753Z.zip`) for
  the unchanged original.

## V1 (GitHub-ready, 2026-11-24)

* First release-shaped archive (`Matformer-DR_GitHub_Ready_v2_20261124T105014_617218Z.zip`),
  superseded by V2.
