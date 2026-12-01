# FINAL RELEASE CHECK — Matformer-DR GitHub Final

Date: 2026-12.  Scope: restructure the V3.1 archive into the final GitHub
repository.  No new experiments, no GPU runs, no git push, no remote upload.
This is the in-repository copy of the release-check report (sensitive-info
scanned; local machine-specific absolute paths abstracted in section 8).

## 1. 哪些原始 Matformer 代码已经安全分离？

The upstream Matformer code was classified file-by-file against the **original
local clone** of <https://github.com/YKQ98/Matformer> at the commit used by
the formal experiments, `9fd30550829b313ff6a1bf819ebe6bcaaeb72b52` (the clone
HEAD matches this commit exactly).

* **Byte-identical upstream files (A)** — 11 of 13 files in `src/matformer/`,
  plus `src/official_source_snapshot/matformer/{graphs.py,train.py}` and the
  runtime snapshot under
  `src/experiments/MP_FE_FiveTask_Batch32_v1/official_snapshot/`.
* **Modified upstream files (B)** — exactly two:
  `src/matformer/config.py` (worker/output-dir defaults) and
  `src/matformer/graphs.py` (adds `env_attr` local-environment descriptors).
  Their exact unified diffs are shipped as `patches/matformer_config.patch`
  and `patches/matformer_graphs.patch`.
* **Separated out of the upload tree** (kept in the V3.1 archive): the
  superseded OPT engine iterations (`bandgap_opt_dr/` v1+v2), the superseded
  unified-test package (`DR_Stage18_Unified_Final500_Test_v1/`), duplicated
  legacy snapshots (`experiments/legacy_reference/` — every file was a
  byte-identical copy of a retained implementation), MP FE batch
  orchestration/audit scripts, and intermediate pilot-stage scripts with no
  importers in the retained code.  **Zero imports of removed modules remain**
  in the final tree (verified by a full-tree import sweep).
* The whole upstream *project* (README, scripts/, notebooks, history) was
  never duplicated in this repository — only the `matformer` Python package
  that the DR code imports.

## 2. 哪些上游代码必须继续保留？

* The **complete vendored package `src/matformer/`** (13 files ≈ 90 KB) must
  stay: the DR model code imports `matformer.models.pyg_att`,
  `matformer.graphs`, `matformer.data` etc. by package name, and a regular
  package cannot be partially shadowed from `src/`.  Removing it, or
  replacing it with an unmodified `pip install` of upstream, **would change
  the frozen graph/input semantics** (`graphs.py` modification) and break
  the reported checkpoint/model correspondence.
* `src/official_source_snapshot/` (unmodified originals of the two modified
  files) must stay: frozen configurations (`configs/*.json`,
  `OFFICIAL_NUMERICAL_PROTOCOL.json`) and the MP Bulk portable package
  (`mp_bulk_portable/engine.py`, `graph_trace.py`) bind to these exact files
  at runtime.
* `src/experiments/MP_FE_FiveTask_Batch32_v1/official_snapshot/` must stay:
  the MP FE single-task engine injects its `matformer.graphs` baseline from
  this snapshot at launch (`runtime_env.py`).
* The `matformer` package is therefore **vendored + patch-provenanced**
  rather than externalized; `scripts/vendor_matformer.py --verify` re-proves
  it from any upstream checkout at the pinned commit plus the patches
  (verified against the original clone AND a fresh clone of the official
  repository).

## 3. 是否仍需保留上游 MIT 许可声明？为什么？

**Yes — and it is retained.**  `LICENSE.upstream` keeps the verbatim upstream
MIT notice (Copyright (c) 2022 K. YAN); `LICENSE` reproduces the MIT text
with an explicit scope preamble.  Reason: the repository still contains
copied, modified and substantially reused upstream Matformer source
(`src/matformer/`, both snapshot directories), so the upstream license and
copyright notice must accompany those files.  No file was renamed, no comment
was stripped, and no license file was removed to avoid this obligation.

At the same time, **no license is granted for the new Matformer-DR research
code or the bundled research outputs** (the researchers have not chosen one):
see `NOTICE`.  The repository is therefore not described as MIT-licensed or
fully open-source as a whole; the two scopes are kept distinct
(`CODE_PROVENANCE.csv` classifies every file).

## 4. 是否改变任何科学计算语义？

**No.**  Verified by construction and by tests:

* No model file, config value, split file, seed, epoch count, evaluation
  metric or result table was modified in this restructure (all retained files
  are byte-identical to V3.1; the only edits were documentation/README/NOTICE/
  CHANGELOG and two provenance-gate wordings already applied in V3.1).
* `tests/publication_fixtures.py` PASS — zero-initialization equivalence
  (Standard ≡ DR outputs), gradients, receipt gates.
* `tests/smoke.py` PASS — four MP Bulk arms with parameter counts
  2,880,641 / 3,026,942 / 3,026,881 / 3,026,881 (equal to the paper Table 5),
  zero-init equivalence, synthetic forward/backward, frozen bootstrap.
* Real checkpoint compatibility: the official DR-All seed-123 Final500
  `state.pt` (SHA256 = registry pin `dc3037978…`) **strict-loads** into the
  released model (`mp_bulk_portable.dr_all`) with 3,026,881 parameters.
* `prepare_data.py --check` PASS for `jarvis_fe`, `jarvis_opt`, `mp_bulk`;
  JARVIS FE full deterministic projection build PASS; split verification
  (`splits/verify_splits.py`) PASS.

## 5. 第三方如何安装并运行？

1. `conda env create -f environment.yml && conda activate matformer-dr`
   (pinned Python 3.10 / PyTorch 2.2.1+cu121 / PyG 2.5.2 / CUDA 12.1 /
   jarvis-tools 2022.9.16; `requirements.txt` alternative).
2. `python -B tests/publication_fixtures.py` — CPU fixture check.
3. Download the pinned datasets into per-task `raw/` directories (links and
   SHA256s in `docs/DATASETS.md`), then
   `python prepare_data.py --dataset <task> --data-root <root>`.
4. `python train.py --dataset mp_bulk --model dr --seed 42 --data-root …
   --output-dir … --device cuda:0` and `python evaluate.py …` (MP Bulk and
   MP FE have ordinary public routes; JARVIS tasks support data preparation
   and historical checkpoint evaluation — see
   `docs/PUBLICATION_WORKFLOWS.md`).
5. Optionally re-prove the vendored upstream package:
   `python scripts/vendor_matformer.py --verify`.

## 6. 哪些测试已通过？(this release environment)

| Check | Result |
| --- | --- |
| Python syntax, all 246 `.py` files | PASS |
| JSON parse, all 50 `.json` files | PASS |
| `tests/publication_fixtures.py` (fresh pinned Py3.10 env) | PASS |
| `tests/smoke.py` (parameter counts = paper) | PASS |
| Import sweep incl. flat-layout packages (0 imports of removed modules) | PASS |
| `scripts/vendor_matformer.py --verify` (original clone + fresh GitHub clone) | PASS |
| `prepare_data.py --check` jarvis_fe / jarvis_opt / mp_bulk | PASS |
| JARVIS FE full projection build | PASS |
| DR-All seed-123 checkpoint strict load (SHA-verified) | PASS |
| Split verification vs pinned archives/digests | PASS |
| Secret/credential scan | PASS (none found) |
| Private research-host path scan | PASS (only legacy `/media/` path-guards inside retained historical source) |
| ZIP integrity + internal SHA256SUMS + fixtures from the extraction | PASS |

## 7. 哪些验证尚未完成？

| Check | Status | Reason |
| --- | --- | --- |
| GPU training / GPU Test inference (any task) | NOT_RUN | no GPU authorization; policy forbids |
| Independent full GPU reproduction | NOT_RUN / NOT CLAIMED | same |
| MP FE data build | NOT_RUN | pinned `megnet.json.zip` absent from this machine |
| MP Bulk / JARVIS graph-cache build | BLOCKED | `jarvis-tools` not installed in the check environment (source check passed) |
| Windows import of `matformer.graphs` | BLOCKED | upstream code uses `multiprocessing.context.ForkContext` (Linux-only); pre-existing, platform-specific |
| Figshare re-download | NOT_RUN | HTTP 403 from this environment (previously recorded); local official files match the pinned hashes |

## 8. 最终需要上传到 GitHub 的准确目录位置

* Repository root to upload: the `Matformer-DR/` directory delivered in the
  release ZIP (every relative path listed in `UPLOAD_FILE_LIST.txt`; the
  local machine-specific location is recorded in the archive-level copy of
  this report).
* Packaged copy: `Matformer-DR_GitHub_Final.zip` (deterministic build;
  SHA256 in `SHA256SUMS`).
* No git push, no remote repository, no upload was performed; the formal
  publication is done by the researchers after review.
