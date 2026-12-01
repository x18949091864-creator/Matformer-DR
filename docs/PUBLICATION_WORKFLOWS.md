# Training and Test workflows

Extract the release ZIP, install the dependencies with environment.yml or requirements.txt in a Python 3.10 environment, and run the root scripts. This release is tested as an extracted source tree. Its package-relative configuration is not intended for a wheel-only install. The original historical Python, PyTorch, PyG, CUDA and supporting package versions remain in the manifests. For this release a fresh CPU-only environment was installed and the fixture suites (`tests/publication_fixtures.py`, `tests/smoke.py`) and the `--check` data paths passed; a fresh GPU environment install and full GPU training/Test runs have NOT been exercised. See [FINAL_RELEASE_CHECK.md](FINAL_RELEASE_CHECK.md) for the executed checks.

Before the commands below, set each DATA variable to the directory containing the raw/ folder described in [Dataset preparation](DATASETS.md). Set RUNS to an existing writable directory outside the checkout. Set the MODEL variables to trusted checkpoint files obtained separately if using historical mode.

| Task | Ordinary train/Test | Historical CPU check | Independent data work |
| --- | --- | --- | --- |
| MP Bulk | Standard, DR, Active-MLP and DR-All with seeds 123, 42, 2025 | Registered Final500 states | Fixed pickle split and exact graph-cache builder. External download unverified. |
| MP FE | DR seeds 123, 42, 2025, 3407 and Standard seeds 42, 2025 | Registered Final500 states, including Standard123 | Verified split and sampled exact projection. Full republishing-size projection unexecuted. |
| JARVIS FE | **BLOCKED** — the independent native-training entry adaptation is not completed or verified (pending the legacy full-run preflight and cache receipt port) | Registered Final500 models | Verified positional split; sampled normalizer/graph equivalence. |
| JARVIS OPT | **BLOCKED** — the independent native-training entry adaptation is not completed or verified (pending the legacy full-run preflight and cache receipt port) | Registered Final300 models | Same positional split and frozen OPT labels; sampled graph equivalence. |

MP FE Standard3407 failed at Epoch177; there is no successful final checkpoint. MP FE Standard123 keeps its separate historical path. OPT Standard is a normal completed training (V3 audit): its checkpoints are SHA-bound in the registry and its 5,572-row per-seed exports were verified on disk. Historical inference under an OPT Standard binding requires the registered export binding (`prediction_SHA256` + `prediction_provenance`); the binding is V3-reconstructed because the contemporaneous checkpoint-to-export receipt is absent (see [OPT verification](OPT_VERIFICATION.md)). CPU inspection of the checkpoint itself (`--check`) has no such requirement.

## MP Bulk

```bash
python prepare_data.py --dataset mp_bulk --data-root "$BULK_DATA"
python train.py --dataset mp_bulk --model dr --seed 42 --data-root "$BULK_DATA" --output-dir "$RUNS/bulk-dr-42" --check
python train.py --dataset mp_bulk --model dr --seed 42 --data-root "$BULK_DATA" --output-dir "$RUNS/bulk-dr-42" --device cuda:0
python evaluate.py --dataset mp_bulk --data-root "$BULK_DATA" --run-dir "$RUNS/bulk-dr-42" --device cuda:0
```

A root containing one completed publication run can be passed to evaluate.py. If it contains multiple completed runs, pass the exact run subdirectory printed by train.py.

## MP FE

```bash
python prepare_data.py --dataset mp_fe --data-root "$MP_FE_DATA"
python train.py --dataset mp_fe --model dr --seed 42 --data-root "$MP_FE_DATA" --output-dir "$RUNS/mp-fe-dr-42" --check
python train.py --dataset mp_fe --model dr --seed 42 --data-root "$MP_FE_DATA" --output-dir "$RUNS/mp-fe-dr-42" --device cuda:0
python evaluate.py --dataset mp_fe --data-root "$MP_FE_DATA" --run-dir "$RUNS/mp-fe-dr-42" --device cuda:0
```

## JARVIS FE

```bash
python prepare_data.py --dataset jarvis_fe --data-root "$JARVIS_FE_DATA" --graphs
python evaluate.py --dataset jarvis_fe --data-root "$JARVIS_FE_DATA" --historical-id jarvis_fe_DR_42 --checkpoint "$JARVIS_FE_MODEL" --allow-legacy-state --check
```

The original training sources are included and fully linked in the source manifest. The root training command returns BLOCKED for this task until the relocated native preflight is available.

## JARVIS OPT

```bash
python prepare_data.py --dataset jarvis_opt --data-root "$JARVIS_OPT_DATA" --graphs
python evaluate.py --dataset jarvis_opt --data-root "$JARVIS_OPT_DATA" --historical-id jarvis_opt_DR_42 --checkpoint "$JARVIS_OPT_MODEL" --allow-legacy-state --check
```

The OPT Ignite v3 implementation is retained. The root trainer checks the raw and split identity and returns BLOCKED for full training. The public data build does not manufacture a historical acceptance receipt.

For supported historical inference, remove --check and specify a fresh --output-dir plus --device cuda:0. OPT Standard historical inference additionally requires the registered export binding (see above). Legacy unpickling is opt-in for exactly registered hashes from trusted sources. Ordinary runs use weights-only loading. Both routes preserve the fixed final checkpoint and full held-out order. JARVIS FE exports the common raw64 comparability measure. MP FE retains the historical normalized error multiplied by the training standard deviation. OPT uses the historical normalized sklearn metric. MP Bulk retains the 393-row Final500 export and historical metric implementation.

## Device and evidence

The public CLI resolves cuda:N in PCI-bus order over the listed devices, respecting CUDA_VISIBLE_DEVICES when set. UUID binding and locks are applied internally. The Linux NVIDIA and kernel-log checks must be available to start a new GPU action. Each command launches at most one task. No GPU job or held-out inference was launched for this archive. The CPU fixtures, local preflight and checkpoint inspection are separate from a formal run.

The [final results update](FINAL_PAPER_RESULTS.md) adds verified MP Bulk DR-All results and historical bindings. The ordinary execution and data verification scope in the table remains unchanged.
