# Known limitations

- For this release a fresh CPU-only environment was installed and the CPU
  fixture suites (`tests/publication_fixtures.py`, `tests/smoke.py`) and the
  `--check` data paths passed on synthetic and pinned inputs.  Full GPU
  training, GPU held-out Test inference, and an independent GPU reproduction
  have NOT been executed and are not claimed; the JARVIS native training
  entry's independent adaptation also remains unverified (BLOCKED, below).
- Native JARVIS FE and OPT training source is present. Authenticated original cache/split and multiple legacy preflight/source receipt contracts still need a reproducible relocation workflow. CLI import and training algorithm availability are distinct from a fully verified GPU reproduction.
- Exact comparisons use a small fixed subset of Train structures and synthetic control graphs. Saved EP/Mask/Shuffle results retain their historical training-execution differences. JARVIS OPT Standard is a normal completed training whose checkpoints and 5,572-row exports were re-verified in the V3 audit; the contemporaneous checkpoint-to-export receipt chain inside the export directories is absent, so the export binding is V3-reconstructed rather than contemporaneous (see docs/OPT_VERIFICATION.md and configs/jarvis_opt/V3_OPT_STANDARD_BINDINGS.json).
- MP FE valid paired seeds are 123, 42, 2025. Standard3407 failed at Epoch177; DR3407 is supplemental. Three exact Train/Test duplicate-structure groups are preserved. JARVIS FE also retains the documented overlap cases and overlap sensitivity.
- MP Bulk Active-MLP had a different realized minibatch order. The 393-material structure-cluster intervals quantify material sampling, conditional on fixed trained models. The later MP Bulk ablations address specific design questions.
- The direct attention coupling study was discontinued and not evaluated. The native preprojection attention multiplier and postprojection residual have incompatible widths. No empirical standalone performance attribution for this pathway is available.
- Mechanism summaries are descriptive and rely on the frozen captures, run-specific graph and local-environment definitions. The correspondence between residual magnitude and prediction improvement does not identify a causal performance contribution.
- A fresh CPU-only environment installation was exercised for this release
  (fixtures pass).  A fresh GPU environment installation and full GPU
  training/Test runs were not exercised.  The primary numerical tests used
  the preserved training environment.  Pymatgen and the environment-analysis
  dependencies have a separate frozen reference file.

- DR-All and DR-Physical match the committed sampling-order hashes for 500/500 epochs in each of the three MP Bulk seeds. The audit verifies recorded sample order. Initialization and RNG require their own evidence.
- MP FE public validation remains limited to CPU preflight and sampled input projection. JARVIS ordinary native Train/Test remains blocked. External MP Bulk Figshare download returned HTTP 403 in the earlier release audit. The researcher-provided official files match the frozen digests.
