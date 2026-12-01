# Release verification records

Independent verification tools and their frozen outputs, retained for
inspection.  None of these scripts trains a model or writes predictions.

| Artifact | What it does | Status |
| --- | --- | --- |
| `mp_bulk_recompute.py` | Recomputes MP Bulk MAE/RMSE/R², material-cluster bootstrap CIs, win rates, medians and trimmed means from the original per-material prediction files and SHA-pinned paired-error archives (tiers A/B/C). | EXECUTED once in the V3 audit; frozen output below. Re-runnable wherever the original research tree is mounted (`MATFORMER_AUDIT_ROOT`). |
| `output/mp_bulk_recompute.json` | Frozen result of the run above. All recomputed values agree with the paper at reported precision (bit-level 1e-15 agreement on the pinned per-seed metrics). | FROZEN EVIDENCE (2026-12-01) |
| `opt_standard_evidence.py` | Reads the three OPT Standard run directories and prints checkpoint-SHA/config/history/export checks. | EXECUTED in the V3 audit (2026-12-01). |

Additional checks live under `splits/verify_splits.py` (split identity),
`scripts/vendor_matformer.py` (upstream provenance) and `tests/` (CPU
fixtures).  The V3.1 audit log remains in the V3.1 research archive
(`RELEASE_AUDIT.md`); the final-release check record is
[docs/FINAL_RELEASE_CHECK.md](../docs/FINAL_RELEASE_CHECK.md).  The per-task
evidence status is in
[REPRODUCIBILITY_MATRIX.csv](../REPRODUCIBILITY_MATRIX.csv).

Not executed in this archive and not claimed as executed: any GPU training or
GPU held-out inference (GPU reproduction is `NOT_RUN` by task policy; the
original experiments are recorded as completed with the evidence levels noted
in the matrix).
