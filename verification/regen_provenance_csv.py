"""Regenerate CODE_PROVENANCE.csv for the final tree (hotfix).

Classification:
  A = byte-identical upstream Matformer source (commit 9fd3055)
  B = upstream Matformer source modified for this research
  C = new research code (models/engines/analysis authored for Matformer-DR)
  D = frozen configurations, results records, data artifacts, docs, tests
"""
import os
from pathlib import Path

FIN = Path(r"D:\matformer\public\GitHub_Final\Matformer-DR")
COMMIT = "9fd30550829b313ff6a1bf819ebe6bcaaeb72b52"

A_FILES = {
    "src/matformer/__init__.py", "src/matformer/data.py", "src/matformer/features.py",
    "src/matformer/train.py", "src/matformer/train_props.py", "src/matformer/utils.py",
    "src/matformer/models/__init__.py", "src/matformer/models/bn_utils.py",
    "src/matformer/models/pyg_att.py", "src/matformer/models/transformer.py",
    "src/matformer/models/utils.py",
    "src/official_source_snapshot/matformer/graphs.py",
    "src/official_source_snapshot/matformer/train.py",
}
B_FILES = {
    "src/matformer/config.py": ("patches/matformer_config.patch",
                                "num_workers 2->0; output_dir workspace-bound"),
    "src/matformer/graphs.py": ("patches/matformer_graphs.patch",
                                "compute_env_attr + env_attr on Data (auxiliary; not consumed by any prediction path)"),
}
MPFE_SNAPSHOT = sorted(
    str(p.relative_to(FIN)).replace("\\", "/")
    for p in (FIN / "src/experiments/MP_FE_FiveTask_Batch32_v1/official_snapshot").rglob("*")
    if p.is_file()
)

header = ["path", "classification", "kind", "provenance_basis", "note"]
rows = []
for dirpath, dirs, names in os.walk(FIN):
    dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
    for n in sorted(names):
        rel = (Path(dirpath) / n).relative_to(FIN).as_posix()
        if rel == "CODE_PROVENANCE.csv":
            continue
        if rel in A_FILES:
            cls, kind, basis, note = "A", "upstream-unmodified", f"YKQ98/Matformer@{COMMIT[:12]} (SHA256-verified)", ""
        elif rel in B_FILES:
            patch, note = B_FILES[rel]
            cls, kind, basis = "B", "upstream-modified", f"YKQ98/Matformer@{COMMIT[:12]} + {patch}"
        elif rel in MPFE_SNAPSHOT:
            cls, kind, basis, note = "A", "upstream-unmodified (runtime snapshot)", f"YKQ98/Matformer@{COMMIT[:12]}", "injected as matformer.graphs by the MP FE engine at launch"
        elif rel.startswith(("src/", "models/", "datasets/", "analysis/")):
            cls, kind, basis, note = "C", "research-code", "Matformer-DR research", ""
        elif rel.startswith(("configs/", "results/", "splits/", "tests/", "docs/", "figures/",
                             "verification/", "scripts/", "manifests/", "patches/", "experiments/",
                             "evaluation/")):
            cls, kind, basis, note = "D", "config-data-docs-tools", "frozen research records", ""
        else:
            cls, kind, basis, note = "D", "repo-metadata", "Matformer-DR release", ""
        rows.append((rel, cls, kind, basis, note))

out = FIN / "CODE_PROVENANCE.csv"
with out.open("w", encoding="utf-8", newline="\n") as f:
    f.write(",".join(header) + "\n")
    for rel, cls, kind, basis, note in rows:
        note = note.replace('"', '""')
        f.write(f'"{rel}","{cls}","{kind}","{basis}","{note}"\n')
print(f"CODE_PROVENANCE.csv: {len(rows)} rows")
from collections import Counter
print(Counter(r[1] for r in rows))
