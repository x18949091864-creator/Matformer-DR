# Upstream Matformer patches

The package vendored at `src/matformer/` corresponds to the upstream
[Matformer](https://github.com/YKQ98/Matformer) repository at commit
`9fd30550829b313ff6a1bf819ebe6bcaaeb72b52`, with **two** files modified for
this research:

| Patch | File | Change |
| --- | --- | --- |
| `matformer_config.patch` | `matformer/config.py` | `num_workers` default 2 → 0; `output_dir` default bound to the project workspace location |
| `matformer_graphs.patch` | `matformer/graphs.py` | adds `compute_env_attr` and attaches per-node local-environment descriptors (`env_attr`: knn degree + neighbor-distance statistics) to the constructed `Data` objects |

All other files under `src/matformer/` are **byte-identical** to upstream at
the pinned commit (verified during the V3.1/final release audit by SHA256
against the original local clone of the upstream repository).  The unmodified
originals of the two modified files are also shipped at
`src/official_source_snapshot/matformer/` because several frozen
configurations and the MP Bulk portable package bind to those exact files at
runtime.

## Does `env_attr` participate in the formal DR prediction path? No.

Code-level conclusion (verified against the shipped sources, nothing
modified):

* `env_attr` is **produced** only inside the modified
  `build_undirected_edgedata` in `src/matformer/graphs.py`.  **No module in
  this repository reads it**: a full-tree search finds no consumer of
  `env_attr` (the models read only `x`, `edge_index`, `edge_attr` and the
  `pilot_*` provenance tensors).
* The formal prediction paths build their graphs as follows:
  * **MP Bulk** — graphs come from the SHA-pinned **unmodified** upstream
    snapshot module (`src/mp_bulk_portable/graph_trace.py`,
    `official_source_snapshot/matformer/graphs.py`): no `env_attr`.
  * **MP FE** — the engine loads the **unmodified** upstream snapshot as
    `matformer.graphs` at launch
    (`src/experiments/MP_FE_FiveTask_Batch32_v1/runtime_env.py`) and
    reconstructs graphs from payloads containing only
    `x / edge_index / edge_attr / physical`: no `env_attr`.
  * **JARVIS FE / OPT** — `ppaic_s1_pilot/provenance.py` imports the modified
    module, so the graph object carries `env_attr` as an **extra, unused
    attribute**; the prediction computation never accesses it.
* The local-environment association analysis computes its descriptors with
  pymatgen `CrystalNN` from sealed captures
  (`analysis/historical/dr_cms/03_local_environment/`), not from
  `graph.env_attr`.

Therefore `env_attr` is an auxiliary descriptor attached to graph objects by
the frozen modified builder; it does **not** enter any model input, parameter,
gradient or output and does not affect the formal DR prediction results.  The
modification is retained verbatim for byte-level fidelity of the frozen
package (graph/provenance identity), not because the prediction path depends
on it.

Why the package is vendored instead of installed from PyPI/git: the
modifications above are part of the frozen package identity (graph-builder
bytes and configuration defaults), so an external install of the unmodified
upstream `matformer` package would **not** reproduce the reported experiments
or load the reported checkpoints exactly.  Rebuilding the vendored package
from upstream is possible with
[scripts/vendor_matformer.py](../scripts/vendor_matformer.py).

Upstream license: MIT, copyright 2022 K. YAN — see
[LICENSE.upstream](../LICENSE.upstream) and [LICENSE](../LICENSE).
