# Upstream and software identity

The frozen experiments reference upstream Matformer commit
`9fd30550829b313ff6a1bf819ebe6bcaaeb72b52` (confirmed against the original
local clone of <https://github.com/YKQ98/Matformer>; see
[patches/README.md](../patches/README.md) and
[CODE_PROVENANCE.csv](../CODE_PROVENANCE.csv)).

* The vendored package `src/matformer/` equals the upstream package at that
  commit **plus two modifications** (`config.py`, `graphs.py`, shipped as
  unified diffs in `patches/`).  All other vendored files are byte-identical
  to upstream (SHA256-verified).  The package is vendored — rather than
  installed from PyPI/git — because the two modifications are part of the
  frozen graph/input semantics and checkpoint compatibility.
* The unmodified upstream originals of the two modified files are under
  `src/official_source_snapshot/`; frozen configurations and the MP Bulk
  portable package bind to those exact files at runtime.
* The MP FE single-task engine loads its baseline graph builder from
  `src/experiments/MP_FE_FiveTask_Batch32_v1/official_snapshot/` (a
  byte-identical upstream snapshot) at launch.
* **`env_attr` (from the `graphs.py` modification) does not participate in
  the formal DR prediction path**: no code reads it; MP Bulk and MP FE build
  their graphs from the unmodified snapshot, and the JARVIS path carries it
  only as an unused extra attribute.  Details in
  [patches/README.md](../patches/README.md).
* `scripts/vendor_matformer.py --verify` re-proves the vendored package from
  an upstream checkout at the pinned commit plus the shipped patches
  (verified against the original clone and against a fresh clone of the
  official repository).
* `LICENSE.upstream` retains the original author notice and MIT license;
  `LICENSE` reproduces it with a scope preamble.  New research code carries
  no license (see `NOTICE`).
* Dependencies such as JARVIS, PyTorch, Torch Geometric and Ignite are
  separate installs; no wheels, official raw datasets or model weights are
  redistributed.

Scientific citation: Yan, Liu, Lin and Ji, Periodic Graph Transformers for
Crystal Material Property Prediction (2022). See CITATION.cff and the
[Matformer repository](https://github.com/YKQ98/Matformer).
