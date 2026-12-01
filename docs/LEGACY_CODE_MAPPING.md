# Legacy implementation map

Portable MP Bulk backbone: `src/matformer/models/pyg_att.py` and
`transformer.py` (vendored upstream package; see
[UPSTREAM_PROVENANCE.md](UPSTREAM_PROVENANCE.md)).  The DR core is under
`src/ppaic_s1_pilot`, `src/ppaic_s1_followup` and
`src/ppaic_s1_full/original_protocol` (with `multiseed` and `radial_ablation`
variants).  Active-MLP and DR-All are in `src/mp_bulk_portable/active_mlp.py`
and `dr_all.py`.  The OPT engines are the Ignite v3 package
(`src/experiments/sftgnn_reorganized/dr/bandgap_opt/core/ignite_v3/bgopt3`),
its EP adapter (`src/experiments/bandgap_ep_control_ignite_v3_v1/epbg3`),
`src/experiments/DR_Bandgap_Mask_v1` and
`src/experiments/DR_Bandgap_Training_RadialShuffle_v1`.

The earlier `experiments/legacy_reference/` snapshot directory was removed
from the GitHub release because every file in it was a byte-identical copy of
a retained implementation (mask/shuffle modules in the `DR_Bandgap_*`
packages, the EP model in `epbg3`, and the MP FE train-shuffle script in
`analysis/historical/dr_cms/12_mp_fe_radial_shuffle_control/code/`); the
complete history remains in the V3.1 research archive.  The same applies to
the superseded OPT engine iterations (v1 `bg300`, v2 `bgopt2`) and the
superseded unified-test package (`DR_Stage18_Unified_Final500_Test_v1`).

The selected radial statistics utility is the frozen MP Stage1
implementation in `analysis/legacy_radial_stats.py`.  The JARVIS analysis and
MP layer/environment scripts require their canonical capture and audit
layouts, also mapped in the private handover.  Treat their static acceptance
and saved results as evidence from the original run.
