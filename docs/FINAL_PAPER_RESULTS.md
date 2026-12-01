# Final paper results

All experiments reported in the paper are complete. The primary results use frozen Final500 checkpoints for MP Bulk, MP FE and JARVIS FE, and frozen Final300 checkpoints for JARVIS OPT. Each task retains its frozen split and native metric units.

| Task | Model | Mean MAE | MAE sample SD | Mean RMSE | RMSE sample SD | Unit | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MP Bulk Modulus | Standard | 0.0437495 | 0.0013061 | 0.0804997 | 0.0019829 | log10(GPa) | VERIFIED |
| MP Bulk Modulus | Active-MLP | 0.0433647 | 0.0015425 | 0.0766727 | 0.0031151 | log10(GPa) | VERIFIED |
| MP Bulk Modulus | DR-All | 0.0425793 | 0.0016865 | 0.0782896 | 0.0061879 | log10(GPa) | VERIFIED |
| MP Bulk Modulus | DR-Physical | 0.0387285 | 0.0015734 | 0.0671812 | 0.0011324 | log10(GPa) | VERIFIED |
| JARVIS Formation Energy | Standard Matformer | 0.0324962 | 0.0002807 | 0.0686575 | 0.0005783 | eV/atom | VERIFIED_FINAL500 |
| JARVIS Formation Energy | DR | 0.0319321 | 0.0000893 | 0.0678940 | 0.0013522 | eV/atom | VERIFIED_FINAL500 |
| JARVIS Formation Energy | EP | 0.0329332 | 0.0004458 | 0.0682527 | 0.0021395 | eV/atom | VERIFIED_FINAL500 |
| JARVIS Formation Energy | Mask | 0.0326144 | 0.0006645 | 0.0686723 | 0.0016773 | eV/atom | VERIFIED_FINAL500 |
| JARVIS Formation Energy | TRAIN_SHUFFLE | 0.0326818 | 0.0000805 | 0.0700404 | 0.0022587 | eV/atom | QUALIFIED_HISTORICAL_REFERENCE |
| JARVIS Formation Energy | Active-MLP | 0.0321594 | 0.0001277 | 0.0671091 | 0.0014327 | eV/atom | VERIFIED_FINAL500 |
| MP Formation Energy | Standard | 0.0209593 | 0.0004521 | 0.0513907 | 0.0022594 | eV/atom | VERIFIED_PAIRED |
| MP Formation Energy | DR | 0.0203482 | 0.0000462 | 0.0459642 | 0.0007340 | eV/atom | VERIFIED_PAIRED |
| JARVIS OPT Bandgap | BG_A0 | 0.1386227 | 0.0032342 | — | — | eV | NORMAL_TRAINING_VERIFIED_V3 |
| JARVIS OPT Bandgap | BG_DR | 0.1368634 | 0.0024935 | — | — | eV | HISTORICAL_FINAL300 |
| JARVIS OPT Bandgap | BG_EP | 0.1459225 | 0.0040162 | — | — | eV | HISTORICAL_FINAL300 |
| JARVIS OPT Bandgap | BG_MASK | 0.1408705 | 0.0034897 | — | — | eV | HISTORICAL_FINAL300 |
| JARVIS OPT Bandgap | BG_TRAIN_SHUFFLE | 0.1437094 | 0.0028503 | — | — | eV | HISTORICAL_FINAL300 |

A dash indicates an unavailable metric or sample SD in the source. Sample SD uses one degree of freedom across trained seeds. See [model tables](../results/PROJECT_FINAL_MODEL_RESULTS.csv), [paired statistics](../results/PROJECT_PAIRED_STATISTICS.csv) and [experiment coverage](../results/PROJECT_EXPERIMENT_COVERAGE.csv).

## MP Bulk Modulus

| MP Bulk reference | Comparison | MAE difference | Relative gain | Material 95% CI |
| --- | --- | --- | --- | --- |
| Standard | DR-Physical | 0.0050210 | 11.4767% | [0.0025552, 0.0076090] |
| Standard | Active-MLP | 0.0003847 | 0.8794% | [-0.0017801, 0.0025792] |
| Active-MLP | DR-Physical | 0.0046363 | 10.6913% | [0.0021883, 0.0071605] |
| DR-All | DR-Physical | 0.0038508 | 9.0438% | [0.0018344, 0.0061066] |

The DR-All versus DR-Physical direction favors DR-Physical for all three seeds. All twelve prediction groups cover the same 393 ordered test materials. Two independent replays agree byte for byte across nine statistical payloads. The bootstrap retains the three seeds together when resampling each material cluster. The interval applies to material sampling conditional on these trained models.

Removing the 20 largest absolute per-material effects leaves a DR-All minus DR-Physical MAE difference of 0.0013839 log10(GPa) over 373 materials. The high-error sensitivity ranks materials by the larger seed-mean absolute error of the two arms. The primary comparison retains all 393 materials. See the [paired analysis and sensitivity](../results/MP_BULK_DR_ALL_MINUS_DR_PHYSICAL.json), [per-seed differences](../results/MP_BULK_DR_ALL_MINUS_DR_PHYSICAL_PER_SEED.csv) and [sampler audit](../results/MP_BULK_MATCHED_ORDER_SUMMARY.json).

## Formation Energy and OPT Bandgap

MP FE uses paired seeds 123, 42 and 2025. Standard3407 collapsed at Epoch177. DR3407 is supplemental. MP FE and JARVIS FE retain their 3 and 24 exact Train/Test structure overlaps respectively. The overlap-excluded analysis is a sensitivity check. JARVIS FE includes verified EP and Mask Final500 evaluations. The historical TRAIN_SHUFFLE reference retains differences in workers, loop and RNG. The Active-MLP Seed123 prediction export was recovered on CPU after the successful GPU forward pass. JARVIS OPT Standard is a normal completed training; the V3 audit re-verified the checkpoint SHAs and the 5,572-row per-seed exports whose recomputed MAEs match the paper, with the contemporaneous export receipt reconstructed (see [OPT verification](OPT_VERIFICATION.md)). The separate paired test-time Shuffle uses its own NORMAL baseline.

[MP overlap](../results/mp_standard_overlap_sensitivity.json) · [JARVIS overlap](../results/JARVIS_FE_OVERLAP24_SENSITIVITY.json) · [JARVIS high-influence sensitivity](../results/JARVIS_FE_FINAL500_HIGH_INFLUENCE_SENSITIVITY.csv) · [OPT provenance](../results/bg_provenance_audit.json)

## Mechanism and study status

The distance and layer comparisons are crystal-weighted. MP and JARVIS FE use different trained seed sets and may have different activation scales. CrystalNN coordination associations are descriptive. They do not identify a causal performance contribution.

[Distance contrasts](../results/MP_JARVIS_MATCHED_DISTANCE_CONTRASTS.csv) · [Layer contrasts](../results/MP_JARVIS_LAYER_CONTRASTS.csv) · [Environment associations](../results/JARVIS_FE_ENVIRONMENT_ASSOCIATIONS.csv)

Stage18 and Stage19 are complete. Stage20 is discontinued and unevaluated. The native attention multiplier has 384 coordinates per head before projection and LayerNorm. The existing residual has 128 coordinates per head after both operations. These widths prevent native elementwise coupling at the frozen insertion point. See [research status](../results/RESEARCH_STATUS.json).

Ordinary native JARVIS Train/Test remains blocked. MP FE public validation covers CPU preflight and sampled projection. The full external data rebuild and public GPU lifecycle remain unverified. Rights to distribute the extension and results remain subject to [NOTICE](../NOTICE).

The [OPT paired inference table](../results/JARVIS_OPT_PAIRED_INFERENCE_SHUFFLE.csv) preserves each seed’s means and sample SD over five replicates. It describes inference-time perturbation, with each paired NORMAL as reference.

The Layer 2 minus Layer 4 norm-share difference was positive in both frozen mechanism analyses. The matched crystal means were 0.1232 for MP FE and 0.0585 for JARVIS FE. The matched short-bin response is higher than the longer-bin response in the saved cross-dataset contrast. These summaries depend on the recorded bin, layer and crystal coverage.
