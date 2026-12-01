# Experiment matrix

| Study | Implementations retained | Public route |
| --- | --- | --- |
| JARVIS FE | Standard, DR, Active-MLP, EP, Mask, TRAIN_SHUFFLE | Data preparation and historical evaluation; native ordinary training blocked |
| JARVIS OPT Bandgap | Standard, DR, EP, Mask, TRAIN_SHUFFLE, paired inference Shuffle | Data preparation and supported historical evaluation; native ordinary training blocked |
| MP FE | Standard and DR, audited fixed-seed pairs and supplementary controls | Public CPU preflight and sampled projection for supported combinations. Full input rebuild and GPU Train/Test are unverified. |
| MP Bulk | Standard, DR, Active-MLP and DR-All | Ordinary Train and Test; historical evaluator and paired statistics |
| Mechanism analyses | Distance bins, layer and head response, residual amplitude association and CrystalNN coordination | Original analysis code and offline reviewer replay |

Optical-gap evidence is reported in eV; formation energy is reported in eV/atom; Bulk modulus uses log10(GPa). A capacity-matched Active-MLP is distinct from the endpoint-product ablation, zero-radial mask and shuffled input. DR-All applies the existing correction to its expanded set of validated periodic edges. Its three MP Bulk Final500 training runs and formal tests are complete. Direct-attention coupling was discontinued and not evaluated.

[Commands and coverage](PUBLICATION_WORKFLOWS.md) · [Scientific limitations](LIMITATIONS.md)

[Final experiment coverage](../results/PROJECT_EXPERIMENT_COVERAGE.csv) · [Research status](../results/RESEARCH_STATUS.json)
