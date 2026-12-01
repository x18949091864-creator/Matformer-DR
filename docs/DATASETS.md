# Dataset preparation

Create a data root per task. Place the original files under raw/. The tools verify archive SHA256 before parsing. Keep the data outside the source checkout when possible. The release ships hashes and split rules. Raw crystals, per-material tables, trained checkpoints, caches and historical execution receipts remain external.

| Task | Place these files under raw/ | Frozen rows | Label and unit |
| --- | --- | --- | --- |
| JARVIS FE | jdft_3d-8-18-2021.json.zip | 44,578 / 5,572 / 5,572 | formation_energy_peratom, eV/atom |
| JARVIS OPT | jdft_3d-8-18-2021.json.zip | 44,578 / 5,572 / 5,572 | optb88vdw_bandgap, eV |
| MP FE | megnet.json.zip | 60,000 / 5,000 / 4,239 | e_form, eV/atom |
| MP Bulk | bulk_megnet_train.pkl, bulk_megnet_val.pkl, bulk_megnet_test.pkl | 4,664 / 393 / 393 | bulk modulus, log10(GPa) |

## Sources and hashes

### JARVIS-DFT (JARVIS FE and JARVIS OPT)

Official links:

* JARVIS project: <https://jarvis.nist.gov/>
* JARVIS databases documentation: <https://pages.nist.gov/jarvis/databases/>
* JARVIS code repository: <https://github.com/usnistgov/jarvis>
* Direct 2021 3D archive used by this study: <https://ndownloader.figshare.com/files/29204826>

This study uses the **JARVIS-DFT 2021 3D archive (`dft_3d_2021`)**, the
`jdft_3d-8-18-2021.json.zip` snapshot, **not** a newer default download of the
JARVIS-DFT database.  The preparation tools reject any other bytes.
SHA256 `03e5af365067117d97c73b83fc74b86f79cdba4cc592b346f5aa2209a24c3925`.
Prediction targets: `formation_energy_peratom` (eV/atom) and
`optb88vdw_bandgap` (eV, optB88-vdW computed band gap).

### Materials Project (MP FE and MP Bulk)

Official links:

* Materials Project: <https://materialsproject.org/>
* Download documentation: <https://docs.materialsproject.org/downloading-data/how-do-i-download-the-materials-project-database>

**MP Formation Energy.** The data-preparation code uses the 69,239-record
MEGNet snapshot distributed through the JARVIS catalog
([catalog page](https://github.com/usnistgov/jarvis/blob/master/docs/databases.md),
JARVIS figshare listing) rather than a direct Materials Project API download:
`megnet.json.zip` via
<https://ndownloader.figshare.com/files/26724977>, SHA256
`f8e4b7cd30a662a565f53e6fc2fb2dda673c74a551adc379421ec773b0d5a404`.
The same benchmark source is used by the upstream Matformer repository
(<https://github.com/YKQ98/Matformer>) and by ALIGNN
(<https://github.com/usnistgov/alignn>).  This snapshot is the historical
fixed benchmark; the current Materials Project database is **not** treated as
identical to it.

**MP Bulk Modulus.** Official benchmark data:
<https://figshare.com/projects/Bulk_and_shear_datasets/165430> (the
author-designated bulk/shear project used by the Matformer benchmark).
The three fixed partitions are pinned as
train `a2ab536c7e659745c084dfae44f88c8b341d7768305f4fb632c73a10fd05d72a`,
validation `bb2ef0895bf17a1e22ded01a21bda33d81ec4f93557bb1ea80bac11e641a7e55`,
Test `680826542d6228a2327eda27cd41d756019d91cf474bffd559273c5935b62167`.

HTTP HEAD checks from the audit environment returned 403 for the listed
Figshare routes. Existing local official files matched the frozen hashes.
Remote acquisition is therefore unverified from that environment. Obtain the
named originals from the official links from an environment with access. The
preparation tool rejects alternative bytes, even if labels or filenames look
similar.

## Locked row order

JARVIS FE, JARVIS OPT and MP FE reconstruct the historical positional shuffle from seed 123. The release compares each ordered raw-position vector against a SHA256 derived from the frozen historical split. The archive digest also binds material IDs, structures and labels. JARVIS retains duplicate JIDs and its one unassigned row. MP Bulk reads the three supplied original partitions in order. None of these flows silently deduplicates or reshuffles the split. The training seed is separate from the split seed.

The fixed split material-ID lists are shipped under `splits/` with their verification report (`splits/README.md`).

Normalization is the frozen training-only mean and population standard deviation in configs/<dataset>/DATA_AND_PROTOCOL.json. Graph inputs use the held-frozen builders and edge provenance. Computing the residual mask does not remove backbone edges.

## Local build

Check a source with `python prepare_data.py --dataset mp_fe --data-root "$MP_FE_DATA" --check`. Remove --check to generate inputs. MP FE projects only Train and Validation JSONL and requires the exact historical file hashes. Graphs are generated on demand by the original training adapter. The historical Test order is projected from the same verified archive during evaluation.

MP Bulk builds shared graph caches and an identity manifest. The public launcher verifies decompressed graph payloads and creates a fresh local preflight record. JARVIS prepares a new Train/Validation projection and a local split receipt. Add --graphs to generate its frozen graph representation. This data preparation is independent of legacy private paths. The original full JARVIS training preflight still needs a released port for the native receipt contract.

Leave prepared data with the data root used during a run. If a dataset is relocated, reprepare its path-bound caches under the new location. See [workflow coverage](PUBLICATION_WORKFLOWS.md).
