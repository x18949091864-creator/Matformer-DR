# Fixed dataset splits

This directory archives the fixed data partitions used by the paper, as plain
material-ID lists plus their frozen verification locks.  No split is
regenerated, reshuffled, or replaced here: each file below was copied from the
research archive and then re-verified against the pinned raw data or pinned
digests during the V3.1 release audit
(`python splits/verify_splits.py --release-root .`).

## What is shipped

| Task | File | Train / Val / Test | Contents |
| --- | --- | --- | --- |
| JARVIS FE and JARVIS OPT | `jarvis/ids_train_val_test.json` | 44,578 / 5,572 / 5,572 | JARVIS `jid` lists in the original order |
| MP FE | `mp_fe/ids_train_val_test.json` | 60,000 / 5,000 / 4,239 | Materials Project `id` lists in the original order |
| MP FE | `mp_fe/split_manifest.json` | — | frozen source/SHA metadata for the MP FE split |
| MP Bulk | `mp_bulk/ids_train_val_test.json` | 4,664 / 393 / 393 | `mp-*` / `mvc-*` IDs in the official partition order |

JARVIS FE and JARVIS OPT share the same structural split (different labels).
The MP Bulk benchmark is distributed as three official fixed pickle files;
`mp_bulk/ids_train_val_test.json` is only an ID transcription of those files
(see `extract_mp_bulk_ids.py`), and the official pickles remain the
authoritative partitions.

## Verification status (V3.1 audit, executed locally)

* **JARVIS FE / OPT.** The ordered raw-position vectors regenerate exactly
  from `configs/jarvis_fe/ORDERED_SPLIT_LOCK.json` / `configs/jarvis_opt/ORDERED_SPLIT_LOCK.json`
  (random seed 123 over the 55,723 records of the pinned
  `jdft_3d-8-18-2021.json.zip`, SHA256 `03e5af36...c3925`) and match the pinned
  `ordered_raw_position_SHA256` for all three partitions.  The shipped JID
  lists equal the `jid` values at exactly those raw positions in the pinned
  archive.  The training list contains 9 duplicate JIDs (44,578 rows,
  44,569 unique), as documented for this benchmark.
* **MP FE.** The compact-JSON SHA256 of each shipped ID list equals the frozen
  digests in `mp_fe/split_manifest.json` (id_train `0a76e01e...`,
  id_val `04a86d9c...`, id_test `8e1c42dc...`).  The manifest records the
  original uncompressed source `megnet.json` (SHA256 `b593d29c...`,
  69,239 records), split algorithm `matformer.data.get_id_train_val_test`,
  split seed 123, and the frozen counts.  The corresponding compressed
  archive used by the release pipeline (`megnet.json.zip`, SHA256
  `f8e4b7cd...a404`) is pinned in `configs/mp_fe/DATA_AND_PROTOCOL.json`.
  For the public copy, the original research-host `source_path` was
  abstracted to `<ORIGINAL_LINUX_HOST>/<ORIGINAL_DATA_DIR>/...` (a
  `source_path_note` field records this); all hashes, counts and statistics
  are unchanged.
* **MP Bulk.** Counts match the frozen 4,664 / 393 / 393; the partitions share
  no material ID; the training target column of the official pickles
  reproduces the frozen normalization mean `1.9352313585523846` and population
  standard deviation `0.36424715045168876` to 1e-12; the three pickles match
  the SHA256 pins in `configs/mp_bulk/DATA_AND_PROTOCOL.json`
  (`a2ab536c...`, `bb2ef089...`, `68082654...`).

## What is NOT shipped (and why)

* The raw archives themselves (`jdft_3d-8-18-2021.json.zip`,
  `megnet.json.zip`, the three bulk pickles).  They are external datasets;
  see `docs/DATASETS.md` for the official links and pinned SHA256s.
* The historical per-task manifest files recorded on the original Linux
  research host (e.g. the JARVIS `split_manifest.json` artifacts pinned in
  `configs/jarvis_fe/DATA_AND_PROTOCOL.json` and
  `configs/jarvis_opt/DATA_AND_PROTOCOL.json`, and the MP FE
  `FE_SPLIT_IDENTITY.csv` pinned in `configs/mp_fe/DATA_AND_PROTOCOL.json`).
  Those files were not accessible from the current machine.  The shipped ID
  lists and the `ORDERED_SPLIT_LOCK` regeneration rules cover the same
  membership and were verified independently against the pinned raw archives
  as described above; they do not claim to be byte-identical to the
  unavailable historical manifest files.
* Checkpoints, predictions, graph caches, and training logs remain external to
  this repository (see `docs/REPRODUCIBILITY.md`).

## Regeneration rules (authoritative)

For JARVIS FE/OPT and MP FE, the canonical definition of a partition is the
seeded positional shuffle stored in `configs/<task>/ORDERED_SPLIT_LOCK.json`
and implemented by `ordered_split()` in `src/publication/data.py`.  The
shipped ID lists are archival copies of that definition, not a replacement
for it.

For MP Bulk, the canonical definition is the row order of the three official
pickle files; no shuffle is applied.
