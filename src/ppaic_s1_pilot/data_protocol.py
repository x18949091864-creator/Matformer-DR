"""Human-run pilot preparation. Read the original archive; build only selected rows."""
from pathlib import Path
from collections import defaultdict
import json
import math
import random
import signal
import time
import zipfile
from .runtime import BASE, require, digest, read_json, write_json

MAX_TRAIN, MAX_VAL, MAX_EPOCHS = 4096, 1024, 30
SELECTION_POLICY = 'exclude_all_raw_duplicate_jids_v2'
ARCHIVE = Path(__import__('matformer_public.paths', fromlist=['location']).location('lab', 'matformer_env/lib/python3.10/site-packages/jarvis/db/jdft_3d-8-18-2021.json.zip'))


def stable_hash(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def sample_pools(train_pool, val_pool, ntrain, nval):
    """Fail on shortages; never replace failed records or use target values."""
    require(1 <= ntrain <= MAX_TRAIN and 1 <= nval <= MAX_VAL, 'Pilot size caps')
    require(len(train_pool) >= ntrain and len(val_pool) >= nval,
            'Not enough eligible pilot records (train=%d, validation=%d, requested=%d/%d); '
            'no backfill or cross-split movement' % (len(train_pool), len(val_pool), ntrain, nval))
    ti = sorted(random.Random(123).sample(range(len(train_pool)), ntrain))
    vi = sorted(random.Random(123).sample(range(len(val_pool)), nval))
    return [train_pool[i] for i in ti], [val_pool[i] for i in vi]


def choose_indices(rows, reference, ntrain, nval):
    """Use identifiers/positions ONLY. Reject ALL occurrences of any repeated JID.

    The frozen history has all 55,723 rows in its positional shuffle (one row is
    unassigned). Verify all three ordered ID lists instead of inspecting test
    target values to reconstruct a validity filter. Selected labels are checked
    later, with failure rather than label-based replacement.
    """
    require(1 <= ntrain <= MAX_TRAIN and 1 <= nval <= MAX_VAL, 'Pilot size caps')
    require(isinstance(rows, list) and len(rows) == 55723, 'Original 55,723 raw rows required')
    occurrences = defaultdict(list)
    for raw_pos, row in enumerate(rows):
        require(isinstance(row, dict), 'Invalid raw record at position ' + str(raw_pos))
        jid = row.get('jid')
        require(isinstance(jid, str) and bool(jid) and jid == jid.strip(),
                'Missing or invalid JID identifier at raw position ' + str(raw_pos))
        occurrences[jid].append(raw_pos)
    require(len(occurrences) == 55712, 'Original 55,712 unique JIDs required')
    counts = [44578, 5572, 5572]
    keys = ('id_train', 'id_val', 'id_test')
    require(isinstance(reference, dict), 'Missing historical split mapping')
    for key, size in zip(keys, counts):
        require(isinstance(reference.get(key), list) and len(reference[key]) == size
                and all(isinstance(j, str) and bool(j) and j == j.strip() for j in reference[key]),
                'Missing/invalid historical identifiers: ' + key)
    shuffled = list(range(len(rows)))
    random.Random(123).shuffle(shuffled)
    nt, nv, ns = int(.8 * len(rows)), int(.1 * len(rows)), int(.1 * len(rows))
    require((nt, nv, ns) == (44578, 5572, 5572), 'Historical counts differ')
    positions = dict(train=shuffled[:nt], validation=shuffled[-(nv + ns):-ns],
                     test=shuffled[-ns:], unassigned=shuffled[nt:-(nv + ns)])
    location = {}
    for partition, indices in positions.items():
        for history_pos, raw_pos in enumerate(indices):
            require(raw_pos not in location, 'Historical position assigned more than once')
            location[raw_pos] = dict(partition=partition, history_pos=history_pos, raw_pos=raw_pos)
    require(len(location) == len(rows), 'Incomplete historical positional mapping')
    for partition, key in zip(('train', 'validation', 'test'), keys):
        require([rows[i]['jid'] for i in positions[partition]] == reference[key],
                'Ordered history identifiers differ: ' + key)
    duplicate_ids = {jid for jid, entries in occurrences.items() if len(entries) > 1}
    duplicate_groups = [dict(jid=jid, count=len(entries),
                             occurrences=[dict(location[i]) for i in entries])
                        for jid, entries in occurrences.items() if jid in duplicate_ids]
    test_jids = set(reference['id_test'])  # Identifiers only; no test atoms/targets.

    def candidates(partition):
        accepted, excluded = [], []
        for history_pos, raw_pos in enumerate(positions[partition]):
            jid = rows[raw_pos]['jid']
            entry = dict(raw_pos=raw_pos, history_pos=history_pos, jid=jid)
            if jid in duplicate_ids:
                excluded.append(dict(entry, reason='repeated_in_original_archive', count=len(occurrences[jid])))
            else:
                # An unexpected overlap is an error, never a second target-based filter.
                require(jid not in test_jids, 'Unexpected unique candidate overlaps historical test JID')
                accepted.append(entry)
        return accepted, excluded

    tp, td = candidates('train')
    vp, vd = candidates('validation')
    selected_t, selected_v = sample_pools(tp, vp, ntrain, nval)
    tj, vj = [x['jid'] for x in selected_t], [x['jid'] for x in selected_v]
    require(len(set(tj)) == len(tj) and len(set(vj)) == len(vj), 'Repeated selected JID')
    require(not (set(tj) & set(vj)), 'Pilot train/validation JID leakage')
    require(not ((set(tj) | set(vj)) & test_jids), 'Pilot/historical test JID leakage')
    excluded_by_partition = {key: sum(rows[i]['jid'] in duplicate_ids for i in value)
                             for key, value in positions.items()}
    audit = dict(selection_policy=SELECTION_POLICY, raw_rows=len(rows), unique_raw_jids=len(occurrences),
                 duplicate_jid_count=len(duplicate_groups),
                 duplicate_raw_record_count=sum(g['count'] for g in duplicate_groups),
                 duplicate_excess_record_count=sum(g['count'] - 1 for g in duplicate_groups),
                 duplicate_groups=duplicate_groups, excluded_by_partition=excluded_by_partition,
                 train_exclusions=td, validation_exclusions=vd,
                 train_pool=len(tp), validation_pool=len(vp), historical_sizes=counts,
                 unassigned_raw_positions=positions['unassigned'], split_seed=123, sample_seed=123,
                 train_jids=tj, validation_jids=vj, train_jids_sha256=stable_hash(tj),
                 validation_jids_sha256=stable_hash(vj),
                 ordered_raw_jids_sha256=stable_hash([r['jid'] for r in rows]),
                 historical_ordered_split_sha256=stable_hash({k: reference[k] for k in keys}),
                 selection_sha256=stable_hash(dict(policy=SELECTION_POLICY, seed=123,
                                                    train=selected_t, validation=selected_v)),
                 test_identifiers_only=True, test_identifier_leakage_check=True, test_used_for_selection=False,
                 exclusion_uses_targets_or_structures=False)
    return selected_t, selected_v, audit


def duplicate_diagnostics(rows, audit, test_jids):
    """Called AFTER selection. Never read atoms/targets of any JID touching test.

    Exact JSON/hash differences are diagnostics, not physical equivalence tests
    and never a rule for keeping one occurrence of a repeated identifier.
    """
    report = []
    for group in audit['duplicate_groups']:
        item = dict(jid=group['jid'], diagnostics_used_for_selection=False)
        if group['jid'] in test_jids:
            item.update(status='IDENTIFIERS_ONLY_TEST_JID', structure_or_target_read=False)
        else:
            entries = [rows[x['raw_pos']] for x in group['occurrences']]
            atoms = [row['atoms'] for row in entries]
            require(all(isinstance(value, dict) for value in atoms), 'Uninterpretable duplicate structure diagnostic')
            structures = [stable_hash(value) for value in atoms]
            field_hashes = [{key: stable_hash(value) for key, value in atom.items()} for atom in atoms]
            all_keys = sorted({key for atom in atoms for key in atom})
            labels = [row['formation_energy_peratom'] for row in entries]
            require(all(isinstance(y, (int, float)) and not isinstance(y, bool) and math.isfinite(y)
                        for y in labels), 'Uninterpretable non-test duplicate target diagnostic')
            item.update(status='DIAGNOSTIC_ONLY_EXCLUDED_ALL', structure_or_target_read=True,
                        ordered_structure_sha256=structures,
                        ordered_structure_equal=len(set(structures)) == 1,
                        structure_field_sha256=field_hashes,
                        differing_structure_fields=[key for key in all_keys
                                                    if len({value.get(key) for value in field_hashes}) > 1],
                        target_equal=all(y == labels[0] for y in labels),
                        target_representation_sha256=[stable_hash(y) for y in labels],
                        physical_structure_equivalence='UNVERIFIED')
        report.append(item)
    return report


def prepare(out, archive, ntrain, nval):
    import numpy as np
    import torch
    from jarvis.core.atoms import Atoms
    from matformer.graphs import PygStructureDataset
    from .geometry import features, RADIAL_WINDOW, DISPERSION_SCALE
    from .provenance import trace_graph, GRAPH_ARGS
    archive = Path(archive).resolve()
    require(archive.is_file() and archive.stat().st_size <= 1024 ** 3, 'Existing original archive required')
    raw_sha = digest(archive)
    # Read an existing ZIP. Never create a ZIP and never download a dataset.
    with zipfile.ZipFile(str(archive), 'r') as z:
        entries = [e for e in z.infolist() if e.filename.endswith('.json')]
        require(len(entries) == 1 and entries[0].file_size <= 4 * 1024 ** 3, 'Unexpected archive members')
        with z.open(entries[0], 'r') as stream:
            rows = json.load(stream)
    config, reference = read_json(BASE / 'config.json'), read_json(BASE / 'ids_train_val_test.json')
    selected_t, selected_v, protocol = choose_indices(rows, reference, ntrain, nval)
    # Save the identifier-only audit before any diagnostics or graph construction.
    write_json(out / 'duplicate_jid_audit.json', protocol)
    diagnostics_only = duplicate_diagnostics(rows, protocol, set(reference['id_test']))
    write_json(out / 'duplicate_jid_diagnostics.json', diagnostics_only)
    selected_values = [rows[x['raw_pos']]['formation_energy_peratom'] for x in selected_t + selected_v]
    require(all(isinstance(y, (int, float)) and not isinstance(y, bool) and math.isfinite(y)
                for y in selected_values), 'Selected label is missing/invalid; no replacement allowed')
    target = np.asarray([rows[x['raw_pos']]['formation_energy_peratom'] for x in selected_t], dtype=float)
    mean, std = float(target.mean()), float(target.std(ddof=0))
    require(math.isfinite(mean) and math.isfinite(std) and std > 0, 'Invalid TRAIN-only normalization')
    protocol.update(train=selected_t, validation=selected_v, normalization=dict(mean=mean, std=std, ddof=0),
                    archive_sha256=raw_sha, archive_path=str(archive), raw_rows=len(rows),
                    graph_args=GRAPH_ARGS, radial_window=RADIAL_WINDOW, dispersion_scale=DISPERSION_SCALE)
    write_json(out / 'split_manifest.json', protocol)
    lookup = PygStructureDataset._get_attribute_lookup('cgcnn')
    diagnostics, active_train, train_count, total_edges = [], 0, len(selected_t), 0
    preparation_start = time.monotonic()

    def timed_out(_s, _f):
        raise RuntimeError('Original graph exceeded 60s; no skip or replacement')

    old_alarm = signal.signal(signal.SIGALRM, timed_out)
    try:
        with (out / 'graphs.jsonl').open('x', encoding='utf-8') as cache:
            for partition, selections in (('train', selected_t), ('validation', selected_v)):
                for entry in selections:
                    require(time.monotonic() - preparation_start <= 7200, 'Preparation exceeds 2h cap; no skips')
                    row = rows[entry['raw_pos']]
                    signal.alarm(60)
                    start = time.perf_counter()
                    try:
                        g, trace = trace_graph(Atoms.from_dict(row['atoms']))
                    finally:
                        signal.alarm(0)
                    total_edges += g.num_edges
                    require(total_edges <= 10000000, 'Total selected graph edge cap exceeded; no truncation')
                    z = g.x.to(torch.int64).reshape(-1)
                    g.x = torch.tensor(lookup[z.numpy()], dtype=torch.float32)
                    geo = features(g.edge_index, g.edge_attr, g.pilot_origin, g.num_nodes)
                    label = row['formation_energy_peratom']
                    require(math.isfinite(label), 'Nonfinite selected label')
                    record = dict(partition=partition, jid=entry['jid'], raw_pos=entry['raw_pos'],
                                  x=g.x.tolist(), edge_index=g.edge_index.tolist(),
                                  edge_attr=g.edge_attr.tolist(), origin=g.pilot_origin.tolist(),
                                  geo=geo['geo'].tolist(), gate=geo['gate'].tolist(),
                                  physical=geo['physical'].tolist(), raw_label=label,
                                  label=float((torch.tensor(label, dtype=torch.float32) - mean) / std))
                    cache.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
                    info = dict(jid=entry['jid'], partition=partition, trace=trace,
                                geometry=geo['diagnostics'], prepare_seconds=time.perf_counter() - start)
                    diagnostics.append(info)
                    if partition == 'train' and geo['diagnostics']['gate_mass'] > 1e-8:
                        active_train += 1
    finally:
        signal.signal(signal.SIGALRM, old_alarm)
    require(digest(archive) == raw_sha, 'Input archive changed')
    write_json(out / 'geometry_diagnostics.json', diagnostics)
    coverage = active_train / train_count
    # Label-free, predeclared exit gate; never resample to make it pass.
    write_json(out / 'prepared.json', dict(status='PASS' if coverage >= .05 else 'NO_GO_LOW_COVERAGE',
                                          selection_policy=SELECTION_POLICY,
                                          train=ntrain, validation=nval, active_train_fraction=coverage,
                                          duplicate_audit_sha256=digest(out / 'duplicate_jid_audit.json'),
                                          duplicate_diagnostics_sha256=digest(out / 'duplicate_jid_diagnostics.json'),
                                          selection_sha256=protocol['selection_sha256'],
                                          graph_cache_sha256=digest(out / 'graphs.jsonl'),
                                          split_sha256=digest(out / 'split_manifest.json'),
                                          config=config, no_test_model_selection=True))
    require(coverage >= .05, 'Fewer than 5% of fixed training structures have effective ambiguity; stop')


def load_prepared(directory):
    import torch
    from torch_geometric.data import Data
    from .runtime import HOME
    p = Path(directory).resolve()
    require(p.parent == HOME and p.is_dir(), 'Prepared data must be a Home pilot direct child')
    metadata = read_json(p / 'prepared.json')
    require(metadata['status'] == 'PASS', 'Prepared data gate failed')
    require(metadata.get('selection_policy') == SELECTION_POLICY, 'Old prepared selection policy; prepare anew')
    require(metadata['config'] == read_json(BASE / 'config.json'), 'Prepared baseline configuration differs')
    require(digest(p / 'graphs.jsonl') == metadata['graph_cache_sha256']
            and digest(p / 'split_manifest.json') == metadata['split_sha256'], 'Prepared input changed')
    require(digest(p / 'duplicate_jid_audit.json') == metadata['duplicate_audit_sha256'], 'Duplicate audit changed')
    require(digest(p / 'duplicate_jid_diagnostics.json') == metadata['duplicate_diagnostics_sha256'],
            'Duplicate diagnostics changed')
    audit, split = read_json(p / 'duplicate_jid_audit.json'), read_json(p / 'split_manifest.json')
    require(audit['selection_policy'] == SELECTION_POLICY and split['selection_policy'] == SELECTION_POLICY
            and audit['selection_sha256'] == split['selection_sha256'] == metadata['selection_sha256'],
            'Prepared selection identities differ')
    splits = {'train': [], 'validation': []}
    for line in (p / 'graphs.jsonl').read_text(encoding='utf-8').splitlines():
        v = json.loads(line)
        g = Data(x=torch.tensor(v['x'], dtype=torch.float32),
                 edge_index=torch.tensor(v['edge_index'], dtype=torch.long),
                 edge_attr=torch.tensor(v['edge_attr'], dtype=torch.float32),
                 pilot_geo=torch.tensor(v['geo'], dtype=torch.float32),
                 pilot_gate=torch.tensor(v['gate'], dtype=torch.float32),
                 pilot_physical=torch.tensor(v['physical'], dtype=torch.bool))
        splits[v['partition']].append((g, float(v['label']), v['jid'], float(v['raw_label'])))
    require([len(splits[k]) for k in ('train', 'validation')] == [metadata['train'], metadata['validation']],
            'Prepared row counts differ')
    require(metadata['train'] <= MAX_TRAIN and metadata['validation'] <= MAX_VAL, 'Prepared caps differ')
    require(not ({x[2] for x in splits['train']} & {x[2] for x in splits['validation']}), 'Prepared JID overlap')
    require(all(len({x[2] for x in values}) == len(values) for values in splits.values()),
            'Prepared partition contains repeated JID')
    require([x[2] for x in splits['train']] == audit['train_jids']
            and [x[2] for x in splits['validation']] == audit['validation_jids'], 'Cache/selection JID order differs')
    require(stable_hash(audit['train_jids']) == audit['train_jids_sha256']
            and stable_hash(audit['validation_jids']) == audit['validation_jids_sha256'], 'Selected JID hash differs')
    repeated = {g['jid'] for g in audit['duplicate_groups']}
    require(not ((set(audit['train_jids']) | set(audit['validation_jids'])) & repeated), 'Cache includes excluded JID')
    return splits, metadata, split['normalization']
