"""Versioned, immutable epoch commits; recovery always forks to a NEW run."""
from pathlib import Path
import json
import os
import re
import uuid
from .runtime import HOME, require, digest, read_json

SCHEMA = 'ppaic_epoch_resume_v1'


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + '\n').encode()


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_write(path, data):
    with Path(path).open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def atomic_projection(path, data):
    """Only derived files in a NEW output may be replaced, never epoch artifacts."""
    path = Path(path)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    durable_write(tmp, data)
    os.replace(tmp, path)
    fsync_dir(path.parent)


def capture_rng(generator, device):
    import random
    import numpy as np
    import torch
    ns = np.random.get_state()
    state = dict(python=random.getstate(), numpy=[ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]],
                 torch_cpu=torch.get_rng_state(), shuffle=generator.get_state(), cuda=None)
    if device.type == 'cuda':  # Never executed by CPU checks; no availability probes.
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state, generator, device):
    import random
    import numpy as np
    import torch
    require((state['cuda'] is None) == (device.type == 'cpu'), 'RNG device protocol differs')
    random.setstate(state['python'])
    ns = state['numpy']
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
    torch.set_rng_state(state['torch_cpu'])
    generator.set_state(state['shuffle'])
    if device.type == 'cuda':
        require(len(state['cuda']) == torch.cuda.device_count(), 'Visible CUDA RNG count differs')
        torch.cuda.set_rng_state_all(state['cuda'])


def pack_scheduler(scheduler):
    """Lossless safe representation of 2.2.x OneCycle's static function field."""
    import hashlib
    import inspect
    import torch
    state = scheduler.state_dict().copy()
    if 'anneal_func' in state:
        fn = state['anneal_func']
        require(fn is torch.optim.lr_scheduler.OneCycleLR._annealing_cos,
                'Unreviewed OneCycle annealing function')
        state['anneal_func'] = dict(module=fn.__module__, qualname=fn.__qualname__,
                                   source_sha256=hashlib.sha256(inspect.getsource(fn).encode()).hexdigest())
    require(not any(callable(v) for v in state.values()), 'Unserializable scheduler state')
    return state


def restore_scheduler(scheduler, saved):
    state = saved.copy()
    initial = pack_scheduler(scheduler)
    if 'anneal_func' in state:
        require(state['anneal_func'] == initial.get('anneal_func'), 'Scheduler callable provenance differs')
        state['anneal_func'] = scheduler.anneal_func  # Only the already verified LOCAL function.
    scheduler.load_state_dict(state)


def check_protocol(state, expected):
    require(state.get('schema') == SCHEMA, 'Not a complete versioned resume checkpoint')
    require(state.get('protocol') == expected, 'Strict resume protocol mismatch (arm/data/config/source/groups/device)')
    epoch = state['completed_epoch']
    require(isinstance(epoch, int) and 0 < epoch < expected['epochs'], 'Run already complete or invalid epoch')
    require(state['global_step'] == epoch * expected['steps_per_epoch'], 'Global optimizer step mismatch')
    require(state['scheduler']['total_steps'] == expected['total_steps']
            and state['scheduler']['last_epoch'] == state['global_step'], 'OneCycle state mismatch')
    require(len(state['history']) == epoch, 'Checkpoint metric history is incomplete')
    require(state['current_metrics'] == state['history'][-1]['record'], 'Current epoch metrics differ')
    require({n: [list(t.shape), str(t.dtype)] for n, t in state['model'].items()}
            == expected['model_state_spec'], 'Stored model structure differs')
    groups = state['optimizer']['param_groups']
    require(len(groups) == len(expected['optimizer_initial_groups']), 'Optimizer group count differs')
    for saved, initial, lr in zip(groups, expected['optimizer_initial_groups'], state['scheduler']['_last_lr']):
        # Only OneCycle-managed lr and beta1 may evolve; every other optimizer
        # option and ordered parameter identity must be unchanged.
        require({k: v for k, v in saved.items() if k not in ('lr', 'betas')}
                == {k: v for k, v in initial.items() if k not in ('lr', 'betas')}, 'Optimizer parameter grouping/options differ')
        require(saved['lr'] == lr and saved['betas'][1] == initial['betas'][1], 'Optimizer/scheduler dynamic options differ')
    initial_schedule = expected['scheduler_initial_state']
    evolving = {'last_epoch', '_step_count', '_last_lr'}
    require({k: v for k, v in state['scheduler'].items() if k not in evolving}
            == {k: v for k, v in initial_schedule.items() if k not in evolving}, 'OneCycle configuration changed')


def safe_load(path):
    import torch
    # No unrestricted-pickle fallback. All newly saved objects use tensors/primitives.
    return torch.load(str(path), map_location='cpu', weights_only=True)


def inside_run(path):
    p = Path(path)
    require(p.is_absolute() and not p.is_symlink(), 'Absolute non-symlink artifact required')
    p = p.resolve()
    require(HOME.resolve() == HOME and HOME in p.parents and p.parent.parent.parent == HOME,
            'Epoch must be inside a Home direct-child run')
    require(re.fullmatch(r'epoch_[0-9]{3}', p.parent.name) is not None, 'Uncommitted/legacy checkpoint forbidden')
    return p


def verify_chain(path, state):
    """Read all committed artifact hashes, but deserialize ONLY the chosen state."""
    path = inside_run(path)
    require(path.name == 'state.pt', 'Resume requires committed state.pt')
    require(not (path.parent.parent / 'completed.json').exists(), 'Completed run cannot resume')
    epochs = [int(x.name[6:]) for x in path.parent.parent.iterdir()
              if re.fullmatch(r'epoch_[0-9]{3}', x.name)]
    require(epochs and max(epochs) == state['completed_epoch'], 'Only latest complete epoch may resume')
    current, entries = path.parent, []
    expected_hash = None
    for entry in reversed(state['history']):
        require(str(current) == entry['commit_dir'], 'History commit path differs')
        cpath = current / 'commit.json'
        if expected_hash:
            require(digest(cpath) == expected_hash, 'Parent commit hash changed')
        commit = read_json(cpath)
        require(commit['schema'] == SCHEMA and commit['epoch'] == entry['record']['epoch'], 'Commit identity differs')
        require(set(commit['files']) == {'state.pt', 'metrics.json', 'validation.json'}, 'Incomplete commit inventory')
        for name, sha in commit['files'].items():
            require((current / name).resolve().parent == current and digest(current / name) == sha,
                    'Committed epoch artifact changed: ' + str(current / name))
        require(read_json(current / 'metrics.json') == entry['record'], 'Committed metrics differ from checkpoint')
        require(digest(current / 'validation.json') == entry['predictions_sha256'], 'Validation predictions changed')
        entries.append(dict(directory=str(current), sha256=digest(cpath)))
        parent = commit['parent']
        if parent is None:
            require(entry['record']['epoch'] == 1, 'Broken epoch ancestry')
        else:
            parent_path = inside_run(Path(parent['directory']) / 'state.pt')
            current, expected_hash = parent_path.parent, parent['sha256']
    require(len(entries) == state['completed_epoch'], 'Broken commit chain length')
    require([x['record']['epoch'] for x in state['history']] == list(range(1, len(entries) + 1)),
            'Epoch history has gaps or duplicates')
    require(str(path.parent) == state['history'][-1]['commit_dir'], 'State not from selected epoch')
    return entries[0]


def best_from_history(history):
    best = min(history, key=lambda x: (x['record']['validation']['mae_eV_per_atom'], x['record']['epoch']))
    return dict(epoch=best['record']['epoch'], validation=best['record']['validation'],
                checkpoint=str(Path(best['commit_dir']) / 'state.pt'),
                predictions=str(Path(best['commit_dir']) / 'validation.json'))


def validate_projections(source, state):
    """A crash may leave projections behind the commit; any other difference fails."""
    source = Path(source)
    canonical = [x['record'] for x in state['history']]
    metrics = source / 'metrics.jsonl'
    found = [json.loads(x) for x in metrics.read_text().splitlines()] if metrics.exists() else []
    require(found == canonical[:len(found)] and len(found) <= len(canonical), 'Metrics inconsistent with committed history')
    latest = read_json(source / 'latest.json') if (source / 'latest.json').exists() else None
    if latest:
        n = latest['epoch']
        require(1 <= n <= len(canonical) and latest['checkpoint'] == str(Path(state['history'][n-1]['commit_dir']) / 'state.pt')
                and latest['sha256'] == digest(latest['checkpoint']), 'Latest projection inconsistent')
    best_file = source / 'best.json'
    if best_file.exists():
        best = read_json(best_file)
        require(any(best == best_from_history(state['history'][:n]) for n in range(1, len(canonical)+1)),
                'Best projection inconsistent')
    require(state['best'] == best_from_history(state['history']), 'Checkpoint best history mismatch')
    return dict(metrics_rows=len(found), committed_rows=len(canonical),
                projection_repair_in_new_output_only=(found != canonical or not latest
                    or latest['epoch'] != len(canonical) or not best_file.exists()
                    or read_json(best_file) != state['best']))


def project(out, state, checkpoint):
    atomic_projection(out / 'metrics.jsonl', ''.join(json.dumps(x['record'], allow_nan=False) + '\n'
                                                   for x in state['history']).encode())
    atomic_projection(out / 'best.json', json_bytes(state['best']))
    atomic_projection(out / 'latest.json', json_bytes(dict(epoch=state['completed_epoch'],
                      checkpoint=str(checkpoint), sha256=digest(checkpoint))))


def commit_epoch(out, state, predictions, parent, fault=None):
    import torch
    epoch = state['completed_epoch']
    final = out / ('epoch_%03d' % epoch)
    require(not final.exists(), 'Refusing to overwrite committed epoch')
    tmp = out / ('.epoch_%03d.pending.' % epoch + uuid.uuid4().hex)
    tmp.mkdir()
    durable_write(tmp / 'metrics.json', json_bytes(state['history'][-1]['record']))
    durable_write(tmp / 'validation.json', json_bytes(predictions))
    require(digest(tmp / 'validation.json') == state['history'][-1]['predictions_sha256'], 'Prediction serialization differs')
    with (tmp / 'state.pt').open('xb') as stream:
        if fault:
            fault(epoch, stream)  # CPU tests only; a partial write never becomes committed.
        torch.save(state, stream, _use_new_zipfile_serialization=False)
        stream.flush()
        os.fsync(stream.fileno())
    commit = dict(schema=SCHEMA, epoch=epoch, parent=parent,
                  files={name: digest(tmp / name) for name in ('state.pt', 'metrics.json', 'validation.json')})
    durable_write(tmp / 'commit.json', json_bytes(commit))
    fsync_dir(tmp)
    os.replace(tmp, final)  # Atomic publication of the COMPLETE epoch bundle.
    fsync_dir(out)
    project(out, state, final / 'state.pt')
    return dict(directory=str(final), sha256=digest(final / 'commit.json'))
