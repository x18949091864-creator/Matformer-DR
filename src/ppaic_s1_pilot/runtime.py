"""Runtime boundaries. Development uses AST/compile only; nothing runs on import."""
from pathlib import Path
import hashlib
import importlib
import json
import os
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'ppaic_s1_pilot'))
HERE = Path(__file__).resolve().parent
BASE = Path(__import__('matformer_public.paths', fromlist=['location']).location('workspace', 'matformer_jarvis_formation_energy'))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=True, indent=2, allow_nan=False)


def software_versions():
    from importlib.metadata import version, PackageNotFoundError
    values = {'python': sys.version}
    for package in ('torch', 'torch-geometric', 'torch-scatter', 'torch-sparse', 'jarvis-tools', 'numpy'):
        try:
            values[package] = version(package)
        except PackageNotFoundError:
            values[package] = 'UNVERIFIED'
    return values


def verify_sources():
    manifest = read_json(HERE / 'SOURCE_MANIFEST.json')
    for path, sha in manifest['protected'].items():
        require(digest(path) == sha, 'Protected source changed; re-audit: ' + path)
    for name, sha in manifest['pilot_sources'].items():
        require(digest(HERE / name) == sha, 'Pilot source changed; re-review: ' + name)
    require(manifest['literature_gate'] == 'CONDITIONAL_PILOT_ONLY', 'Literature gate closed')
    return manifest


def new_output(value):
    raw = Path(value).expanduser()
    require(raw.is_absolute() and not raw.is_symlink(), 'Absolute new output required')
    require(HOME.resolve() == HOME, 'Home output root redirects')
    out = raw.resolve()
    require(out.parent == HOME and not out.exists(), 'Use a NEW direct child of ' + str(HOME))
    HOME.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    return out


def install_io_guard(out):
    """Python I/O guard, not an OS security sandbox. All output stays in this run."""
    out = out.resolve()
    sys.dont_write_bytecode = True
    for key in ('TMPDIR', 'TMP', 'TEMP', 'MPLCONFIGDIR', 'XDG_CACHE_HOME', 'TORCH_HOME'):
        directory = out / ('runtime_' + key.lower())
        directory.mkdir()
        os.environ[key] = str(directory)
    import tempfile
    tempfile.tempdir = str(out / 'runtime_tmpdir')

    def inside(value):
        if isinstance(value, int):
            return True  # Already-open terminal descriptors.
        try:
            p = Path(os.fsdecode(value)).resolve()
            return p == out or out in p.parents
        except (TypeError, ValueError):
            return False

    def null_sink(path, flags):
        if isinstance(path, int) or os.fsdecode(path) != '/dev/null':
            return False
        info = os.lstat('/dev/null')
        return (stat.S_ISCHR(info.st_mode) and os.major(info.st_rdev) == 1
                and os.minor(info.st_rdev) == 3 and not flags & os.O_EXCL
                and flags & os.O_ACCMODE in (os.O_WRONLY, os.O_RDWR))

    def audit(event, args):
        if event == 'open':
            path, mode, flags = args
            writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            writing |= isinstance(mode, str) and any(c in mode for c in 'wax+')
            if writing and not inside(path):
                require(null_sink(path, flags), 'Write outside new run forbidden: ' + str(path))
        elif event in ('os.mkdir', 'os.remove', 'os.rmdir', 'os.truncate', 'os.chmod'):
            require(inside(args[0]), 'Outside-run mutation: ' + event)
        elif event in ('os.rename', 'os.link', 'os.symlink'):
            require(inside(args[0]) and inside(args[1]), 'Outside-run path change: ' + event)
        elif event in ('socket.connect', 'socket.getaddrinfo', 'os.system'):
            raise RuntimeError('Network/shell forbidden in pilot: ' + event)
        elif event == 'subprocess.Popen':
            # Font discovery is read-only; no worker or background process permitted.
            cmd = args[1]
            require(isinstance(cmd, (list, tuple)) and cmd and cmd[0] in ('fc-list', 'fc-match'),
                    'Unexpected subprocess forbidden')
    sys.addaudithook(audit)


def bootstrap(cpu_only=True):
    """Import torch only when the human executes a guarded runtime command."""
    if cpu_only:
        def device_guard(frame, event, arg):
            if event == 'call':
                filename = frame.f_code.co_filename.replace('\\', '/')
                if '/torch/cuda/' in filename and frame.f_code.co_name in {
                    'is_available', 'device_count', 'current_device', 'get_device_name',
                    'get_device_properties', '_lazy_init', 'init', 'set_device',
                    'synchronize', 'manual_seed', 'manual_seed_all', 'empty_cache',
                    'memory_stats', 'memory_allocated', 'mem_get_info', 'cudart'}:
                    raise RuntimeError('CPU command blocked device operation before execution')
            elif event == 'c_call':
                name = getattr(arg, '__name__', '')
                if name.startswith(('_cuda_', '_mps_')) and 'getCompiledVersion' not in name:
                    raise RuntimeError('CPU command blocked native device operation: ' + name)
        sys.setprofile(device_guard)
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    if cpu_only:
        # Static answers suppress legacy availability probes; never call the originals.
        torch.cuda.is_available = lambda: False
        torch.cuda.device_count = lambda: 0

        def forbidden(*args, **kwargs):
            raise RuntimeError('GPU operation forbidden in this CPU command')
        for name in ('init', '_lazy_init', 'current_device', 'get_device_name',
                     'get_device_properties', 'set_device', 'manual_seed',
                     'manual_seed_all', 'synchronize', 'empty_cache', 'memory_stats',
                     'memory_allocated', 'mem_get_info', 'cudart'):
            if hasattr(torch.cuda, name):
                setattr(torch.cuda, name, forbidden)
    return torch


def legacy_modules():
    """Load unchanged baseline classes; neutralize features.py's unused device probe."""
    import torch
    probe = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        p = importlib.import_module('matformer.models.pyg_att')
        t = importlib.import_module('matformer.models.transformer')
    finally:
        torch.cuda.is_available = probe
    return p.Matformer, p.MatformerConfig, t.MatformerConv


def cpu_seed(seed=123):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)  # No manual_seed_all/device probe.


def validate_cpu_report(value):
    path = Path(value).resolve()
    require(HOME in path.parents, 'CPU report must be a saved Home pilot result')
    report = read_json(path)
    manifest = verify_sources()
    require(report.get('status') == 'PASS' and report.get('cpu_only') is True,
            'A successful user-run CPU report is required')
    require(report.get('pilot_sources') == manifest['pilot_sources'], 'Stale CPU report')
    require(report.get('software_versions') == software_versions(), 'CPU report uses another software environment')
    return report
