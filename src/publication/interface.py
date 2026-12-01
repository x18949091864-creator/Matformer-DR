"""Publication CLI helpers. Importing this module does not import Torch."""
import contextlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
DATASETS = ("jarvis_fe", "jarvis_opt", "mp_fe", "mp_bulk")
BULK = {"standard": "Standard", "dr": "DR", "active_mlp": "ActiveMLP", "dr_all": "DRAll"}
MPFE = {"standard": "Matformer", "dr": "DR"}

def refuse(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write(path, obj):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")

def config(dataset, name="DATA_AND_PROTOCOL"):
    return read(REPO / "configs" / dataset / (name + ".json"))

def device_binding(device):
    match = re.fullmatch(r"cuda:(\d+)", device)
    refuse(match is not None, "Specify a CUDA device as cuda:N.")
    ordinal = int(match.group(1))
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader"],
        text=True, timeout=15)
    devices = [tuple(part.strip() for part in line.split(",")) for line in output.splitlines()]
    devices.sort(key=lambda part: part[2].lower())
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        allowed = devices
    elif not visible:
        allowed = []
    else:
        allowed = []
        for token in visible.split(","):
            if token.isdecimal() and 0 <= int(token) < len(devices):
                allowed.append(devices[int(token)])
                continue
            matches = [part for part in devices if token.startswith("GPU-") and part[1].startswith(token)]
            refuse(len(matches) == 1, "Unknown, ambiguous or unsupported CUDA visibility entry.")
            allowed.append(matches[0])
    refuse(ordinal < len(allowed), "Requested CUDA device is outside the current visibility.")
    physical, uuid, _ = allowed[ordinal]
    return int(physical), uuid

def invoke(module, arguments):
    old = sys.argv
    try:
        sys.argv = [module, *map(str, arguments)]
        return importlib.import_module(module).main()
    finally:
        sys.argv = old

def quiet_cpu():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

def bulk_data_root(path):
    path = Path(path).resolve()
    manifest = path / "prepared" / "mp_bulk" / "CACHE_MANIFEST.json"
    refuse(manifest.is_file(), "Prepare the official bulk files with prepare_data.py before use.")
    return path / "raw", manifest

def local_mp_inputs(root):
    folder = Path(root).resolve() / "prepared" / "mp_fe"
    return {part: folder / ("FE_" + part + ".jsonl") for part in ("train", "validation", "test")}

def configure_shared_lock(uuid):
    if os.environ.get("MATFORMER_SHARED_GPU_LOCK"):
        return
    import stat
    import tempfile
    import re
    refuse(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid) is not None, "Malformed GPU UUID.")
    path = Path(tempfile.gettempdir()) / ("matformer-device-" + str(os.getuid()) + "-" + uuid + ".lock")
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_RDWR, 0o600)
    try:
        info = os.fstat(fd)
        refuse(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_mode & 0o077 == 0,
               "Unsafe device lock ownership or permissions.")
    finally:
        os.close(fd)
    os.environ["MATFORMER_SHARED_GPU_LOCK"] = str(path)

def verified_release():
    manifest = REPO / "manifests" / "SOURCE_HASHES.json"
    for name, digest in read(manifest).items():
        refuse(sha(REPO / name) == digest, "Published source or configuration changed: " + name)
    return sha(manifest)

