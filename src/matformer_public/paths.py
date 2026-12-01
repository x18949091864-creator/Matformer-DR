"""Resolve external historical assets without using workstation paths."""
import os
from pathlib import Path
SRC = Path(__file__).resolve().parents[1]

def location(kind, relative=""):
    if kind == "src":
        base = SRC
    else:
        name = "MATFORMER_" + kind.upper() + "_ROOT"
        base = Path(os.environ.get(name, str(SRC.parent / "external" / kind))).expanduser().resolve()
    return str(base / relative)

def gpu_uuid():
    return os.environ.get("MATFORMER_GPU_UUID", "")
