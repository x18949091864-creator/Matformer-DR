"""Rebuild / verify the vendored upstream matformer package.

The repository vendors the upstream Matformer package at the pinned commit
9fd30550829b313ff6a1bf819ebe6bcaaeb72b52 with two modifications (see
patches/README.md).  This script verifies the vendored copy, or rebuilds it
from an upstream checkout, so that a third party can prove the provenance of
src/matformer without trusting this repository's copy.

Modes
-----
python scripts/vendor_matformer.py --verify
    Verify that every file in src/matformer either matches upstream at the
    pinned commit byte-for-byte or matches the shipped patches applied on top
    of it.  Requires an upstream checkout:

    --upstream-checkout PATH    use an existing git checkout (any repo state;
                                the script reads the pinned commit via git)
    --upstream-url URL          clone https://github.com/YKQ98/Matformer
                                into a temporary directory first
                                (default: the official repository URL)

python scripts/vendor_matformer.py --rebuild --upstream-checkout PATH
    Rebuild src/matformer from the upstream checkout at the pinned commit plus
    the patches (with --verify run afterwards).  Refuses to overwrite unless
    the current files verify or --force is given.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

COMMIT = "9fd30550829b313ff6a1bf819ebe6bcaaeb72b52"
OFFICIAL_URL = "https://github.com/YKQ98/Matformer"
ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src" / "matformer"
PATCHES = ROOT / "patches"
MODIFIED = {"config.py", "graphs.py"}
UPSTREAM_FILES = [
    "__init__.py", "config.py", "data.py", "features.py", "graphs.py",
    "train.py", "train_props.py", "utils.py",
    "models/__init__.py", "models/bn_utils.py", "models/pyg_att.py",
    "models/transformer.py", "models/utils.py",
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def blob(checkout, path):
    proc = subprocess.run(["git", "-C", str(checkout), "-c", "core.autocrlf=false",
                           "show", f"{COMMIT}:matformer/{path}"],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise RuntimeError(f"cannot read {path} at {COMMIT} from {checkout}")
    # canonicalize to LF: some clones serve CRLF text on checkout
    return proc.stdout.replace(b"\r\n", b"\n")


def expected_bytes(checkout, rel):
    up = blob(checkout, rel)
    if rel in MODIFIED:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            dest = td / "matformer" / rel
            dest.parent.mkdir(parents=True)
            dest.write_bytes(up)
            proc = subprocess.run(["git", "-c", "core.autocrlf=false", "apply",
                                   "--whitespace=nowarn", "-p0",
                                   str(PATCHES / f"matformer_{rel.replace('.py', '')}.patch")],
                                  cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.returncode != 0:
                raise RuntimeError(f"patch application failed for {rel}: {proc.stderr.decode()[:300]}")
            return dest.read_bytes()
    return up


def verify(checkout):
    problems = []
    for rel in UPSTREAM_FILES:
        path = VENDOR / rel
        if not path.is_file():
            problems.append(f"{rel}: missing")
            continue
        if sha(path.read_bytes()) != sha(expected_bytes(checkout, rel)):
            problems.append(f"{rel}: does not match upstream@{COMMIT[:12]} + patches")
    if problems:
        print("VERIFY FAILED:")
        for p in problems:
            print("  -", p)
        return False
    print(f"VERIFY PASS: src/matformer == upstream {COMMIT[:12]} + shipped patches")
    return True


def rebuild(checkout, force):
    if not force:
        for rel in UPSTREAM_FILES:
            path = VENDOR / rel
            if path.is_file() and sha(path.read_bytes()) != sha(expected_bytes(checkout, rel)):
                print("Refusing: existing files differ from the verified content; use --force.")
                return False
    staging = {}
    for rel in UPSTREAM_FILES:
        staging[rel] = expected_bytes(checkout, rel)
    for rel, data in staging.items():
        dest = VENDOR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    print("REBUILT src/matformer from upstream checkout + patches")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--rebuild", action="store_true")
    ap.add_argument("--upstream-checkout", type=Path)
    ap.add_argument("--upstream-url", default=OFFICIAL_URL)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.upstream_checkout:
        checkout = args.upstream_checkout.resolve()
        if not (checkout / ".git").is_dir():
            print("Not a git checkout:", checkout)
            return 1
        blob(checkout, "config.py")  # fail fast if commit is absent
    else:
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "clone", "--no-checkout", args.upstream_url, td],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            blob(Path(td), "config.py")
            ok = rebuild(Path(td), args.force) if args.rebuild else verify(Path(td))
            return 0 if ok else 1
    ok = rebuild(checkout, args.force) if args.rebuild else verify(checkout)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
