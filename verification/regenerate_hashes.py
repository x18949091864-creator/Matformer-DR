"""Regenerate release integrity files for the V3.1 tree (release tooling).

Conventions (same as V2):
  * manifests/SOURCE_HASHES.json — SHA256 of every file in the repository
    except itself and SHA256SUMS, keyed by POSIX relative path, sorted.
  * SHA256SUMS — '<sha256>  <posix path>' lines for every file except
    SHA256SUMS itself, sorted by path.

The publication gate (publication.interface.verified_release) checks every
path listed in manifests/SOURCE_HASHES.json, so this script MUST be re-run
after any file change in a release tree.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

EXCLUDED_FROM_MANIFEST = {"manifests/SOURCE_HASHES.json", "SHA256SUMS"}
EXCLUDED_FROM_SUMS = {"SHA256SUMS"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    files = {}
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
        for name in names:
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            files[rel] = sha(p)

    manifest = {k: v for k, v in sorted(files.items()) if k not in EXCLUDED_FROM_MANIFEST}
    with (root / "manifests" / "SOURCE_HASHES.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    # The manifest file itself changed above; recompute its digest before
    # writing the sums so the listed value matches the shipped file.
    files["manifests/SOURCE_HASHES.json"] = sha(root / "manifests" / "SOURCE_HASHES.json")

    with (root / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as f:
        for k in sorted(k for k in files if k not in EXCLUDED_FROM_SUMS):
            f.write(f"{files[k]}  {k}\n")

    print(f"SOURCE_HASHES.json: {len(manifest)} entries; SHA256SUMS: {len(files) - 1} lines")


if __name__ == "__main__":
    main()
