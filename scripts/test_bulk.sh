#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="$repo/src"
export PYTHONDONTWRITEBYTECODE=1
exec "${MATFORMER_PYTHON:-python}" -m mp_bulk_portable.evaluate "$@"
