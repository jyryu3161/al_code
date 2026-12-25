#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
py="${ALDOCK_PYTHON:-}"
if [[ -z "$py" ]]; then
    for v in "${VIRTUAL_ENV:-}" "$root/.venv-paper" "$root/.venv" "$root/.venv-cuda"; do
        if [[ -f "$v/.aldock-profile" && -x "$v/bin/python" ]]; then py="$v/bin/python"; break; fi
    done
fi
if [[ -z "$py" ]]; then echo 'Run ./install.sh --profile paper first or set ALDOCK_PYTHON.' >&2; exit 2; fi
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg
exec "$py" -B "$root/paper/reproduce.py" "$@"
