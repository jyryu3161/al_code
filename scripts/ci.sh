#!/usr/bin/env bash
# Local counterpart of the CPU workflow. Run in a freshly installed ALDock venv.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH
for script in install.sh reproduce.sh scripts/ci.sh scripts/gnina-launch; do bash -n "$script"; done
ruff check src tests scripts paper
ruff format --check src tests scripts paper
aldock --version
aldock screen configs/primary.yml plan
aldock screen configs/target.yml plan
python -m pytest -q -m 'not live' --cov=aldock --cov-report=term
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
aldock init "$tmp/new" --target TEST
aldock screen "$tmp/new/screen.yml" plan
aldock demo "$tmp/demo"
