#!/usr/bin/env bash
# Create a separate, pinned environment. Never install into the calling interpreter.
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
profile=cpu
envdir=""
installer=auto
engines=0
python_bin=""
usage() {
    cat <<'EOF'
Usage: ./install.sh [--profile cpu|paper|cuda] [--venv DIR] [--python PATH]
                    [--installer auto|uv|pip] [--engines]
  cpu    full platform, tests and paper replay, CPU PyTorch (default)
  paper  offline analysis and figures, no PyTorch or docking executables
  cuda   full platform with PyTorch 2.8.0 for CUDA 12.8
  --engines  additionally fetch the two hash-checked Linux docking binaries
No study data are downloaded. No screen is started.
EOF
}
die() { printf '%s\n' "$*" >&2; exit 2; }
while (( $# )); do
    case "$1" in
        --profile) profile="${2:?provide a profile}"; shift 2 ;;
        --venv) envdir="${2:?provide a path}"; shift 2 ;;
        --python) python_bin="${2:?provide an interpreter}"; shift 2 ;;
        --installer) installer="${2:?provide an installer}"; shift 2 ;;
        --engines) engines=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "Unknown option $1" ;;
    esac
done
case "$profile" in
    cpu) default_env=.venv ;;
    cuda|paper) default_env=".venv-$profile" ;;
    *) die "Choose --profile cpu, paper or cuda" ;;
esac
if [[ "$profile" == "paper" && "$engines" == 1 ]]; then die "--engines requires cpu or cuda"; fi
[[ "$(uname -s):$(uname -m)" == Linux:x86_64 ]] || die "The tested locks target Linux x86-64. On Windows use WSL2."
if [[ "$installer" == auto ]]; then
    if command -v uv >/dev/null 2>&1; then installer=uv; else installer=pip; fi
fi
[[ "$installer" == uv || "$installer" == pip ]] || die "Choose auto, uv or pip"
if [[ "$installer" == uv ]]; then
    command -v uv >/dev/null || die "uv is missing. Install uv or use --installer pip."
fi
if [[ -z "$envdir" ]]; then envdir="$here/$default_env"; fi
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
marker="$envdir/.aldock-profile"
py="$envdir/bin/python"
if [[ -f "$marker" ]]; then
    [[ "$(cat "$marker")" == "$profile" && -x "$py" && -f "$envdir/pyvenv.cfg" ]] || die "Profile mismatch or incomplete environment. Choose a fresh --venv."
else
    if [[ -e "$envdir" || -L "$envdir" ]]; then
        [[ -d "$envdir" && ! -L "$envdir" && -z "$(ls -A -- "$envdir")" ]] || die "Refusing to modify an unrelated directory. Choose a new --venv."
    fi
    if [[ "$installer" == uv ]]; then
        uv venv --python "${python_bin:-3.10}" "$envdir"
    else
        if [[ -z "$python_bin" ]]; then
            if command -v python3.10 >/dev/null; then python_bin=python3.10; else python_bin=python3; fi
        fi
        "$python_bin" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,10) else "Install CPython 3.10 and its venv module, or use uv.")'
        "$python_bin" -m venv "$envdir"
    fi
    printf '%s\n' "$profile" > "$marker"
fi
"$py" -I -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix and sys.version_info[:2] == (3,10) else "Required: an isolated CPython 3.10 environment")'
if [[ "$installer" == uv ]]; then
    install=(uv pip install --python "$py")
    depcheck=(uv pip check --python "$py")
else
    "$py" -m ensurepip --upgrade >/dev/null
    "$py" -m pip install --quiet "pip==25.3"
    install=("$py" -m pip install)
    depcheck=("$py" -m pip check)
fi
if [[ "$profile" != paper ]]; then
    if [[ "$profile" == cpu ]]; then
        flavour=cpu
        sha=16d75fa4e96ea28a785dfd66083ca55eb1058b6d6c5413f01656ca965ee2077e
    else
        flavour=cu128
        sha=0c96999d15cf1f13dd7c913e0b21a9a355538e6cfc10861a17158320292f5954
    fi
    wheel="https://download-r2.pytorch.org/whl/$flavour/torch-2.8.0%2B$flavour-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=$sha"
    "${install[@]}" --no-deps "$wheel"
fi
"${install[@]}" -r "$here/constraints/$profile.txt"
if [[ "$profile" != paper ]]; then
    "${install[@]}" --no-build-isolation --no-deps --force-reinstall "$here"
    "$envdir/bin/aldock" --version
fi
"${depcheck[@]}"
"$py" -I -c 'import rdkit, pandas, matplotlib, sklearn, svgpath2mpl; print("Paper dependencies OK")'
if [[ "$engines" == 1 ]]; then "$py" "$here/scripts/fetch_engines.py" "$here/tools"; fi
printf 'ALDock %s environment ready. Activate with\n  source %q\n' "$profile" "$envdir/bin/activate"
