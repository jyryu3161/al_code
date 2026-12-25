# Installation and verification

[Home](../README.md) · [Study replay](reproduction.md) · [Another target](targets.md)

The supported locks target **CPython 3.10 on Linux x86-64**. Use a fresh checkout. On Windows run the Linux instructions inside a compatible WSL2 distribution. Python alone is sufficient for the analysis replay. Only actual screens need external executables.

## 1. Choose an installer

With [uv](https://docs.astral.sh/uv/), `install.sh` can provision Python 3.10. The tested installer is `uv==0.11.7`. To use standard pip, supply CPython 3.10 with its `venv` and `ensurepip` modules. Both paths read the same exact package versions. The pip bootstrap pins pip 25.3. Dependency resolution and downloads require internet access during setup.

```bash
git clone https://github.com/jyryu3161/al_code.git
cd al_code
./install.sh --help
./install.sh --profile cpu
source .venv/bin/activate
aldock --version
aldock demo runs/demo-cpu
```

Use one profile per directory. Deactivate the current environment before switching. Running the same installer command again reinstalls the checked-out package in its managed environment. An existing unrelated directory or a different profile is rejected. Use a fresh directory for an independent reproduction.

| Profile | Default directory | Contents |
| --- | --- | --- |
| `paper` | `.venv-paper` | [Analysis packages](../constraints/paper.txt), figure generation and independent acquisition replay. No `aldock` CLI |
| `cpu` | `.venv` | [Platform and tests](../constraints/cpu.txt), CPU PyTorch 2.8.0, Chemprop 1.6.1, Meeko, RDKit and the paper dependencies |
| `cuda` | `.venv-cuda` | [Full platform](../constraints/cuda.txt) with PyTorch 2.8.0 for CUDA 12.8 and NVIDIA runtime libraries |

```bash
# Example with an explicit interpreter and custom directory
./install.sh --profile paper --installer pip --python python3.10 --venv .venv-local-paper
ALDOCK_PYTHON="$PWD/.venv-local-paper/bin/python" ./reproduce.sh --help
```

Each platform profile fetches the exact CPU or CUDA PyTorch wheel by URL and SHA-256 in [install.sh](../install.sh), then installs the dependency lock. The CPU environment also includes the NCCL package required by the Linux XGBoost dependency. The paper profile avoids these large downloads. Dependency checks run after installation. Use `uv pip freeze --python .venv/bin/python` or `python -m pip freeze` with a pip-installed environment to record the local package list.

## 2. Install external programs for a screen

For a new system, use a recent Linux distribution with glibc 2.35 or newer, a compatible C++ runtime, and a compatible NVIDIA driver for GPU use. The GNINA Linux asset links cuDNN 9 and CUDA 12 runtime libraries even when using `--no_gpu`. The CUDA profile also supports CPU training and CPU GNINA on hosts with the required libraries. A CPU-only PyTorch installation by itself does not provide those GNINA dependencies.

```bash
./install.sh --profile cuda --engines
source .venv-cuda/bin/activate
python scripts/fetch_engines.py --verify-only
tools/vina --version
tools/gnina-launch --version
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())'
```

The optional flag downloads about 2.06 GB of executables from the upstream releases. The installer checks each size and SHA-256 before installing. It preserves existing files and refuses mismatches. The projects retain their own licenses.

| Release | Asset | SHA-256 |
| --- | --- | --- |
| [AutoDock Vina 1.2.7](https://github.com/forlilab/AutoDock-Vina/releases/tag/v1.2.7) | `vina_1.2.7_linux_x86_64` | `f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644` |
| [GNINA 1.3.3](https://github.com/gnina/gnina/releases/tag/v1.3.3) | `gnina.cuda12.8.static` | `3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172` |

If external downloads are blocked, put approved copies of the assets in a local directory under the names `vina` and `gnina`. Run `python scripts/fetch_engines.py tools --source-dir /path/to/copies`. This also installs `tools/gnina-launch`. The launcher resolves NVIDIA libraries from the active Python environment and exposes them only to the GNINA process. It does not modify the system linker or install a driver.

On an older managed host, use a compatible container or an administrator-provided isolated runtime. If this runtime supplies a matched loader, C library and C++ runtime, `ALDOCK_GLIBC_DIR` may point to the directory holding `ld-linux-x86-64.so.2` and the libraries. Keep the host's system libraries intact. For a custom GNINA build, point `engines.gnina` at the executable or wrapper, set `gnina_binary` to its actual binary, and record the new digest in a new protocol.

## Test the actual executables

This optional integration check uses an artificial seven-atom site, 36 generated library entries and relaxed thresholds. The 20 requests exercise sampling, scoring, restart, two small committees, ranking and a three-cluster lock. Scores on this fixture have no biological interpretation. By default both stages use the CPU. Pass `--gpu` to the generator to use the first visible GPU for GNINA.

```bash
python scripts/synthetic_study.py runs/test-site
cfg=runs/test-site/screen.yml
aldock screen "$cfg" check
aldock screen "$cfg" run --through 0
aldock screen "$cfg" run
aldock screen "$cfg" audit --deep
aldock screen "$cfg" report
```

A successful audit has `finished=true` and `closed_through=2`. The report contains three assignments and two priorities. The generator refuses to overwrite an existing directory.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Python version or wheel mismatch | Check `uname -m`, `python --version` and the interpreter selected by `--python`. Use an empty `--venv`. |
| GNINA cannot start | Check `tools/gnina-launch --version` in the activated environment. Confirm glibc, NVIDIA libraries and file permissions. |
| GPU unavailable | Check visible device count before starting. `cnn_device: 0` means the first *visible* GPU. Use `cnn_device: null` and `device: cpu` for the CPU path. |
| Different PNG hashes | Install Liberation Sans, restart the Python process with a fresh Matplotlib cache, then check the graphics libraries. Other fonts may change pixels. |
| CUDA memory or CPU oversubscription | Begin with a pilot. Reduce `workers` or `graph_jobs`. Changing `graph_batch_size` or `cnn_chunk` requires a new workspace. |
| Interrupted installation | Re-run the same command. A failed download leaves verified cached packages available. If a directory lacks the profile marker, use a fresh path. |
