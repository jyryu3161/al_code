# Environment locks

[install.sh](../install.sh) targets Linux x86-64 and CPython 3.10. `paper.txt`, `cpu.txt` and `cuda.txt` are resolved package versions. `paper.in` records the direct analysis requirements. The full environments use the dependencies in `pyproject.toml` with extras `dock,graph,research,test` and include the paper environment. The two PyTorch distributions are installed with the hashes embedded in the installer. The remaining package versions are pinned by version, without wheel hashes. `build.txt` pins the wheel build tools.

Changes to any release lock should be tested in a new environment. Record the package list, installer version, architecture and observed numerical differences. The source snapshots `analysis.txt` and `cpu-tested.txt` are retained from 0.1.3. They are not used by the 0.2.0 installer.
