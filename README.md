# ALDock

[![Reproducibility](https://github.com/jyryu3161/al_code/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jyryu3161/al_code/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/code-MIT-276749)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/tested%20Python-3.10-386b97)](docs/installation.md)

**Pool-based active learning for molecular docking.** ALDock learns from completed queries, scores the remaining library with a committee of Chemprop directed message passing networks and selects the next batch. AutoDock Vina generates poses. GNINA scores each pose at fixed coordinates. A template check controls which observations enter training and nomination.

[한국어](README.ko.md) · [Install](docs/installation.md) · [Reproduce the study](docs/reproduction.md) · [Screen another target](docs/targets.md) · [Methods](docs/methods.md) · [Output files](docs/files.md)

| Goal | Start here | Resources |
| --- | --- | --- |
| Test the platform | `aldock demo runs/demo-cpu` | CPU and synthetic scores |
| Reproduce the paper | `./reproduce.sh` | CPU and [companion archives](docs/reproduction.md) |
| Screen a new target | `aldock init my-screen --target TARGET_X` | Own inputs and docking programs |
| Inspect the two-target design | `aldock screen configs/primary.yml plan` | No study inputs or engines |

## Quick start

Use a Linux x86-64 shell with [uv](https://docs.astral.sh/uv/) or CPython 3.10 and its `venv` module. The installer creates an isolated environment and leaves the study data to the researcher.

```bash
git clone https://github.com/jyryu3161/al_code.git
cd al_code
./install.sh --profile cpu
source .venv/bin/activate
aldock demo runs/demo-cpu
aldock screen configs/primary.yml plan
```

The demo fits five networks on synthetic scores. It checks two acquisition rounds and writes 12 distinct selections. Run `./scripts/ci.sh` for the offline test suite, including a complete synthetic screen with simulated external programs. A [small integration example](docs/installation.md#test-the-actual-executables) also exercises both real binaries on an artificial site.

## Reproduce STK33 and MAP2K4

Place the companion `ALDock-data-v1.zip` in `downloads/`. The [data dictionary](paper/DATA_DICTIONARY.md) lists the contents and the [manifest](paper/SHA256SUMS) identifies the exact archives. The dataset is prepared for Zenodo. A public DOI is pending.

```bash
./install.sh --profile paper
./reproduce.sh --out runs/paper
```

The analysis checks **131,072 requests and 366,947 poses**, reconstructs the nominations and priority list, and regenerates seven tables and four figures. The paper profile requires no GPU, docking software, model training or supplier catalogue. To replay all 30 acquisition decisions from 117,113,340 pool predictions and refit both embeddings, add the second archive.

```bash
./reproduce.sh --pools downloads/ALDock-pools-v1.zip --refit-umap --out runs/full-replay
```

Read `verification.json` in the chosen output directory. The [offline Docker workflow](docs/reproduction.md#replay-in-a-container) performs the same analysis. A third archive, `ALDock-models-v1.zip`, supports [CPU verification of all 150 networks](docs/reproduction.md#3-check-the-portable-models) against synthetic probes and the available acquired structures. A fresh screen from the original licensed inputs is a separate procedure.

| Target | Requests | Scored | Eligible for ranking | Cluster representatives | First priority |
| --- | ---: | ---: | ---: | ---: | ---: |
| STK33 | 65,536 | 60,743 | 17,438 | 30 | 10 |
| MAP2K4 | 65,536 | 62,039 | 10,622 | 30 | 10 |

Each target contributes its own ranked list. ALDock clusters the first 1,000 eligible products including boundary ties, chooses the member with the highest **GNINA CNNaffinity** across poses in each cluster, then orders the 30 representatives by that same score. Supplier ID breaks ties. The first ten retain their original cluster and assay IDs. The 60 assignments correspond to 59 products. The 20 first-priority products are distinct.

**Interpretation.** These are computational nominations. Diversity selection can trade some predicted affinity for broader chemical coverage. The [selection analysis](docs/methods.md#purchase-priority-and-hit-rate) quantifies the overlap with the score-only list. Experimental hit rates remain unknown.

## Run a new screen

```bash
aldock init my-screen --target TARGET_X
aldock screen my-screen/screen.yml plan
```

Edit the generated YAML, supply a library CSV, rigid receptor PDBQT and a single 3D reference SDF in the receptor frame. The default pilot requests 320 compounds. Run `check --inputs-only` before installing the external programs. Follow the [target guide](docs/targets.md) for the full preflight, execution, restart and reporting commands.

```mermaid
flowchart LR
  A[Library and reference] --> B[Initial sample]
  B --> C[Vina poses]
  C --> D[GNINA scores and template checks]
  D --> E[Fit committee]
  E --> F[Rank unseen pool]
  F -->|Next batch| C
  D -->|At endpoint| G[Rank eligible products]
  G --> H[Cluster representatives]
  H --> I[Purchase priorities]
```

The [pilot YAML](configs/target.yml) and [two-target protocol](configs/primary.yml) use the same [validated schema](configs/screen.schema.json). Configure acquisition budgets, exploration weights, model architecture, validation, reference and contact thresholds, docking parameters, clustering, seeds and compute resources. Immutable records guard against changes across restarts.

## Repository guide

| Location | Purpose |
| --- | --- |
| [src/aldock/study](src/aldock/study) | Production screening, scoring, D-MPNN models, selection, audits and assay locks |
| [paper](paper) | Independent CPU analysis, selection checks, publication tables and plots |
| [scripts](scripts) | External binary installation, synthetic inputs, record checks and deposit exporters |
| [Advanced execution](docs/advanced.md) | Original JSON interface, queue sharding, reference preparation and assay reconciliation |
| [Optional diagnostics](docs/comparisons.md) | Separate benchmark, finite-cohort and comparison designs |
| [Tests](tests) · [Contributing](CONTRIBUTING.md) | Validation of the ranking, training, restart and integrity contracts |

## Citation and licensing

Cite [this software version](CITATION.cff) and identify the exact data release you use. See [methods and upstream references](docs/methods.md) and [changes since the archived study code](CHANGELOG.md). The [MIT license](LICENSE) covers the original code. The plotting helper has a [separate MIT notice](paper/LICENSE_ng_plot_kit.txt). External software, models and database records remain subject to their respective terms. This repository contains no commercial catalogue, private receptor files, campaign weights or measured assay data.
