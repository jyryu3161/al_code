# ALDock

ALDock selects molecules for docking, trains an ensemble of **five Chemprop D-MPNNs** on completed queries, and scores the entire remaining library before selecting the next batch. AutoDock Vina generates poses. GNINA evaluates each pose at fixed coordinates. The molecular label is the **maximum CNNaffinity**, with larger values preferred.

[한국어 안내](README.ko.md) · [Study instructions](docs/reproduction.md) · [Methods](docs/methods.md) · [Comparisons](docs/comparisons.md) · [Audit trail](docs/files.md)

## Try the D-MPNN on CPU

The demonstration creates 80 synthetic structures and artificial response values. It needs no commercial catalogue, receptor, or docking software. Its output is for software testing only. The tested environment uses Python 3.10 on Linux x86-64.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints/analysis.txt '.[graph,research,dock,test]'
aldock demo runs/demonstration
python -m pytest -q -m 'not live'
```

For a GPU installation select a matching [PyTorch build](https://pytorch.org/get-started/locally/) before installing the project. The full study additionally uses [AutoDock Vina 1.2.7](https://github.com/ccsb-scripps/AutoDock-Vina/releases/tag/v1.2.7) and [GNINA 1.3.3](https://github.com/gnina/gnina/releases/tag/v1.3.3). The example study configuration expects CUDA.

## Run a screen

The principal command is `aldock study`. It uses the study configuration in [examples/study](examples/study) and the native Chemprop 1.6.1 directed-message-passing network. The library, receptor files, reference molecules and external executables are supplied by the researcher. [Prepare the inputs and build the graph cache](docs/reproduction.md) before running these commands.

```bash
aldock study examples/study/study.json start
aldock study examples/study/study.json run --workers 16
aldock audit-study examples/study/study.json --deep
```

Both target examples start with 4,096 requests. Each of 15 acquisition rounds requests 4,096 additional molecules and accepts up to 2,048 new training labels. Each target has 65,536 requests, or **131,072 requests** across the two targets. The example sets `stop_after` to 15 and retains the original weight schedule. Exploration starts at 0.8 and decreases by about 0.0316 per round. Failed docking attempts consume budget. Completed jobs can be resumed. A complete run retains all requested IDs, pose files, per-pose scores, validation decisions, model states and per-compound predictions.

After all rounds, rank template-passing supplier molecules within each target. Use **maximum GNINA CNNaffinity alone** to order the molecules. Cluster the first 1,000 including boundary ties. Choose the highest-scoring member of each cluster, breaking ties by supplier ID, for 30 experimental assignments per target. Retain the average of Vina and GNINA ranks only as a comparison. Past screening and assay outcomes never enter eligibility or selection.

## Components

| Command | Use |
| --- | --- |
| `aldock catalogue` | Validate supplier structures, merge connectivity duplicates in file order and compute reference similarities |
| `aldock graphs` | Cache native Chemprop features and compare each restored tensor with its source |
| `aldock study` | Run docking, rescoring, template assessment, ensemble prediction and nomination |
| `aldock audit-study` | Reconstruct rankings and check queue and score integrity |
| `aldock cohort`, `benchmark`, `evaluate` | Compare D-MPNN, MC dropout MLP, random forest, XGBoost and ridge on shared folds |
| `aldock contrasts`, `share-initial`, `outcomes` | Configure matched prospective arms, share verified initial observations and analyze completed runs |
| `aldock assays` | Verify the assignment lock, prepare blank forms and validate returned measurements |
| `aldock ablate` | Compare three policies, uniform random selection and heavy-atom count on a fixed cohort |
| `aldock replay` | Use a fully labelled finite pool to isolate policy effects |

The YAML examples for `aldock run`, `check` and `verify` exercise the separate fingerprint baselines. The experiment configuration is JSON. The `rank` helper orders a separate eligible pose table by maximum CNNaffinity and exports diagnostic ranks. Study nominations require completed rounds.

## Scientific scope

CNNaffinity is a computed ranking signal. It cannot establish experimental binding or biological activity. Reference-guided selection depends on the reference geometry and hydrogen-bond definition. A fitted common-substructure RMSD measures similarity after rigid alignment. An additional unaligned RMSD records agreement in the receptor frame.

The choice of combining Vina pose sampling with GNINA scoring follows a [virtual-screening benchmark](https://doi.org/10.1021/acs.jcim.5c00380) and the [authors' pose ranking code](https://github.com/lan-codes/Benchmark_VS/blob/8d3b1581ead68c4d4d8cf4aa495f1304fc72bdab/utils/analysis_utils.py#L47-L71). The active-learning design, target structures and search settings here have their own validation requirements. See [Methods](docs/methods.md) for the scope of this comparison.

## Availability

The [MIT licence](LICENSE) covers original project code. Each external program, model and database retains its own terms. The repository excludes commercial catalogues, private target files, machine-specific wrappers, trained weights and experimental results. See [Reproduction](docs/reproduction.md) for file formats and source identifiers.
