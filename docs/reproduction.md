# Reproduce the STK33 and MAP2K4 study

[Home](../README.md) · [Installation](installation.md) · [Data dictionary](../paper/DATA_DICTIONARY.md) · [Protocol](../configs/primary.yml) · [Methods](methods.md)

The versioned Python source, shell entry points and validated scientific configuration live in this repository. The companion archives are prepared for deposit. A public Zenodo record is pending. Obtain the files from the study authors until a persistent identifier is assigned. No credentials or private data are embedded in this repository.

## Choose the question

| Question | Inputs | Check |
| --- | --- | --- |
| Do the paper results follow from the recorded scores? | `ALDock-data-v1.zip`, about 39 MiB | Request and pose ledgers, nomination order, seven tables, four figures |
| Did the committee select the right molecules from each unseen pool? | Add `ALDock-pools-v1.zip`, about 2 GiB | Recompute every ordering and all 122,880 acquired positions |
| Can the portable weights be checked without the full catalogue? | Add `ALDock-models-v1.zip`, about 190 MiB, to the analysis ZIP | Validate 150 networks, 9,805 acquired-compound predictions and 600 synthetic probes |
| Do the saved models reproduce all acquired-compound predictions? | Authorized run archives and assignment lock | Reconstruct training membership and validation, load model weights on CPU, compare predictions and rebuild the final lock |
| Can the campaign be repeated from the original inputs? | Licensed catalogue, matched reference files, initial panel, Vina, GNINA and training hardware | Start a new two-target campaign in a separate workspace |

The first three options require no supplier access or new docking. The fourth option uses restricted study artifacts for an additional audit without retraining. A fresh campaign carries the entire sampling and training cost. The study tree was archived as [0.1.3](https://github.com/jyryu3161/al_code/commit/c51b358f25747bc4fd22d10f6cf3a21e78257dc1). Version 0.2.0 adds the portable interface and record checks. It preserves the recorded plan, including the endpoint amendment.

## 1. Rebuild the paper on a CPU

Use the [installation requirements](installation.md) and work from the checkout root. Copy the original archives, without extracting or renaming them, into `downloads/`. The [committed SHA-256 list](../paper/SHA256SUMS) pins the archives. The script also checks every internal file and never imports code from an archive.

```bash
./install.sh --profile paper
./reproduce.sh --data downloads/ALDock-data-v1.zip --out runs/paper
(cd runs/paper && sha256sum -c SHA256SUMS)
```

The script recomputes per-target counts, round and phase summaries, failure categories, similarity, projection, nomination and size-stratified results. It uses the recorded 50-dimensional coordinates for independent k-means verification, checks cluster winners against the ranking ledger and confirms the selected SDF identities. The rebuilt tables are checked byte for byte. Supply a fresh or empty output folder for each invocation.

| Output | Meaning |
| --- | --- |
| `verification.json` | Pass status, environment, source hashes, selected counts, table matches and PNG comparisons |
| `analysis/` | Nine regenerated summaries and the alternative selection diagnostics |
| `assignments.csv` and `priority.csv` | 60 assigned rows and 20 first-priority rows with original target and assay IDs |
| `tables/` | Table 1 and Tables S1–S6 in the language of the manuscript |
| `figures/` | Figures 1–4, each as PDF, SVG and PNG |
| `SHA256SUMS` | Checksums for this result directory |

The expected counts are 131,072 requests, 122,782 scored requests, 366,947 poses, 2,000 clustered products across the two lists, 59 distinct nominated products and 20 distinct purchase priorities. See the [reference run](../paper/reference.json). `--no-figures` skips rendering. `--strict-figures` requires all four PNG hashes to match. The reference host used Liberation Sans. PDF and SVG creation metadata can differ across runs.

### Replay in a container

The [Dockerfile](../Dockerfile) builds an analysis-only image from a pinned Linux amd64 Python base. Its build context excludes study data, credentials and run folders. Build with network access and run offline. The following command mounts the files read-only and writes results as the calling user.

```bash
docker build --platform linux/amd64 -t aldock-replay:0.2.0 .
mkdir -p runs/container
docker run --rm --network none --read-only --tmpfs /tmp:rw,exec,nosuid,size=2g \
  --user "$(id -u):$(id -g)" \
  --mount type=bind,src="$PWD/downloads",dst=/data,readonly \
  --mount type=bind,src="$PWD/runs/container",dst=/out \
  aldock-replay:0.2.0 --data /data/ALDock-data-v1.zip \
  --pools /data/ALDock-pools-v1.zip --refit-umap --strict-figures --out /out/full
```

For the small replay omit `--pools /data/ALDock-pools-v1.zip` and `--refit-umap`. The reference host used CPython 3.10.12. The container used 3.10.22. Both reproduced the ordered 60 assignments, tables, coordinates and four PNG hashes. The base image is pinned. Debian packages come from distribution repositories at build time.

## 2. Recheck acquisition and structural selection

```bash
(cd downloads && sha256sum -c ../paper/SHA256SUMS)
./reproduce.sh --data downloads/ALDock-data-v1.zip \
  --pools downloads/ALDock-pools-v1.zip --refit-umap --strict-figures \
  --out runs/complete-replay
```

- `--pools` verifies 117,113,340 eligible pool rows across 30 acquisitions. The archive stores the five pre-docking predictions per row and integer positions, including the tie-break order. It omits the full product ID and structure list. Each round recomputes the remaining pool, mean, population standard deviation, normalization limits, exploration weight, cutoff, selected order and all five predictions for each selected molecule. Review `acquisition_audit.csv`.
- `--refit-umap` regenerates Morgan fingerprints and both 50-dimensional embeddings from the ranked structures. The report records coordinate equality, cluster-label equality and overlap of the representatives. A differing ordered representative set stops replay. Numerical differences in coordinates are reported separately.
- Clustering is fit once per target in the selection procedure. Refit checks and alternative ten-cluster sensitivity analyses do not alter the purchase tier.

## 3. Check the portable models

The optional model archive stores one numeric NPZ file per committee member plus a JSON index of seeds, split positions, training-order digests, scalers, epochs and validation errors. The archive contains no catalogue, product IDs, molecular structures, pickled network objects or executable code. These models estimate the computational endpoint in the original campaigns. A new target requires its own training.

```bash
./install.sh --profile cpu
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python paper/check_models.py --data downloads/ALDock-data-v1.zip \
  --models downloads/ALDock-models-v1.zip --out runs/model-audit.json
```

The verifier checks the [model archive digest](../paper/models.sha256) and each internal entry. It reconstructs the training row order and validation split before each acquisition, checks fit-only standardization and loads only finite float32 arrays into the expected native model tensors. The 2,000 clustered structures include 39 initial requests for which there is no preceding committee. This leaves 1,961 acquired products with five stored predictions each. Four synthetic probes exercise every network, including those from cycles without a clustered product. These are numerical consistency checks on an adaptively selected subset. They do not measure prospective hit rate or generalization.

## 4. Optional audit of saved study records

Only use trusted archives whose redistribution and access conditions permit this analysis. These archives are maintained separately from the two analysis ZIPs. Verify their external checksums. Extract the two per-target run archives and `ALDock-inputs-and-lock-v1.zip` into a fresh `records/` directory without flattening paths. Check each internal `*.SHA256SUMS` from that directory.

```bash
./install.sh --profile cpu
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python scripts/audit_records.py records/runs --config configs/primary.yml \
  --sample 4096 --out runs/record-audit
```

The audit reconstructs the history available before each round, compares training tables with prior accepted rows, regenerates the validation split, checks fit-only scaling and restores each of 150 checkpoints using `weights_only=True`. With `--sample 4096` it checks all five model outputs for every acquired product, a total of 614,400 values. The CPU check allows absolute deviations up to `1e-4` with zero relative tolerance. The [recorded full audit](../paper/record-audit.json) found a maximum absolute error of 9.54 × 10⁻⁷. The default is a faster sample of 16 acquisitions per network. The audit also verifies the best mode for each successful request and regenerates 16 joint nomination files, including the poses and ordered assignments.

To inspect only the first-priority tier from an existing complete lock, use the following command.

```bash
aldock prioritize records/runs/frozen_MAP2K4_STK33 runs/priority-10 --per-target 10
```

## 5. Optional new campaign from original inputs

Prepare the [exact inputs](advanced.md#2-prepare-matched-structures) and verify [the binaries and hardware](installation.md). The licensing and coordinate requirements are material. In particular, the MAP2K4 model frame cannot be recovered from the ligand graph. Keep all original byte streams, including supplier row order. The original catalogue and unabridged product-indexed predictions are excluded from the analysis deposit.

```bash
./install.sh --profile cuda --engines
source .venv-cuda/bin/activate
cfg=configs/primary.yml
aldock screen "$cfg" plan
aldock screen "$cfg" check
```

Review the plan before proceeding. The original request budget is 65,536 per target. Initialization is followed by 15 acquisitions on a 20-step exploration schedule. Each step requests 4,096 products and admits up to 2,048 new training labels after initialization. Set `workers` and `graph_jobs` to local capacity. Allocate scratch space for the full graph cache, per-request pose files and 30 full prediction tables. Preserve the workspace across interruptions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
aldock screen "$cfg" prepare
aldock screen "$cfg" run --through 0
aldock screen "$cfg" run
aldock screen "$cfg" audit --deep
```

The [new-target guide](targets.md) explains each stage. A new campaign is sensitive to hardware, floating-point reductions, engine builds, library ordering and contact geometry. Small differences near a cutoff can propagate to future rounds. Exact recovery of the reported analysis is tested from the frozen observations. No claim of bitwise equality across independent GPU training and docking runs is made.

## Deposit maintainers

[export_paper.py](../scripts/export_paper.py) builds the analysis archive from the checksummed manuscript data package. [export_pools.py](../scripts/export_pools.py) reads verified source prediction tables and exports the restricted-field pool matrices. [export_models.py](../scripts/export_models.py) creates the numeric committee archive from verified local checkpoints. Use each script's `--help` to see its required paths. Keep the original manifests and version a new data release if archive contents change. A source-code archive alone cannot substitute for a data deposit.
