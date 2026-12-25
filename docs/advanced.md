# Advanced execution with the archived JSON interface

[Main reproduction guide](reproduction.md) · [Methods](methods.md) · [Files](files.md)

Use [the YAML interface](targets.md) for a new project. This page preserves the low-level commands for existing JSON studies and sharded queues. These commands use their own catalogue and output paths. Do not mix interfaces within a workspace.

## 1. Install the platform

Follow [the installation guide](installation.md). Run from the repository root with the platform environment activated. Check the paths in `examples/study/study.json` before using this page. For a loader, use `"gnina": "../../tools/gnina-launch"` and `"gnina_binary": "../../tools/gnina"`. Each path resolves relative to its configuration file. Record the binary and wrapper hashes. Set `CUDA_VISIBLE_DEVICES` on the host before starting.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

## 2. Prepare matched structures

| Required input under `inputs/` | Contents |
| --- | --- |
| `Enamine_screening_collection_202512.csv` | Licensed export. UTF-8 CSV with exactly `Catalog ID,smiles` in this order and unique supplier IDs |
| `reference_STK33.sdf` | One 3D molecule, ligand A1AAY of [PDB 8VF6](https://www.rcsb.org/structure/8VF6), chain A |
| `reference_MAP2K4.sdf` | One 3D molecule in the provided model frame, graph [CHEMBL4790247](https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL4790247) |
| `receptor_STK33.pdbqt`, `receptor_MAP2K4.pdbqt` | Prepared rigid receptor for each matching reference, with polar hydrogens and without the reference ligand |
| `STK33_ref.csv` | Optional initialization panel used by the discovery configuration. The same two-column CSV schema applies |

The catalogue digest for the specified export is `2ed62389ee5daf79ee98614b900dac4e085af524c97c4cde02e8c84bd2c06e82`. File order determines the representative for a repeated key. Other exports or coordinates yield different runs. The input files require access from their owners. The source repository contains no commercial catalogue or private structural models.

Use authenticated chemical graphs when ligand PDB records omit bond multiplicity. Given the extracted ligand files, these commands write a 3D SDF plus an identity record. They preserve heavy-atom positions.

```bash
aldock reference inputs/STK33_ligand.pdb \
  'CN(C)[C@@H]1CCN(C1)C(=O)c2ccc3[nH]nc(C#Cc4ccccc4c5ccccc5)c3c2' \
  inputs/reference_STK33.sdf --name '8VF6 ligand'
aldock reference inputs/MAP2K4_ligand.pdb \
  'CCCS(=O)(=O)Nc1ccc(F)c(C(=O)c2n[nH]c3ncc(-c4ccc(S(=O)(=O)NC(C)=O)cc4)cc23)c1F' \
  inputs/reference_MAP2K4.sdf --name CHEMBL4790247 --sanitize-input
```

Use the prepared receptors for an exact rerun. In the STK33 input, missing side-chain heavy atoms were restored and the unresolved segment was left unmodeled. The MAP2K4 receptor and ligand coordinates came from a predicted complex. A public chemical graph alone cannot reconstruct this coordinate frame. Check alignment and steric contacts before interpreting fitted RMSD. Test template redocking independently and report the spread across seeds.

For a software-only engine test, follow the [artificial site example](installation.md#test-the-actual-executables).

## 3. Build the population and native graph cache

```bash
aldock catalogue inputs/Enamine_screening_collection_202512.csv runs/catalogue \
  --reference STK33 inputs/reference_STK33.sdf \
  --reference MAP2K4 inputs/reference_MAP2K4.sdf --jobs 8
aldock graphs runs/catalogue --jobs 8 --batch-size 512
cfg=examples/study/study.json
aldock study "$cfg" start
aldock audit-study "$cfg" --deep
```

Read `catalogue.json` under each target and `initial.json` in each output directory. Compare to [the population accounting](methods.md). All primary and comparative runs can share immutable structure features and graphs. They keep separate model states and observed data.

## 4. Execute or resume

The example executes initialization and rounds 1–15. The study file sets `stop_after` to 15. Both target plans retain `cycles: 20` so that the exploration weight follows the original schedule. Set `--workers` to the number of concurrent one-thread Vina jobs the host supports.

```bash
cfg=examples/study/study.json
aldock study "$cfg" run --workers 16
aldock audit-study "$cfg" --deep > runs/discovery_audit.json
```

For a staged execution, the following is equivalent in scientific inputs. The initial queue already exists after `start`.

```bash
cfg=examples/study/study.json
aldock study "$cfg" dock --cycle 0 --workers 16
aldock study "$cfg" score --cycle 0
aldock study "$cfg" check --cycle 0
aldock study "$cfg" run --cycle 1 --through 1 --workers 16
aldock audit-study "$cfg" --deep
aldock study "$cfg" run --cycle 2 --workers 16
```

* The optional study key `stop_after` fixes the last round for execution, auditing and nominations. ALDock records it in `observation_window.json`. Omitting the key uses the entire plan. The command-line option `--through` can pause an individual run earlier. It cannot extend a fixed endpoint. A resumed study uses the same settings.
* A single `score --cycle N --partial` process may score completed immutable blocks while Vina is still running. It leaves the round open. Run full `score` and `check` after every docking job has returned.
* `select --cycle N` requires complete observations through N−1. It trains and ranks the entire remaining eligible pool. Use `dock`, `score` and `check` on N in that order. `run --cycle N` resumes at the start of N, validating completed work.
* Use one writer per stage per run. `--names STK33` and `--names MAP2K4` can isolate runs. After both finish, use `aldock study "$cfg" finalize` **without** a names filter to produce the joint assignment lock.
* A hash mismatch signals changed inputs or damaged output. Preserve the original artifacts for diagnosis. Rebuild altered scientific settings in a new directory. Never edit a queue to fill a failed request.
* The [optional comparison designs](comparisons.md) use separate training data. They are outside the two-target reproduction workflow.

## 5. Reconcile experimental returns

```bash
locked=runs/discovery/frozen_MAP2K4_STK33
aldock assays "$locked" runs/forms
aldock assays "$locked" runs/assays --screen inputs/returned_screen.csv
aldock assays "$locked" runs/assays \
  --response inputs/returned_response.csv --kd inputs/returned_kd.csv
```

The first command writes empty forms only after verifying the combined list. By default the screen return must cover all 60 assignments. Add `--priority-per-target 10` to each command to scope the forms and return checks to 20 assignments. Keep each scope in a separate directory. The latter commands require real, traceable measurements. Keep original report IDs, units, dose levels and censored values. See the [data dictionary](files.md). The software sends no orders and performs no external upload.


## Distributing the Vina queue

A coordinator prepares the complete queue with `start` (initial round) or `select --cycle N` (subsequent rounds). With a shared POSIX filesystem that supports file locks, each worker node can then process a disjoint partition. All workers must use the same input files, program builds, environment and output directory.

```bash
# Example for cycle 1, one command per worker node.
aldock study "$cfg" dock --cycle 1 --shard 0 3 --workers 16
aldock study "$cfg" dock --cycle 1 --shard 1 3 --workers 16
aldock study "$cfg" dock --cycle 1 --shard 2 3 --workers 16
# On one coordinator after all partitions have closed.
aldock study "$cfg" score --cycle 1
aldock study "$cfg" check --cycle 1
```

For `--shard i k`, positions `i, i+k, i+2k, ...` of each original queue belong to one partition. Both numbers are integers with `0 <= i < k`. A restart checks hashes of completed poses before doing any additional work. Existing records do not shift the indices. Use each partition once and keep the same partition count until those workers exit. Do not run the unpartitioned `dock` or `run` action against that round concurrently.

Partitioning leaves the design, seed, acquisition budget, ligand ordering, rescoring packets and final rankings unchanged. Only the coordinator runs GNINA, checks the full ledger and selects the next batch. An unfinished partition prevents that round from contributing labels to training. Record separate wall times for distributed runs.
