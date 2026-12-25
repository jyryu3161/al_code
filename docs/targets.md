# Screen another target

[Installation](installation.md) · [Example YAML](../configs/target.yml) · [Schema](../configs/screen.schema.json) · [Methods](methods.md) · [Files](files.md)

ALDock assumes a template-guided small-molecule screen. Supply a plausible 3D reference in the receptor frame with at least one directional hydrogen bond. The methods depend on that reference. Inspect the binding site, reference protonation and pose alignment before using the scores for a new system. The example is a pilot configuration, with no claim of transfer performance.

## Create a pilot

Activate a platform environment from the repository root, then run the following commands.

```bash
aldock init my-screen --target TARGET_X
aldock screen my-screen/screen.yml plan
```

The project contains a fully editable `screen.yml` and an empty `inputs/`. Relative paths refer to the YAML directory. By default `init` looks for the repository's `tools/` under the current directory. Use `--tools /path/to/tools` when generating a project elsewhere. Existing configuration files are preserved.

| File in `my-screen/inputs/` | Contract |
| --- | --- |
| `library.csv` | UTF-8, exactly `Catalog ID,smiles`. Supply one distinct string identifier per row. Preserve leading zeros and supplier order. |
| `receptor.pdbqt` | Prepared rigid receptor with the ligand removed, atom types, residue identifiers and polar hydrogens retained. |
| `reference.sdf` | One single-component 3D molecule with the intended bond orders. Keep coordinates in the same frame as the receptor. |
| Optional `panel.csv` | Same two-column CSV. Set `targets.TARGET_X.panel: inputs/panel.csv`. Every surviving panel structure receives a fresh request. |

No assay labels or prior docking scores are read. Duplicate library connectivity is merged in input order. An overlap between the initial panel and the eligible library uses the supplier ID. Do not supply an initial panel larger than the initialization budget after filtering.

## Review the configuration

| YAML section | Decision |
| --- | --- |
| `workspace` | A dedicated new directory for this protocol. Keep the inputs elsewhere. |
| `targets.<label>` | Name, reference, receptor, optional panel, random seed, Vina seed and optional box-width override. Targets share a library but train independently. |
| `engines` | Vina path, GNINA command and actual binary. `cnn_device: null` selects CPU, `0` selects the first visible GPU. |
| `execution` | `device` controls fitting and pool inference. Each concurrent Vina job uses one CPU. `graph_jobs` controls preprocessing parallelism. `graph_batch_size` fixes graph blocks. |
| `design` | Initialization, per-round training cap, number of acquisitions, weight schedule, committee size, nomination cutoff, clusters and priority count. |
| `docking` | Cubic box edge in Å, exhaustiveness, modes, energy window, timeout, rescore seed and packet size. The reference center of mass fixes the box center. |
| `parameters.network` | Hidden width, depth, readout layers, dropout, epochs, patience, warmup, batch size, three learning rates and validation settings. |
| `parameters.thresholds` | Fitted MCS RMSD, reference-residue Jaccard, donor–acceptor distance, minimum angle and MCS timeout. |
| `parameters.diversity` | UMAP dimensions, neighborhood, minimum distance, seed, k-means restarts and iteration limit. |
| `parameters.similarity_min` | Admission threshold on the 1,024-bit Morgan similarity to this target's reference. |
| `parameters.exploration_start`, `exploration_end` | Relative contribution of normalized ensemble spread at the two ends of the schedule. |

Add `library_sha256` and per-target `reference_sha256`, `receptor_sha256`, `panel_sha256` to check specific input releases. `vina_sha256` and `gnina_sha256` pin the engine files. The [primary configuration](../configs/primary.yml) shows a two-target example with digests. Use a separate label for each target, starting with a letter and containing only ASCII letters, digits and underscores. Unknown keys, duplicate keys and incompatible settings fail validation.

**Plan the budget.** The number of requests per target is `initial + 2 × training_cap × acquisitions`. The pilot uses `128 + 2 × 32 × 3 = 320` requests. All initial template passes can enter training. Later acquisitions submit twice the cap and admit up to the cap. Failures consume budget. A scheduled final round can exceed the observation endpoint, preserving the original exploration slope. The pilot uses three for both.

**Check the learning and nomination conditions.** Use enough distinct structures for both training and validation. A scaffold split needs multiple scaffolds and enough fit rows after group holdout. The scaffold setting only changes checkpoint validation. It does not establish external predictive performance. Nomination needs at least three passing supplier structures and enough distinct fingerprints for the requested clusters. UMAP cannot place isolated Jaccard fingerprints in this workflow. When support is insufficient, ALDock stops. Investigate the input, template and budget before creating a revised study.

## Validate, run and resume

```bash
cfg=my-screen/screen.yml
aldock screen "$cfg" check --inputs-only
aldock screen "$cfg" check
aldock screen "$cfg" prepare
aldock screen "$cfg" start
```

`check --inputs-only` reads the complete CSV, checks the input digests and inspects reference contacts. The full `check` also hashes and probes the engines with `--version` and verifies device availability. `prepare` computes library features, target eligibility and packed graph tensors. `start` fixes the initial queues. None of these steps docks a compound. The first `run` below does.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
aldock screen "$cfg" run --through 0
aldock screen "$cfg" audit
aldock screen "$cfg" run
aldock screen "$cfg" audit --deep
```

- `run --through 0` closes initialization only. `run --through 1` includes the first acquisition. The endpoint is inclusive.
- `run` automatically performs missing preparation and initialization, checks reusable artifacts, completes the configured acquisitions, freezes the representatives and exports the priority tier. Reissue the same command after an interruption.
- Use one coordinator. To change parallelism, edit only `workers` and `graph_jobs`. Changes to the inputs, device, package versions, scientific settings or graph batching require a separate workspace.
- `audit --deep` rechecks graph fingerprints, original and selected poses, score consistency, ranking and query history. Review `closed_through` and `finished` for each target.
- `finalize` rebuilds the joint lock after all rounds are closed. `report` reads the existing lock and checks previously exported files without generating any poses.

## Review the purchase tier

With the pilot values, `my-screen/results/priority_4/` contains `assignments.csv` for all eight representatives, `priority.csv` for the four first-priority assignments, `quote.csv` with unique products, an SDF, empty return forms and `selection.json` with digests. The complete lock is `my-screen/results/runs/frozen_TARGET_X/`. For a multi-target study, the lock name uses the sorted labels joined by underscores.

To inspect another purchase size after selection, leave the study YAML unchanged. This command reads the lock, preserves assay IDs and writes a new directory.

```bash
locked=my-screen/results/runs/frozen_TARGET_X
aldock prioritize "$locked" my-screen/results/priority_2 --per-target 2
```

There is no reclustering, ordering service or automatic upload. Keep original forms read-only and fill a separate copy. The [assay guide](files.md#nomination-and-assay-records) explains the supported study-specific return schema and the priority subset flag. Review any assay definition independently before applying it to a different target.
