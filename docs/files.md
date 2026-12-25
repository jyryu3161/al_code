# Results and integrity checks

[Study instructions](reproduction.md) · [Methods](methods.md) · [Comparisons](comparisons.md)

This dictionary covers both `aldock screen` and the underlying `aldock study` engine. A request is one molecule submitted for a target and arm. A mode is a pose of that molecule. A training label is a successfully scored request admitted to a model's training pool. An experimental assignment is one nominated target–compound pair.

## YAML workspace

Under the configured `workspace`, `resolved/contract.json` records the protocol, target order, input digests and relevant package versions. `resolved/study.json` and `resolved/<target>.json` are the generated engine specifications. `resolved/prepared.json` records catalogue and graph digests. `resolved/engines.json` records the engine hashes and version checks. Each target run lives in `runs/<target>/`. The joint lock is `runs/frozen_<sorted_labels>/`.

`priority_N/` contains all assignments and a separate list of the first N representatives per target. The quote list collapses IDs only if the structures agree across targets. `forms/priority_screen.csv` carries the original assignment digest and contains only first-priority rows. `forms/screen_form.csv` is the complete blank form. Copy forms elsewhere before filling. Changing an exported form causes a subsequent report check to fail.

For the analysis archives and their smaller CSV ledgers, see the [companion data dictionary](../paper/DATA_DICTIONARY.md).

## Library

* `catalogue/features/` contains the source and reference digests, ordered raw-row blocks, molecular features and count ledger. File stems use the zero-based raw offset.
* `catalogue/<target>/catalogue.json` records the stepwise counts and hashes of `catalogue_parts/*.parquet`. Each target has a contiguous `pool_index` starting at zero.
* `catalogue/graphs/` stores packed native Chemprop tensors. Verify the block hashes and `complete.json` before a full prediction. Partial builds support ingestion only.

## One run

Round 00 denotes initialization. Later rounds use their two-digit numbers in place of NN.

| Path relative to a run | Content |
| --- | --- |
| `design.json`, `engines.json` | Plan, target, label, reference, catalogue, receptor and optional panel digests, executable hashes and device |
| `observation_window.json` | Present when the study sets `stop_after`. Records the inclusive acquisition endpoint and the number of steps in the original weight schedule. |
| `initial.json` | Panel accounting, pool size, uniform draw count, initial queue digest |
| `queue_NN.parquet` | Ordered requests fixed before docking |
| `poses_NN/design.json` | Search settings, version records, receptor and queue digests |
| `poses_NN/<index>.json` | One completion marker per attempt, with a status and digests for a successful job |
| `poses_NN/<index>.{sdf,pdbqt}.gz` | Complete returned modes for a successfully docked molecule |
| `scores_NN/batch_*.json.gz` | Completed GNINA packets. Each packet refers to a fixed range of queue positions |
| `scores_NN/modes.parquet` | One record per returned pose, including Vina energy, CNNaffinity, CNNscore and coordinate checks |
| `scores_NN/results.parquet` | One record per request including failed attempts and the ligand-level extreme scores |
| `scores_NN/<index>.sdf.gz` | Original Vina coordinates of the maximum-CNNaffinity mode with score annotations |
| `scores_NN/evaluated.parquet` | Structural metrics and training membership for all requests |
| `scores_NN/audit.json` | Closure counts and hashes. A score packet by itself cannot close a round |
| `scores_NN/elapsed.json` | Timing for the `run` command with simultaneous runs and restart status |
| `selection_NN/inputs.json` | Training history, catalogue identity and random seed for a new acquisition |
| `selection_NN/training.parquet` | Cumulative rows available to the model before this round |
| `selection_NN/committee.json`, `member_*.pt` | D-MPNN split indices, seeds, checkpoints and validation performance |
| `selection_NN/predictions.parquet` | Full remaining eligible pool with archived forecasts and acquisition statistics |
| `selection_NN/top.parquet` | Ordered acquisitions before any results from this round are observed |
| `selection_NN/record.json`, `verified.json` | Decision record and independent order verification |
| `selection_NN/timing.json` | Fit/prediction and selection/verification timings |

Only acquisition rounds have a selection directory. Fingerprint comparisons retain model-specific settings, draws and estimates. Use `aldock audit-study CONFIG --deep` to check queue chemistry, digests, pose integrity and selection coverage. A progress report has `finished=false` while work is incomplete. A completed report requires every expected round to be closed.

### Identifiers and numeric fields

| Field | Meaning |
| --- | --- |
| `CID` | String identifier. Preserve leading zeros |
| `SMILES`, `key` | Retained input graph and SHA-256 of the non-isomeric canonical SMILES |
| `row`, `pool_index`, `index` | Source row, target-specific catalogue position and request identifier within the campaign. External references have `pool_index = -1` |
| `origin` | `screen` is a uniform draw, `panel_overlap` a supplier match to the initial panel, `reference_panel` an external-only structure, `active` a later acquisition |
| `pose`, `n_modes` | One-based chosen mode and total modes for that ligand |
| `vina_min`, `vina_energy` | Minimum Vina energy and energy of the chosen mode, in kcal/mol |
| `CNNaffinity` | Computed affinity output, maximized over the ligand's modes |
| `CNNscore`, `CNNaffinity_variance` | Pose score and GNINA-reported variance. Both are separate from surrogate disagreement |
| `coordinate_error_A` | Heavy-atom coordinate deviation across the fixed-coordinate scoring step, in Å |
| `fitted_rmsd`, `fixed_rmsd` | RMSD after rigid alignment and RMSD in the receptor frame, in Å |
| `mcs_atoms`, `mcs_fraction`, `underdetermined` | Matched heavy atoms, fraction of the larger molecule and a flag for poorly determined alignment |
| `direction_jaccard`, `bonds` | Contacted-residue Jaccard similarity and geometric contact records |
| `passes`, `fixed_passes`, `in_training` | Primary structural rule, receptor-frame variant and actual training admission |
| `mu`, `sigma`, `utility`, `uncertainty`, `acquisition` | Predictive mean, spread, normalized exploitation, normalized exploration and weighted priority |

Scores are absent for failed preparations or engine failures. A scoring or identity mismatch must be investigated before closing the round. Never impute failures as zero or replace a missing CNN score with a Vina score.

## Nomination and assay records

Each primary run produces an `experimental/` directory after all planned attempts. It contains `all_ranks.csv`, `cluster_members.csv`, `embedding.csv`, `pairwise_similarity.csv`, `assay_candidates.csv`, `poses.sdf` and the digest ledger `selection.json`. The joint directory `frozen_MAP2K4_STK33/` copies these files with target prefixes and includes the combined assignment table plus `frozen_order.json`. Hashes identify each precise version. Store a read-only copy outside the analysis directory for independent verification.

`nomination_rank` is the first occupied position of each maximum CNNaffinity tie in descending score order. `selection_rank` orders the cluster representatives by the same score, then supplier ID. The comparison columns occur only in `all_ranks.csv` for a study. The midranks `vina_rank` and `affinity_rank` are averaged into `mean_rank`. `consensus_rank` is the lowest occupied place within each mean-rank tie. The selection manifest records the primary `ranking_rule`, the reference `comparison_rule` and the minimum included `cutoff_CNNaffinity`. `pose_differs` identifies a chosen mode other than Vina mode 1. `chosen_pose_at_vina_min` additionally captures energy ties. Any chemistry alerts are annotations after selection.

The `assays` command reads only a complete locked directory and its supplied returns. All form rows carry `target`, `assay_id`, `CID`, `order_sha256` and a provider `report_id`. Retain both repetitions and the provider's raw values. The following forms are written separately.

| File | Additional fields | Required data |
| --- | --- | --- |
| `screen_form.csv` | `concentration_uM,percent_control` | One 10 µM observation per assignment. A primary screen hit requires strictly less than 50% control |
| `response_form.csv` | `replicate,well,concentration_nM,signal` | Two replicates per assayed molecule, each with 11 distinct positive concentrations and three solvent controls at zero |
| `kd_form.csv` | `replicate,relation,Kd_nM` | One positive reported value or bound per replicate. Relations can be `=`, `>`, `<`, `>=` or `<=` |

The response table stores 100 times signal divided by the same replicate's mean solvent signal. The program checks that the two dose grids match. Limits are retained as limits. No curve fitting or substitution for unmeasured data is performed.

For a priority-only response file, set the purchase tier explicitly. The command first verifies the complete lock, then restricts the expected assignment list and records its size. The default requires the complete assigned screen. Omitting an expected observation, including a reserve by mistake or reusing the wrong lock raises an error. The threshold and units in this legacy return format are specific to the study.

```bash
aldock assays runs/primary/runs/frozen_MAP2K4_STK33 runs/returns-10 \
  --priority-per-target 10 --screen inputs/returned_priority.csv
```

## Comparison outputs

* `evaluate` verifies per-fold hashes, held-out IDs, shared neural validation rows and scaffold separation. It writes `oof.csv.gz`, `folds.csv`, `fivefold.csv`, `pooled.csv`, `paired.csv`, `spread.csv` and `summary.json`. Read a missing scaffold string as the empty acyclic group.
* `outcomes` checks that all arms and seeds are present and have matched initial observations. It writes round curves, per-query records, timing and provenance. Policy comparisons also include threshold and PCA tables. Model comparisons include all run metrics and median-correlation seeds.
* `ablate` stores each seed and policy separately with choices, round metrics and hashes. Finite-cohort recall has a known denominator. Full-library yield is conditional on the acquisition strategy and the available query budget.
