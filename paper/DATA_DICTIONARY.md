# Data dictionary for the two primary screens

The unit of analysis is a target–compound request. Each target contributes 4,096 initial requests and 15 later batches of 4,096. The reported 131,072 requests include failures. The 366,947 poses correspond to 122,782 successfully scored requests. The six reference redockings are separate. This deposit contains no experimental activity measurements.

## Files in ALDock-data-v1.zip

All paths below are relative to the extracted directory. The release checks SHA-256 against the published software manifest. CSV files use UTF-8 with optional byte order marks. Read IDs as strings. Read floating-point values with round-trip precision. Empty numeric fields are missing and never mean zero.

| Location | Key and interpretation |
| --- | --- |
| 03_data/records/*_requests.csv.gz | One row per (target, cycle, request). cycle 0 denotes initialization. CID is the product or reference identifier. index is unique within a target. row is the zero-based input row. pool_index is the eligible library position, negative for external panel-only entries. |
| 03_data/records/*_poses.csv.gz | Add pose to the request key. Pose numbers start at one in Vina order. selected identifies the highest GNINA CNNaffinity, ties resolved by the earlier pose. Each molecule can return up to three poses. |
| 03_data/records/acquisition.csv | Normalization limits, pool size, training count before acquisition, exploration weight and the cutoff for each nonzero cycle. |
| 03_data/records/round_checks.csv | Original hashes for the queue, evaluated requests, modes and audit files. These hashes refer to the source run artifacts, not to the CSV exports. |
| 03_data/records/settings.json | Input, binary and schedule provenance. The 20-step weight schedule was stopped after acquisition 15. |
| 03_data/population.csv | Library filters, eligible counts, panel overlap, reference graphs and denominator definitions. |
| 03_data/reference_production.csv, reference_contacts.csv | Reference-pose checks and contacts, separate from the training population. |
| 03_data/ranks.csv | Template-passing catalogue members. nomination_rank counts larger scores plus one. Ties at the top-1,000 boundary are retained. |
| 03_data/cluster_members.csv, embedding.csv | Ordered by descending score then CID within each target. Each row stores a supplier structure or its corresponding 50-dimensional UMAP coordinates. cluster is an arbitrary within-target integer, independent of rank. |
| 03_data/pairwise_similarity.csv | Tanimoto similarity for all 435 pairs within each 30-compound set and target. The two sets are unclustered score leaders and cluster representatives. |
| 03_data/summary.csv, rounds.csv, phases.csv, nominations_by_round.csv, failures.csv | Derived counts, rates, acquisition performance and failure categories. |
| 03_data/projection.csv, similarity.csv, size_strata.csv, standardized.csv | PCA display coordinates, structural summaries, heavy-atom strata and descriptive standardization. |
| 03_data/tables/ | Reference CSVs for Table 1 and Tables S1–S6. Headers follow the Korean manuscript. |
| 03_data/selection/ | Decision audit. method_comparison, method_members and method_pairs contain four candidate rules. Only representatives was used to define the purchase tier. top10_union includes four additional comparison-only entries. |
| 04_candidates/assay_candidates.csv, frozen_order.json | Immutable 60-row assignment file and its digest. assay_id encodes the target and selection_rank. One reserve product is shared across targets. |
| 04_candidates/*_poses.sdf | Original selected coordinates in assignment order per target. Energies are in kcal/mol and distances in angstroms. Structure alerts were attached after ranking. |
| 04_candidates/01_priority/priority_20.csv | First ten representatives by maximum CNNaffinity for each target. No orders or experimental outcomes are implied. |
| 04_candidates/forms/ | Blank screen, concentration-response and dissociation constant forms. Any template concentrations are planned values. |

## Molecular and acquisition fields

* origin distinguishes screen (uniform sample), reference_panel (external only), panel_overlap (panel member found in the library) and active (acquired). Both panel categories are excluded from the initial uniform baseline. The overlapping molecules remain eligible for nomination under their library identifiers.
* status and detail describe scoring and failures. A failed query still consumes the budget and is excluded from future acquisition. n_modes counts poses. vina_energy is the energy at the CNNaffinity winner, vina_min is the lowest returned energy. CNNaffinity, CNNscore and the ensemble output are computed scores. No assay units are attached.
* fitted_rmsd measures a rigidly superposed common substructure. fixed_rmsd keeps the original receptor coordinates. The primary gate combines fitted_rmsd at most 2 Å and direction_jaccard at least 0.30. The contact calculation uses the unaligned receptor frame. fixed_passes is a sensitivity analysis.
* cutoff and high use the top decile of successfully scored initial uniform samples with ties. high_pass also requires the template gate. For the joint rate the denominator includes unsuccessful requests. in_training marks accepted labels, capped at 2,048 after each acquisition round.
* member_0 through member_4 are out-of-round model outputs. mu and sigma are the mean and population standard deviation. utility and uncertainty are independently min–max scaled on the full remaining pool. acquisition is their weighted sum. No proposed future label enters this ranking.
* For Table S4 and S5, 대표 is representative rank, 구매 is priority status, 군집 is the cluster ID and 군집 전 is the pre-clustering score rank. In Table S6, median and maximum refer to the 45 within-set similarities. The two top-ten rules overlap. They cannot be treated as independent trials.

## Optional ALDock-pools-v1.zip

Each target has an int32 id_order vector indexed by pool_index. This is a lexical tie-breaking rank, with zero first. For each acquisition, index.npy holds the remaining positions in strictly increasing order. members.npy is a 5-by-N float32 matrix in the same order. Values are lossless exports of the five predictions. No complete supplier ID list, structures or trained weights occur in this file. Pool records can be checked without the original commercial catalogue.

## Interpretation and access

These files cover the current primary screens. They exclude historical assay data, unfinished comparisons, full commercial input catalogues, unpublished receptor models and external executables. Inputs for rerunning a screen are listed separately in the repository. Redistribution of third-party material depends on the rights under which it was obtained. The code licence applies to software only.
