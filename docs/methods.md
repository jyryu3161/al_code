# From a molecular library to testable compounds

[Reproduction](reproduction.md) · [Comparison designs](comparisons.md) · [Files and checks](files.md)

This document describes the [primary protocol](../configs/primary.yml). The YAML driver and the original JSON interface use the same study engine. All scores in the active-learning loop are computational. The experimental panel is fixed before historical activities can be reconciled.

## Population

The source is a single Enamine Screening Collection export from December 2025. Retain the supplier ID, submitted SMILES and original row number. Parse with RDKit and keep the first entry for each canonical SMILES calculated with `isomericSmiles=False`. This merges stereochemical and isotopic variants that share this representation. Docking uses the retained supplier structure, including its specified stereochemistry. No neutralization, alternate tautomer enumeration or salt stripping is performed.

Use a radius-2, 1,024-bit Morgan fingerprint without chirality. Keep a structure for a target when its Tanimoto similarity to that reference is at least 0.10 and no atom belongs to the inherited [element exclusion list](../src/aldock/study/screen_library.py). The exclusions are sequential.

| Step | STK33 | MAP2K4 |
| --- | ---: | ---: |
| Rows in the submitted export | 4,705,628 | 4,705,628 |
| Failed parsing or no heavy atoms | 0 | 0 |
| Later rows with a repeated connectivity key | 20,525 | 20,525 |
| Below the reference similarity threshold | 475,473 | 1,013,232 |
| Excluded element among the remaining structures | 5,052 | 3,590 |
| Eligible catalogue | **4,204,578** | **3,668,281** |

Counts refer to this export and these exact chemical graphs. No upper bound on heavy atoms or rotatable bonds is applied. Charged and multicomponent entries remain in the eligible pool. The ligand preparation step requires a single component. An incompatible request is recorded as a failed attempt without a replacement. Count all requests in cost and yield denominators. The example inputs never use past assays, old docking scores or earlier campaign IDs to determine eligibility.

### Initialization and reference guidance

A reference ligand plays two structural roles. Its heavy-atom center of mass locates the 20 Å cubic search region. Its geometry and hydrogen bonds define a check on the returned pose. Vina searches freely inside the box, with no explicit atom restraints or template-aligned starting coordinates. An optional panel of structures provides initial training queries and has a separate role.

| Primary run | Eligible reference-panel structures | Matching supplier records | Panel only | Uniform supplier draw | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| STK33 | 298 | 65 | 233 | 3,798 | 4,096 |
| MAP2K4 | 0 | 0 | 0 | 4,096 | 4,096 |

For STK33 the supplied panel has 394 records, 340 distinct keys and 300 keys meeting the similarity cutoff. The element rule leaves 298. Replace overlapping keys by their supplier records. Draw the remaining slots uniformly without replacement from eligible non-panel keys. Freshly dock the entire initialization. External-only structures can inform the model. A final assignment must map to an eligible Enamine record. The separate comparison templates specify uniform initial samples without the panel.

## Pose generation and scoring

1. Generate a single ETKDGv3 conformer with explicit H atoms. Relax with MMFF for up to 1,000 steps. Count an embedding or convergence failure. Meeko 0.7.1 prepares a single PDBQT setup with rigid macrocycles. Embedding and docking use separate deterministic seeds derived from the run's Vina seed and compound ID.
2. AutoDock Vina 1.2.7 samples at exhaustiveness 8, retaining up to three modes within 5 kcal/mol. One CPU thread is used per compound. The reference center is fixed within target. Archive the original PDBQT and atom-mapped SDF.
3. GNINA 1.3.3 uses `--score_only --cnn_scoring rescore`, seed 1742 and the default CNN weights. Each Vina mode is scored at its original coordinates. Check molecule identifiers, mode coverage and heavy-atom coordinates. Store the maximum CNNaffinity as the molecular response. Ties favor the earliest Vina mode. Keep CNNscore for pose diagnostics. Keep the minimum Vina energy and the Vina energy of the chosen mode as separate fields.
4. Apply the template tests below to the maximum-CNNaffinity pose. A failed test never triggers a search for a more convenient lower-ranked mode.

The choice of pose generator and score follows the [2025 benchmark](https://doi.org/10.1021/acs.jcim.5c00380) and the [authors' analysis code](https://github.com/lan-codes/Benchmark_VS/blob/8d3b1581ead68c4d4d8cf4aa495f1304fc72bdab/utils/analysis_utils.py#L47-L71). That benchmark used greater search effort and more poses. It evaluates ranking on different targets and cannot establish enrichment on these two kinases. A maximum over several modes can depend on how many were returned. Preserve this count for sensitivity analysis.

### Structural checks

* Match the first RDKit maximum common substructure (MCS) with atom elements, bond order, valence matching, ring-to-ring matching and complete rings. The timeout is 60 s. A missing or timed-out match fails. Require RMSD ≤ 2 Å after optimal proper rigid rotation and translation of the matched heavy atoms.
* In the **original receptor frame**, derive donor–hydrogen pairs and acceptors from PDBQT atom types. For each direction use a donor–acceptor distance ≤ 3.5 Å and a D–H···A angle ≥ 120°. Compare sets of protein residues contacted by the reference and candidate. Require intersection over union ≥ 0.30.
* Starting with 0.1.1, resolve each mapped ligand hydrogen via Meeko's `REMARK H PARENT` and `REMARK SMILES IDX`. The former links a hydrogen serial to its parent's SMILES index. The latter maps that index to a PDBQT serial. See the [Meeko 0.7.1 writer](https://github.com/forlilab/Meeko/blob/v0.7.1/meeko/writer.py#L613-L657) and [reader](https://github.com/forlilab/Meeko/blob/v0.7.1/meeko/rdkit_mol_create.py#L322-L342). This protocol counts only N, O and S donor types. A P-bound hydrogen labelled HD stays in the pose but contributes no donor contact. For receptors without atom maps, retain the nearest compatible heavy atom. Require a parent distance of 0.65–1.50 Å in either case. An inconsistent explicit mapping stops evaluation.
* Store both tests, the correspondences, contact geometry, matched coverage and the unaligned MCS RMSD. Flag underdetermined alignments. The study preserves the original first-match rule without imposing a new minimum MCS size. Tiny matches, symmetry, protonation and the reference conformation can change this result. Fitted RMSD alone cannot establish placement in a pocket.

In the primary and gated comparison runs, all passing initialization scores enter the training pool. In each later batch admit at most 2,048 passing compounds, sorted by decreasing CNNaffinity and then ascending supplier ID. The smaller prospective model comparison admits at most 512. Record the check even for the ungated comparison. A failed request, failed check or score beyond the cap still removes the requested molecule from the next pool.

## Model and acquisition

Each round fits five [Chemprop 1.6.1 directed bond-message-passing networks](https://pypi.org/project/chemprop/1.6.1/) from scratch. The network and molecular graph types come from the installed package. A local training loop controls splits, checkpoint selection and repeatability. A native graph cache avoids reparsing the same SMILES. The graph packing checks compare each reconstructed tensor with the Chemprop batch representation.

The model uses hidden width 300, depth 3, mean aggregation, a two-layer readout and zero dropout. Use a common 20% random validation split for checkpoint selection. Estimate target centering and scaling on the remaining fit subset. Optimize squared error with Adam and Chemprop's Noam learning-rate schedule, using batches of 50 for up to 30 epochs. Restore the minimum validation MSE with patience 10. The split seed is `campaign_seed + 1009 × round`. Member `j` uses this seed plus `100003 × j` for initialization and shuffling.

Predict **every** remaining eligible supplier compound. Use the mean μ and population standard deviation σ of five predictions on the original scale. For a remaining pool P, define N(x) = (x − minₚ x)/(maxₚ x − minₚ x). A constant component maps to zero. Extrema are pooled over P before ranking.

For acquisition round t, let T denote the number of steps in the original weight schedule and H the final observed round. For 1 ≤ t ≤ H ≤ T and T > 1,

```text
α(t) = 0.8 − 0.6 × (t − 1)/(T − 1)
A(t) = (1 − α(t)) × N(μ) + α(t) × N(σ)
```

Sort in decreasing A and break ties by ascending ID as a string. This maximizes a computed affinity. When the endpoint is Vina energy, lower energies have higher utility. The exploration contribution always favors larger spread. Ensemble spread measures model disagreement. It has no guaranteed coverage as a predictive interval.

After reviewing interim results, the investigators shortened the primary campaigns to 15 acquisition rounds and retained the original weight schedule (H = 15, T = 20). Exploration starts at 0.8 and decreases by approximately 0.0316 per round. The separate STK33 comparison templates specify H = T = 15. They do not contribute to the reported primary screens. Each acquisition requests 4,096 compounds. Train only on data available before a round. Every query carries its pre-docking prediction. The program checks full-pool coverage, recomputes the utility from ensemble outputs and independently lexicographically sorts all rows before docking. Both targets together have a budget of 131,072 requests including initialization.

## Experimental nomination by maximum CNNaffinity

Pool the **queried, scored, template-passing supplier molecules** from all primary rounds for one target, including initialization and molecules beyond training caps. The denominator excludes failed submissions and external-only panel structures. Order molecules by descending maximum GNINA CNNaffinity. The molecular rank is one plus the number of strictly higher maxima.

```text
nomination_rank(i) = 1 + count(j where max_CNNaffinity(j) > max_CNNaffinity(i))
```

Keep all ties at the 1,000th position. Break ordering ties by supplier ID as a string in ascending order. This order governs embedding input, cluster winners and assignment IDs. The SDF for experimental review uses the maximum-CNNaffinity mode. Neither prior assays nor purchasing history affect eligibility or ranking.

Compute 2,048-bit radius-2 Morgan fingerprints for this subset. Use Jaccard UMAP in 50 dimensions with 15 neighbors, minimum distance 0.1 and seed 42. Partition with k-means (30 clusters, 20 starts, 500 iterations, seed 42). Choose one molecule per cluster by maximum CNNaffinity, then ID. Compare all 435 pairwise Tanimoto similarities for the first 30 and the 30 representatives. Overlapping pairs are dependent.

For a separate comparison in `all_ranks.csv`, average the midranks of minimum Vina energy (ascending) and maximum CNNaffinity (descending) with equal weights. These two optima can occur in different poses. Retain both the minimum energy and the energy at the chosen pose. The comparison ranks are excluded from cluster inputs, experimental assignments and SDF properties.

Freeze **30 experimental assignments per target** together. The number of distinct compounds can be smaller than 60 when the two targets share a representative. Candidate identities and poses are immutable before assay reconciliation. Selecting a molecule for experimental testing does not establish a hit.

## Purchase priority and hit rate

Sort the 30 representatives by maximum CNNaffinity and then ascending supplier ID. Preserve their original cluster labels and assay IDs. The first ten form the initial purchase tier. The other twenty remain reserves. This is a budget decision made after nomination. It does not change the 30-cluster assignment.

| Within-target comparison of ten products | STK33 | MAP2K4 |
| --- | ---: | ---: |
| Shared by priority and unclustered top ten | 7 | 9 |
| Original clusters covered by the unclustered top ten | 7 | 9 |
| Original clusters covered by the priority ten | 10 | 10 |
| Mean maximum CNNaffinity, unclustered top ten | 8.4305 | 8.2945 |
| Mean maximum CNNaffinity, priority ten | 8.4144 | 8.2892 |
| Median pairwise Tanimoto, unclustered top ten | 0.1701 | 0.1328 |
| Median pairwise Tanimoto, priority ten | 0.1533 | 0.1304 |

The score-only rule concentrates more assignments in highly ranked clusters. This could improve the experimental hit fraction if the score enriches true binders within those series. It could also concentrate shared scoring errors. Cluster coverage is one measure of structural spread. It does not guarantee independent mechanisms, equal novelty or higher hit rates. Ten-cluster refits are post hoc sensitivity analyses only. See `analysis/selection/` and Table S6 after [replay](reproduction.md).

Report actual responses over the tested assignments within each target. Count unmeasured reserves separately. Measurements of the priority set alone do not identify the hit rate of the alternative selection. If both strategies are evaluated, preserve the overlap and use consistent assay definitions, with uncertainty appropriate to the shared products and small denominators.

## Limits of inference

- Initial draws and adaptively chosen batches differ in composition. The initial STK33 panel contributes external structures to training. Separate those from uniform catalogue draws when reporting yields.
- The automatic split is used to select checkpoints. Repeated adaptive evaluation and related structures preclude interpreting this split as an independent prospective test. A scaffold option is available for new campaigns.
- The pose and template filters depend on chemical preparation and reference quality. The study records small or underdetermined alignments and both fixed-frame and fitted RMSD. A fitted value can be small after a large rigid displacement.
- The observation window was shortened after interim review. The original weighting horizon is retained. Comparisons of observed phases are descriptive and cannot establish a causal gain over a matched random policy.
- The first-priority tier is a decision aid. No measured binding, selectivity, hit expansion or efficacy claim follows from these computational scores.

## Software and precedent

The choice of Vina pose sampling with GNINA scoring is informed by a [virtual-screening benchmark](https://doi.org/10.1021/acs.jcim.5c00380) and its [pose-ranking implementation](https://github.com/lan-codes/Benchmark_VS/blob/8d3b1581ead68c4d4d8cf4aa495f1304fc72bdab/utils/analysis_utils.py#L47-L71). ALDock has its own active-learning policy and template checks. Please acknowledge the software used in your run, including [Vina](https://github.com/forlilab/AutoDock-Vina), [GNINA](https://github.com/gnina/gnina), [Chemprop](https://github.com/chemprop/chemprop), [RDKit](https://www.rdkit.org/), [Meeko](https://github.com/forlilab/Meeko), [UMAP](https://github.com/lmcinnes/umap) and [scikit-learn](https://scikit-learn.org/).
