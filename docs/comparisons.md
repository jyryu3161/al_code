# Optional comparison designs

[Study methods](methods.md) · [Reproduction](reproduction.md) · [Output dictionary](files.md)

> These are separate experiments or diagnostics. No additional STK33 comparison is needed to reproduce the two primary screens. The primary archive contains no completed comparative campaign or measured hit rate.

## Questions and denominators

| Question | Analysis | Unit of comparison |
| --- | --- | --- |
| How accurately does a surrogate reproduce CNNaffinity? | Five-fold cross-validation on an identical initial cohort | Same withheld molecule and split for all five models |
| How does each surrogate perform on the series it selects? | STK33, five prospective arms × three seeds | Each arm's own queries with predictions retained before docking |
| Does exploration or template screening change acquisition? | STK33, three prospective arms × three seeds | Matched initialization, budget and round |
| How do acquisition and sampling rules affect recovery? | STK33, five strategies in a fixed cohort | Same initially undisclosed molecules, cutoff and holdout |

All use maximum CNNaffinity unless a separate diagnostic explicitly declares an alternative endpoint. STK33 is the methods target. Both targets have a discovery run and a fixed-cohort prediction benchmark. D-MPNN is the selected discovery model. Report other models' better results wherever they occur.

## Common test sets

Complete `check --cycle 0` in discovery first. Extract all successfully scored uniform supplier draws, including those failing the structural check. Exclude both panel-only and panel-overlap initialization entries from the benchmark. This avoids using the guided panel as the test population.

```bash
for target in STK33 MAP2K4
do
  d="runs/independent/$target"
  aldock cohort "runs/discovery/$target" "$d/panel.csv"
  aldock sensitivity examples/study/study.json runs/analysis/initial --names "$target"
  aldock benchmark "$d/panel.csv" "$d/models" --device cuda
  aldock evaluate "$d/panel.csv" "$d/models" "$d/summary" --target "$target"
done
```

Use grouped five-fold splits by RDKit Murcko scaffold for the primary comparison. Acyclic molecules share the empty scaffold. The secondary comparison uses shuffled K-fold splits (seed 32719). Both neural networks share a validation split within each training fold, respecting scaffold groups in the grouped analysis. The held-out rows do not participate in fitting, validation, target normalization or checkpoint selection. Tree and ridge models use all outer-training rows.

| Model | Fixed-cohort fit | Prospective fit or uncertainty |
| --- | --- | --- |
| D-MPNN | Five independently initialized Chemprop networks | Same architecture. Mean and population SD across members |
| MC dropout MLP | 1,024 fingerprint inputs, two hidden widths of 128 and 256, batch normalization, dropout 0.2 | 50 stochastic forward passes with fixed batch statistics |
| Random forest | 100 trees, maximum depth 10 | Refit after training-only search. SD across trees |
| XGBoost | 15 bootstrap fits, 100 boosting steps, depth 10, learning rate 0.1 | 15 bootstrap fits after training-only search. Mean and SD across fits |
| Ridge | Penalty 1.0 | Point estimate from all training data. SD from 15 bootstrap fits |

The four fingerprint models use radius-2, 1,024-bit Morgan fingerprints. For prospective RF and XGBoost, sample 10 parameter sets within each round using three-fold training MAE. RF ranges are 50–200 trees, depth 5–20 and 2–10 samples for a split. XGBoost uses 100 boosting steps, learning rate 0.01–0.30, depth 3–15 and subsample fraction 0.6–1.0. A spread estimate from one method is on its own empirical scale.

Report fold means and sample standard deviations next to pooled out-of-fold metrics. MAE and RMSE measure the error in the computational response. Spearman ρ measures ranking. The Theil–Sen regression uses observed values on the horizontal axis and predictions on the vertical axis. Compare both full and 1st–99th percentile widths. For top-5% retrieval, select exactly ceil(0.05 n) predictions, breaking ties by ID. Count all observations tied at the observed cutoff as relevant. In a paired bootstrap, sample scaffold groups 2,000 times using the same groups for all models. The predictions remain fixed. Intervals describe test-set variation conditional on the fitted models. All differences are D-MPNN minus comparator.

## Prospective configurations

Start from the configured [primary study](../examples/study/study.json). The commands below use the included JSON examples.

```bash
cfg=examples/study/study.json
a=runs/configs/policies/comparisons.json
m=runs/configs/models/models.json
aldock contrasts "$cfg" runs/configs/policies
aldock contrasts "$cfg" runs/configs/models --models
aldock study "$a" start
aldock study "$m" start
aldock audit-study "$a" --deep
aldock audit-study "$m" --deep
```

Both prospective comparisons use 15 acquisition rounds and three random seeds (73001, 73002, 73003). The dynamic arms start with an exploration weight of 0.8 and reduce it by 0.6/14 per round. The primary campaigns use the original decrement of 0.6/19. All runs predict the complete remaining STK33 pool.

| Experiment | Number of arms × seeds | Initial | Requests per round | Training cap per update | Total requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Policy and template | 3 × 3 | 4,096 | 4,096 | 2,048 | 589,824 |
| Model | 5 × 3 | 1,024 | 1,024 | 512 | 245,760 |

The three policy arms are weighted acquisition with template checks, mean-only selection with the checks, and weighted acquisition without checks on either initialization or updates. The five model arms each use weighted acquisition and template checks. Model runs use the first 1,024 entries of their seed's ordered random draw. Only a matched fresh initialization can be shared. Later rounds select, dock and score their own compounds.

### Share matched initial measurements once

```bash
a=runs/configs/policies/comparisons.json
m=runs/configs/models/models.json
donors=(STK33_weighted_73001 STK33_weighted_73002 STK33_weighted_73003)
aldock study "$a" run --names "${donors[@]}" --cycle 0 --through 0 --workers 16
aldock share-initial "$a" "$m" --dry-run
aldock share-initial "$a" "$m"
aldock share-initial "$a" "$a"
aldock study "$m" run --cycle 1 --workers 16
aldock study "$a" run --cycle 1 --workers 16
```

The donor must have the same ordered structural rows, sampling configuration, receptor, template, CNN packet boundaries and executable digests. Each recipient recomputes its training membership. Matching removes 39,936 duplicated initialization requests across the prospective comparisons. Together with discovery, the full design has 1,007,616 logical requests and 967,680 physical attempts when shared. Each includes preparation failures. These are budget calculations.

### Summarize completed comparisons

```bash
aldock outcomes runs/configs/policies/comparisons.json runs/analysis/policies
aldock outcomes runs/configs/models/models.json runs/analysis/models --models
```

Report every replicate and the between-seed sample SD. The reference for high scores is the initial random sample's top decile within seed. A cumulative count at that fixed cutoff has a known query denominator. The number of high scorers in the entire unqueried catalogue is unknown. A separate within-arm decile reproduces a trajectory statistic, whose endpoint depends on its own definition. Describe it as such. Include the Vina energy threshold and heavy-atom-stratified comparisons as diagnostics. The ungated arm's validation marks are calculated after scoring for this analysis.

For the prospective scatter plots use each model's median-ρ seed and publish the predictions from every seed. Analyze queries with both an archived prior prediction and a docking score, regardless of template outcome. Include failed attempts in yield denominators. Methods can sample different chemistry. Their prospective scatter plots answer a different question from common-fold cross-validation. Shared elapsed times include other concurrent jobs and cannot be added across arms.

## Finite-cohort diagnosis

```bash
aldock ablate runs/independent/STK33/panel.csv runs/analysis/finite --device cuda
```

Reuse the **uniform observed initial cohort** for a fixed-population test. Hold out 10% for evaluation, give each arm 1,024 identical initial queries and hide other scores until queried. Let B equal 1% of cohort size rounded to the nearest integer. Request 2B and add at most B labels per update for 15 rounds. Keep the initial undisclosed cohort's upper-decile cutoff fixed, including ties. Its size is known, so cumulative recall is defined. Track recall of high-scoring template passers separately.

Use the three acquisition arms with two controls, uniform random selection and descending heavy-atom count. The controls quantify the contribution of sampling and molecular size to retrieval. All models trained on CNNaffinity prioritize larger values. Finite-cohort results are excluded from experimental nominations. The three overlapping partitions quantify computational variation within this cohort. They do not provide independent biological replicates. The `replay` command and CPU `demo` are additional software diagnostics with separate formats.
