# Spec: meta-evaluation (do the graders agree with human raters, beyond what trivial shortcuts explain?)

Files you own: `src/openeval/metaeval.py`, `tests/test_openeval_metaeval.py`.

Purpose: given human-rated outputs (`openeval.data.RatedOutput`, from DialSummEval or SummEval) and automatic metric columns aligned with them, quantify how well each metric tracks each human target, with uncertainty, relative to one more human rater and relative to trivial baselines. No models here: this module consumes score arrays. Read `docs/ARCHITECTURE.md` first, in particular "Facts about the data that shape the design". Use `runlab.stats` (`corr`, `demean_by_group`, `human_equivalent_raters`, `system_level_corr`, `holm`) instead of re-implementing them; numpy and scikit-learn are available.

Why the design is what it is (measured on DialSummEval, corrected labels):
- Half of the variance of the human scores is between systems, almost all of it two weak systems. A lookup table that scores a summary with its system's mean rating on other dialogues reaches 84 to 119 percent of a held-out human on pooled correlation. So pooled and system-level numbers cannot tell a quality grader from a system recognizer.
- Log word count alone correlates 0.57 with human relevance within a dialogue among the nine neural systems; a held-out human reaches 0.51. So a relevance number without length control cannot tell a quality grader from a word counter.
- A reward model must rank several samples of ONE policy for the same chat. The matching granularity is: same dialogue, similar systems.

Hence one **confirmatory statistic** per (grader, target), everything else descriptive.

## Targets and raters
```python
def human_target(rows, target) -> np.ndarray                 # annotator mean per row (r.mean(target))
def rater_matrix(rows, target) -> np.ndarray                 # [n_rows, n_raters] from r.rater_scores(target)
def subset_mask(rows, systems) -> np.ndarray                 # boolean mask: r.system in systems
```
`target` is any name accepted by `RatedOutput.mean` (`consistency`, `relevance`, `content`, `form`, the four raw dimensions).

## The within-dialogue statistic
```python
def within_corr(x, y, groups, covariate=None) -> float
```
Pearson correlation between `x` and `y` after subtracting each group's (dialogue's) mean from both. With `covariate` (for example log word count): also subtract group means from the covariate, regress the demeaned `x` and the demeaned `y` on it (one pooled slope each, ordinary least squares without intercept) and correlate the two residuals. Rows where `x`, `y` or the covariate is non-finite are dropped. Returns `nan` if either side has zero variance.

```python
def confirmatory(rows, score, target, *, systems=DSE_NEURAL9, n_boot=2000, seed=0, alpha=0.05) -> dict
```
Restrict to `systems` (pass `None` for all rows). With `g` = dialogue ids (`input_id`), `w` = log(1 + whitespace word count of `output`), `H` = rater matrix, and for each held-out rater `i` the panel `P_i` = mean of the other raters:
- `plain` = mean over i of `within_corr(score, P_i, g)`
- `partial` = mean over i of `within_corr(score, P_i, g, covariate=w)`   (the confirmatory statistic)
- `human_plain`, `human_partial` = the same two with rater i's own scores in place of `score` (how well one more human predicts the panel)
- `r1` = mean over rater pairs of `within_corr(H[:, a], H[:, b], g)` (single-rater reliability at this granularity)
- `q` = `plain / human_plain`, `k_star` = `runlab.stats.human_equivalent_raters(q, r1)`; and `q_partial` = `partial / human_partial`.
- `full_plain`, `full_partial` = `within_corr(score, mean of all raters, g[, w])` (the conventional number, reported for context).
- Cluster bootstrap over dialogues (resample dialogue ids with replacement, keep all rows of a drawn dialogue, give each drawn copy its own group label, recompute everything inside the resample): percentile intervals `plain_lo/hi`, `partial_lo/hi`, `k_star_lo/hi`, and for the difference to a human `partial_minus_human_lo/hi`.
- Also return `n`, `n_dialogues`, `n_nan` (rows dropped for a non-finite score), `target`.
Evaluating the grader and the held-out human against the same leave-one-out panel is what makes "this grader is worth k human raters" a fair statement; correlating a grader with the 3-rater mean and a human with a 2-rater mean would not be.

Reference values to test against (real data, `load_dialsummeval()`, `DSE_NEURAL9`): `human_plain` / `human_partial` is about 0.52 / 0.52 for consistency, 0.58 / 0.33 for relevance, 0.57 / 0.51 for content. `r1` is about 0.43 for consistency and 0.495 for relevance. With `score` = log word count and target relevance, `q` is about 1.15 and `k_star` about 1.9 (a word counter is "worth" almost two human raters on relevance until length is partialled out, which is the whole point of the partial statistic). These were computed by an independent reviewer; use a tolerance of 0.03 on correlations and 0.3 on `k_star`. If your implementation disagrees beyond that, investigate before loosening the test, and report any remaining disagreement.

## Pairwise accuracy without circularity
```python
def loo_pairwise_accuracy(rows, score, target, *, systems=None, min_gap=1.0, n_boot=1000, seed=0) -> dict
```
For each held-out rater i: take all same-dialogue pairs of rows (within `systems`) whose absolute gap on the mean of the OTHER raters is at least `min_gap`; the grader gets 1 for ordering the pair like that panel, 0.5 for a tie in its own scores, 0 otherwise; the held-out rater i is scored on the same pairs the same way. Micro-average over pairs, then average over i. Returns `acc`, `human_acc`, `n_pairs` (mean over i), `acc_lo/hi` (cluster bootstrap over dialogues). Selecting pairs with a panel that excludes the rater being scored avoids inflating the human benchmark. Reference values (corrected labels, all 14 systems, `min_gap=1.0`): `human_acc` about 0.83 for consistency and 0.87 for relevance; on `DSE_NEURAL9` about 0.74 and 0.80 (tolerance 0.03).

## Trivial baselines every table must include
```python
def baseline_scores(rows, target, *, seed=0) -> dict[str, np.ndarray]
```
- `base_words`: log(1 + word count of the output).
- `base_copied5`: `openeval.text.copied_frac(r.source, r.output)`.
- `base_system_lookup`: for each row, the mean human `target` of the same system over all OTHER dialogues (leave-one-dialogue-out). Knows nothing about the summary.
- `base_surface`: out-of-fold predictions (5-fold `GroupKFold` by dialogue) of a ridge regression (`sklearn.linear_model.RidgeCV`, standardized features) on surface features with no access to meaning: log words, compression (output words / source words), `copied5`, extractive coverage (share of output tokens in any shared run, `sum(extractive_fragments) / n_tokens`), share of output tokens that are speaker names, ends-with-terminal-punctuation flag, number of sentences.

## Tables
```python
def validity_table(rows, scores: dict[str, np.ndarray], *, targets=TARGETS, systems=DSE_NEURAL9, include_baselines=True, n_boot=2000, seed=0) -> list[dict]
```
One row per (metric, target): everything from `confirmatory`, plus `pair_acc`, `pair_human_acc`, `pair_n` from `loo_pairwise_accuracy` on the same `systems`, plus three descriptive columns computed on ALL rows: `pooled_r` (Pearson between metric and 3-rater mean), `system_r` (`runlab.stats.system_level_corr`, Pearson), `all_within` (`within_corr` on all systems). Baseline rows carry `is_baseline=True`. Add `p_value` for the confirmatory statistic (two-sided, from the bootstrap distribution: `2 * min(P(draw <= 0), P(draw >= 0))`, floored at `1 / n_boot`) and `p_holm` across the non-baseline metrics within each target.

```python
def compare_metrics(rows, scores, target, *, systems=DSE_NEURAL9, statistic="partial", n_boot=2000, seed=0) -> dict
```
Paired cluster bootstrap: in each resample compute `statistic` for every metric on the same drawn dialogues. Returns `{"p_best": {metric: share of resamples where it is the highest}, "diff": {(a, b): {"diff", "lo", "hi"}} for every ordered pair a < b in the given order}`. Overlapping intervals are not a test of a difference; this is.

```python
def admission(table, *, baseline="base_surface") -> list[dict]
```
Pre-declared rule for letting a grader into the scorecard: for each (metric, target) row that is not a baseline, `admitted = partial_lo > 0 and partial > (partial of the baseline row for the same target)`. Returns `{metric, target, partial, partial_lo, baseline_partial, admitted, reason}`.

```python
def bias_table(rows, scores, covariates: dict[str, np.ndarray], *, target="content", systems=None) -> list[dict]
```
For each (metric, covariate): `raw_rho` = Spearman(metric, covariate); `partial_rho` = `runlab.stats.partial_corr(metric, covariate, human_target)` (does the metric still move with, say, length once the human rating is held fixed?); `human_rho` = Spearman(human target, covariate).

```python
def as_markdown(rows: list[dict], columns: list[str | tuple[str, str]], floatfmt=".3f") -> str
```
Tidy table for reports; a column may be `(key, header)`.

## Tests
Pure tests on synthetic `RatedOutput` rows (for example 40 dialogues x 9 systems, 3 raters = latent quality + independent rater noise, with output word counts you control):
- a metric equal to the latent quality has `q` above 1 and `k_star` above 1; a noisy copy of one rater's view has `k_star` below 1;
- a metric equal to log word count, when length drives the human target, has high `plain` but `partial` near 0; a real quality metric keeps its `partial`;
- a dialogue-difficulty confound inflates `pooled_r` but not `plain`;
- `base_system_lookup` scores high on `pooled_r` and near 0 on the confirmatory statistic when systems differ only in mean;
- `loo_pairwise_accuracy` is 1.0 for the panel itself and about 0.5 for noise; ties count 0.5;
- `admission` rejects a metric that does not beat the surface baseline; `compare_metrics` gives `p_best` near 1 to a clearly better metric and a difference interval that excludes 0;
- non-finite scores are dropped and counted; results are deterministic for a fixed seed; interval bounds bracket the point estimate; `as_markdown` has a header and one line per row.
Real-data tests (offline, uses the committed rating file and the cached SAMSum; a few seconds; keep `n_boot` small where intervals are not being tested): the reference values listed above.
