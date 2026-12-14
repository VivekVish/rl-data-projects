# Spec: runlab compare and checks (understand what changed, fast)

Files you own: `src/runlab/compare.py`, `src/runlab/checks.py`, `tests/test_runlab_compare_checks.py`.

`runlab` must not import torch or anything from `openeval` / `posttrain`. Read `src/runlab/store.py` and `src/runlab/stats.py` first and use `runlab.stats` for all statistics.

A run's `samples.jsonl` has one row per evaluated item: `item_id`, free-text fields (for example `source`, `output`, `reference`) and numeric metric fields. Two runs evaluated on the same items are compared *paired* on `item_id`.

## compare.py
```python
def numeric_fields(rows: list[dict]) -> list[str]
```
Names of fields that are numeric (int/float, not bool) in at least 90% of rows where present, excluding `item_id`. Stable order of first appearance.

```python
def paired_table(a: RunView, b: RunView, metrics=None, *, n_boot=10_000, seed=0, table="samples") -> dict
```
Join `a` (treatment) and `b` (baseline) on `item_id`; for each metric present in both, `runlab.stats.paired_diff(a_vals, b_vals)` (difference = a minus b). Returns `{"a": a.id, "b": b.id, "n_joined", "only_in_a", "only_in_b", "rows": [ {metric, n, mean_a, mean_b, diff, lo, hi, p_value, p_holm, d_z, wins, ties, losses} ... ]}` where `p_holm` is the Holm adjustment across the metrics in this table. Rows where either side is missing or non-finite for a metric are dropped for that metric.

```python
def group_table(runs_a: list[RunView], runs_b: list[RunView], metrics=None, *, pair_on="seed") -> dict
```
Several seeds per arm. Pair runs by `tags[pair_on]` (both arms must have the same set of tag values; raise a clear error otherwise). For each metric build the matrix `D[seed, item]` of paired differences (a minus b) over the items common to every run, and report `runlab.stats.crossed_ci(D)`: `diff`, `lo`, `hi`, `se`, `df`, `v_seed`, `v_item`, `v_resid`, plus `seed_means` (the per-seed mean differences, descriptive) and `mde` = `runlab.stats.mde_from_se(se, df)`. Seeds scored on one shared test set are crossed with items; a bootstrap over items alone ignores seed variance and a "positive in every seed" rule passes noise about one time in eight with three seeds, so neither is offered. `p_value` = two-sided t-test of the mean against 0 with that `se` and `df`; `p_holm` across the metrics in the table. With one seed per arm this reduces to the paired t-interval over items, and the result says `n_seeds == 1`.

```python
def top_movers(a: RunView, b: RunView, metric: str, k=10, *, text_fields=("source", "output", "reference")) -> dict
```
`{"improved": [...], "regressed": [...]}`: the `k` items with the largest positive and negative `a - b` on `metric`, each `{item_id, delta, a: value, b: value, fields: {name: {"a": ..., "b": ...}}}` with the text fields from both runs, so a researcher can read why the number moved.

```python
def scoreboard(runs: list[RunView], metrics: list[str], *, baseline: RunView | None = None, n_boot=5000, seed=0) -> list[dict]
```
One row per run: `run_id`, `name`, `tags`, `n`, and for each metric `mean`, `lo`, `hi` (`runlab.stats.bootstrap_ci`), plus `diff`, `diff_lo`, `diff_hi`, `p_value` versus `baseline` when given (paired on common items).

```python
def render_table(rows: list[dict], columns: list[str | tuple[str, str]], *, fmt="markdown" | "plain", floatfmt=".3f") -> str
```
Small formatter used by the CLI (no third-party table library). A column may be `(key, header)`.

## checks.py
Automatic flags that point a researcher at the thing worth reading first.
```python
@dataclass(frozen=True)
class Flag:
    severity: str      # "info" | "warn" | "alert"
    code: str          # stable identifier, e.g. "proxy_heldout_divergence"
    message: str       # one sentence a human can act on, with the numbers
    evidence: dict

def check_run(view: RunView, *, baseline: RunView | None = None, text_field="output", proxy_metric: str | None = None,
              heldout_metrics: Sequence[str] = (), guardrails: dict[str, tuple[float | None, float | None]] | None = None,
              length_field: str | None = None, n_boot=2000, seed=0) -> list[Flag]
```
Detectors (each a small private function; return flags sorted alert, warn, info):
- `run_not_completed` (alert): status is failed/interrupted/running; include the error type and message.
- `non_finite_metric` (alert): any `nan`/`inf` in `metrics.jsonl` values; name the metric and first step.
- `diverging_curve` (warn): for any metric whose name contains `loss`, the last value is more than 3x its minimum and above its first value.
- `grader_errors` (warn if more than 1% of samples carry a non-empty `_errors` field, alert above 10%).
- `empty_outputs` (alert if more than 5% of `text_field` values are empty or whitespace).
- `output_collapse` (alert if the most common non-empty output accounts for more than 20% of samples; warn above 5%): the policy says the same thing regardless of input.
- `length_drift` (warn; needs `baseline`): median word count of `text_field` (or `length_field` if given) differs from the baseline's by more than a factor of 1.5 either way.
- `guardrail_violation` (alert; needs `baseline` and `guardrails`): for each `metric: (max_drop, max_rise)`, paired mean change versus baseline is below `-max_drop` or above `max_rise` (None disables a side) AND the 95% CI of the change excludes 0.
- `spec_violations` (warn; alert when it also exceeds the baseline's rate by more than 3 points): share of samples with a field `spec_ok` equal to false/0 is above 5 percent. Outputs that break the task's stated format (too long, copied from the input, cut off) are not summaries, whatever a learned grader says about them.
- `unfinished_outputs` (warn): share of samples with a field `finished` equal to false/0 is above 2 percent (generation hit the token cap).
- `out_of_support` (warn; needs `support: dict[field, (lo, hi)]`): more than 10 percent of samples have a value outside the given range for some field. Used with the range of `len_words` and `copied5` over the human-rated summaries: a learned grader has no validity evidence for outputs outside the region where it was validated.
- `proxy_heldout_divergence` (alert; needs `baseline`, `proxy_metric`, `heldout_metrics`): the proxy improved (paired CI lower bound above 0) while a held-out metric did not improve (its CI upper bound is at or below 0 gives "alert: got worse"; CI spans 0 gives "warn: no detectable improvement"). This is the reward-overoptimization alarm: the number being optimized went up and an independent measure of the same quality did not. To compare magnitudes across metrics report each change in units of the baseline's across-item standard deviation.
- `metric_missing` (info): a requested metric is absent from samples.
`check_run` must never raise on missing optional pieces (no samples, no metrics file); it reports what it could check.

## Tests (fast, synthetic runs written with `RunStore` in `tmp_path`)
`numeric_fields` ignores text and booleans; `paired_table` recovers a planted difference with the right sign, handles partially overlapping item sets and reports the counts, and its Holm values match `runlab.stats.holm`; `group_table` with 3 seeds per arm recovers a planted difference, its interval is wider than the single-seed item-only interval when seeds disagree, it reports the variance components and per-seed means, and it raises when the two arms have different seed tags; `top_movers` returns the planted extreme items with both runs' text; `scoreboard` rows and baseline differences; `render_table` in both formats; each detector fires on a run constructed to trigger it and stays silent on a healthy run (one test per detector); `proxy_heldout_divergence` distinguishes "held-out got worse" from "no detectable improvement" and stays silent when both improve.
