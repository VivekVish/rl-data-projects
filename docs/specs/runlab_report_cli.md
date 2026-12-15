# Spec: runlab report, command line and blind pairwise labelling

Files you own: `src/runlab/report.py`, `src/runlab/cli.py`, `src/runlab/label.py`, `tests/test_runlab_report_cli.py`.

`runlab` must not import torch, matplotlib or anything from `openeval` / `posttrain`. Read `src/runlab/store.py`, `src/runlab/compare.py`, `src/runlab/checks.py`, `src/runlab/sweep.py` and `src/runlab/cache.py` first and build on them; do not re-implement statistics (use `runlab.stats` and `runlab.compare`).

Purpose: after a sweep finishes, a researcher should get from "runs are done" to "I know what changed, whether it is real, and which examples to read" in one command.

## label.py (blind pairwise preference)
A check that does not descend from any automatic grader: a person (or an independent model) sees the input and two outputs in random order and says which is better, without knowing which system wrote which.
```python
def make_pack(pairs: Sequence[dict], *, seed: int) -> tuple[list[dict], dict, dict]
```
`pairs`: dicts with `pair_id`, `source`, `a_text`, `b_text`, `a_label`, `b_label` (labels name the systems, for example `"rloo"` and `"pi0"`) and optional `meta` (kept in the key only). Side is randomized per pair with `random.Random(f"{seed}:{pair_id}")`. Pairs whose two texts are identical after `str.strip()` are dropped. Returns `(pack, key, info)`: `pack` rows are `{"pair_id", "source", "text_1", "text_2"}` in a seeded shuffled order and contain nothing that identifies a system; `key` is `{pair_id: {"1": label, "2": label, "meta": ...}}`; `info` is `{"n_pairs", "n_dropped_identical"}`.
```python
def write_pack(pack_path, key_path, pairs, *, seed) -> dict      # writes JSONL pack and JSON key, returns info
def read_labels(path) -> list[dict]                               # rows {"pair_id", "choice": "1" | "2" | "tie"}; last entry per pair wins
def score_pack(labels, key, *, target: str, strata: dict[str, str] | None = None) -> dict
```
`score_pack`: over labelled pairs that involve `target`: `n`, `wins`, `losses`, `ties`, `tie_rate`, `win_rate` = wins / (wins + losses), `lo` / `hi` = Wilson 95% interval for it, `p_value` = exact two-sided binomial test of wins against 0.5 among non-ties (`scipy.stats.binomtest`), `n_unlabelled`. With `strata` (pair_id -> stratum name) also `by_stratum: {name: {n, wins, losses, ties, win_rate}}`.
```python
def label_loop(pack, labels_path, *, read=input, write=print, instruction: str = "") -> int
```
Terminal loop: for each pair not yet in `labels_path`, show the instruction, the source and the two texts, accept `1`, `2`, `t` (tie), `s` (skip), `q` (quit); append each answer to `labels_path` immediately (resumable). Returns the number of pairs labelled in this call. `read` and `write` are injectable for tests.

## report.py (self-contained HTML)
```python
def build_report(store, *, group: str | Sequence[str], by: str, baseline: str, metrics: Sequence[str], pair_on="seed",
                 primary: str | None = None, proxy_metric: str | None = None, heldout_metrics: Sequence[str] = (),
                 guardrails: dict | None = None, curves: Sequence[str] = (), movers_metric: str | None = None, k: int = 4,
                 title: str | None = None, notes: str = "", generated_at: str | None = None) -> str
def write_report(path, store, **kwargs) -> Path
```
Runs are the completed runs of `group` (one name or several), split into arms by `tags[by]`; `baseline` names the reference arm. Sections, in this order:
1. **Header**: title, one line of provenance (group, number of runs by status, git commit of the first run if recorded in its metadata, `generated_at` if given; do not call the clock yourself in `build_report` so output is reproducible).
2. **Read this first**: flags from `runlab.checks.check_run` for every non-baseline run against the baseline run with the same `pair_on` tag (pass `proxy_metric`, `heldout_metrics`, `guardrails`); group identical codes per arm ("3 of 3 seeds"), alerts first. If there are no flags say so.
3. **Arms versus baseline**: for each non-baseline arm and metric, `runlab.compare.group_table` (difference, 95% interval, Holm p-value within arm, per-seed means, MDE). One table, arms as row groups. A cell whose interval excludes 0 is marked with text ("up" / "down"), never by color alone.
4. **Forest plot** of the `primary` metric (default: first metric): one row per arm, point and interval, vertical zero line, shared axis. Inline SVG written by hand.
5. **Training curves** for each name in `curves` found in `metrics.jsonl`: small multiples, one panel per metric, one line per run, colored by arm, with a legend. Inline SVG.
6. **Biggest movers** on `movers_metric` (default: primary): for each non-baseline arm, the `k` most improved and `k` most regressed items from the first shared seed (`runlab.compare.top_movers`), showing source (collapsed in a `<details>`), both outputs side by side and the two values.
7. **Runs**: id, arm, seed, status, duration, and the summary values of `metrics` when present.
8. **Footer**: `notes` (plain text, escaped) and the equivalent `runlab report ...` command.
Requirements: one HTML string with inline CSS and inline SVG only (no JavaScript, no external fonts, images or stylesheets, no `http(s)://` resource references); all text from runs is HTML-escaped; readable in light and dark (`prefers-color-scheme`); tables scroll horizontally on narrow screens. Before writing chart or color code, invoke the `dataviz` skill (Skill tool) and follow its palette and mark guidance. Missing optional pieces (no curves, a metric absent from some runs, an arm with a missing seed) must degrade to a visible note, not an exception.

## cli.py (click; entry point `main`, installed as `runlab`)
Global option `--store PATH` (default: env `RUNLAB_DIR`, else `runs`). A RUN argument may be a run id, a unique id prefix, or a unique run name; an ambiguous or unknown reference exits with code 2 and lists candidates.
- `runlab ls [--group G] [--status S] [--tag k=v ...] [--metrics a,b]`: table of runs (id, name, status, duration, chosen summary metrics).
- `runlab show RUN`: config, tags, status, summary, error (if any) and the flags from `check_run`.
- `runlab diff A B [--metrics a,b] [--movers METRIC] [-k N]`: `paired_table` (A minus B) and optionally `top_movers` with texts.
- `runlab compare --group G --by KEY --baseline ARM [--pair-on seed] [--metrics a,b]`: `group_table` of each arm against the baseline.
- `runlab check RUN [--baseline RUN] [--proxy M] [--heldout a,b]`: print flags; exit code 1 if any flag has severity `alert` (so a script can stop on it), else 0.
- `runlab sweep SPEC [--workers N] [--retry-failed] [--dry-run]`: `runlab.sweep.run_sweep` with one progress line per event; exit code 1 if any trial failed.
- `runlab report --group G --by KEY --baseline ARM --metrics a,b --out FILE [--primary M] [--proxy M] [--heldout a,b] [--curves a,b] [--title T]`.
- `runlab cache`: `Cache(<store>/_cache).disk_usage()` as a table.
- `runlab label PACK --out LABELS [--instruction TEXT]` and `runlab label-score LABELS KEY --target LABEL`.
Output is plain text through `runlab.compare.render_table`. No command may print a Python traceback for a user error (unknown run, missing file, bad `k=v`): print one line to stderr and exit 2.

## Tests (fast, synthetic runs written with `RunStore` in `tmp_path`, `click.testing.CliRunner`)
- label: side assignment is seeded, differs across pairs and is roughly balanced over 200 pairs; the pack contains no label strings; identical pairs are dropped and counted; `score_pack` matches a hand-computed Wilson interval and binomial p-value on a small example, handles ties, unlabelled pairs and strata; `label_loop` with scripted input is resumable and honors skip and quit.
- report: with 2 arms x 2 seeds x 12 items and a planted difference, the HTML has every section, names each arm, marks the planted difference as "up", contains at least two `<svg` elements, has no `<script`, no `http://` and no `https://`, and escapes a planted `<b>` in an output text; it still builds when curves are missing and when one seed of one arm is missing.
- cli: each command runs on the synthetic store and prints the expected values; RUN resolution by prefix and by name; exit codes for ambiguous reference (2), alert flags (1), failed sweep (1); `sweep --dry-run` lists trials without creating runs.
