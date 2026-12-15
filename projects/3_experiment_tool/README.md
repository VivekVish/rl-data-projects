# Project 3: `runlab`, a tool to run and understand experiments faster

A small library and command-line tool (4,000 lines, no server, plain files) that the other two projects were run with. It exists because of four things that slow this kind of research down, and each part of it removes one of them:

| What costs time | What `runlab` does about it |
|---|---|
| Rerunning everything after a crash, an edit or one new system | A content-addressed cache at the level of single rows: only missing rows are computed |
| "Which run was that, and what code produced it?" | A run store: the id is a hash of the config; git commit, uncommitted code files and package versions are captured |
| A sweep that dies overnight, or half dies | Resumable sweeps in separate worker processes; failed, interrupted and orphaned runs are detected and can be retried alone |
| Reading means and deciding by eye | Paired comparisons with the right unit of analysis, intervals, multiple-comparison correction, and the rows that moved most, with their text |
| Failures that do not raise an error | Automatic checks on every run: collapse, length drift, broken format, proxy and held-out reward moving apart |
| Human feedback collected ad hoc | A blind pairwise labeling tool whose packs can go to a person or a model, with the key kept apart |

Everything below is real output from this repository.

## Tour

### 1. Describe a sweep, run it, survive failures

The main comparison of Project 2 is this file (`projects/2_training_comparison/sweeps/main.yaml`):

```yaml
name: p2_main
entrypoint: posttrain.train:run      # any function (run, config) -> None
base: {proxy: rm_A, reward_design: gated, steps: 64, seqs_per_step: 32, version: 1}
grid:
  method: [sft_more, bc_filtered, dpo, rloo]
seeds: [0, 1, 2]
overrides:
  - when: {method: dpo}
    set: {lr: 5.0e-05, dpo_beta: 0.1}
env: {RLDATA_THREADS: '2'}
```

```bash
runlab sweep projects/2_training_comparison/sweeps/main.yaml --workers 2
```

Each trial runs in its own process. What decides whether a trial is done is what its run directory says, not the exit code, so the sweep is safe to start again at any time: completed trials are skipped, and `--retry-failed` relaunches the failed, interrupted and orphaned ones.

This was needed. During the pilot the kernel killed two of three training workers for memory (a different job ran beside them). The log of the sweep:

```text
[   118s] end  2/6 p2_pilot/method=bc_filtered/config=far/seed=3 failed 117.513
[   118s] end  3/6 p2_pilot/method=dpo/config=near/seed=3 failed 117.509
pilot: 6 trials, 2 failed, 1887s
```

The two runs were stored as failed with the cause ("worker was killed by signal 9 (SIGKILL), return code -9 without finishing the run") and an alert `run_not_completed`. The same command with `--retry-failed` skipped the four completed trials and reran those two:

```text
[     0s] skip 1/6 p2_pilot/method=bc_filtered/config=near/seed=3 skipped
[   663s] skip 4/6 p2_pilot/method=dpo/config=far/seed=3 skipped
pilot: 6 trials, 0 failed, 861s
```

A run whose worker vanished without a trace (the whole machine restarted) says "running" forever in most homegrown setups. Here a worker writes its process id next to the run, a "running" run without a live worker is reported as stale, and a stale run is retried or rewritten as failed.

### 2. See what exists

```text
$ runlab ls --group p2_pilot --metrics val_r_proxy,val_r_heldout,val_len_words,val_spec_ok
name                                            status     duration  val_r_proxy  val_r_heldout  val_len_words  val_spec_ok
p2_pilot/method=bc_filtered/config=near/seed=3  completed  15.4m          -0.197         -0.305         17.245        0.900
p2_pilot/method=dpo/config=far/seed=3           completed  11.7m           0.408          0.434         23.770        0.860
p2_pilot/method=rloo/config=near/seed=3         completed  17.7m          -0.420         -0.601         16.115        0.895
p2_pilot/method=rloo/config=far/seed=3          completed  17.6m           0.013         -0.109         19.130        0.870
p2_pilot/method=bc_filtered/config=far/seed=3   completed  14.3m          -0.171         -0.253         17.925        0.915
p2_pilot/method=dpo/config=near/seed=3          completed  11.0m           0.239          0.265         21.845        0.865
```

`runlab show <run>` prints the config, tags, status, summary, error and flags of one run.

### 3. Compare arms with the right statistics

<!-- COMPARE -->

### 4. Find out why: the rows that moved

<!-- DIFF -->

### 5. Automatic checks

<!-- CHECK -->

The checks, all computed from the stored rows and curves: `run_not_completed`, `non_finite_metric`, `diverging_curve`, `grader_errors`, `empty_outputs`, `output_collapse` (many prompts, few distinct outputs), `length_drift` against a baseline run, `guardrail_violation`, `spec_violations`, `unfinished_outputs`, `out_of_support` (the policy left the region where the reward model saw data), `proxy_heldout_divergence` (the optimized reward rises while a held-out one does not), and `metric_missing` when a check could not be computed. `runlab check` exits 1 on an alert, so it can gate a pipeline.

### 6. One file to send someone

<!-- REPORT -->

### 7. Blind pairwise labels, from a person or a model

```bash
runlab label projects/2_training_comparison/blind/pack_B.jsonl --out labels_B_me.jsonl \
    --instruction "Which summary would you rather receive if you had missed the chat?"
runlab label-score labels_B_me.jsonl <key outside the repo>/key_B.json --target trained
```

A pack is a JSONL file of pairs (`pair_id`, `source`, `text_1`, `text_2`) in random order with random sides; the key that says which side is which is written separately. Labeling in the terminal is resumable. Scoring reports the win rate with a Wilson interval and the ties. The model judge of Projects 1 and 2 read exactly these files, so a person can label the same packs later and the two can be compared pair by pair.

## The cache, in numbers

Scoring in Project 1 is a table of summaries by graders. Each cell is cached under a key made of the grader's spec (model id, revision, parameters, version, a fingerprint of its source code) and the row's inputs:

```python
cache = Cache("runs/_cache")
scores = cache.map(
    "grade/nli", spec=grader.spec(), items=rows,
    key_fn=lambda r: (r["dialogue"], r["summary"]),
    compute_batch=grader.score_batch, batch_size=32,
)
```

| Event | Without the cache | With it |
|---|---|---|
| First pass over the 1,400 human-rated summaries with 8 graders | 30 min (10,352 cells; the 1,294 distinct summaries are computed once) | same |
| The same command again | 30 min | 3.7 s (10,352 hits, 0 computed) |
| The scorecard job was killed after about an hour, then restarted | start over | finished stages replayed in 0.2 s or less each; 26,542 cells from cache, 3,639 computed |
| The planted-error job was killed, then restarted | start over | 19 s |
| A fifteenth system is added to the scorecard | rescore fourteen | only the new rows |

Rows are appended as each batch finishes, so a crash loses at most one batch. A spec that cannot be serialized in a stable way is rejected instead of being turned into a string, because a string with a memory address in it would silently never hit. A result that records a transient failure (an API error) can be marked so that it is returned but not stored.

## Design decisions

- **Files, not a service.** A run is a directory with `run.json`, `metrics.jsonl` and `samples.jsonl`. Results are committed with the code, diffable, and readable without the tool. The cost: no live dashboard and no queries across thousands of runs.
- **The run id is the hash of the config.** The same config is the same run, which is what makes sweeps resumable. Code is deliberately not in the hash (any edit would orphan every run); a `version` field in the config is bumped when a change to code should invalidate results, and each run records the commit and whether code files were uncommitted.
- **Row-level tables are the primary record.** Summaries are derived from them. Every comparison in the tool joins two runs on the item id, which is what makes paired statistics and "show me the rows that moved" one command each.
- **Statistics are part of the tool.** A comparison prints an interval, a p-value corrected over the metrics shown, and the smallest effect it could have detected. Seeds and items are treated as crossed: three seeds on the same 300 chats are not 900 independent observations.
- **Left out on purpose.** Scheduling across machines, GPU allocation, hyperparameter search strategies, a web app. Each is a product of its own, and none was the bottleneck here.

## Layout and tests

| Module | Lines | What |
|---|---|---|
| `runlab.cache` | 303 | `Cache.map`, `Cache.memo`, spec hashing |
| `runlab.store` | 356 | `RunStore`, `Run` (writer), `RunView` (reader), environment capture |
| `runlab.sweep`, `runlab.worker` | 687 | sweep specs, worker processes, resume and retry |
| `runlab.stats` | 506 | bootstrap and crossed intervals, sign-flip test, Holm, correlations within groups, rater equivalence |
| `runlab.compare` | 461 | paired tables, arm against baseline, top movers |
| `runlab.checks` | 564 | the automatic flags |
| `runlab.report` | 621 | the single-file HTML report |
| `runlab.label` | 207 | blind pairwise packs, labeling loop, scoring |
| `runlab.cli` | 344 | the `runlab` command |

87 tests (`tests/test_runlab_*.py`) cover, among other things: the cache key changes when the spec changes and not when dictionary order does; a killed worker is recorded as failed and retried; statistics against closed-form cases.

## Limits

- One machine. Workers are local processes, and the sweep does not know how much memory a trial needs: the incident above was mine to prevent, the tool only made it cheap.
- The checks are heuristics with thresholds chosen for this task. They are meant to make a person look, not to decide.
- The report is static. It answers the questions asked when it was generated.
