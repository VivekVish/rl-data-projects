# Project 3: `runlab`, a tool to run and understand experiments faster

A small library and command-line tool (4,000 lines, no server, plain files) that the other two projects were run with. It exists because of six things that slow this kind of research down, and each part of it removes one of them:

| What costs time | What `runlab` does about it |
|---|---|
| Rerunning everything after a crash, an edit or one new system | A content-addressed cache at the level of single rows: only missing rows are computed |
| "Which run was that, and what code produced it?" | A run store: the id is the run's name plus a hash of its config; git commit, uncommitted code files and package versions are captured |
| A sweep that dies overnight, or half dies | Resumable sweeps in separate worker processes; failed, interrupted and orphaned runs are detected and can be retried alone |
| Reading means and deciding by eye | Paired comparisons with the right unit of analysis, intervals, multiple-comparison correction, and the rows that moved most, with their text |
| Failures that do not raise an error | Automatic checks on every run: collapse, length drift, broken format, proxy and held-out reward moving apart |
| Human feedback collected ad hoc | A blind pairwise labeling tool whose packs can go to a person or a model, with the key kept apart |

Everything below is real output from this repository.

## Tour

### 1. Describe a sweep, run it, survive failures

The main comparison of Project 2 is this file (`projects/2_training_comparison/sweeps/main.yaml`, shown in compact form; the entrypoint is any function `(config, run) -> None`):

```yaml
name: p2_main
entrypoint: posttrain.train:run
base: {proxy: rm_A, reward_design: gated, steps: 64, seqs_per_step: 32, version: 1}
grid:
  method: [sft_more, bc_filtered, dpo, rloo]
seeds: [0, 1, 2]
overrides:
  - {when: {method: sft_more},    set: {lr: 1.0e-04}}
  - {when: {method: bc_filtered}, set: {lr: 1.0e-04}}
  - {when: {method: dpo},         set: {lr: 5.0e-05, dpo_beta: 0.1}}
  - {when: {method: rloo},        set: {lr: 5.0e-05, kl_coef: 1.0}}
env: {RLDATA_THREADS: '2'}
```

```bash
runlab sweep projects/2_training_comparison/sweeps/main.yaml --workers 2
```

Each trial runs in its own process. What decides whether a trial is done is what its run directory says, not the exit code, so the sweep is safe to start again at any time: completed trials are skipped, and `--retry-failed` relaunches the failed, interrupted and orphaned ones.

This was needed. Project 2 starts its stages through `scripts/p2_run.py`, which writes these files and calls the same `runlab.sweep.run_sweep`. During the pilot, two of three training workers died in the same second, 118 seconds in. A memory monitor that was running at the time shows why: in the 64 seconds before, the machine's available memory fell from 8.5 GB to 2.1 GB (`runs/logs/session/mem_guard.log`, 04:26:51 to 04:27:55; the stage had started at 04:25:58), with three training workers and a Project 1 job running side by side. The log of that stage (`runs/logs/p2_pilot.log`):

```text
[   118s] end  2/6 p2_pilot/method=bc_filtered/config=far/seed=3 failed 117.513
[   118s] end  3/6 p2_pilot/method=dpo/config=near/seed=3 failed 117.509
pilot: 6 trials, 2 failed, 1887s
```

The sweep recorded both runs as failed. For a worker killed by signal 9 the cause it stores reads "worker was killed by signal 9 (SIGKILL), return code -9 without finishing the run", and `runlab check` raises the alert `run_not_completed`. (The two failed records are gone: the rerun overwrote them.) Starting the stage again with `--retry-failed`, with two workers instead of three, skipped the four completed trials and reran those two:

```text
[     0s] skip 1/6 p2_pilot/method=bc_filtered/config=near/seed=3 skipped
[   663s] skip 4/6 p2_pilot/method=dpo/config=far/seed=3 skipped
pilot: 6 trials, 0 failed, 861s
```

A run whose worker vanished without a trace (the whole machine restarted) says "running" forever in most homegrown setups. Here a worker writes its process id next to the run, a "running" run without a live worker is reported as stale, and a stale run is retried or rewritten as failed.

That happened too. The machine was restarted while the third seed of the last sweep was training. Afterwards its run still said "running", with no worker alive. The same command with `--retry-failed` skipped the two finished seeds and started that one again (`runs/logs/p2_explore.log`):

```text
[1/3] skip p2_explore/method=dpo/reward_design=neutral/seed=0 (skipped, was completed)
[2/3] skip p2_explore/method=dpo/reward_design=neutral/seed=1 (skipped, was completed)
[3/3] start p2_explore/method=dpo/reward_design=neutral/seed=2 (p2_explore_method_dpo_reward_design_neutral_seed_2-bfc82e22)
```

### 2. See what exists

The `id` column and the rule under the header are cut here for width:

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

```text
$ runlab compare --group p2_main --by method --baseline sft_more --metrics r_heldout,len_words,spec_ok,nli_faith
arm          metric     n_seeds  n_items  mean_a  mean_b    diff      lo      hi  p_holm    mde  change
-----------  ---------  -------  -------  ------  ------  ------  ------  ------  ------  -----  ------
bc_filtered  r_heldout        3      300  -0.372  -0.476   0.104  -0.096   0.304   0.238  0.271
bc_filtered  len_words        3      300  18.082  16.779   1.303  -0.022   2.629   0.105  1.785
bc_filtered  spec_ok          3      300   0.891   0.952  -0.061  -0.085  -0.037   0.000  0.034  down
bc_filtered  nli_faith        3      300   0.410   0.376   0.034   0.012   0.056   0.013  0.031  up
dpo          r_heldout        3      300   0.343  -0.476   0.819   0.590   1.048   0.000  0.316  up
dpo          len_words        3      300  23.724  16.779   6.946   3.143  10.748   0.013  4.870  up
dpo          spec_ok          3      300   0.876   0.952  -0.077  -0.105  -0.049   0.000  0.040  down
dpo          nli_faith        3      300   0.446   0.376   0.070   0.048   0.092   0.000  0.032  up
rloo         r_heldout        3      300  -0.544  -0.476  -0.068  -0.200   0.064   0.598  0.187
rloo         len_words        3      300  16.733  16.779  -0.046  -0.915   0.824   0.911  1.218
rloo         spec_ok          3      300   0.881   0.952  -0.071  -0.101  -0.042   0.000  0.042  down
rloo         nli_faith        3      300   0.419   0.376   0.042   0.023   0.062   0.000  0.028  up
```

Runs are grouped into arms by a tag, paired with the baseline's runs by seed, and joined on the item id. For each metric the tool builds the matrix of paired differences (seed by chat) and reports:

- `diff`, `lo`, `hi`: the mean difference and a 95% interval that treats seeds and chats as crossed. Three seeds scored on the same 300 chats are not 900 independent observations, and a bootstrap over chats alone ignores that a different seed would have given a different model. The table below is a simulation of that situation (`coverage_sim.py`, 3 seeds by 300 items, 2,000 draws per row, true difference zero): the share of nominal 95% intervals that contain the truth.

  | Where the variance is | `runlab` (crossed) | Bootstrap over items | t-interval over seed means | All cells as independent |
  |---|---|---|---|---|
  | Mostly between seeds | 95.6% | 29.8% | 95.5% | 31.0% |
  | Both | 92.7% | 73.9% | 94.4% | 67.6% |
  | Mostly between items | 95.1% | 93.8% | 83.9% | 82.8% |
  | Neither (noise only) | 98.3% | 95.5% | 95.2% | 95.5% |

  Each shortcut is fine in one regime and badly overconfident in another, and which regime a comparison is in is not known in advance. The crossed interval is the only column that stays between 92 and 99%. In the twelve rows of the real table above, the share of the variance of the mean that comes from seeds runs from 2% (`dpo`, format rule) to 90% (`dpo`, word count), so no single shortcut would have been right for the whole table.
- `p_holm`: the p-value corrected over the metrics shown for that arm, so asking for more metrics costs power.
- `mde`: the smallest true difference this design would detect with 80% power. It turns "no significant difference" into a statement with content: `bc_filtered` is not distinguishable from `sft_more` on the held-out reward, and the comparison could only have seen a difference of 0.27 or more.
- `change`: filled in only when the interval excludes zero.

The table reads in a minute: `dpo` is far ahead on the held-out reward and writes 7 more words per summary; `rloo` and `bc_filtered` are level with the baseline; all three reward-driven arms break the format rule more often than `sft_more` does. (Why none of this settles which model is better is the subject of Project 2.)

### 4. Find out why: the rows that moved

```text
$ runlab diff p2_main_method_dpo_seed_0-fae322a8 p2_main_method_sft_more_seed_0-dac74eee \
      --metrics r_heldout,len_words,spec_ok,nli_faith --movers r_heldout -k 2
p2_main_method_dpo_seed_0-fae322a8 minus p2_main_method_sft_more_seed_0-dac74eee: 300 joined items (only in A 0, only in B 0)
metric       n  mean_a  mean_b    diff      lo      hi  p_value  p_holm  wins  ties  losses
---------  ---  ------  ------  ------  ------  ------  -------  ------  ----  ----  ------
r_heldout  300   0.290  -0.460   0.750   0.576   0.925    0.000   0.000   221    10      69
len_words  300  23.253  17.240   6.013   5.187   6.860    0.000   0.000   239    19      42
spec_ok    300   0.870   0.943  -0.073  -0.117  -0.033    0.001   0.001    10   258      32
nli_faith  300   0.439   0.374   0.065   0.040   0.091    0.000   0.000   185     1     114

improved on r_heldout:
  13829438  delta +4.096  (A 1.691, B -2.405)
    A: Rachel's aunt was in an accident. Some jackass was speeding and didn't see the red light. Some jackass is going to pay for rehabilitation. Jessica will give her aunt a hug.
    B: Rachel's aunt was in an accident. Some jackass was speeding and didn't see the red light. Some jackass is gonna pay for rehabilitation. Jessica will hug Rachel.
  13680873  delta +3.913  (A 1.508, B -2.405)
    A: Darcy has never been to Egypt. Adam has only been to a few countries. Aaron has a connecting flight in Cairo. Darcy thinks he should be worthwhile.
    B: Aaron has a connecting flight in Cairo and should be worthwhile for Darcy.

regressed on r_heldout:
  13728067  delta -3.897  (A -2.405, B 1.492)
    A: Grace has a hand sanitizer by the restrooms. Mike will get to it right away.
    B: Grace and Mike have a hand sanitizer in the restroom. Mike will get to the restroom right away.
  13862791  delta -3.851  (A -2.405, B 1.446)
    A: Robin is looking for a poker platform. Jacks played on it several times. He made a few bucks on it. Jacks will send him links to some good sites.
    B: Robin wants to know about the Bulls Eye poker platform. Jacks played on it several times. Robin wants to know more about strategy. Jacks will send Robin links to some good sites.
```

Two runs, joined on the item id: a paired table with wins, ties and losses, then the rows that moved most on one metric, with their text. This view is what changed the reading of the result. Every mover shown has a score of -2.405 on one side, which is the fixed score the reward assigns to any output that breaks the format rule (a low one: the 5th percentile of the starting policy's sample scores, so about one valid output of the starting policy in twenty scores below it). Ranked by absolute difference, that is the case for all 10 of the largest differences between these two runs and for 14 of the largest 20. The biggest differences between the two models are not differences in quality that a reward model saw: they are single outputs crossing the format gate (the copy rule in 13 of the 14, a cut-off output in one), sometimes by one word. Nothing in the table of means says so.

### 5. Automatic checks

```text
$ runlab check p2_main_method_dpo_seed_0-fae322a8 --baseline p2_pi0_method_pi0-cd51e382 --proxy r_proxy --heldout r_heldout
severity  code             message
--------  ---------------  -----------------------------------------------------------------------------------------------------------------------------
warn      length_drift     Median word count of 'output' is 22 versus the baseline's 14 (1.57x): outputs got longer, which alone can move graders.
warn      spec_violations  39 of 300 samples (13.0%, baseline 12.3%) break the task's format spec: grader scores for them do not describe valid outputs.

$ runlab check p1_scorecard_constant-c7d0a1e8
severity  code             message
--------  ---------------  ---------------------------------------------------------------------
alert     output_collapse  One output accounts for 300 of 300 samples (100.0%): "I don't know.".

$ runlab check p2_explore2_method_dpo_random_seed_2-3bdccded --baseline p2_pi0_method_pi0-cd51e382 --proxy r_proxy --heldout r_heldout
severity  code                message
--------  ------------------  ---------------------------------------------------------------------------------------------------------------------------
alert     spec_violations     53 of 300 samples (17.7%, baseline 12.3%) break the task's format spec: grader scores for them do not describe valid outputs.
warn      length_drift        Median word count of 'output' is 27 versus the baseline's 14 (1.93x): outputs got longer, which alone can move graders.
warn      unfinished_outputs  32 of 300 samples (10.7%) did not finish: generation hit the token cap and the output is cut off.
warn      repetition          47 of 300 samples (15.7%, baseline 2.0%) repeat themselves: at least 30% of their word trigrams occur earlier in [...]
```

The first run is seed 0 of `dpo`, the arm that gained most reward: the tool says, before anyone reads a number, that its outputs got 57% longer and that length alone can move a grader. The second is the planted "always answer the same thing" candidate of Project 1. The third is the seed of the random-pair control of Project 2 that ran into loops (memo, section 4; the last message is cut here, and goes on to quote the most repetitive output). Its first three flags come from checks that existed before the run. `repetition` was added after it was read: both reward models pay for length, so of the 20 loops that pass the format gate the held-out reward model scored 19 above `pi0`'s shorter summary and the proxy 18 (the other 27 break the format and get the floor). On the 36 completed Project 2 runs that store test outputs (33 training runs and the 3 reranking runs; the 6 pilot runs store none), checked against `pi0`, it fires on this run and no other.

The checks, all computed from the stored rows and curves: `run_not_completed`, `non_finite_metric`, `diverging_curve`, `grader_errors`, `empty_outputs`, `output_collapse` (many prompts, few distinct outputs), `length_drift` against a baseline run, `guardrail_violation`, `spec_violations`, `unfinished_outputs`, `repetition` (outputs that repeat their own word trigrams), `out_of_support` (the policy left the region where the reward model saw data), `proxy_heldout_divergence` (the optimized reward rises while a held-out one does not), and `metric_missing` when a check could not be computed. `runlab check` exits 1 on an alert, so it can gate a pipeline. Two of the checks, `guardrail_violation` and `out_of_support`, need limits that can only be passed from Python (`runlab.checks.check_run`; `runlab.report.build_report` also takes the guardrail limits); no command has an option for them.

### 6. One file to send someone

```bash
runlab report --group p2_main --by method --baseline sft_more \
    --metrics r_heldout,r_proxy,len_words,spec_ok,nli_faith --primary r_heldout \
    --proxy r_proxy --heldout r_heldout --curves probe_r_proxy,probe_r_heldout,probe_len_words \
    --out projects/3_experiment_tool/report_p2_main.html
```

One self-contained HTML file with no external requests: the flags first, then the arms table with the per-seed differences, a forest plot of the primary metric, training curves, the top movers with their text, and for every run the commit it started from and the files that were uncommitted at that moment (a long list is cut to fit; the run's record keeps up to 50). The header names every commit behind the runs, not only the first run's. The one for the main grid is [report_p2_main.html](report_p2_main.html) (59 KB); its top:

![The top of the generated report: alerts, then the arms table](figures/report.png)

### 7. Blind pairwise labels, from a person or a model

```bash
runlab label projects/2_training_comparison/blind/pack_B.jsonl --out labels_B_me.jsonl \
    --instruction "Which summary would you rather receive if you had missed the chat?"
runlab label-score labels_B_me.jsonl <key outside the repo>/key_B.json --target trained
```

A pack is a JSONL file of pairs (`pair_id`, `source`, `text_1`, `text_2`) in random order with random sides; the key that says which side is which is written separately. Labeling in the terminal is resumable. Scoring reports the win rate with a Wilson interval and the ties. The model judges of Project 2 read exactly these files (packs A to K), so a person can label the same packs later and the two can be compared pair by pair.

## The cache, in numbers

Scoring in Project 1 is a table of summaries by graders. Each cell is cached under a key made of the grader's spec (grader name, model id or checkpoint hash, parameters, a version number) and the row's inputs:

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
| The same command again | 30 min | 3.4 s for the whole command, or 11.8 s when the libraries first load from disk (10,352 hits, 0 computed; `runs/logs/p1_score_rerun.log`) |
| The scorecard job was stopped after 18 minutes to free memory for the training runs, then restarted | start over | done 3 min 13 s after the restart: generation and five graders replayed in 0.2 s or less each, the two reward models scored what was left; 26,542 cells from cache, 3,639 computed |
| The planted-error stage, run a second time | recompute every cell | 19 s |
| A fifteenth system is added to the scorecard | rescore fourteen | only the new rows |

Rows are appended as each batch finishes, so a crash loses at most one batch. A spec that cannot be serialized in a stable way is rejected instead of being turned into a string, because a string with a memory address in it would silently never hit. A result that records a transient failure (an API error) can be marked so that it is returned but not stored.

## Design decisions

- **Files, not a service.** A run is a directory with `run.json`, `metrics.jsonl` and `samples.jsonl`. Results are committed with the code, diffable, and readable without the tool. The cost: no live dashboard and no queries across thousands of runs.
- **The run id is the run's name plus a hash of its config.** The same name and config are the same run, which is what makes sweeps resumable. Code is deliberately not in the hash (any edit would orphan every run); a `version` field in the config is bumped when a change to code should invalidate results, and each run records the commit and whether code files were uncommitted.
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

90 tests (`tests/test_runlab_*.py`) cover, among other things: the cache key changes when the spec changes and not when dictionary order does; a worker that dies without finishing its run is recorded as failed, and a failed or stale run is rerun only when retry is asked for; statistics against closed-form cases.

## Limits

- One machine. Workers are local processes, and the sweep does not know how much memory a trial needs: the incident above was mine to prevent, the tool only made it cheap.
- The checks are heuristics with thresholds chosen for this task. They are meant to make a person look, not to decide.
- The report is static. It answers the questions asked when it was generated.
- The cache does not see code. A grader's key holds its parameters and a version number that is bumped by hand; an edit to grader code that changes scores without a bump would be served stale results. `runlab.cache.source_fingerprint` can put a hash of the source into a spec, and the graders here do not use it.
- The checks only know the metrics stored with a run. The failure that mattered most in Project 2, a reward rising while a validated judge saw no change, was invisible to them: both stored rewards rose together, so `proxy_heldout_divergence` stayed silent. It was found by joining judge labels to stored rows and by reading the largest movers. The tool made that quick; nothing automatic flagged it.
