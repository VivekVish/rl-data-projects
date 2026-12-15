# Architecture

Three Python packages, one per project, in one repository so that the evaluation, the training comparison and the tool are tested against each other on real runs.

| Package | Project | Role |
|---|---|---|
| `runlab` | 3 | Experiment tool: cache, run store, sweeps, statistics, compare and diff, checks, HTML report, blind labeling, CLI. Imports numpy, scipy, pyyaml and click, and never torch. |
| `openeval` | 1 | The evaluation: data and splits, task definition and format gate, systems (things that write summaries), graders (things that score them), validation against human ratings, planted-error probes. |
| `posttrain` | 2 | Training on feedback: policy wrapper, reward designs, the methods (`sft_more`, `bc_filtered`, `dpo`, `rloo`) and their controls (`bc_random`, `dpo_random`), evaluation hook, pre-registered analysis. |

`openeval` and `posttrain` use `runlab` for caching, run records and statistics. `runlab` knows nothing about them.

```
scripts/p1_run.py            score -> validate -> raters -> probes -> scorecard        (Project 1)
scripts/p1_claude_pack.py    blind packs of human-rated summaries for a model judge
scripts/judge_systems.py     blind packs of system outputs or planted errors for a judge
scripts/p1_train_reward_models.py, p2_train_pi0.py, p2_prepare.py  reward models, starting policy, calibration and pools
scripts/p2_run.py            pilot -> select -> main -> reward -> controls -> rerank -> reward2   (sweeps through runlab)
scripts/p2_analyze.py        the registered analysis of Project 2 (results.json, tables.md), from the run store
scripts/p2_blind.py          blind preference packs and the close-reading sheet
projects/1_open_ended_eval/figures.py, tables.py, projects/2_training_comparison/figures.py   figures and tables from result files
projects/2_training_comparison/judge_tables.py, reward_vs_judge.py, gain_decomposition.py, explore_packs.py, explore_arms.py
                             judge evidence and exploratory analyses of Project 2 (added after the main grid)
projects/3_experiment_tool/coverage_sim.py                         coverage of the crossed interval against common shortcuts
runs/                        the run store (small JSON results are committed; model weights and the cache are not)
```

## Data flow

```
SAMSum chats -> systems (reference, extractive baselines, zero-shot and fine-tuned models) -> summaries
                                                                                       |
DialSummEval: 1,400 summaries rated by 3 people -> validation of graders -> which graders may be used
                                                                                       |
                             format gate (rule) + admitted graders + guardrails -> scorecard per system
                                                                                       |
reward models fitted to the ratings (half A: proxy, half B: held out) -> reward designs -> training arms -> same scorecard
```

## Main interfaces

- `runlab.cache.Cache(root)`: `memo(namespace, spec, fn)` for a whole stage and `map(namespace, spec, items, key_fn=, compute_batch=)` for rows. Keys are content hashes of the spec and the item, so adding a grader or a system computes only the new cells and an interrupted job resumes.
- `runlab.store.RunStore(root)`: `store.start(name, config, group=, tags=)` gives a `Run` with `log(step, **metrics)`, `log_samples(rows)`, `summary(**scalars)`, `save_json(name, obj)`. Each run is a directory with its config, git commit, dirty files, timing, status and traceback. `store.get(run_id)` and `store.list(group=, tags=)` read them back.
- `runlab.sweep`: a YAML grid and seeds become deterministic run ids; workers are subprocesses; finished trials are skipped and failed ones can be retried.
- `runlab.stats`: `bootstrap_ci`, `paired_diff`, `crossed_ci` (seeds crossed with items), `within_group_corr`, `partial_corr`, `human_equivalent_raters`, `holm`, `mde`, `required_n`.
- `openeval.graders.base`: `Item(source, output, reference, item_id)` and `Grader` with `spec()`, `score_batch(items)`, `metrics`, `close()`; `score_all(graders, items, cache)`.
- `openeval.task`: the instruction, `spec_check(source, output, finished)` (the format gate) and the rubric text shared by every judge.
- `openeval.metaeval`: the confirmatory statistic, baselines, admission rule and the human-equivalent rater count.
- `posttrain.train.run(config, run)`: one training run of any method, started by a sweep worker; `posttrain.analysis`: endpoints, guardrails, decision rule and predictions of the pre-registration as functions of stored runs.

## Conventions

- **Text.** A chat is one turn per line, `Name: utterance`. Every summary, whatever produced it, goes through `openeval.text.normalize_summary` before it is graded or stored, so no grader can score formatting that identifies a system.
- **Metric names** are flat, lowercase and globally unique (`rouge_l`, `nli_faith`, `rm_A_overall`). No blended headline numbers: composites are computed at analysis time from stored columns.
- **Cache keys.** A grader's or system's `spec()` holds everything that determines its output: model id, prompt text, decoding parameters, maximum lengths, dtype, and a version integer that is raised when its logic changes.
- **Errors are not scores.** An infrastructure failure returns `{"_error": ...}` and is never cached.
- **Determinism.** Everything is seeded, and anything whose order reaches a model or a result file is sorted.
- **Models.** Only ids listed in `openeval.hf.MODELS`, loaded from the local cache with `HF_HUB_OFFLINE=1`. bf16 autocast for FLAN-T5 and the MiniLM and DistilRoBERTa cross-encoders; float32 for Qwen and DeBERTa.
- **Provenance.** A run records the commit it was made from and the files that differed from it when it started (up to 50, the run store excluded). The Project 2 analysis counts only those under `src/`, `scripts/` or `pyproject.toml` as uncommitted code, and reports, for every run, whether its commit descends from the pre-registration commit; it reports such runs and does not refuse them.

## Tests

`tests/test_<package>_<module>.py`, offline. Pure-logic tests use stubs or tiny inputs; tests that load a real cached model are marked `slow`.

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m pytest tests -q -m "not slow"
.venv/bin/ruff check src scripts tests
```
