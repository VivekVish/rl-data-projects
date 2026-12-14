# Architecture and conventions

Read this before adding code. It is the contract between the three packages.

## Packages

| Package | Project | Role |
|---|---|---|
| `runlab` | 3 | Experiment tool: cache, run store, sweeps, statistics, compare/diff, checks, HTML report, CLI. Depends only on numpy, scipy, pandas, pyyaml, click, jinja2. Never imports torch. |
| `openeval` | 1 | The evaluation: data and splits, task definition, systems (things that produce summaries), graders (things that score them), meta-evaluation against human ratings, probes, scorecard. |
| `posttrain` | 2 | Training on feedback: policy wrapper, methods (sft, bc_filtered, dpo, rloo), evaluation hook, analysis. |

`openeval` and `posttrain` use `runlab` for caching, run records and statistics. `runlab` knows nothing about them.

## Existing foundations (do not change their public behavior without telling the lead)

- `runlab/stats.py`: `bootstrap_ci`, `paired_diff`, `sign_flip_pvalue`, `crossed_ci` (seeds x items interval), `mde_from_se`, `hierarchical_bootstrap`, `corr`, `corr_ci`, `within_group_corr`, `system_level_corr`, `pairwise_accuracy`, `partial_corr`, `demean_by_group`, `human_equivalent_raters`, `holm`, `mde`, `required_n`.
- `runlab/cache.py`: `Cache(root)` with `memo(namespace, spec, fn)` (stage level), `map(namespace, spec, items, key_fn=, compute_batch=, batch_size=, skip_if=)` (row level), `path_for(namespace, spec, suffix)`; `digest`, `canonical_json`, `source_fingerprint`.
- `runlab/store.py`: `RunStore(root)`, `store.start(name, config, group=, tags=)` returns a `Run` (context manager) with `log(step, **metrics)`, `log_samples(rows)` (each row needs `item_id`), `summary(**scalars)`, `save_json(name, obj)`, `artifact_path(name)`; `store.get(run_id)` returns a `RunView` with `.config .summary .tags .status .metrics() .samples() .samples_by_id() .load_json(name)`; `store.list(name=, group=, status=, tags=)`.
- `openeval/paths.py`: `REPO_ROOT`, `DATA_DIR`, `RUNS_DIR` (`runs/`), `CACHE_DIR` (`runs/_cache`), `setup_hf_env()`.
- `openeval/data.py`: `Example(id, source, reference)`; `RatedOutput(item_id, input_id, system, source, output, reference, ratings, dataset, raw_output, raw_ratings)` with `.mean(target)` and `.rater_scores(target)` where target is a rated dimension or a composite (`content` = consistency and relevance, `form` = coherence and fluency); `DIMENSIONS`, `TARGETS = (consistency, relevance, content, form)`, `DSE_SYSTEMS`, `DSE_EXTRACTIVE`, `DSE_WEAK`, `DSE_NEURAL9`; loaders `load_samsum(split)`, `load_dialsummeval(normalize=True, fix_labels=True)`, `load_summeval()`; fixed splits `dse_halves()`, `dse_pilot()`, `samsum_eval_set(n=300)`, `samsum_val_set(n=200)`, `feedback_prompts()`, `samsum_train_pool()`, `two_reference_set()`.
- `openeval/text.py`: `split_sentences`, `words`, `ngrams`, `dialogue_turns`, `speakers`, `detokenize`, `normalize_summary`, `extractive_fragments`, `copied_frac(source, summary, min_span=5)`.
- `openeval/task.py`: `INSTRUCTION`, `MAX_SUMMARY_WORDS` (50), `MAX_COPIED_FRAC`, `COPY_MIN_SPAN`, `MAX_NEW_TOKENS` (72), `seq2seq_prompt(source)`, `chat_messages(source)`, `spec_check(source, output, finished=True)` (the deterministic format gate), `spec_ok`, `RUBRIC`, `JUDGED_DIMENSIONS`, `task_spec()`.
- `openeval/hf.py`: `autocast(enabled)`, `set_threads(n)`, `seed_everything(seed)`, `MODELS` (ids of every model in the local cache).
- `openeval/graders/base.py`: `Item(source, output, reference, item_id)`, `Grader` (abstract: `name`, `requires_reference`, `batch_size`, `spec()`, `score_batch(items)`, `metrics`, `close()`), `score(grader, items, cache)`, `score_all(graders, items, cache)`, `ERROR_KEY`.

## Facts about the data that shape the design (measured; see `tests/test_openeval_data.py`)

- In the released DialSummEval ratings the third annotator's consistency and relevance columns are exchanged. The loader corrects this by default and keeps the released values in `raw_ratings`.
- The human raters scored transcript excerpts very highly (LONGEST-3 has the highest content score of all 14 systems, above the human reference; whole-chat copies average 4.7 consistency and 4.9 relevance). The rubric has no concision dimension. So the task instruction states a 50-word budget and a no-copy rule and `task.spec_check` enforces them; quality graders are never asked to penalize length or copying.
- Two weak systems (PGN, Transformer) carry about half of the rating variance, and summary length alone predicts human relevance about as well as a human rater does. Any grader-validity number must therefore be reported within dialogue, on the nine pretrained abstractive systems (`DSE_NEURAL9`), with length partialled out, next to trivial baselines.
- Released reference summaries are lowercased and several systems have tokenized punctuation. All text is passed through `normalize_summary` and references are restored from SAMSum, so graders cannot score formatting that identifies a system.

## Conventions

- **Text**: a dialogue (`source`) is one turn per line, `Name: utterance`. Summaries are plain prose and every summary, whatever produced it, goes through `openeval.text.normalize_summary` before it is graded or stored.
- **Metric names** are flat, lowercase, globally unique: `rouge_l`, `len_words`, `faith_nli`, `rm_overall`, `judge_qwen15_consistency`. Higher is better unless the name says otherwise (`len_words`, `compression`, `copied5` are descriptive, not better/worse).
- **Cache keys**: a grader or system `spec()` must contain everything that determines its output: model id, prompt or template text, decoding parameters, max lengths, dtype, and an integer `version` that you bump when logic changes. Never put objects in a spec.
- **Errors are not scores**: infrastructure failures return `{"_error": "..."}` and are never cached (see `graders/base.py`).
- **Determinism**: seed everything; sort anything whose order reaches a model or a result file.
- **Models**: load only ids listed in `openeval.hf.MODELS`; they are in the local cache and the process runs offline (`HF_HUB_OFFLINE=1`). Do not download anything. Use `with autocast():` for FLAN-T5 and the MiniLM/DistilRoBERTa cross-encoders; float32 for Qwen, SmolLM2 and DeBERTa. Always `model.eval()` and `torch.no_grad()` for inference. Free models in `close()`.
- **Dialogue truncation**: when a pair must be truncated, truncate the dialogue, never the summary.
- **No blended headline numbers**: report atomic metrics; composites are computed at analysis time from stored columns.

## Tests

- Tests live in `tests/test_<package>_<module>.py`, run offline, and must be fast: pure-logic tests use stubs or tiny inputs.
- Tests that load a real cached model are marked `@pytest.mark.slow`, call `torch.set_num_threads(1)`, and use at most a handful of short inputs so each finishes in a few seconds.
- Run only your own test file while developing: `OMP_NUM_THREADS=1 .venv/bin/python -m pytest tests/test_x.py -q`. The machine has 4 cores shared with other work, so do not start long or multi-threaded jobs.
- `.venv/bin/ruff check <your files>` must pass (line length 110).

## Style

- Docstrings say what and why, including the measurement caveat when there is one. No narration of the obvious.
- Type hints on public functions. `from __future__ import annotations` at the top.
- Never use em dashes or en dashes in prose, comments or docstrings; use commas, colons or parentheses.
- Keep modules small and dependency-light. Do not add new third-party dependencies.
