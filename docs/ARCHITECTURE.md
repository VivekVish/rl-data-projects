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

- `runlab/stats.py`: `bootstrap_ci`, `paired_diff`, `sign_flip_pvalue`, `hierarchical_bootstrap`, `corr`, `corr_ci`, `within_group_corr`, `system_level_corr`, `pairwise_accuracy`, `partial_corr`, `holm`, `mde`, `required_n`.
- `runlab/cache.py`: `Cache(root)` with `memo(namespace, spec, fn)` (stage level), `map(namespace, spec, items, key_fn=, compute_batch=, batch_size=, skip_if=)` (row level), `path_for(namespace, spec, suffix)`; `digest`, `canonical_json`, `source_fingerprint`.
- `runlab/store.py`: `RunStore(root)`, `store.start(name, config, group=, tags=)` returns a `Run` (context manager) with `log(step, **metrics)`, `log_samples(rows)` (each row needs `item_id`), `summary(**scalars)`, `save_json(name, obj)`, `artifact_path(name)`; `store.get(run_id)` returns a `RunView` with `.config .summary .tags .status .metrics() .samples() .samples_by_id() .load_json(name)`; `store.list(name=, group=, status=, tags=)`.
- `openeval/paths.py`: `REPO_ROOT`, `DATA_DIR`, `RUNS_DIR` (`runs/`), `CACHE_DIR` (`runs/_cache`), `setup_hf_env()`.
- `openeval/data.py`: `Example(id, source, reference)`, `RatedOutput(item_id, input_id, system, source, output, reference, ratings, dataset, raw_output)` with `.mean(dim)` and `.overall()`; `load_samsum(split)`, `load_dialsummeval()`, `load_summeval()`, `dse_halves()`, `samsum_eval_set()`, `samsum_val_set()`, `samsum_train_pool()`; `DIMENSIONS`, `DSE_SYSTEMS`, `DSE_EXTRACTIVE`, `detokenize`, `normalize_dialogue`.
- `openeval/text.py`: `split_sentences`, `words`, `ngrams`, `dialogue_turns`, `speakers`.
- `openeval/task.py`: `INSTRUCTION`, `MAX_SUMMARY_WORDS`, `seq2seq_prompt(source)`, `chat_messages(source)`, `RUBRIC`, `task_spec()`.
- `openeval/hf.py`: `autocast(enabled)`, `set_threads(n)`, `seed_everything(seed)`, `MODELS` (ids of every model in the local cache).
- `openeval/graders/base.py`: `Item(source, output, reference, item_id)`, `Grader` (abstract: `name`, `requires_reference`, `batch_size`, `spec()`, `score_batch(items)`, `metrics`, `close()`), `score(grader, items, cache)`, `score_all(graders, items, cache)`, `ERROR_KEY`.

## Conventions

- **Text**: a dialogue (`source`) is one turn per line, `Name: utterance`. Summaries are plain prose.
- **Metric names** are flat, lowercase, globally unique: `rouge_l`, `len_words`, `faith_nli`, `rm_overall`, `judge_qwen15_consistency`. Higher is better unless the name says otherwise (`len_words`, `compression`, `copy_frac` are descriptive, not better/worse).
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
