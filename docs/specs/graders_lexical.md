# Spec: lexical and heuristic graders

Files you own: `src/openeval/graders/lexical.py`, `tests/test_openeval_graders_lexical.py`.

Both graders subclass `openeval.graders.base.Grader`. No models, pure Python (plus `rouge_score`, installed).

## `RougeGrader(name="rouge")`
- `requires_reference = True`. Metrics: `rouge_1`, `rouge_2`, `rouge_l` (F-measure in [0, 1], `rouge_score.rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)`).
- Empty or whitespace-only output scores 0.0 on all three. Empty reference also scores 0.0.
- `spec()`: `{"version": 1, "stemmer": True}`.

## `HeuristicGrader(name="heur")`
Reference-free, deterministic descriptors of the output. These exist because human raters in DialSummEval rewarded transcript excerpts (LEAD-3, LONGEST-3), so "is this a summary or a copy of the chat?" has to be measured separately from quality. Reuse the foundations: `openeval.text.words` (lowercased word tokens), `openeval.text.split_sentences`, `openeval.text.copied_frac`, `openeval.text.extractive_fragments`, `openeval.text.speakers`, `openeval.task.spec_check`.

Metrics (all floats):
- `len_words`: number of whitespace-separated words in the output (the same count `spec_check` uses).
- `n_sentences`: number of sentences (0 for empty output).
- `compression`: `len_words(output) / max(1, len_words(source))` with whitespace words. Lower means more compressed.
- `copied5`: `openeval.text.copied_frac(source, output, 5)`, the share of output tokens inside verbatim runs of 5 or more chat tokens (the copy term of the task's format gate).
- `longest_copied_span`: length in tokens of the longest extractive fragment (`max(extractive_fragments(...))`, 0 if none).
- `copy2`: share of output bigram positions whose bigram occurs anywhere in the source bigram set (0.0 with fewer than 2 tokens). A softer copy measure used as a drift guardrail.
- `repeat3`: share of output trigram positions whose trigram already occurred earlier in the output (0.0 with fewer than 3 tokens). Detects degenerate repetition.
- `has_speaker_labels`: 1.0 if the output contains a transcript-style turn, defined as some speaker name from `speakers(source)` followed by a colon (regex `(^|[\s.!?"'])<escaped name>\s*:`), else 0.0.
- `spec_text_ok`: 1.0 if `spec_check(source, output)` reports no violation (non-empty, at most 50 words, `copied5` at most 0.5), else 0.0. Whether a generated output was cut off at the token cap is a property of the generation, not of the text, so pipelines combine this with the stored `finished` flag.

`spec()`: `{"version": 1, **openeval.task.task_spec()}`.

Provide the bigram and trigram computations as module-level pure functions so they can be unit-tested directly and reused by analysis code.

## Tests (pure, fast)
Cover at least: identical output and reference gives ROUGE 1.0; disjoint gives 0.0; empty output; a verbatim 3-turn excerpt has `copied5` close to 1, `copy2` close to 1, `has_speaker_labels` 1, `spec_text_ok` 0; an abstractive one-sentence summary has `copied5` 0 and `spec_text_ok` 1; a 51-word output fails `spec_text_ok` and a 50-word one passes; a sentence repeated three times gives high `repeat3`; `len_words` and `copied5` agree exactly with `spec_check`; scoring through `openeval.graders.base.score` with a `runlab.cache.Cache(tmp_path)` returns the same values on the second call without calling `score_batch` again; `score_all` with both graders merges columns.
