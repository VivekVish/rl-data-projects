# Spec: NLI faithfulness, NLI reference coverage and embedding similarity graders

Files you own: `src/openeval/graders/nli.py`, `src/openeval/graders/embed.py`, `tests/test_openeval_graders_nli_embed.py`.

All three subclass `openeval.graders.base.Grader`. Models are loaded lazily on first `score_batch` and freed in `close()`. Import `openeval.hf` before `transformers` (it configures the offline local cache). Use `with autocast():` from `openeval.hf` for the MiniLM / DistilRoBERTa cross-encoders and the embedding model; float32 (autocast disabled) when `model_id` contains "deberta". Cast logits to float32 before softmax.

Context you need: on this task an off-the-shelf NLI model turned out to be a weak faithfulness grader (pilot: Kendall tau about 0.18 with human consistency, below summary length at 0.21), because chat lines ("Elena: Happy birthday my dear!") do not entail third-person statements in the way MNLI premises do. The grader is still needed: it is the standard baseline, and the validation study must be able to show its weakness and compare variants. Implement it faithfully, do not try to "fix" it with heuristics.

## `NLIFaithfulnessGrader(model_id=MODELS["nli"], name="nli", granularity="document", window_turns=3, max_length=512, pair_batch_size=64)`
SummaC-ZS style, reference-free.
- Split the output into sentences (`openeval.text.split_sentences`). Each sentence is a hypothesis.
- `granularity="document"`: the premise is the whole dialogue (truncate the premise only, `truncation="only_first"`, to `max_length`). `granularity="window"`: premises are sliding windows of `window_turns` consecutive turns (stride 1; a dialogue shorter than the window gives one premise); a sentence's entailment score is the max over windows, its contradiction score is the max over windows.
- Read the label order from `model.config.id2label` (do not hard-code indices). Labels are `contradiction`, `entailment`, `neutral` in some order.
- Metrics: `{name}_faith` = mean over sentences of P(entail); `{name}_faith_min` = min over sentences of P(entail); `{name}_contra` = mean over sentences of P(contradiction).
- Empty output: `{name}_faith = 0.0`, `{name}_faith_min = 0.0`, `{name}_contra = 0.0`.
- All (premise, hypothesis) pairs for a `score_batch` call are flattened and run through the model in chunks of `pair_batch_size`, sorted by length to limit padding, then mapped back.
- `spec()`: version, model_id, granularity, window_turns, max_length.

## `NLICoverageGrader(model_id=MODELS["nli"], name="nlicov", max_length=512)`
Reference-based recall-style metric: does the candidate summary entail what the human reference says?
- `requires_reference = True`. Premise = the candidate output; hypotheses = sentences of the reference.
- Metric: `{name}_ref_cov` = mean over reference sentences of P(entail). Empty output or empty reference gives 0.0.

## `EmbeddingSimilarityGrader(model_id=MODELS["embed"], name="emb", max_length=256)`
- `requires_reference = True`.
- Sentence embedding = attention-mask-weighted mean pooling of the last hidden state of `AutoModel`, L2-normalized (the standard recipe for `sentence-transformers/all-MiniLM-L6-v2`; do not import the `sentence_transformers` package, it is not installed).
- Metrics: `emb_ref_sim` = cosine(output, reference); `emb_src_sim` = cosine(output, source). Empty output gives 0.0 for both.
- Embed each distinct text once per `score_batch` call.

## Tests
Pure tests (no model): pair construction and aggregation with a stub scoring function (make the model call injectable, for example a `_predict(pairs) -> ndarray[n, 3]` method that tests monkeypatch): one sentence vs three sentences, window construction for a 5-turn dialogue with `window_turns=3` (3 windows) and for a 2-turn dialogue (1 window), max-over-windows, empty output, label-order handling when `id2label` is permuted.

Slow tests (`@pytest.mark.slow`, `torch.set_num_threads(1)`, real cached models, 2 to 4 tiny inputs): an entailed paraphrase scores higher `nli_faith` than a contradicted statement for a plain prose premise; `emb_ref_sim` of identical texts is about 1.0 and exceeds that of unrelated texts; results are identical on a second call through `score(grader, items, cache)` and the second call does not load the model.
