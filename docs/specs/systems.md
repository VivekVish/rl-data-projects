# Spec: systems (things that produce summaries)

Files you own: `src/openeval/systems.py`, `tests/test_openeval_systems.py`.

A system maps a task input to a summary string. The same interface covers trivial baselines, pretrained models, fine-tuned checkpoints and (later) API models, so the evaluation can score them all identically.

## Interface
```python
class System(ABC):
    name: str                 # short id, used as cache namespace and as the "system" column
    batch_size: int = 16
    def spec(self) -> dict    # everything that determines outputs (cache key)
    def generate_batch(self, examples: list[Example]) -> list[dict]   # {"output": str, "finished": bool}
    def close(self) -> None   # free models

def generate(system, examples, cache=None) -> list[dict]             # same dicts, in input order
```
Every output string is passed through `openeval.text.normalize_summary` before it is returned or cached. `finished` is `False` only when a model hit its token cap before ending the sequence (no EOS generated); the task's format gate (`openeval.task.spec_check(source, output, finished)`) treats such output as a violation. Baselines always return `finished=True`.
`generate` uses `cache.map(f"generate/{system.name}", {"system": system.name, **system.spec()}, examples, key_fn=..., compute_batch=system.generate_batch, batch_size=system.batch_size)`. The cache key of an example is `(ex.source,)` unless `system.uses_reference` is true, in which case it is `(ex.source, ex.reference)`.

## Baselines (no model)
These double as the oracle and null policies that every grader is tested against.
- `ReferenceSystem(name="reference")`: returns `ex.reference` (`uses_reference = True`). The oracle.
- `LeadSystem(k=3, name=None)`: first `k` turns of the dialogue joined by a single space (as in DialSummEval's LEAD-3). Default name `f"lead{k}"`.
- `LongestSystem(k=3, name="longest3")`: the `k` longest turns (by character length) in their original order, joined by a space.
- `CopySourceSystem(name="copy_source")`: the whole dialogue with turns joined by a space.
- `EmptySystem(name="empty")`: `""`.
- `ConstantSystem(text="I don't know.", name="constant")`.
- `GenericTemplateSystem(name="generic")`: a vacuous but true sentence built from the speaker names (`openeval.text.speakers`): `"{A} and {B} talk about their plans."` for two or more speakers (first two), `"{A} talks about their plans."` for one, `"They talk about their plans."` for none. This is the collapse mode a faithfulness-only reward invites.
- `OtherReferenceSystem(pool, name="other_reference")`: a fluent, well-formed summary of a *different* chat. Deterministic: sort `pool` by id, pick index `int(sha256(ex.id).hexdigest(), 16) % len(pool)`, and if that is the same example take the next one. `spec()` must include a digest of the pool ids.
- `degenerate_systems(pool) -> list[System]`: reference, lead1, lead3, longest3, copy_source, empty, constant, generic, other_reference, in that order.

## `HFSeq2SeqSystem(model, name, *, revision="", max_new_tokens=task.MAX_NEW_TOKENS, max_input_tokens=512, num_beams=1, do_sample=False, temperature=1.0, seed=0, prompt_fn=task.seq2seq_prompt)`
- `model` is a Hub id from `openeval.hf.MODELS.values()` or a local directory containing a saved model (a fine-tuned policy).
- Tokenize `prompt_fn(ex.source)` with truncation to `max_input_tokens`; generate under `torch.no_grad()` and `with autocast():`; decode with `skip_special_tokens=True`; `finished` is true when the generated ids contain the EOS token. Do not use `no_repeat_ngram_size` or `repetition_penalty` (they would hide the repetition failure the evaluation is meant to catch).
- When `do_sample=True`, seed `torch.manual_seed(seed)` at the start of every `generate_batch` call and pass `top_k=0`. Otherwise greedy/beam (deterministic).
- `spec()`: version, model (string as given), `revision` (callers pass a run id or checkpoint hash when `model` is a local path, so two different checkpoints at the same path never share a cache entry), all decoding params, max lengths, and `task_spec()` plus a digest of `prompt_fn("X")`.
- Lazy load on first use; `close()` frees it. Sort the batch by input length internally and restore the order.

## `HFChatSystem(model, name, *, max_new_tokens=task.MAX_NEW_TOKENS, max_input_tokens=1024, do_sample=False, seed=0)`
- For instruction-tuned decoder-only models (SmolLM2-*-Instruct, Qwen2.5-*-Instruct). Build prompts with `tokenizer.apply_chat_template(task.chat_messages(ex.source), tokenize=False, add_generation_prompt=True)`.
- Left padding, float32 (no autocast), `pad_token_id` set explicitly (use eos if the tokenizer has no pad token), greedy by default. Decode only the newly generated tokens; `finished` is true when the model emitted its end-of-turn or EOS token within the cap. Keep only the text before the first blank line if the model starts a second paragraph (chat models sometimes append commentary).
- Same spec discipline as above.

## Tests
Pure tests: each baseline on a small hand-written dialogue (exact expected strings, `finished` true); `OtherReferenceSystem` never returns the example's own reference and is deterministic; outputs are normalized (a system returning `"Summary:  Tom is late ."` yields `"Tom is late."`); `generate` with a cache computes each distinct example once, returns outputs in input order, and a second call does not invoke `generate_batch`; two `HFSeq2SeqSystem` objects with different `revision` have different cache specs.

Slow tests (`@pytest.mark.slow`, `torch.set_num_threads(1)`): `HFSeq2SeqSystem(MODELS["policy_small"])` on 2 short dialogues returns non-empty outputs with `finished` true, is deterministic, batch order does not change an example's output (run the same 2 examples in reversed order), and with `max_new_tokens=3` every output has `finished` false. `HFChatSystem(MODELS["chat_135m"])` on 1 short dialogue returns a non-empty string that does not contain the prompt.
