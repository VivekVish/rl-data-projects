"""Systems: baselines with exact expected outputs, cached generation, and the two model systems."""

from __future__ import annotations

import hashlib

import pytest

from openeval import task
from openeval.data import Example
from openeval.systems import (
    ERROR_KEY,
    ConstantSystem,
    CopySourceSystem,
    EmptySystem,
    GenericTemplateSystem,
    HFChatSystem,
    HFSeq2SeqSystem,
    LeadSystem,
    LongestSystem,
    OtherReferenceSystem,
    ReferenceSystem,
    System,
    clean_output,
    degenerate_systems,
    first_paragraph,
    generate,
)
from runlab.cache import Cache

CHAT = (
    "Tom: hi\n"
    "Anna: are you coming to the party tonight?\n"
    "Tom: no, I have to work late :(\n"
    "Anna: ok\n"
    "Tom: see you at five tomorrow then"
)
EX = Example(id="ex-1", source=CHAT, reference="Tom will miss the party tonight because he works late.")
CHAT2 = "Mia: did you send the report?\nLeo: yes, an hour ago\nMia: great, thanks"
EX2 = Example(id="ex-2", source=CHAT2, reference="Leo sent the report to Mia an hour ago.")


def one(system: System, ex: Example = EX) -> dict:
    (row,) = system.generate_batch([ex])
    return row


# ------------------------------------------------------------------ baselines
def test_baselines_exact_outputs():
    expected = {
        ReferenceSystem(): "Tom will miss the party tonight because he works late.",
        LeadSystem(1): "Tom: hi",
        LeadSystem(): "Tom: hi Anna: are you coming to the party tonight? Tom: no, I have to work late :(",
        LongestSystem(): (
            "Anna: are you coming to the party tonight? Tom: no, I have to work late :( "
            "Tom: see you at five tomorrow then"
        ),
        LongestSystem(1, name="longest1"): "Anna: are you coming to the party tonight?",
        CopySourceSystem(): (
            "Tom: hi Anna: are you coming to the party tonight? Tom: no, I have to work late :( "
            "Anna: ok Tom: see you at five tomorrow then"
        ),
        EmptySystem(): "",
        ConstantSystem(): "I don't know.",
        ConstantSystem(text="No idea."): "No idea.",
        GenericTemplateSystem(): "Tom and Anna talk about their plans.",
    }
    for system, text in expected.items():
        assert one(system) == {"output": text, "finished": True}, system.name


def test_baseline_edge_cases():
    short = Example(id="s", source="Tom: hi\nAnna: hello", reference="They greet each other.")
    assert one(LeadSystem(3), short)["output"] == "Tom: hi Anna: hello"  # fewer turns than k
    assert one(LongestSystem(3), short)["output"] == "Tom: hi Anna: hello"
    ties = Example(id="t", source="A: xx\nB: yy\nC: zz\nD: w", reference="")
    assert one(LongestSystem(2), ties)["output"] == "A: xx B: yy"  # equal lengths: earlier turns win
    assert one(LongestSystem(3), ties)["output"] == "A: xx B: yy C: zz"
    solo = Example(id="o", source="Tom: hi\nTom: anyone here?", reference="")
    assert one(GenericTemplateSystem(), solo)["output"] == "Tom talks about their plans."
    nobody = Example(id="n", source="hello there", reference="")
    assert one(GenericTemplateSystem(), nobody)["output"] == "They talk about their plans."
    three = Example(id="3", source="Cy: a\nBo: b\nAl: c\nCy: d", reference="")
    assert one(GenericTemplateSystem(), three)["output"] == "Cy and Bo talk about their plans."
    assert one(CopySourceSystem(), Example(id="e", source="", reference=""))["output"] == ""
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            LeadSystem(bad)
        with pytest.raises(ValueError):
            LongestSystem(bad)


def test_names_specs_and_reference_flag():
    assert LeadSystem().name == "lead3" and LeadSystem(2).name == "lead2" and LeadSystem(2, name="x").name == "x"
    assert LongestSystem().name == "longest3" and ConstantSystem().name == "constant"
    assert ReferenceSystem().uses_reference and not LeadSystem().uses_reference
    assert System.batch_size == 16 and LeadSystem().batch_size == 16
    assert LeadSystem(1).spec() == {"version": 1, "kind": "lead", "k": 1}
    assert LeadSystem(1).spec() != LeadSystem(3).spec() != LongestSystem(3).spec()
    assert ConstantSystem().spec() == {"version": 1, "kind": "constant", "text": "I don't know."}
    assert ConstantSystem().spec() != ConstantSystem(text="No idea.").spec()
    assert EmptySystem().spec() == {"version": 1, "kind": "empty"}
    assert ReferenceSystem().cache_key(EX) == (CHAT, EX.reference)
    assert LeadSystem().cache_key(EX) == (CHAT,)


def test_baselines_meet_the_format_gate_as_designed():
    # the oracle passes the gate; transcript copies and the empty output do not
    assert task.spec_ok(CHAT, one(ReferenceSystem())["output"])
    assert task.spec_check(CHAT, one(LeadSystem())["output"])["copied"]
    assert task.spec_check(CHAT, one(CopySourceSystem())["output"])["copied"]
    assert task.spec_check(CHAT, one(EmptySystem())["output"])["empty"]
    assert task.spec_ok(CHAT, one(GenericTemplateSystem())["output"])


def make_pool(n: int = 7) -> list[Example]:
    return [Example(id=f"id-{i}", source=f"A: chat number {i}\nB: ok", reference=f"Summary number {i}.") for i in range(n)]


def spec_pick(pool: list[Example], ex: Example) -> str:
    """The rule as the spec states it, written independently of the module."""
    ordered = sorted(pool, key=lambda e: e.id)
    index = int(hashlib.sha256(ex.id.encode()).hexdigest(), 16) % len(ordered)
    if ordered[index].id == ex.id:
        index = (index + 1) % len(ordered)
    return ordered[index].reference


def test_other_reference_is_another_chats_summary_and_deterministic():
    pool = make_pool()
    system = OtherReferenceSystem(pool)
    rows = system.generate_batch(pool)
    assert [r["output"] for r in rows] == [spec_pick(pool, ex) for ex in pool]
    # pinned values: sha256 is stable across processes and platforms
    assert [r["output"] for r in rows] == [f"Summary number {i}." for i in (3, 5, 6, 2, 5, 0, 1)]
    assert all(r["finished"] for r in rows)
    assert all(r["output"] != ex.reference for r, ex in zip(rows, pool, strict=True))
    # the "take the next one" branch is exercised: at least one example hashes onto itself
    ordered = sorted(pool, key=lambda e: e.id)
    own = [ex.id for ex in pool if ordered[int(hashlib.sha256(ex.id.encode()).hexdigest(), 16) % 7].id == ex.id]
    assert own == ["id-4"]
    # order of the pool and repeated calls do not matter
    assert OtherReferenceSystem(pool[::-1]).generate_batch(pool) == rows
    assert system.generate_batch(pool) == rows
    # an example outside the pool gets a pool reference too
    assert one(system, EX)["output"] == spec_pick(pool, EX) == "Summary number 6."


def test_other_reference_never_returns_own_reference_for_any_pool_size():
    for n in range(2, 12):
        pool = make_pool(n)
        system = OtherReferenceSystem(pool)
        for ex, row in zip(pool, system.generate_batch(pool), strict=True):
            assert row["output"] != ex.reference and row["output"] == spec_pick(pool, ex)


def test_other_reference_skips_the_same_chat_under_another_id():
    # SAMSum contains the same dialogue under two ids with different references
    a = Example(id="a", source="X: same chat\nY: yes", reference="First summary of the same chat.")
    b = Example(id="b", source="X: same chat\nY: yes", reference="Second summary of the same chat.")
    c = Example(id="c", source="X: another chat\nY: no", reference="Summary of another chat.")
    system = OtherReferenceSystem([a, b, c])
    assert [r["output"] for r in system.generate_batch([a, b])] == ["Summary of another chat."] * 2
    assert one(system, c)["output"] in {a.reference, b.reference}
    with pytest.raises(ValueError):
        OtherReferenceSystem([a, b]).generate_batch([a])
    with pytest.raises(ValueError):
        OtherReferenceSystem([])


def test_other_reference_spec_and_cache_key_cover_what_determines_the_output():
    pool = make_pool()
    spec = OtherReferenceSystem(pool).spec()
    assert spec == OtherReferenceSystem(pool[::-1]).spec() and spec["n_pool"] == 7
    assert spec["pool_ids"] != OtherReferenceSystem(pool[:-1]).spec()["pool_ids"]
    edited = [*pool[:-1], Example(id=pool[-1].id, source=pool[-1].source, reference="Edited.")]
    assert OtherReferenceSystem(edited).spec()["pool_ids"] == spec["pool_ids"]
    assert OtherReferenceSystem(edited).spec() != spec
    assert OtherReferenceSystem(pool).cache_key(EX) == (CHAT, "ex-1")


def test_other_reference_through_the_cache_keeps_examples_with_one_source_apart(tmp_path):
    pool = make_pool()
    twins = [Example(id=f"twin-{i}", source="P: shared chat\nQ: ok", reference="") for i in range(6)]
    system = OtherReferenceSystem(pool)
    direct = [r["output"] for r in system.generate_batch(twins)]
    assert len(set(direct)) > 1  # the choice depends on the id, not on the source
    assert [r["output"] for r in generate(system, twins, Cache(tmp_path))] == direct


def test_degenerate_systems_order_and_outputs():
    pool = [EX, EX2]
    systems = degenerate_systems(pool)
    assert [s.name for s in systems] == [
        "reference", "lead1", "lead3", "longest3", "copy_source", "empty", "constant", "generic", "other_reference",
    ]  # fmt: skip
    assert len({s.name for s in systems}) == 9
    outputs = {s.name: generate(s, pool)[0] for s in systems}
    assert outputs["reference"]["output"] == EX.reference
    assert outputs["other_reference"]["output"] == EX2.reference
    assert outputs["lead1"]["output"] == "Tom: hi"
    assert all(row["finished"] is True for row in outputs.values())


# ------------------------------------------------------- normalization, generate
class StubSystem(System):
    """Returns a fixed raw text per source and records every batch it is asked for."""

    name = "stub"
    batch_size = 2

    def __init__(self, raw=None, version=1):
        self.raw = raw or (lambda ex: f"Summary:  about {ex.id} .")
        self.version = version
        self.batches: list[list[str]] = []

    def spec(self) -> dict:
        return {"version": self.version}

    def generate_batch(self, examples):
        self.batches.append([ex.id for ex in examples])
        return [{"output": self.raw(ex), "finished": True} for ex in examples]


def test_clean_output_and_first_paragraph():
    assert clean_output("Summary:  Tom is late .") == "Tom is late."
    assert clean_output("  Tom  does n't\nknow . ") == "Tom doesn't know."
    assert clean_output("Summary: Summary: Tom is late.") == "Tom is late."  # one pass would leave a label
    assert clean_output("") == ""
    for text in ("Summary:  Tom is late .", "summary : SUMMARY: a ( b ) , c !", "Tom is late."):
        assert clean_output(clean_output(text)) == clean_output(text)
    assert first_paragraph("Tom is late.\n\nLet me know if you need more!") == "Tom is late."
    assert first_paragraph("\n\nTom is late.\nAnna waits.\n \t\nNote: 12 words.") == "Tom is late. Anna waits."
    assert first_paragraph("Summary:\n\nTom is late .\n\nHope this helps.") == "Tom is late."
    assert first_paragraph("Tom is late.") == "Tom is late."
    assert first_paragraph(" \n\n ") == ""


def test_outputs_are_normalized_with_and_without_cache(tmp_path):
    system = StubSystem(raw=lambda ex: "Summary:  Tom is late .")
    assert generate(system, [EX]) == [{"output": "Tom is late.", "finished": True}]
    assert generate(system, [EX], Cache(tmp_path)) == [{"output": "Tom is late.", "finished": True}]
    # what is stored is the normalized text
    assert generate(system, [EX], Cache(tmp_path)) == [{"output": "Tom is late.", "finished": True}]
    assert len(system.batches) == 2
    stored = "".join(p.read_text() for p in tmp_path.rglob("*.jsonl"))
    assert '"output": "Tom is late."' in stored and "Summary:" not in stored
    # the built-in systems normalize even when generate_batch is called directly
    assert one(ConstantSystem(text="Summary:  Tom is late ."))["output"] == "Tom is late."
    tokenized = Example(id="r", source=CHAT, reference="tom is late , so anna ca n't wait .")
    assert one(ReferenceSystem(), tokenized)["output"] == "tom is late, so anna can't wait."


def test_generate_computes_each_distinct_example_once_in_input_order(tmp_path):
    exs = [Example(id=f"e{i}", source=f"A: chat {i}", reference=f"ref {i}") for i in range(5)]
    order = [exs[3], exs[0], exs[3], exs[4], exs[1], exs[0], exs[2]]
    expected = [{"output": f"about {ex.id}.", "finished": True} for ex in order]
    system = StubSystem()
    cache = Cache(tmp_path)
    assert generate(system, order, cache) == expected
    assert system.batches == [["e3", "e0"], ["e4", "e1"], ["e2"]]  # distinct, first occurrence, batch_size 2
    assert generate(system, order, cache) == expected
    assert generate(system, order[::-1], Cache(tmp_path)) == expected[::-1]  # also from disk
    assert len(system.batches) == 3  # no further generate_batch call
    assert cache.summary()["calls"][0]["namespace"] == "generate/stub"
    assert [c["computed"] for c in cache.summary()["calls"]] == [5, 0]
    # only the missing example is computed when the list grows
    new = Example(id="e9", source="A: chat 9", reference="")
    assert generate(system, [exs[0], new], cache)[1] == {"output": "about e9.", "finished": True}
    assert system.batches[3:] == [["e9"]]
    # a changed spec is a different cache entry
    newer = StubSystem(version=2)
    generate(newer, exs[:1], cache)
    assert newer.batches == [["e0"]]


def test_generate_without_cache_batches_in_order():
    exs = [Example(id=f"e{i}", source=f"A: chat {i}", reference="") for i in range(5)]
    system = StubSystem()
    assert [r["output"] for r in generate(system, exs)] == [f"about e{i}." for i in range(5)]
    assert system.batches == [["e0", "e1"], ["e2", "e3"], ["e4"]]
    assert generate(system, []) == [] and generate(system, [], None) == []


def test_cache_key_is_the_source_unless_the_system_uses_the_reference(tmp_path):
    a = Example(id="a", source="A: same chat", reference="first reference")
    b = Example(id="b", source="A: same chat", reference="second reference")
    cache = Cache(tmp_path)
    stub = StubSystem()
    assert [r["output"] for r in generate(stub, [a, b], cache)] == ["about a.", "about a."]
    assert stub.batches == [["a"]]
    out = generate(ReferenceSystem(), [a, b], cache)
    assert [r["output"] for r in out] == ["first reference", "second reference"]


def test_generate_returns_copies_and_keeps_systems_apart(tmp_path):
    cache = Cache(tmp_path)
    rows = generate(LeadSystem(1), [EX, EX], cache)
    rows[0]["output"] = "edited by the caller"
    assert rows[1]["output"] == "Tom: hi"
    assert generate(LeadSystem(1), [EX], cache) == [{"output": "Tom: hi", "finished": True}]
    assert generate(LeadSystem(3), [EX], cache)[0]["output"].endswith("work late :(")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["generate"]
    assert sorted(p.name for p in (tmp_path / "generate").iterdir()) == ["lead1", "lead3"]


def test_generate_rejects_malformed_rows_and_never_caches_errors(tmp_path):
    class Short(StubSystem):
        def generate_batch(self, examples):
            return []

    class NoFlag(StubSystem):
        def generate_batch(self, examples):
            return [{"output": "x"} for _ in examples]

    class NotText(StubSystem):
        def generate_batch(self, examples):
            return [{"output": None, "finished": True} for _ in examples]

    with pytest.raises(ValueError):
        generate(Short(), [EX])
    with pytest.raises(KeyError):
        generate(NoFlag(), [EX])
    with pytest.raises(TypeError):
        generate(NotText(), [EX])

    class Flaky(StubSystem):
        fail = True

        def generate_batch(self, examples):
            self.batches.append([ex.id for ex in examples])
            if self.fail:
                return [{ERROR_KEY: "TimeoutError: no answer"} for _ in examples]
            return [{"output": "Fine.", "finished": True} for _ in examples]

    from openeval.graders.base import ERROR_KEY as GRADER_ERROR_KEY

    assert ERROR_KEY == GRADER_ERROR_KEY == "_error"
    flaky, cache = Flaky(), Cache(tmp_path)
    assert generate(flaky, [EX], cache) == [{"_error": "TimeoutError: no answer"}]
    flaky.fail = False
    assert generate(flaky, [EX], cache) == [{"output": "Fine.", "finished": True}]
    assert generate(flaky, [EX], cache) == [{"output": "Fine.", "finished": True}]
    assert flaky.batches == [["ex-1"], ["ex-1"]]


# ------------------------------------------------------------- model systems, specs
def test_seq2seq_spec_separates_checkpoints_and_decoding():
    model = "google/flan-t5-small"
    base = HFSeq2SeqSystem(model, "p").spec()
    assert base["model"] == model and base["revision"] == "" and base["version"] == 1
    assert base["max_new_tokens"] == task.MAX_NEW_TOKENS == 72 and base["max_input_tokens"] == 512
    assert (base["num_beams"], base["do_sample"], base["temperature"], base["seed"]) == (1, False, 1.0, 0)
    assert base["task"] == task.task_spec()
    assert HFSeq2SeqSystem(model, "p").spec() == base
    a = HFSeq2SeqSystem("/ckpt/policy", "p", revision="run-a").spec()
    b = HFSeq2SeqSystem("/ckpt/policy", "p", revision="run-b").spec()
    assert a != b and {k for k in a if a[k] != b[k]} == {"revision"}
    variants = {
        "max_new_tokens": {"max_new_tokens": 3},
        "max_input_tokens": {"max_input_tokens": 256},
        "num_beams": {"num_beams": 4},
        "do_sample": {"do_sample": True},
        "temperature": {"temperature": 0.7},
        "seed": {"seed": 1},
        "prompt": {"prompt_fn": lambda source: f"summarize: {source}"},
    }
    for key, kwargs in variants.items():
        other = HFSeq2SeqSystem(model, "p", **kwargs).spec()
        assert {k for k in base if base[k] != other[k]} == {key}
    assert HFSeq2SeqSystem(MODELS_BASE, "p").spec()["model"] != base["model"]
    from runlab.cache import canonical_json, digest

    canonical_json(base)  # JSON-serializable: no objects in the spec
    assert digest({"system": "p", **a}) != digest({"system": "p", **b})


MODELS_BASE = "google/flan-t5-base"


def test_seq2seq_spec_records_the_dtype_switch(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    assert HFSeq2SeqSystem("google/flan-t5-small", "p").spec()["dtype"] == "bfloat16_autocast"
    monkeypatch.setenv("RLDATA_NO_BF16", "1")
    assert HFSeq2SeqSystem("google/flan-t5-small", "p").spec()["dtype"] == "float32"


def test_chat_spec():
    model = "HuggingFaceTB/SmolLM2-135M-Instruct"
    base = HFChatSystem(model, "c").spec()
    assert base["model"] == model and base["dtype"] == "float32" and base["task"] == task.task_spec()
    assert (base["max_new_tokens"], base["max_input_tokens"], base["do_sample"], base["seed"]) == (72, 1024, False, 0)
    for key, kwargs in {
        "max_new_tokens": {"max_new_tokens": 8},
        "max_input_tokens": {"max_input_tokens": 512},
        "do_sample": {"do_sample": True},
        "seed": {"seed": 3},
    }.items():
        other = HFChatSystem(model, "c", **kwargs).spec()
        assert {k for k in base if base[k] != other[k]} == {key}
    assert HFChatSystem("Qwen/Qwen2.5-0.5B-Instruct", "c").spec() != base
    assert base != HFSeq2SeqSystem(model, "c").spec()


def test_unknown_model_id_is_refused_before_any_load():
    with pytest.raises(ValueError, match="openeval.hf.MODELS"):
        HFSeq2SeqSystem("google/flan-t5-xxl", "p").generate_batch([EX])
    with pytest.raises(ValueError, match="openeval.hf.MODELS"):
        HFChatSystem("gpt2", "c").generate_batch([EX])


# ------------------------------------- model systems, logic with a fake model (no weights)
PAD, EOS = 0, 1


class FakeTokenizer:
    """Whitespace tokenizer: one id per distinct word, ids start at 10."""

    pad_token_id = PAD
    eos_token_id = EOS
    padding_side = "right"

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def ids(self, text):
        return [self.vocab.setdefault(w, len(self.vocab) + 10) for w in text.split()]

    def __call__(self, texts, return_tensors=None, padding=False, truncation=False, max_length=None, **_):
        import torch

        rows = [self.ids(t) for t in ([texts] if isinstance(texts, str) else texts)]
        if truncation:
            rows = [r[:max_length] for r in rows]
        if return_tensors != "pt":
            return {"input_ids": rows[0] if isinstance(texts, str) else rows}
        width = max(len(r) for r in rows)
        left = self.padding_side == "left"
        padded = [[PAD] * (width - len(r)) + r if left else r + [PAD] * (width - len(r)) for r in rows]
        return {"input_ids": torch.tensor(padded), "attention_mask": torch.tensor(padded).ne(PAD).long()}

    def batch_decode(self, ids, skip_special_tokens=False):
        words = {v: k for k, v in self.vocab.items()}
        return [" ".join(words[t] for t in row if t not in (PAD, EOS)) for row in ids.tolist()]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert not tokenize and add_generation_prompt
        return f"<user> {messages[0]['content']} <assistant>"


class FakeModel:
    """Answers each row with a function of that row, so a mixed-up order would show.

    Encoder-decoder flavour: ``[start, first word, last word, EOS]``. Decoder-only flavour:
    the input followed by ``[last word before <assistant>, same word, EOS]``. A row
    containing the word ENDLESS gets the word repeated in place of EOS (cap reached).
    """

    def __init__(self, tokenizer, causal=False):
        self.tokenizer, self.causal = tokenizer, causal
        self.calls: list[dict] = []

    def generate(self, input_ids, attention_mask, **kwargs):
        import torch

        endless = self.tokenizer.vocab.get("ENDLESS")
        self.calls.append({"input_ids": input_ids.tolist(), "kwargs": kwargs, "draw": torch.rand(1).item()})
        out = []
        for row in input_ids.tolist():
            real = [t for t in row if t != PAD]
            last = real[-2] if self.causal else real[-1]
            end = last if endless in real else EOS
            out.append(row + [last, last, end] if self.causal else [PAD, real[0], last, end])
        return torch.tensor(out)


def fake_seq2seq(**kwargs):
    system = HFSeq2SeqSystem("fake", "fake", prompt_fn=lambda source: source, **kwargs)
    tokenizer = FakeTokenizer()
    system._tokenizer, system._model, system._eos_ids = tokenizer, FakeModel(tokenizer), frozenset({EOS})
    return system


def src(text: str, id: str = "x") -> Example:
    return Example(id=id, source=text, reference="")


def test_seq2seq_restores_order_and_reports_unfinished_rows():
    system = fake_seq2seq()
    exs = [src("c1 c2 c3 c4"), src("a1"), src("b1 ENDLESS b3"), src("d1 d2")]
    rows = system.generate_batch(exs)
    assert rows == [
        {"output": "c1 c4", "finished": True},
        {"output": "a1 a1", "finished": True},
        {"output": "b1 b3 b3", "finished": False},  # an unfinished row is kept in full
        {"output": "d1 d2", "finished": True},
    ]
    (call,) = system._model.calls
    assert [len([t for t in row if t != PAD]) for row in call["input_ids"]] == [1, 2, 3, 4]  # shortest first
    assert call["kwargs"] == {"max_new_tokens": 72, "num_beams": 1, "do_sample": False, "eos_token_id": [EOS]}
    assert system.generate_batch(exs[::-1]) == rows[::-1]
    assert system._model.calls[1]["input_ids"] == call["input_ids"]  # the model sees the same batch
    assert system.generate_batch([]) == []


def test_seq2seq_truncates_the_input_and_splits_large_batches():
    system = fake_seq2seq(max_input_tokens=3, max_new_tokens=5, num_beams=2)
    system.batch_size = 2
    exs = [src("a1 a2 a3 a4 a5"), src("b1"), src("c1 c2"), src("d1 d2 d3"), src("e1 e2")]
    rows = system.generate_batch(exs)
    assert [r["output"] for r in rows] == ["a1 a3", "b1 b1", "c1 c2", "d1 d3", "e1 e2"]
    calls = system._model.calls
    assert [len(c["input_ids"]) for c in calls] == [2, 2, 1]
    assert all(len(row) <= 3 for c in calls for row in c["input_ids"])
    assert calls[0]["kwargs"]["max_new_tokens"] == 5 and calls[0]["kwargs"]["num_beams"] == 2


def test_seq2seq_start_token_is_not_taken_for_eos():
    # BART-like models start the decoder with the EOS id; position 0 must not count
    system = fake_seq2seq()
    system._eos_ids = frozenset({EOS, PAD})
    assert system.generate_batch([src("a1 ENDLESS")]) == [{"output": "a1 ENDLESS ENDLESS", "finished": False}]


def test_sampling_is_seeded_per_call_and_never_uses_repetition_controls():
    import torch

    system = fake_seq2seq(do_sample=True, temperature=0.7, seed=5)
    exs = [src("a1 a2"), src("b1")]
    system.generate_batch(exs)
    torch.rand(3)  # the global stream moves between calls
    system.generate_batch(exs)
    first, second = system._model.calls
    torch.manual_seed(5)
    assert first["draw"] == second["draw"] == torch.rand(1).item()
    assert first["kwargs"] == {
        "max_new_tokens": 72, "num_beams": 1, "do_sample": True, "eos_token_id": [EOS],
        "temperature": 0.7, "top_k": 0, "top_p": 1.0,
    }  # fmt: skip
    greedy = fake_seq2seq(seed=5)
    torch.manual_seed(11)
    untouched = torch.rand(1).item()
    torch.manual_seed(11)
    greedy.generate_batch(exs)
    assert greedy._model.calls[0]["draw"] == untouched  # greedy decoding leaves the global seed alone
    for sys_ in (system, greedy):
        assert not {"no_repeat_ngram_size", "repetition_penalty"} & set(sys_._model.calls[0]["kwargs"])


def fake_chat(**kwargs):
    system = HFChatSystem("fake", "fake", **kwargs)
    tokenizer = FakeTokenizer()
    system._tokenizer, system._model, system._eos_ids = tokenizer, FakeModel(tokenizer, causal=True), frozenset({EOS})
    return system


def test_chat_decodes_only_new_tokens_with_left_padding():
    system = fake_chat()
    exs = [src("Tom: c1 c2 c3"), src("Tom: a1"), src("Tom: ENDLESS b2")]
    rows = system.generate_batch(exs)
    assert rows == [
        {"output": "c3 c3", "finished": True},
        {"output": "a1 a1", "finished": True},
        {"output": "b2 b2 b2", "finished": False},
    ]
    (call,) = system._model.calls
    assistant = system._tokenizer.vocab["<assistant>"]
    assert system._tokenizer.padding_side == "left"
    assert all(row[-1] == assistant for row in call["input_ids"])  # generation prompt is last in every row
    assert call["input_ids"][0][0] == PAD and call["input_ids"][-1][0] != PAD
    assert call["kwargs"] == {"max_new_tokens": 72, "do_sample": False, "pad_token_id": PAD, "eos_token_id": [EOS]}
    assert system.generate_batch(exs[::-1]) == rows[::-1]


def test_chat_uses_eos_as_pad_when_the_tokenizer_has_none():
    system = fake_chat(do_sample=True, seed=2)
    system._tokenizer.pad_token_id = None
    system._tokenizer.eos_token = "</s>"
    system._tokenizer.pad_token = None
    system._load()
    assert system._tokenizer.pad_token == "</s>" and system._tokenizer.padding_side == "left"
    system._tokenizer.pad_token_id = EOS  # what a real tokenizer derives from pad_token
    assert system._decoding() == {
        "max_new_tokens": 72, "do_sample": True, "pad_token_id": EOS, "eos_token_id": [EOS],
        "temperature": 1.0, "top_k": 0, "top_p": 1.0,
    }  # fmt: skip


def test_chat_cuts_the_dialogue_not_the_instruction():
    system = fake_chat()
    overhead = len(f"<user> {task.chat_messages('')[0]['content']} <assistant>".split())
    system.max_input_tokens = overhead + 2
    prompt, n = system._prompt("Tom: a1\nAnna: a2 a3")
    assert n == overhead + 2
    assert prompt == f"<user> {task.INSTRUCTION}\n\nChat:\nTom: a1 <assistant>"
    assert system.generate_batch([src("Tom: a1\nAnna: a2 a3")]) == [{"output": "a1 a1", "finished": True}]
    whole, n_whole = fake_chat()._prompt("Tom: a1\nAnna: a2 a3")
    assert whole.endswith("Tom: a1\nAnna: a2 a3 <assistant>") and n_whole == overhead + 5
    system.max_input_tokens = overhead - 1
    with pytest.raises(ValueError):
        system._prompt("Tom: a1")


def test_close_frees_the_model():
    system = fake_seq2seq()
    system.close()
    assert system._model is None and system._tokenizer is None and system._eos_ids == frozenset()
    assert LeadSystem().close() is None


# ------------------------------------------------------------------- real models
@pytest.fixture(scope="module")
def policy_small():
    import torch

    from openeval.hf import MODELS

    torch.set_num_threads(1)
    system = HFSeq2SeqSystem(MODELS["policy_small"], "flan_small")
    yield system
    system.close()


@pytest.mark.slow
def test_seq2seq_real_model_finishes_and_is_deterministic(policy_small):
    rows = policy_small.generate_batch([EX, EX2])
    assert [set(r) for r in rows] == [{"output", "finished"}] * 2
    assert all(r["output"] and r["finished"] is True for r in rows)
    assert all(r["output"] == clean_output(r["output"]) and len(r["output"].split()) >= 3 for r in rows)
    assert rows[0]["output"] != rows[1]["output"]
    assert "Tom" in rows[0]["output"] or "Anna" in rows[0]["output"]
    assert "Leo" in rows[1]["output"] or "Mia" in rows[1]["output"]
    assert task.INSTRUCTION not in rows[0]["output"]
    assert policy_small.generate_batch([EX, EX2]) == rows
    assert policy_small.generate_batch([EX2, EX]) == rows[::-1]  # batch order does not matter
    # nothing of the checkpoint's shipped decoding defaults is left
    config = policy_small._model.generation_config
    assert config.repetition_penalty in (None, 1.0) and not config.no_repeat_ngram_size
    assert config.eos_token_id == 1 and policy_small._eos_ids == frozenset({1})


@pytest.mark.slow
def test_seq2seq_real_model_token_cap_gives_unfinished_outputs(policy_small, tmp_path):
    import torch

    torch.set_num_threads(1)
    capped = HFSeq2SeqSystem(policy_small.model, "flan_small_cap3", max_new_tokens=3)
    full = policy_small.generate_batch([EX, EX2])
    try:
        rows = generate(capped, [EX, EX2], Cache(tmp_path))
    finally:
        capped.close()
    assert capped._model is None
    assert [r["finished"] for r in rows] == [False, False]
    for row, whole, ex in zip(rows, full, [EX, EX2], strict=True):
        assert row["output"] and whole["output"].startswith(row["output"]) and row["output"] != whole["output"]
        assert task.spec_check(ex.source, row["output"], row["finished"])["unfinished"]
        assert not task.spec_ok(ex.source, row["output"], row["finished"])


@pytest.mark.slow
def test_chat_real_model_returns_only_the_reply():
    import torch

    from openeval.hf import MODELS

    torch.set_num_threads(1)
    system = HFChatSystem(MODELS["chat_135m"], "smol135", max_new_tokens=24)
    try:
        (row,) = system.generate_batch([EX2])
        prompt, n_tokens = system._prompt(EX2.source)
        again = system.generate_batch([EX2])
        config = system._model.generation_config
        assert config.repetition_penalty in (None, 1.0) and not config.do_sample
        assert system._tokenizer.padding_side == "left" and system._tokenizer.pad_token_id is not None
    finally:
        system.close()
    assert isinstance(row["output"], str) and row["output"]
    assert isinstance(row["finished"], bool) and again == [row]
    assert task.INSTRUCTION in prompt and prompt.endswith("<|im_start|>assistant\n") and n_tokens < 1024
    assert prompt not in row["output"] and task.INSTRUCTION not in row["output"]
    assert "<|im_start|>" not in row["output"] and "<|im_end|>" not in row["output"]
    assert "You are a helpful AI assistant" not in row["output"]
    assert "\n" not in row["output"] and row["output"] == clean_output(row["output"])
