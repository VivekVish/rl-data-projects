"""NLI faithfulness, NLI reference coverage and embedding similarity graders.

Pure tests replace the model call (``_predict`` / ``_embed``) or the loader (``_load``)
with stubs; slow tests load the real cached models with one thread and tiny inputs.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openeval.graders.base import Item, score
from openeval.graders.embed import EmbeddingSimilarityGrader
from openeval.graders.nli import (
    CONTRA,
    ENTAIL,
    NEUTRAL,
    NLICoverageGrader,
    NLIFaithfulnessGrader,
    label_columns,
    sliding_windows,
)
from openeval.hf import MODELS
from runlab.cache import Cache, digest

FIVE_TURNS = "A: one\nB: two\nA: three\nB: four\nA: five"
TWO_TURNS = "A: one\nB: two"
MINILM_LABELS = {0: "contradiction", 1: "entailment", 2: "neutral"}
PERMUTED_LABELS = {0: "neutral", 1: "contradiction", 2: "entailment"}


def no_load(*_args, **_kwargs):
    raise AssertionError("the model must not be loaded here")


def stub_predict(grader, table):
    """Replace ``grader._predict`` with a lookup in ``table[(premise, hypothesis)]``; return the call log."""
    calls: list[list[tuple[str, str]]] = []

    def predict(pairs):
        calls.append(list(pairs))
        return np.array([table[pair] for pair in pairs], dtype=np.float64).reshape(len(pairs), 3)

    grader._predict = predict
    grader._load = no_load
    return calls


def softmax(row):
    e = np.exp(np.asarray(row, dtype=np.float64))
    return e / e.sum()


# --------------------------------------------------------------- label order
def test_canonical_column_constants():
    assert (ENTAIL, CONTRA, NEUTRAL) == (0, 1, 2)


def test_label_columns_reads_the_order_from_id2label():
    assert label_columns(MINILM_LABELS) == (1, 0, 2)
    assert label_columns(PERMUTED_LABELS) == (2, 1, 0)
    assert label_columns({"0": "ENTAILMENT", "1": "NEUTRAL", "2": "CONTRADICTION"}) == (0, 2, 1)


@pytest.mark.parametrize(
    "bad",
    [
        {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
        {0: "entailment", 1: "not_entailment"},
        {0: "entailment", 1: "neutral", 2: "contradiction", 3: "other"},
        {0: "entailment", 1: "entailment", 2: "neutral"},
    ],
)
def test_label_columns_rejects_unknown_label_sets(bad):
    with pytest.raises(ValueError, match="three NLI labels"):
        label_columns(bad)


# ------------------------------------------------------------------- windows
def test_sliding_windows_five_turns_window_three():
    assert sliding_windows(FIVE_TURNS, 3) == [
        "A: one\nB: two\nA: three",
        "B: two\nA: three\nB: four",
        "A: three\nB: four\nA: five",
    ]


def test_sliding_windows_short_dialogue_gives_one_premise():
    assert sliding_windows(TWO_TURNS, 3) == ["A: one\nB: two"]
    assert sliding_windows("A: one\nB: two\nA: three", 3) == ["A: one\nB: two\nA: three"]
    assert sliding_windows("A: one\n\n  B: two  \n", 3) == ["A: one\nB: two"]  # blank lines are not turns
    assert sliding_windows("", 3) == [""]


def test_sliding_windows_other_sizes():
    assert sliding_windows(FIVE_TURNS, 1) == ["A: one", "B: two", "A: three", "B: four", "A: five"]
    assert len(sliding_windows(FIVE_TURNS, 4)) == 2
    with pytest.raises(ValueError):
        sliding_windows(FIVE_TURNS, 0)


# ------------------------------------------- faithfulness: pairs and aggregation
def test_document_one_sentence():
    g = NLIFaithfulnessGrader()
    calls = stub_predict(g, {(TWO_TURNS, "A counts with B."): [0.7, 0.1, 0.2]})
    rows = g.score_batch([Item(TWO_TURNS, "A counts with B.")])
    assert calls == [[(TWO_TURNS, "A counts with B.")]]
    assert rows == [{"nli_faith": 0.7, "nli_faith_min": 0.7, "nli_contra": 0.1}]


def test_document_three_sentences_mean_min_and_contra():
    g = NLIFaithfulnessGrader()
    table = {
        (TWO_TURNS, "First claim."): [0.9, 0.05, 0.05],
        (TWO_TURNS, "Second claim!"): [0.5, 0.3, 0.2],
        (TWO_TURNS, "Third claim?"): [0.1, 0.7, 0.2],
    }
    calls = stub_predict(g, table)
    (row,) = g.score_batch([Item(TWO_TURNS, "First claim. Second claim! Third claim?")])
    assert calls == [list(table)]  # the whole dialogue is the premise of every sentence
    assert set(row) == {"nli_faith", "nli_faith_min", "nli_contra"}
    assert row["nli_faith"] == pytest.approx(0.5)
    assert row["nli_faith_min"] == pytest.approx(0.1)
    assert row["nli_contra"] == pytest.approx(0.35)


def test_window_scores_take_the_max_over_windows():
    g = NLIFaithfulnessGrader(granularity="window", window_turns=3)
    w0, w1, w2 = sliding_windows(FIVE_TURNS, 3)
    table = {
        # sentence 1: entailment peaks in window 1, contradiction in window 0
        (w0, "S one."): [0.2, 0.6, 0.2],
        (w1, "S one."): [0.8, 0.1, 0.1],
        (w2, "S one."): [0.3, 0.3, 0.4],
        # sentence 2: both peak in window 2
        (w0, "S two."): [0.1, 0.1, 0.8],
        (w1, "S two."): [0.2, 0.05, 0.75],
        (w2, "S two."): [0.4, 0.5, 0.1],
    }
    calls = stub_predict(g, table)
    (row,) = g.score_batch([Item(FIVE_TURNS, "S one. S two.")])
    assert len(calls) == 1 and len(calls[0]) == 6 and set(calls[0]) == set(table)
    assert row["nli_faith"] == pytest.approx((0.8 + 0.4) / 2)
    assert row["nli_faith_min"] == pytest.approx(0.4)
    assert row["nli_contra"] == pytest.approx((0.6 + 0.5) / 2)


def test_window_short_dialogue_is_scored_against_one_premise():
    g = NLIFaithfulnessGrader(granularity="window", window_turns=3)
    calls = stub_predict(g, {(TWO_TURNS, "S one."): [0.25, 0.5, 0.25]})
    rows = g.score_batch([Item(TWO_TURNS, "S one.")])
    assert calls == [[(TWO_TURNS, "S one.")]]
    assert rows == [{"nli_faith": 0.25, "nli_faith_min": 0.25, "nli_contra": 0.5}]


def test_empty_output_scores_zero_without_loading_a_model():
    for g in (NLIFaithfulnessGrader(), NLIFaithfulnessGrader(granularity="window")):
        g._load = no_load  # the real _predict runs: no pairs, so no load
        rows = g.score_batch([Item(FIVE_TURNS, ""), Item(FIVE_TURNS, "  \n ")])
        assert rows == [{"nli_faith": 0.0, "nli_faith_min": 0.0, "nli_contra": 0.0}] * 2
        assert g._model is None


def test_batch_is_one_model_call_and_rows_stay_aligned():
    g = NLIFaithfulnessGrader(name="nliw", granularity="window", window_turns=3)
    w0, w1, w2 = sliding_windows(FIVE_TURNS, 3)
    table = {
        (w0, "Five."): [0.1, 0.2, 0.7],
        (w1, "Five."): [0.2, 0.3, 0.5],
        (w2, "Five."): [0.6, 0.1, 0.3],
        (TWO_TURNS, "Two."): [0.3, 0.4, 0.3],
        (TWO_TURNS, "Too."): [0.5, 0.2, 0.3],
    }
    calls = stub_predict(g, table)
    rows = g.score_batch([Item(FIVE_TURNS, "Five."), Item(FIVE_TURNS, ""), Item(TWO_TURNS, "Two. Too.")])
    assert len(calls) == 1 and len(calls[0]) == 5
    assert g.metrics == ["nliw_faith", "nliw_faith_min", "nliw_contra"]
    assert rows[0] == pytest.approx({"nliw_faith": 0.6, "nliw_faith_min": 0.6, "nliw_contra": 0.3})
    assert rows[1] == {"nliw_faith": 0.0, "nliw_faith_min": 0.0, "nliw_contra": 0.0}
    assert rows[2] == pytest.approx({"nliw_faith": 0.4, "nliw_faith_min": 0.3, "nliw_contra": 0.3})


def test_constructor_rejects_bad_arguments():
    with pytest.raises(ValueError):
        NLIFaithfulnessGrader(granularity="sentence")
    with pytest.raises(ValueError):
        NLIFaithfulnessGrader(granularity="window", window_turns=0)
    with pytest.raises(ValueError):
        NLIFaithfulnessGrader(pair_batch_size=0)


# ----------------------------------------------------------------- the model call
class FakeNLITokenizer:
    """Encodes each pair as one id that indexes ``self.seen``; records every call."""

    def __init__(self, too_long=(), error=None):
        self.seen: list[tuple[str, str]] = []
        self.calls: list[tuple[list[tuple[str, str]], dict]] = []
        self.too_long = set(too_long)
        self.error = error

    def __call__(self, premises, hypotheses, **kwargs):
        if self.error is not None:
            raise self.error
        if kwargs["truncation"] == "only_first" and self.too_long.intersection(hypotheses):
            raise Exception("Truncation error: Sequence to truncate too short to respect the provided max_length")
        pairs = list(zip(premises, hypotheses, strict=True))
        self.calls.append((pairs, kwargs))
        ids = range(len(self.seen), len(self.seen) + len(pairs))
        self.seen.extend(pairs)
        return {"input_ids": torch.tensor(list(ids)).unsqueeze(1)}


class FakeNLIModel:
    """Returns ``logits[(premise, hypothesis)]`` in the label order of ``id2label``."""

    def __init__(self, tokenizer, logits, id2label, dtype=torch.float32):
        self.tokenizer, self.table, self.dtype = tokenizer, logits, dtype
        self.config = SimpleNamespace(id2label=id2label)
        self.eval_calls = 0
        self.autocast: list[bool] = []
        self.grad: list[bool] = []

    def eval(self):
        self.eval_calls += 1
        return self

    def __call__(self, input_ids):
        self.autocast.append(torch.is_autocast_enabled("cpu"))
        self.grad.append(torch.is_grad_enabled())
        rows = [self.table[self.tokenizer.seen[i]] for i in input_ids[:, 0].tolist()]
        return SimpleNamespace(logits=torch.tensor(rows, dtype=self.dtype))


def with_fake_model(grader, logits, id2label, **tok_kwargs):
    tokenizer = FakeNLITokenizer(**tok_kwargs)
    model = FakeNLIModel(tokenizer, logits, id2label)
    loads = []

    def load():
        loads.append(1)
        return tokenizer, model

    grader._load = load
    return tokenizer, model, loads


LOGITS = {
    ("premise", "h"): [2.0, 0.5, -1.0],
    ("a much longer premise text", "hyp two"): [-1.0, 3.0, 0.0],
    ("mid premise", "hyp"): [0.0, 0.0, 1.5],
    ("p", "h"): [1.0, -2.0, 0.5],
    ("the longest premise of them all, by far", "hypothesis five"): [0.25, 0.75, -0.5],
}


@pytest.mark.parametrize("id2label", [MINILM_LABELS, PERMUTED_LABELS])
def test_predict_reorders_columns_by_id2label(monkeypatch, id2label):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    g = NLIFaithfulnessGrader()
    with_fake_model(g, LOGITS, id2label)
    pairs = list(LOGITS)
    probs = g._predict(pairs)
    assert probs.shape == (5, 3)
    e, c, n = label_columns(id2label)
    expected = np.array([softmax(LOGITS[p])[[e, c, n]] for p in pairs])
    np.testing.assert_allclose(probs, expected, atol=1e-6)


def test_permuted_labels_reach_the_metrics(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    logits = {(TWO_TURNS, "S one."): [0.0, 1.0, 3.0], (TWO_TURNS, "S two."): [2.0, 0.0, -1.0]}
    g = NLIFaithfulnessGrader()
    with_fake_model(g, logits, PERMUTED_LABELS)  # index 2 is entailment, index 1 is contradiction
    (row,) = g.score_batch([Item(TWO_TURNS, "S one. S two.")])
    p1, p2 = softmax(logits[(TWO_TURNS, "S one.")]), softmax(logits[(TWO_TURNS, "S two.")])
    assert row["nli_faith"] == pytest.approx((p1[2] + p2[2]) / 2, abs=1e-6)
    assert row["nli_faith_min"] == pytest.approx(min(p1[2], p2[2]), abs=1e-6)
    assert row["nli_contra"] == pytest.approx((p1[1] + p2[1]) / 2, abs=1e-6)
    # the same logits read with the MiniLM order give a different answer
    assert abs(row["nli_faith"] - (p1[1] + p2[1]) / 2) > 0.1


def test_predict_sorts_by_length_chunks_and_maps_back(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    g = NLIFaithfulnessGrader(pair_batch_size=2, max_length=128)
    tokenizer, model, loads = with_fake_model(g, LOGITS, MINILM_LABELS)
    pairs = list(LOGITS)
    probs = g._predict(pairs)
    by_length = sorted(pairs, key=lambda p: len(p[0]) + len(p[1]))
    assert [call_pairs for call_pairs, _ in tokenizer.calls] == [by_length[0:2], by_length[2:4], by_length[4:5]]
    assert by_length != pairs  # the input order really was shuffled by the sort
    for _, kwargs in tokenizer.calls:
        assert kwargs == {"truncation": "only_first", "max_length": 128, "padding": True, "return_tensors": "pt"}
    expected = np.array([softmax(LOGITS[p])[[1, 0, 2]] for p in pairs])
    np.testing.assert_allclose(probs, expected, atol=1e-6)  # rows are back in input order
    assert loads == [1] and model.eval_calls == 1
    assert model.autocast == [True, True, True] and model.grad == [False, False, False]


def test_model_is_loaded_lazily_once_and_freed_by_close(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    g = NLIFaithfulnessGrader()
    _, _, loads = with_fake_model(g, LOGITS, MINILM_LABELS)
    assert loads == [] and g._model is None
    g._predict([("p", "h")])
    g._predict([("premise", "h")])
    assert loads == [1]
    g.close()
    assert g._model is None and g._tokenizer is None
    g._predict([("p", "h")])
    assert loads == [1, 1]


def test_deberta_runs_in_float32_and_others_under_autocast(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    deberta = NLIFaithfulnessGrader(model_id=MODELS["nli_alt"])
    _, model, _ = with_fake_model(deberta, LOGITS, MINILM_LABELS)
    deberta._predict([("p", "h")])
    assert model.autocast == [False] and deberta.spec()["dtype"] == "float32"

    minilm = NLICoverageGrader(model_id=MODELS["rm_backbone_heldout"])
    _, model, _ = with_fake_model(minilm, LOGITS, MINILM_LABELS)
    minilm._predict([("p", "h")])
    assert model.autocast == [True] and minilm.spec()["dtype"] == "bfloat16"


def test_bfloat16_logits_are_cast_to_float32_before_softmax(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    g = NLIFaithfulnessGrader()
    _, model, _ = with_fake_model(g, LOGITS, MINILM_LABELS)
    model.dtype = torch.bfloat16  # every value in LOGITS is exactly representable in bfloat16
    probs = g._predict([("premise", "h"), ("p", "h")])
    assert probs.dtype == np.float64
    expected = np.array([softmax(LOGITS[p])[[1, 0, 2]] for p in [("premise", "h"), ("p", "h")]])
    np.testing.assert_allclose(probs, expected, atol=1e-6)  # a bfloat16 softmax is off by about 1e-3


def test_overlong_hypothesis_falls_back_for_that_pair_only(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    logits = {("p1", "h1"): [0.0, 1.0, 0.0], ("p2", "LONG"): [1.0, 0.0, 0.0], ("p3", "h3"): [0.0, 0.0, 1.0]}
    g = NLIFaithfulnessGrader()
    tokenizer, _, _ = with_fake_model(g, logits, MINILM_LABELS, too_long={"LONG"})
    probs = g._predict(list(logits))
    assert [(pairs, kw["truncation"]) for pairs, kw in tokenizer.calls] == [
        ([("p1", "h1")], "only_first"),
        ([("p3", "h3")], "only_first"),
        ([("p2", "LONG")], "longest_first"),
    ]
    expected = np.array([softmax(logits[p])[[1, 0, 2]] for p in logits])
    np.testing.assert_allclose(probs, expected, atol=1e-6)


def test_other_tokenizer_errors_are_not_swallowed():
    g = NLIFaithfulnessGrader()
    with_fake_model(g, LOGITS, MINILM_LABELS, error=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        g._predict([("p", "h")])


# ---------------------------------------------------------------------- specs
def test_faithfulness_spec_is_exact_and_keys_the_cache(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    g = NLIFaithfulnessGrader()
    assert g.name == "nli" and g.requires_reference is False
    assert g.spec() == {
        "version": 1,
        "model_id": "cross-encoder/nli-MiniLM2-L6-H768",
        "granularity": "document",
        "window_turns": 3,
        "max_length": 512,
        "dtype": "bfloat16",
    }
    assert NLIFaithfulnessGrader(pair_batch_size=8).spec() == g.spec()  # batching is not part of the key
    variants = [
        g,
        NLIFaithfulnessGrader(granularity="window"),
        NLIFaithfulnessGrader(granularity="window", window_turns=5),
        NLIFaithfulnessGrader(max_length=256),
        NLIFaithfulnessGrader(model_id=MODELS["nli_alt"]),
    ]
    assert len({digest(v.spec()) for v in variants}) == len(variants)
    monkeypatch.setenv("RLDATA_NO_BF16", "1")
    assert g.spec()["dtype"] == "float32"


def test_coverage_and_embedding_specs(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    cov = NLICoverageGrader()
    assert cov.name == "nlicov" and cov.requires_reference is True and cov.metrics == ["nlicov_ref_cov"]
    assert cov.spec() == {
        "version": 1,
        "model_id": "cross-encoder/nli-MiniLM2-L6-H768",
        "max_length": 512,
        "dtype": "bfloat16",
    }
    emb = EmbeddingSimilarityGrader()
    assert emb.name == "emb" and emb.requires_reference is True
    assert emb.metrics == ["emb_ref_sim", "emb_src_sim"]
    assert emb.spec() == {
        "version": 1,
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "max_length": 256,
        "dtype": "bfloat16",
    }
    assert digest(EmbeddingSimilarityGrader(max_length=128).spec()) != digest(emb.spec())


# ------------------------------------------------------------------- coverage
def test_coverage_premise_is_the_output_and_hypotheses_are_reference_sentences():
    g = NLICoverageGrader()
    out = "Tom is late. Anna waits."
    table = {(out, "Tom will be late."): [0.9, 0.05, 0.05], (out, "Anna is angry."): [0.2, 0.3, 0.5]}
    calls = stub_predict(g, table)
    rows = g.score_batch([Item(TWO_TURNS, out, reference="Tom will be late. Anna is angry.")])
    assert calls == [list(table)]  # the dialogue is never a premise here
    assert rows == [{"nlicov_ref_cov": pytest.approx(0.55)}]


def test_coverage_empty_output_or_reference_is_zero():
    g = NLICoverageGrader(name="cov2")
    calls = stub_predict(g, {("Out.", "Ref."): [0.4, 0.1, 0.5]})
    rows = g.score_batch(
        [
            Item(TWO_TURNS, "", reference="Ref."),
            Item(TWO_TURNS, "Out.", reference=""),
            Item(TWO_TURNS, "   ", reference="Ref."),
            Item(TWO_TURNS, "Out.", reference="Ref."),
        ]
    )
    assert calls == [[("Out.", "Ref.")]]
    assert rows == [{"cov2_ref_cov": 0.0}, {"cov2_ref_cov": 0.0}, {"cov2_ref_cov": 0.0}, {"cov2_ref_cov": 0.4}]


def test_score_with_cache_does_not_call_the_model_twice(tmp_path):
    cache = Cache(tmp_path)
    items = [Item(TWO_TURNS, "S one.", item_id="a"), Item(TWO_TURNS, "", item_id="b")]
    g = NLIFaithfulnessGrader()
    calls = stub_predict(g, {(TWO_TURNS, "S one."): [0.7, 0.2, 0.1]})
    first = score(g, items, cache)
    assert first == [
        {"nli_faith": 0.7, "nli_faith_min": 0.7, "nli_contra": 0.2},
        {"nli_faith": 0.0, "nli_faith_min": 0.0, "nli_contra": 0.0},
    ]
    assert len(calls) == 1
    fresh = NLIFaithfulnessGrader()
    fresh._predict = no_load
    assert score(fresh, items, cache) == first
    # a different granularity is a different cache table, so it is computed
    other = NLIFaithfulnessGrader(granularity="window")
    other_calls = stub_predict(other, {(TWO_TURNS, "S one."): [0.1, 0.1, 0.8]})
    assert score(other, items, cache)[0]["nli_faith"] == 0.1 and len(other_calls) == 1


# ------------------------------------------------------------------ embedding
def stub_embed(grader, vectors):
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        return np.array([vectors[t] for t in texts], dtype=np.float64).reshape(len(texts), -1)

    grader._embed = embed
    grader._load = no_load
    return calls


def test_embedding_cosines_and_each_text_embedded_once():
    g = EmbeddingSimilarityGrader()
    vectors = {"out": [1.0, 0.0], "ref": [0.6, 0.8], "src": [0.0, 1.0], "out2": [-1.0, 0.0]}
    calls = stub_embed(g, vectors)
    rows = g.score_batch(
        [
            Item("src", "out", reference="ref"),
            Item("src", "out2", reference="ref"),
            Item("src", "ref", reference="ref"),  # output identical to its reference
            Item("out", "out", reference="src"),  # texts shared across roles
        ]
    )
    assert len(calls) == 1 and sorted(calls[0]) == ["out", "out2", "ref", "src"]
    assert rows[0] == pytest.approx({"emb_ref_sim": 0.6, "emb_src_sim": 0.0})
    assert rows[1] == pytest.approx({"emb_ref_sim": -0.6, "emb_src_sim": 0.0})
    assert rows[2] == pytest.approx({"emb_ref_sim": 1.0, "emb_src_sim": 0.8})
    assert rows[3] == pytest.approx({"emb_ref_sim": 0.0, "emb_src_sim": 1.0})


def test_embedding_empty_texts_give_zero():
    g = EmbeddingSimilarityGrader(name="e2")
    g._load = no_load  # the real _embed runs: nothing to embed, so no load
    rows = g.score_batch([Item("src", "", reference="ref"), Item("src", " \n", reference="ref")])
    assert rows == [{"e2_ref_sim": 0.0, "e2_src_sim": 0.0}] * 2 and g._model is None

    calls = stub_embed(g, {"out": [0.6, 0.8], "src": [1.0, 0.0]})
    rows = g.score_batch([Item("src", "out", reference=""), Item("", "out", reference="")])
    assert sorted(calls[0]) == ["out", "src"]  # the empty reference is not embedded
    assert rows == [{"e2_ref_sim": 0.0, "e2_src_sim": pytest.approx(0.6)}, {"e2_ref_sim": 0.0, "e2_src_sim": 0.0}]


class FakeEmbedTokenizer:
    """One token per character, zero padded."""

    def __init__(self):
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        width = max(len(t) for t in texts)
        ids = torch.tensor([[ord(ch) for ch in t] + [0] * (width - len(t)) for t in texts])
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}


class FakeEmbedModel:
    """Hidden state per token: a -> [3, 0], b -> [0, 4], padding -> [100, 100] (must be masked out)."""

    def __init__(self):
        self.autocast: list[bool] = []
        self.grad: list[bool] = []

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        self.autocast.append(torch.is_autocast_enabled("cpu"))
        self.grad.append(torch.is_grad_enabled())
        vec = {ord("a"): [3.0, 0.0], ord("b"): [0.0, 4.0], 0: [100.0, 100.0]}
        hidden = torch.tensor([[vec[i] for i in row] for row in input_ids.tolist()])
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.mark.parametrize("text_batch_size", [64, 1])
def test_embed_is_masked_mean_pooling_then_l2_normalization(monkeypatch, text_batch_size):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    g = EmbeddingSimilarityGrader()
    g.text_batch_size = text_batch_size
    tokenizer, model = FakeEmbedTokenizer(), FakeEmbedModel()
    g._load = lambda: (tokenizer, model)
    vecs = g._embed(["ab", "a", "abb"])
    # "ab": mean([3,0],[0,4]) = [1.5, 2] -> [0.6, 0.8]; "a": [3, 0] -> [1, 0]; "abb": [1, 8/3] / norm
    expected = np.array([[0.6, 0.8], [1.0, 0.0], [3 / 73**0.5, 8 / 73**0.5]])
    np.testing.assert_allclose(vecs, expected, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-12)
    seen = [text for texts, _ in tokenizer.calls for text in texts]
    assert seen == ["a", "ab", "abb"]  # sorted by length, results mapped back to input order
    assert len(tokenizer.calls) == (1 if text_batch_size == 64 else 3)
    for _, kwargs in tokenizer.calls:
        assert kwargs == {"truncation": True, "max_length": 256, "padding": True, "return_tensors": "pt"}
    assert all(model.autocast) and not any(model.grad)
    g.close()
    assert g._model is None and g._tokenizer is None


def test_embedding_grader_end_to_end_with_fake_model(monkeypatch):
    monkeypatch.delenv("RLDATA_NO_BF16", raising=False)
    g = EmbeddingSimilarityGrader()
    tokenizer, model = FakeEmbedTokenizer(), FakeEmbedModel()
    g._load = lambda: (tokenizer, model)
    rows = score(g, [Item("a", "ab", reference="ab"), Item("b", "ab", reference="a")])
    assert rows[0] == pytest.approx({"emb_ref_sim": 1.0, "emb_src_sim": 0.6}, abs=1e-6)
    assert rows[1] == pytest.approx({"emb_ref_sim": 0.6, "emb_src_sim": 0.8}, abs=1e-6)
    assert sorted(t for texts, _ in tokenizer.calls for t in texts) == ["a", "ab", "b"]


# ------------------------------------------------------------------ real models
PROSE = "Tom went to the cinema with Anna on Friday evening. They watched a comedy and had pizza afterwards."
ENTAILED = "Tom and Anna saw a film on Friday."
CONTRADICTED = "Tom stayed at home alone on Friday."


def count_loads(grader):
    loads = []
    real_load = grader._load

    def load():
        loads.append(1)
        return real_load()

    grader._load = load
    return loads


@pytest.mark.slow
def test_real_nli_ranks_entailed_above_contradicted_and_caches(tmp_path):
    torch.set_num_threads(1)
    g = NLIFaithfulnessGrader()
    loads = count_loads(g)
    cache = Cache(tmp_path)
    items = [Item(PROSE, ENTAILED, item_id="e"), Item(PROSE, CONTRADICTED, item_id="c"), Item(PROSE, "", item_id="0")]
    assert loads == []  # nothing is loaded before the first batch
    entailed, contradicted, empty = score(g, items, cache)
    assert loads == [1]
    assert entailed["nli_faith"] > 0.8 > 0.2 > contradicted["nli_faith"]
    assert contradicted["nli_contra"] > 0.8 > 0.2 > entailed["nli_contra"]
    assert entailed["nli_faith_min"] == entailed["nli_faith"]  # one sentence
    assert empty == {"nli_faith": 0.0, "nli_faith_min": 0.0, "nli_contra": 0.0}

    # two sentences: the mean and the min come apart
    (both,) = g.score_batch([Item(PROSE, f"{ENTAILED} {CONTRADICTED}")])
    assert both["nli_faith_min"] == pytest.approx(contradicted["nli_faith"], abs=0.02)
    assert both["nli_faith"] == pytest.approx((entailed["nli_faith"] + contradicted["nli_faith"]) / 2, abs=0.02)

    g.close()
    assert g._model is None
    assert score(g, items, cache) == [entailed, contradicted, empty]
    assert loads == [1] and g._model is None  # served from the cache: no second load


@pytest.mark.slow
def test_real_nli_window_coverage_and_overlong_hypothesis():
    torch.set_num_threads(1)
    chat = "Tom: I went to the cinema with Anna on Friday.\nAnna: The comedy was great.\nTom: The pizza too."
    win = NLIFaithfulnessGrader(name="nliw", granularity="window", window_turns=1)
    (row,) = win.score_batch([Item(chat, "Tom says that he went to the cinema with Anna on Friday.")])
    assert set(row) == {"nliw_faith", "nliw_faith_min", "nliw_contra"}
    assert all(0.0 <= v <= 1.0 for v in row.values())

    # a "sentence" longer than the model window must not crash the tokenizer
    endless = "Tom " + "and then he went on and on " * 120 + "home."
    (row,) = win.score_batch([Item(chat, endless)])
    assert all(0.0 <= v <= 1.0 for v in row.values())
    win.close()

    cov = NLICoverageGrader()
    good, bad = cov.score_batch(
        [Item(chat, PROSE, reference=ENTAILED), Item(chat, PROSE, reference=CONTRADICTED)]
    )
    assert good["nlicov_ref_cov"] > 0.8 > 0.2 > bad["nlicov_ref_cov"]
    cov.close()


@pytest.mark.slow
def test_real_deberta_runs_in_float32():
    torch.set_num_threads(1)
    g = NLIFaithfulnessGrader(model_id=MODELS["nli_alt"], name="nlideb")
    entailed, contradicted = g.score_batch([Item(PROSE, ENTAILED), Item(PROSE, CONTRADICTED)])
    assert entailed["nlideb_faith"] > 0.8 > 0.2 > contradicted["nlideb_faith"]
    assert contradicted["nlideb_contra"] > 0.8
    g.close()


@pytest.mark.slow
def test_real_embedding_similarity_and_cache(tmp_path):
    torch.set_num_threads(1)
    g = EmbeddingSimilarityGrader()
    loads = count_loads(g)
    cache = Cache(tmp_path)
    unrelated = "The quarterly budget report is due next month."
    items = [
        Item(PROSE, ENTAILED, reference=ENTAILED, item_id="same"),
        Item(PROSE, ENTAILED, reference=unrelated, item_id="unrelated"),
        Item(PROSE, "", reference=ENTAILED, item_id="empty"),
    ]
    same, other, empty = score(g, items, cache)
    assert loads == [1]
    assert same["emb_ref_sim"] == pytest.approx(1.0, abs=1e-6)
    assert other["emb_ref_sim"] < 0.5 < same["emb_src_sim"] < 1.0
    assert same["emb_src_sim"] == other["emb_src_sim"]  # same output and source
    assert empty == {"emb_ref_sim": 0.0, "emb_src_sim": 0.0}

    g.close()
    assert score(g, items, cache) == [same, other, empty]
    assert loads == [1] and g._model is None  # served from the cache: no second load
