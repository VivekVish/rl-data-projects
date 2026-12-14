"""Data loaders, the label correction and the fixed splits (offline, uses the cached datasets)."""

import numpy as np

from openeval import data
from openeval.data import (
    DIMENSIONS,
    DSE_EXCHANGED_ANNOTATOR,
    DSE_NEURAL9,
    TARGETS,
    build_splits,
    dse_halves,
    dse_pilot,
    feedback_prompts,
    load_dialsummeval,
    load_samsum,
    load_summeval,
    samsum_eval_set,
    samsum_train_pool,
    samsum_val_set,
    splits,
    two_reference_set,
)


def _resid(rows, values):
    """Remove dialogue and system means (double centering on the complete 100 x 14 design)."""
    dialogues = sorted({r.input_id for r in rows})
    systems = sorted({r.system for r in rows})
    m = np.zeros((len(dialogues), len(systems)))
    di = {d: i for i, d in enumerate(dialogues)}
    si = {s: i for i, s in enumerate(systems)}
    for r, v in zip(rows, values, strict=True):
        m[di[r.input_id], si[r.system]] = v
    m = m - m.mean(axis=1, keepdims=True) - m.mean(axis=0, keepdims=True) + m.mean()
    return m.ravel()


def test_dialsummeval_shape_and_restored_text():
    rows = load_dialsummeval()
    assert len(rows) == 1400 and len({r.input_id for r in rows}) == 100 and len({r.system for r in rows}) == 14
    assert all(len(r.ratings[d]) == 3 for r in rows for d in DIMENSIONS)
    refs = [r for r in rows if r.system == "Reference"]
    # the released references are fully lowercased; the loader restores the original cased text
    assert all(r.raw_output == r.raw_output.lower() for r in refs)
    assert sum(r.output != r.output.lower() for r in refs) >= 99
    assert all("\n" in r.source or ":" in r.source for r in rows)
    assert not any(" ." in r.output or " ," in r.output for r in rows if r.system in ("PGN", "UniLM", "PLM-BART"))


def test_label_correction_aligns_the_third_annotator():
    fixed, released = load_dialsummeval(), load_dialsummeval(fix_labels=False)
    k = DSE_EXCHANGED_ANNOTATOR
    # (a) verbatim extracts cannot contradict the chat: after the correction both attentive
    # annotators put LEAD-3 consistency at ceiling; as released, annotator k does not.
    lead = [r for r in fixed if r.system == "LEAD-3"]
    for annotator in (1, k):
        assert sum(r.ratings["consistency"][annotator] == 5 for r in lead) >= 99
    assert sum(r.ratings["consistency"][k] == 5 for r in released if r.system == "LEAD-3") < 50
    # (b) for every annotator pair, the same-label correlation exceeds the cross-label one
    for a, b in ((0, 1), (0, k), (1, k)):
        con_a = _resid(fixed, [r.ratings["consistency"][a] for r in fixed])
        rel_a = _resid(fixed, [r.ratings["relevance"][a] for r in fixed])
        con_b = _resid(fixed, [r.ratings["consistency"][b] for r in fixed])
        rel_b = _resid(fixed, [r.ratings["relevance"][b] for r in fixed])
        same = (np.corrcoef(con_a, con_b)[0, 1] + np.corrcoef(rel_a, rel_b)[0, 1]) / 2
        cross = (np.corrcoef(con_a, rel_b)[0, 1] + np.corrcoef(rel_a, con_b)[0, 1]) / 2
        assert same > cross + 0.1, (a, b, same, cross)
    # (c) released values are kept and only two columns of one annotator changed
    for f, r in zip(fixed, released, strict=True):
        assert f.raw_ratings == r.ratings
        assert f.ratings["coherence"] == r.ratings["coherence"] and f.ratings["fluency"] == r.ratings["fluency"]
        assert f.ratings["consistency"][k] == r.ratings["relevance"][k]
        assert f.ratings["consistency"][:k] == r.ratings["consistency"][:k]
    # (d) the correction raises inter-annotator agreement (0.52 to 0.65 and 0.55 to 0.67 pooled)
    for dim, before, after in (("consistency", 0.52, 0.65), ("relevance", 0.55, 0.67)):
        for rows, expected in ((released, before), (fixed, after)):
            m = np.array([r.ratings[dim] for r in rows])
            r_mean = np.mean([np.corrcoef(m[:, i], m[:, j])[0, 1] for i, j in ((0, 1), (0, 2), (1, 2))])
            assert abs(r_mean - expected) < 0.01


def test_composite_targets():
    r = load_dialsummeval()[0]
    assert set(TARGETS) == {"consistency", "relevance", "content", "form"}
    assert np.isclose(r.mean("content"), (r.mean("consistency") + r.mean("relevance")) / 2)
    assert np.isclose(r.mean("form"), (r.mean("coherence") + r.mean("fluency")) / 2)
    assert len(r.rater_scores("content")) == 3
    assert np.isclose(np.mean(r.rater_scores("form")), r.mean("form"))


def test_summeval_loads_with_three_experts():
    rows = load_summeval()
    assert len(rows) == 1600 and len({r.input_id for r in rows}) == 100
    assert all(len(r.ratings["consistency"]) == 3 for r in rows)


def test_split_file_matches_a_fresh_rebuild():
    assert splits() == build_splits()


def test_splits_are_disjoint_and_balanced():
    rated = load_dialsummeval()
    half_a, half_b = dse_halves()
    assert len(half_a) == len(half_b) == 50 and not half_a & half_b
    assert half_a | half_b == {r.input_id for r in rated}
    assert len(dse_pilot()) == 10 and dse_pilot() <= half_a
    mean = {name: np.mean([r.mean("content") for r in rated if r.input_id in half]) for name, half in (("a", half_a), ("b", half_b))}
    assert abs(mean["a"] - mean["b"]) < 0.05

    test, pool, val, fb, sft = samsum_eval_set(), samsum_eval_set(None), samsum_val_set(), feedback_prompts(), samsum_train_pool()
    assert (len(test), len(val), len(fb)) == (300, 200, 512)
    assert {e.id for e in test} <= {e.id for e in pool}
    sources = [{e.source for e in xs} for xs in (pool, val, fb, sft)]
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            assert not sources[i] & sources[j]
    rated_sources = {r.source for r in rated}
    assert not rated_sources & sources[0] and not rated_sources & sources[3]
    train_sources = {e.source for e in load_samsum("train")}
    assert not sources[0] & train_sources and not sources[1] & train_sources
    assert all(len(e.source.split()) <= data.MAX_WORDS for xs in (pool, val, fb) for e in xs)
    assert samsum_eval_set(50) == test[:50] and samsum_train_pool(10) == sft[:10]


def test_two_reference_set_has_two_different_human_summaries():
    pairs = two_reference_set()
    assert len(pairs) >= 80
    assert all(second.strip() and second.strip() != ex.reference.strip() for ex, second in pairs)
    assert not {ex.source for ex, _ in pairs} & {e.source for e in samsum_train_pool()}


def test_neural9_are_the_pretrained_abstractive_systems():
    systems = {r.system for r in load_dialsummeval()}
    assert set(DSE_NEURAL9) <= systems and len(DSE_NEURAL9) == 9
