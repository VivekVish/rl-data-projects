"""Tests for openeval.metaeval: synthetic rows with known structure, then the real ratings.

The synthetic rater model is ``rating = 3 + quality + extras + independent rater noise``, so
the expected size of every statistic can be worked out by hand. The cluster bootstrap and
the leave-one-rater-out statistics are checked against a slow, literal re-implementation
of the spec (``brute_confirmatory`` and explicitly rebuilt resamples).
"""

from __future__ import annotations

import dataclasses
import math
from itertools import combinations

import numpy as np
import pytest
from scipy import stats as st

from openeval import metaeval as M
from openeval.data import DIMENSIONS, DSE_NEURAL9, RatedOutput, load_dialsummeval
from runlab.stats import holm, human_equivalent_raters

SYSTEMS = tuple(f"S{k}" for k in range(9))
SOURCE = "Ann: Let's meet at five at the station.\nBob: OK, see you there."


def make_rows(
    n_dialogues: int = 40,
    systems: tuple[str, ...] = SYSTEMS,
    *,
    seed: int = 0,
    rater_sd: float = 0.8,
    n_raters: int = 3,
    length_effect: float = 0.0,
    difficulty_sd: float = 0.0,
    system_means: dict[str, float] | None = None,
) -> tuple[list[RatedOutput], dict[str, np.ndarray]]:
    """Synthetic rated outputs and the latent variables behind them (aligned arrays)."""
    rng = np.random.default_rng(seed)
    rows: list[RatedOutput] = []
    latent: dict[str, list[float]] = {"quality": [], "log_words": [], "difficulty": []}
    for d in range(n_dialogues):
        difficulty = float(rng.normal(0, difficulty_sd)) if difficulty_sd else 0.0
        for name in systems:
            quality = float(rng.normal())
            n_words = int(rng.integers(5, 60))
            mean = 3 + quality + difficulty + length_effect * math.log1p(n_words)
            mean += (system_means or {}).get(name, 0.0)
            ratings = {
                dim: [float(v) for v in mean + rng.normal(0, rater_sd, n_raters)] for dim in DIMENSIONS
            }
            rows.append(
                RatedOutput(
                    item_id=f"d{d:03d}:{name}",
                    input_id=f"d{d:03d}",
                    system=name,
                    source=SOURCE,
                    output=" ".join(["w"] * n_words),
                    reference="ref",
                    ratings=ratings,
                    dataset="synthetic",
                )
            )
            latent["quality"].append(quality)
            latent["log_words"].append(math.log1p(n_words))
            latent["difficulty"].append(difficulty)
    return rows, {k: np.array(v) for k, v in latent.items()}


def tiny_row(input_id: str, system: str, scores: list[float], output: str = "a b c") -> RatedOutput:
    """A row whose four dimensions all carry the same per-rater scores."""
    return RatedOutput(
        item_id=f"{input_id}:{system}",
        input_id=input_id,
        system=system,
        source=SOURCE,
        output=output,
        reference="ref",
        ratings={dim: list(scores) for dim in DIMENSIONS},
        dataset="synthetic",
    )


def brute_confirmatory(rows: list[RatedOutput], score: np.ndarray, target: str) -> dict[str, float]:
    """The statistics of the spec, written out literally with ``within_corr`` (no shortcuts)."""
    g = np.array([r.input_id for r in rows])
    raters = np.array([r.rater_scores(target) for r in rows])
    w = np.log1p(np.array([len(r.output.split()) for r in rows], dtype=float))
    k = raters.shape[1]
    panels = [np.delete(raters, i, axis=1).mean(axis=1) for i in range(k)]
    out = {
        "plain": np.mean([M.within_corr(score, panels[i], g) for i in range(k)]),
        "partial": np.mean([M.within_corr(score, panels[i], g, covariate=w) for i in range(k)]),
        "human_plain": np.mean([M.within_corr(raters[:, i], panels[i], g) for i in range(k)]),
        "human_partial": np.mean([M.within_corr(raters[:, i], panels[i], g, covariate=w) for i in range(k)]),
        "r1": np.mean([M.within_corr(raters[:, a], raters[:, b], g) for a, b in combinations(range(k), 2)]),
        "full_plain": M.within_corr(score, raters.mean(axis=1), g),
        "full_partial": M.within_corr(score, raters.mean(axis=1), g, covariate=w),
    }
    out["q"] = out["plain"] / out["human_plain"]
    out["q_partial"] = out["partial"] / out["human_partial"]
    out["k_star"] = human_equivalent_raters(float(out["q"]), float(out["r1"]))
    out["partial_minus_human"] = out["partial"] - out["human_partial"]
    return {name: float(v) for name, v in out.items()}


def rebuilt_resample(
    rows: list[RatedOutput], score: np.ndarray, drawn_ids: np.ndarray
) -> tuple[list[RatedOutput], np.ndarray]:
    """All rows of every drawn dialogue, each drawn copy under its own dialogue id."""
    by_id: dict[str, list[int]] = {}
    for k, r in enumerate(rows):
        by_id.setdefault(r.input_id, []).append(k)
    new_rows, index = [], []
    for copy, dialogue in enumerate(drawn_ids):
        for k in by_id.get(str(dialogue), []):
            new_rows.append(dataclasses.replace(rows[k], input_id=f"copy{copy:04d}"))
            index.append(k)
    return new_rows, score[np.array(index, dtype=int)]


# ------------------------------------------------------------------ targets and raters
def test_human_target_rater_matrix_and_subset_mask():
    a = dataclasses.replace(
        tiny_row("d0", "A", [1.0, 2.0, 3.0]),
        ratings={
            "coherence": [5.0, 5.0, 5.0],
            "consistency": [1.0, 2.0, 3.0],
            "fluency": [3.0, 4.0, 5.0],
            "relevance": [3.0, 4.0, 2.0],
        },
    )
    b = tiny_row("d0", "B", [4.0, 4.0, 1.0])
    rows = [a, b]
    assert M.human_target(rows, "consistency").tolist() == [2.0, 3.0]
    assert M.human_target(rows, "content").tolist() == [2.5, 3.0]
    assert M.rater_matrix(rows, "consistency").tolist() == [[1.0, 2.0, 3.0], [4.0, 4.0, 1.0]]
    # a composite is averaged per rater, so the rater structure survives
    assert M.rater_matrix(rows, "content").tolist() == [[2.0, 3.0, 2.5], [4.0, 4.0, 1.0]]
    assert M.rater_matrix(rows, "form").tolist() == [[4.0, 4.5, 5.0], [4.0, 4.0, 1.0]]
    assert M.subset_mask(rows, ["B"]).tolist() == [False, True]
    assert M.subset_mask(rows, "A").tolist() == [True, False]
    assert M.subset_mask(rows, None).tolist() == [True, True]
    assert M.subset_mask(rows, (s for s in ("A", "B"))).tolist() == [True, True]
    assert M.rater_matrix([], "consistency").shape == (0, 0)


def test_rater_matrix_rejects_ragged_raters():
    rows = [tiny_row("d0", "A", [1.0, 2.0, 3.0]), tiny_row("d0", "B", [1.0, 2.0])]
    with pytest.raises(ValueError, match="raters"):
        M.rater_matrix(rows, "consistency")


def test_length_covariate_is_log1p_of_whitespace_words():
    rows = [
        tiny_row("d0", "A", [1.0, 2.0], output="one two  three"),
        tiny_row("d0", "B", [1.0, 2.0], output=""),
    ]
    assert M.length_covariate(rows).tolist() == [math.log(4.0), 0.0]


# ------------------------------------------------------- the within-dialogue statistic
def test_within_corr_removes_group_means():
    g = ["a", "a", "b", "b"]
    x, y = [1.0, 2.0, 11.0, 12.0], [2.0, 1.0, 12.0, 11.0]
    assert np.corrcoef(x, y)[0, 1] > 0.9  # the pooled number is carried by the group means
    assert M.within_corr(x, y, g) == pytest.approx(-1.0)
    # demeaned x = (-1, 0, 1, -1, 1), demeaned y = (-1/3, 2/3, -1/3, -1, 1): r = 2 / sqrt(4 * 8/3)
    g5 = ["a", "a", "a", "b", "b"]
    assert M.within_corr([0, 1, 2, 10, 12], [0, 1, 0, 5, 7], g5) == pytest.approx(math.sqrt(3 / 8))


def test_within_corr_partials_the_covariate_with_one_pooled_slope():
    # per group: c = (-1, 1, 0, 0), a = (0, 0, 1, -1), x = a + 3c, y = a - 2c, plus group offsets
    c = np.array([-1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0])
    a = np.array([0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0])
    offset = np.array([0.0] * 4 + [1.0] * 4)
    x, y, cov = a + 3 * c + 100 * offset, a - 2 * c + 50 * offset, c + 7 * offset
    g = np.array([0] * 4 + [1] * 4)
    assert M.within_corr(x, y, g) == pytest.approx(-10 / math.sqrt(200))
    assert M.within_corr(x, y, g, covariate=cov) == pytest.approx(1.0)


def test_within_corr_with_covariate_matches_explicit_regression():
    rng = np.random.default_rng(0)
    n, n_groups = 120, 15
    g = rng.integers(0, n_groups, n)
    cov = rng.normal(size=n)
    x = rng.normal(size=n) + 0.8 * cov + g
    y = 0.5 * x + rng.normal(size=n) - 0.6 * cov - 2 * g

    def demean(v):
        return v - np.array([v[g == k].mean() for k in range(n_groups)])[g]

    xd, yd, cd = demean(x), demean(y), demean(cov)
    rx = xd - (xd @ cd) / (cd @ cd) * cd
    ry = yd - (yd @ cd) / (cd @ cd) * cd
    assert M.within_corr(x, y, g, covariate=cov) == pytest.approx(np.corrcoef(rx, ry)[0, 1], abs=1e-12)
    assert M.within_corr(x, y, g) == pytest.approx(np.corrcoef(xd, yd)[0, 1], abs=1e-12)


def test_within_corr_drops_non_finite_rows():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(10), 5)
    x, y, cov = rng.normal(size=50), rng.normal(size=50), rng.normal(size=50)
    keep = np.ones(50, dtype=bool)
    keep[[3, 17, 30]] = False
    x2, y2, cov2 = x.copy(), y.copy(), cov.copy()
    x2[3], y2[17], cov2[30] = np.nan, np.inf, -np.inf
    assert M.within_corr(x2, y2, g, covariate=cov2) == pytest.approx(
        M.within_corr(x[keep], y[keep], g[keep], covariate=cov[keep]), abs=1e-12
    )
    # a bad covariate value only matters when the covariate is used
    keep_xy = np.ones(50, dtype=bool)
    keep_xy[[3, 17]] = False
    assert M.within_corr(x2, y2, g) == pytest.approx(
        M.within_corr(x[keep_xy], y[keep_xy], g[keep_xy]), abs=1e-12
    )


def test_within_corr_is_nan_without_within_group_variance():
    g = np.repeat(np.arange(4), 3)
    rng = np.random.default_rng(2)
    y = rng.normal(size=12)
    constant_within = np.repeat([0.1, 3.7, 2.2, 9.9], 3)  # varies between groups only
    assert math.isnan(M.within_corr(constant_within, y, g))
    assert math.isnan(M.within_corr(y, constant_within, g))
    assert math.isnan(M.within_corr([1.0, 2.0], [2.0, 1.0], [0, 0]))  # fewer than 3 rows


def test_within_corr_covariate_edge_cases():
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(6), 4)
    x, y, cov = rng.normal(size=24), rng.normal(size=24), rng.normal(size=24)
    # nothing is left of a side that is an exact linear function of the covariate within groups
    assert math.isnan(M.within_corr(2.5 * cov + g, y, g, covariate=cov))
    assert math.isnan(M.within_corr(x, -cov + 3.0, g, covariate=cov))
    # a covariate without within-group variance has nothing to remove
    assert M.within_corr(x, y, g, covariate=g.astype(float)) == pytest.approx(M.within_corr(x, y, g))


def test_within_corr_validates_shapes():
    with pytest.raises(ValueError):
        M.within_corr([1.0, 2.0, 3.0], [1.0, 2.0], [0, 0, 0])
    with pytest.raises(ValueError):
        M.within_corr([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], [0, 0, 0], covariate=[1.0])


# ----------------------------------------------------------------------- confirmatory
def test_confirmatory_point_estimates_match_the_literal_definition():
    rows, latent = make_rows(12, SYSTEMS[:5], seed=4, length_effect=1.0)
    rng = np.random.default_rng(4)
    score = latent["quality"] + rng.normal(0, 1.0, len(rows))
    got = M.confirmatory(rows, score, "relevance", systems=None, n_boot=0)
    want = brute_confirmatory(rows, score, "relevance")
    for key, value in want.items():
        assert got[key] == pytest.approx(value, abs=1e-10), key
    assert (got["n"], got["n_dialogues"], got["n_nan"], got["target"]) == (60, 12, 0, "relevance")
    assert math.isnan(got["partial_lo"]) and math.isnan(got["p_value"])  # no bootstrap was asked for


def test_confirmatory_restricts_to_systems():
    rows, latent = make_rows(10, SYSTEMS[:6], seed=5)
    score = latent["quality"] + np.random.default_rng(5).normal(0, 1.0, len(rows))
    keep = [k for k, r in enumerate(rows) if r.system in SYSTEMS[:4]]
    got = M.confirmatory(rows, score, "consistency", systems=SYSTEMS[:4], n_boot=0)
    want = brute_confirmatory([rows[k] for k in keep], score[keep], "consistency")
    assert got["n"] == 40
    for key in ("plain", "partial", "human_plain", "human_partial", "r1", "k_star"):
        assert got[key] == pytest.approx(want[key], abs=1e-10), key
    # the default is the nine pretrained systems of DialSummEval, none of which is in the toy data
    with pytest.raises(ValueError, match="no rows"):
        M.confirmatory(rows, score, "consistency", n_boot=0)


def test_cluster_bootstrap_matches_explicitly_rebuilt_resamples():
    rows, latent = make_rows(12, SYSTEMS[:5], seed=6, length_effect=1.0)
    rng = np.random.default_rng(6)
    score = latent["quality"] + rng.normal(0, 1.5, len(rows))
    score[[2, 9, 31]] = np.nan
    n_boot, seed = 40, 11
    got = M.confirmatory(rows, score, "consistency", systems=None, n_boot=n_boot, seed=seed)
    finite = np.isfinite(score)
    kept_rows, kept_score = [r for r, f in zip(rows, finite, strict=True) if f], score[finite]
    ids = np.unique([r.input_id for r in rows])
    picks = np.random.default_rng(seed).integers(0, ids.size, size=(n_boot, ids.size))
    draws: dict[str, list[float]] = {k: [] for k in ("plain", "partial", "k_star", "partial_minus_human")}
    for pick in picks:
        stats = brute_confirmatory(*rebuilt_resample(kept_rows, kept_score, ids[pick]), "consistency")
        for key, values in draws.items():
            values.append(stats[key])
    for key, values in draws.items():
        lo, hi = np.quantile(values, [0.025, 0.975])
        assert got[f"{key}_lo"] == pytest.approx(lo, abs=1e-9), key
        assert got[f"{key}_hi"] == pytest.approx(hi, abs=1e-9), key
    partial = np.array(draws["partial"])
    p = max(2 * min(np.mean(partial <= 0), np.mean(partial >= 0)), 1 / n_boot)
    assert got["p_value"] == pytest.approx(p)


def test_latent_quality_is_worth_more_than_one_rater_and_a_noisier_view_less():
    rows, latent = make_rows(40, seed=0, rater_sd=0.8)
    quality = M.confirmatory(rows, latent["quality"], "consistency", systems=None, n_boot=0)
    # one rater against a panel of two: 1 / sqrt(1.64 * 1.32) = 0.68; the latent: 1 / sqrt(1.32) = 0.87
    assert quality["human_plain"] == pytest.approx(0.68, abs=0.06)
    assert quality["plain"] == pytest.approx(0.87, abs=0.04)
    assert quality["q"] > 1.15
    assert quality["k_star"] > 3
    assert quality["r1"] == pytest.approx(1 / 1.64, abs=0.07)
    # a view with rater-like but larger independent noise (sd 1.2 against 0.8) is less than one rater
    noisy_view = latent["quality"] + np.random.default_rng(1).normal(0, 1.2, len(rows))
    noisy = M.confirmatory(rows, noisy_view, "consistency", systems=None, n_boot=0)
    assert 0 < noisy["k_star"] < 1
    assert noisy["q"] < 1


def test_an_exchangeable_extra_rater_is_worth_about_one_rater():
    rows, latent = make_rows(300, seed=2, rater_sd=0.8)
    fourth_rater = latent["quality"] + np.random.default_rng(3).normal(0, 0.8, len(rows))
    res = M.confirmatory(rows, fourth_rater, "consistency", systems=None, n_boot=0)
    assert res["q"] == pytest.approx(1.0, abs=0.05)
    assert res["k_star"] == pytest.approx(1.0, abs=0.2)


def test_word_counter_loses_its_correlation_when_length_is_partialled_out():
    rows, latent = make_rows(80, seed=7, length_effect=1.5)
    lw = latent["log_words"]
    assert lw == pytest.approx(M.length_covariate(rows), abs=1e-12)
    # a copy of the covariate has nothing left after partialling: undefined, not 0. The latent
    # column differs from the covariate in the last bit (math.log1p against numpy), which must
    # not turn rounding noise into a statistic.
    for copy in (M.length_covariate(rows), lw, 3.0 * lw - 1.0):
        exact = M.confirmatory(rows, copy, "consistency", systems=None, n_boot=20)
        assert exact["plain"] > 0.45
        assert math.isnan(exact["partial"]) and math.isnan(exact["q_partial"])
        assert math.isnan(exact["partial_lo"]) and math.isnan(exact["p_value"])
    jitter = lw + np.random.default_rng(7).normal(0, 0.01, len(rows))
    counter = M.confirmatory(rows, jitter, "consistency", systems=None, n_boot=200)
    assert counter["plain"] > 0.45
    assert abs(counter["partial"]) < 0.1
    assert counter["partial_lo"] < 0 < counter["partial_hi"]
    assert counter["p_value"] > 0.05
    raw_count = M.confirmatory(rows, np.expm1(lw), "consistency", systems=None, n_boot=0)
    assert raw_count["plain"] > 0.45 and abs(raw_count["partial"]) < 0.1
    # a quality metric keeps (here: gains) its correlation once the length share of the panel is removed
    quality = M.confirmatory(rows, latent["quality"], "consistency", systems=None, n_boot=200)
    assert quality["partial"] > 0.8
    assert quality["partial"] > quality["plain"] > 0.6
    assert quality["partial_lo"] > 0.75
    assert quality["p_value"] == pytest.approx(1 / 200)  # floored: no draw at or below 0


def test_non_finite_scores_are_dropped_and_counted():
    rows, latent = make_rows(15, SYSTEMS[:6], seed=8)
    score = latent["quality"] + np.random.default_rng(8).normal(0, 1.0, len(rows))
    bad = score.copy()
    bad[[0, 13, 40, 77]] = np.nan
    bad[[5, 60]] = [np.inf, -np.inf]
    keep = np.isfinite(bad)
    got = M.confirmatory(rows, bad, "consistency", systems=None, n_boot=50, seed=1)
    assert (got["n"], got["n_nan"], got["n_dialogues"]) == (84, 6, 15)
    # identical to an analysis of the surviving rows (same dialogues, so the same resamples)
    kept_rows = [r for r, f in zip(rows, keep, strict=True) if f]
    want = M.confirmatory(kept_rows, bad[keep], "consistency", systems=None, n_boot=50, seed=1)
    for key, value in want.items():
        if key not in ("n_nan", "target"):
            assert got[key] == pytest.approx(value, abs=1e-10), key
    pair = M.loo_pairwise_accuracy(rows, bad, "consistency", n_boot=0)
    assert (pair["n"], pair["n_nan"]) == (84, 6)
    everything = M.confirmatory(rows, np.full(len(rows), np.nan), "consistency", systems=None, n_boot=10)
    assert (everything["n"], everything["n_nan"]) == (0, 90) and math.isnan(everything["partial"])


def test_confirmatory_is_deterministic_and_intervals_bracket_the_estimate():
    rows, latent = make_rows(30, seed=9, length_effect=0.5)
    score = latent["quality"] + np.random.default_rng(9).normal(0, 1.0, len(rows))
    a = M.confirmatory(rows, score, "content", systems=None, n_boot=300, seed=5)
    b = M.confirmatory(rows, score, "content", systems=None, n_boot=300, seed=5)
    c = M.confirmatory(rows, score, "content", systems=None, n_boot=300, seed=6)
    assert a == b
    assert a["partial"] == c["partial"] and a["partial_lo"] != c["partial_lo"]
    for key in ("plain", "partial", "k_star", "partial_minus_human"):
        assert a[f"{key}_lo"] < a[key] < a[f"{key}_hi"], key
    assert a["partial_minus_human"] == pytest.approx(a["partial"] - a["human_partial"])
    narrow = M.confirmatory(rows, score, "content", systems=None, n_boot=300, seed=5, alpha=0.5)
    assert a["partial_lo"] < narrow["partial_lo"] < narrow["partial_hi"] < a["partial_hi"]


def test_confirmatory_validates_inputs():
    rows, latent = make_rows(4, SYSTEMS[:3], seed=10)
    with pytest.raises(ValueError, match="one score per row"):
        M.confirmatory(rows, latent["quality"][:-1], "consistency", systems=None)
    one_rater = [tiny_row("d0", s, [float(k)]) for k, s in enumerate(SYSTEMS[:3])]
    with pytest.raises(ValueError, match="at least 2 raters"):
        M.confirmatory(one_rater, [1.0, 2.0, 3.0], "consistency", systems=None)


# ------------------------------------------------------------------ pairwise accuracy
def pair_rows() -> list[RatedOutput]:
    """One dialogue, three outputs, three raters; the expected credits are worked out below."""
    return [
        tiny_row("d0", "A", [1.0, 1.0, 1.0]),
        tiny_row("d0", "B", [2.0, 3.0, 2.0]),
        tiny_row("d0", "C", [4.0, 2.0, 5.0]),
    ]


def test_loo_pairwise_accuracy_hand_computed():
    rows = pair_rows()
    # held-out 0: panel (1, 2.5, 3.5), pairs AB AC BC, rater 0 (1, 2, 4) orders all three: 3/3
    # held-out 1: panel (1, 2, 4.5), pairs AB AC BC, rater 1 (1, 3, 2) gets BC wrong: 2/3
    # held-out 2: panel (1, 2.5, 3), BC gap 0.5 is below min_gap, pairs AB AC, rater 2: 2/2
    res = M.loo_pairwise_accuracy(rows, [2.0, 1.0, 1.0], "consistency", n_boot=0)
    assert res["human_acc"] == pytest.approx(8 / 9)
    assert res["n_pairs"] == pytest.approx(8 / 3)
    # the score puts A above B and C (wrong, 0) and ties B with C (0.5): 0.5/3, 0.5/3 and 0/2
    assert res["acc"] == pytest.approx(1 / 9)
    assert (res["n"], res["n_dialogues"], res["n_nan"], res["min_gap"]) == (3, 1, 0, 1.0)
    # ties count one half: a constant score is at chance exactly
    assert M.loo_pairwise_accuracy(rows, [7.0, 7.0, 7.0], "consistency", n_boot=0)["acc"] == pytest.approx(
        0.5
    )
    assert M.loo_pairwise_accuracy(rows, [1.0, 2.0, 3.0], "consistency", n_boot=0)["acc"] == pytest.approx(
        1.0
    )
    assert M.loo_pairwise_accuracy(rows, [3.0, 2.0, 1.0], "consistency", n_boot=0)["acc"] == pytest.approx(
        0.0
    )
    # a larger gap keeps only AC for held-out 0 and 2 (gaps 2.5, 2) and AC, BC for held-out 1
    wide = M.loo_pairwise_accuracy(rows, [1.0, 3.0, 2.0], "consistency", min_gap=2.0, n_boot=0)
    assert wide["n_pairs"] == pytest.approx(4 / 3)
    assert wide["acc"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert wide["human_acc"] == pytest.approx((1 + 0.5 + 1) / 3)


def test_loo_pairwise_accuracy_only_pairs_rows_of_the_same_dialogue_and_subset():
    rows = pair_rows() + [tiny_row("d1", "A", [5.0, 5.0, 5.0]), tiny_row("d1", "D", [1.0, 1.0, 1.0])]
    score = [2.0, 1.0, 1.0, 0.0, 9.0]
    res = M.loo_pairwise_accuracy(rows, score, "consistency", n_boot=0)
    # d1 adds one pair per held-out rater, ordered wrongly by the score and rightly by the rater
    assert res["n_pairs"] == pytest.approx(8 / 3 + 1)
    assert res["acc"] == pytest.approx((0.5 / 4 + 0.5 / 4 + 0 / 3) / 3)
    assert res["human_acc"] == pytest.approx((4 / 4 + 3 / 4 + 3 / 3) / 3)
    sub = M.loo_pairwise_accuracy(rows, score, "consistency", systems=("A", "B", "C"), n_boot=0)
    assert sub["n_pairs"] == pytest.approx(8 / 3) and sub["acc"] == pytest.approx(1 / 9)


def test_loo_pairwise_gap_of_exactly_min_gap_counts_despite_rounding():
    # held-out rater 3 sees panels 4/3 and 1/3 (a gap of 1 up to rounding); no other panel has a pair
    rows = [tiny_row("d0", "X", [1.0, 1.0, 2.0, 9.0]), tiny_row("d0", "Y", [0.0, 0.0, 1.0, 9.0])]
    res = M.loo_pairwise_accuracy(rows, [1.0, 0.0], "consistency", n_boot=0)
    assert res["n_pairs"] == pytest.approx(1 / 4)
    assert res["acc"] == pytest.approx(1.0)  # raters without pairs are left out of the average
    assert res["human_acc"] == pytest.approx(0.5)  # rater 3 ties the pair


def test_loo_pairwise_accuracy_panel_itself_noise_and_interval():
    clean, latent = make_rows(20, seed=11, rater_sd=0.0)
    res = M.loo_pairwise_accuracy(clean, latent["quality"], "consistency", n_boot=50)
    assert res["acc"] == 1.0 and res["human_acc"] == 1.0
    assert (res["acc_lo"], res["acc_hi"]) == (1.0, 1.0)

    rows, latent = make_rows(40, seed=12)
    noise = np.random.default_rng(12).normal(size=len(rows))
    res = M.loo_pairwise_accuracy(rows, noise, "consistency", n_boot=300, seed=2)
    assert res["n_pairs"] > 500
    assert res["acc"] == pytest.approx(0.5, abs=0.04)
    assert res["acc_lo"] < 0.5 < res["acc_hi"]
    assert res["acc_lo"] < res["acc"] < res["acc_hi"]
    assert 0.6 < res["human_acc_lo"] < res["human_acc"] < res["human_acc_hi"] < 1.0
    assert res == M.loo_pairwise_accuracy(rows, noise, "consistency", n_boot=300, seed=2)
    good = M.loo_pairwise_accuracy(rows, latent["quality"], "consistency", n_boot=0)
    assert good["acc"] > good["human_acc"] > 0.7


def test_pairwise_bootstrap_matches_explicitly_rebuilt_resamples():
    rows, latent = make_rows(10, SYSTEMS[:5], seed=13)
    score = latent["quality"] + np.random.default_rng(13).normal(0, 1.5, len(rows))
    n_boot, seed = 30, 4
    got = M.loo_pairwise_accuracy(rows, score, "consistency", n_boot=n_boot, seed=seed)
    ids = np.unique([r.input_id for r in rows])
    picks = np.random.default_rng(seed).integers(0, ids.size, size=(n_boot, ids.size))
    acc, human = [], []
    for pick in picks:
        res = M.loo_pairwise_accuracy(*rebuilt_resample(rows, score, ids[pick]), "consistency", n_boot=0)
        acc.append(res["acc"])
        human.append(res["human_acc"])
    assert (got["acc_lo"], got["acc_hi"]) == pytest.approx(tuple(np.quantile(acc, [0.025, 0.975])), abs=1e-12)
    assert (got["human_acc_lo"], got["human_acc_hi"]) == pytest.approx(
        tuple(np.quantile(human, [0.025, 0.975])), abs=1e-12
    )


# ------------------------------------------------------------------------- baselines
def test_surface_features_of_one_row():
    row = tiny_row("d0", "A", [1.0, 2.0], output="Ann and Bob will meet at five at the station. See you!")
    feats = dict(zip(M.SURFACE_FEATURES, M._surface_features([row])[0], strict=True))
    assert feats["log_words"] == pytest.approx(math.log(13))  # 12 words
    assert feats["compression"] == pytest.approx(12 / 13)  # the chat has 13 whitespace words
    assert feats["copied5"] == pytest.approx(6 / 12)  # "meet at five at the station"
    assert feats["coverage"] == pytest.approx(10 / 12)  # all but "and", "will"
    assert feats["speaker_share"] == pytest.approx(2 / 12)
    assert feats["ends_terminal"] == 1.0
    assert feats["n_sentences"] == 2.0
    unfinished = tiny_row("d0", "B", [1.0, 2.0], output="They agree to meet and")
    assert M._surface_features([unfinished])[0][M.SURFACE_FEATURES.index("ends_terminal")] == 0.0


def test_baseline_scores_words_copying_and_system_lookup():
    ratings = {("d0", "A"): 1.0, ("d1", "A"): 2.0, ("d2", "A"): 6.0, ("d0", "B"): 4.0, ("d1", "B"): 5.0}
    outputs = [
        "see you there",
        "Let's meet at five at the station",
        "ok",
        "one two three four five six seven",
        "hm",
    ]
    rows = [
        tiny_row(d, s, [v - 0.5, v + 0.5], output=o)
        for ((d, s), v), o in zip(ratings.items(), outputs, strict=True)
    ]
    base = M.baseline_scores(rows, "consistency")
    assert tuple(base) == M.BASELINES == ("base_words", "base_copied5", "base_system_lookup", "base_surface")
    assert base["base_words"] == pytest.approx(np.log1p([3, 7, 1, 7, 1]))
    assert base["base_copied5"].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    # the mean rating of the same system over the OTHER dialogues
    assert base["base_system_lookup"] == pytest.approx([4.0, 3.5, 1.5, 5.0, 4.0])
    assert base["base_surface"].shape == (5,)
    lonely = M.baseline_scores([rows[0], rows[3]], "consistency")
    assert np.isnan(lonely["base_system_lookup"]).all()  # no other dialogue to look up
    assert np.isnan(lonely["base_surface"]).all()  # one dialogue cannot be held out from itself


def test_base_surface_is_held_out_by_dialogue():
    rows, latent = make_rows(25, SYSTEMS[:6], seed=14, length_effect=1.5)
    base = M.baseline_scores(rows, "consistency", seed=0)["base_surface"]
    assert np.isfinite(base).all()
    # length is the only surface cue in the toy outputs, and it drives a share of the ratings
    assert np.corrcoef(base, M.human_target(rows, "consistency"))[0, 1] > 0.4
    assert np.array_equal(base, M.baseline_scores(rows, "consistency", seed=0)["base_surface"])
    # changing the ratings of one dialogue must not change the predictions FOR that dialogue
    changed = [
        dataclasses.replace(
            r, ratings={d: [v + 40 * len(r.output.split()) for v in vals] for d, vals in r.ratings.items()}
        )
        if r.input_id == "d003"
        else r
        for r in rows
    ]
    moved = M.baseline_scores(changed, "consistency", seed=0)["base_surface"]
    own = np.array([r.input_id == "d003" for r in rows])
    assert moved[own] == pytest.approx(base[own], abs=1e-9)
    assert np.abs(moved[~own] - base[~own]).max() > 1.0


def test_system_lookup_is_high_pooled_and_near_zero_on_the_confirmatory_statistic():
    weak = ("W0", "W1")
    rows, _ = make_rows(60, SYSTEMS + weak, seed=15, system_means={"W0": -3.0, "W1": -3.0})
    table = M.validity_table(rows, {}, targets=("consistency",), systems=SYSTEMS, n_boot=200)
    row = next(r for r in table if r["metric"] == "base_system_lookup")
    assert row["is_baseline"] is True
    # between-system variance is 2/11 * 9/11 * 9 = 1.34 of a total of about 2.55
    assert row["pooled_r"] > 0.65
    assert row["system_r"] > 0.99
    assert row["all_within"] > 0.65
    # among systems of equal quality the lookup has nothing to offer
    assert abs(row["partial"]) < 0.1 and abs(row["plain"]) < 0.1
    assert row["partial_lo"] < 0 < row["partial_hi"]
    assert (row["n"], row["n_dialogues"]) == (540, 60)


# ----------------------------------------------------------------------------- tables
def test_dialogue_difficulty_inflates_pooled_r_but_not_the_within_statistic():
    rows, latent = make_rows(60, seed=16, difficulty_sd=2.0)
    confounded = latent["difficulty"] + np.random.default_rng(16).normal(0, 1.0, len(rows))
    table = M.validity_table(
        rows,
        {"confounded": confounded},
        targets=("consistency",),
        systems=None,
        include_baselines=False,
        n_boot=20,
    )
    assert len(table) == 1
    row = table[0]
    y = M.human_target(rows, "consistency")
    assert row["pooled_r"] == pytest.approx(np.corrcoef(confounded, y)[0, 1])
    assert row["pooled_r"] > 0.6
    assert abs(row["plain"]) < 0.1 and abs(row["all_within"]) < 0.1 and abs(row["full_plain"]) < 0.1
    assert row["all_within"] == pytest.approx(row["full_plain"])  # systems=None: the same rows


def test_validity_table_layout_and_columns():
    weak = ("W0",)
    rows, latent = make_rows(20, SYSTEMS[:5] + weak, seed=17, system_means={"W0": -2.0}, length_effect=0.5)
    rng = np.random.default_rng(17)
    scores = {
        "good": latent["quality"] + rng.normal(0, 0.3, len(rows)),
        "rand": rng.normal(size=len(rows)),
        "weak": latent["quality"] + rng.normal(0, 4.0, len(rows)),
    }
    scores["good"][7] = np.inf  # must not wipe out the descriptive columns
    scores["good"][13] = np.nan  # rows 7 and 13 both belong to the five analysed systems
    targets = ("relevance", "form")
    table = M.validity_table(
        rows, scores, targets=targets, systems=(s for s in SYSTEMS[:5]), n_boot=100, seed=3
    )
    names = ["good", "rand", "weak", *M.BASELINES]
    assert [(r["target"], r["metric"]) for r in table] == [(t, m) for t in targets for m in names]
    assert [r["is_baseline"] for r in table] == [False] * 3 + [True] * 4 + [False] * 3 + [True] * 4
    by = {(r["metric"], r["target"]): r for r in table}

    # the confirmatory and pairwise columns are those of the stand-alone functions on the same systems
    good = by[("good", "relevance")]
    conf = M.confirmatory(rows, scores["good"], "relevance", systems=SYSTEMS[:5], n_boot=100, seed=3)
    for key, value in conf.items():
        assert good[key] == value or (math.isnan(good[key]) and math.isnan(value)), key
    pair = M.loo_pairwise_accuracy(rows, scores["good"], "relevance", systems=SYSTEMS[:5], n_boot=0)
    assert (good["pair_acc"], good["pair_human_acc"], good["pair_n"]) == (
        pair["acc"],
        pair["human_acc"],
        pair["n_pairs"],
    )
    assert (good["n"], good["n_nan"]) == (98, 2)

    # descriptive columns use ALL rows (finite scores only)
    finite = np.isfinite(scores["good"])
    y = M.human_target(rows, "relevance")
    assert good["pooled_r"] == pytest.approx(np.corrcoef(scores["good"][finite], y[finite])[0, 1])
    systems = np.array([r.system for r in rows])
    means = [
        (scores["good"][finite & (systems == s)].mean(), y[finite & (systems == s)].mean())
        for s in np.unique(systems)
    ]
    assert good["system_r"] == pytest.approx(np.corrcoef(np.array(means).T)[0, 1])
    groups = np.array([r.input_id for r in rows])
    assert good["all_within"] == pytest.approx(M.within_corr(scores["good"], y, groups))

    # baselines are fitted on all rows and scored like any metric
    base = M.baseline_scores(rows, "form", seed=3)
    words_row = by[("base_words", "form")]
    assert (
        words_row["plain"]
        == M.confirmatory(rows, base["base_words"], "form", systems=SYSTEMS[:5], n_boot=0)["plain"]
    )
    surface = M.confirmatory(rows, base["base_surface"], "form", systems=SYSTEMS[:5], n_boot=100, seed=3)
    assert by[("base_surface", "form")]["partial"] == surface["partial"]
    lookup = by[("base_system_lookup", "form")]
    assert lookup["system_r"] == pytest.approx(1.0, abs=1e-3)

    # Holm within each target across the non-baseline metrics only
    for target in targets:
        block = [by[(m, target)] for m in ("good", "rand", "weak")]
        assert [r["p_holm"] for r in block] == pytest.approx(holm([r["p_value"] for r in block]))
        assert all(math.isnan(by[(m, target)]["p_holm"]) for m in M.BASELINES)
        assert all(math.isfinite(by[(m, target)]["p_value"]) for m in ("base_system_lookup", "base_surface"))
        # the toy outputs copy nothing, and a constant column has no statistic at all
        assert math.isnan(by[("base_copied5", target)]["plain"]) and math.isnan(
            by[("base_copied5", target)]["p_value"]
        )
        assert math.isnan(by[("base_words", target)]["partial"]) and by[("base_words", target)]["plain"] != 0
    assert good["p_value"] == pytest.approx(1 / 100)
    assert good["p_holm"] == pytest.approx(3 / 100)
    assert by[("rand", "relevance")]["p_value"] > 0.05


def test_validity_table_rejects_reserved_names_and_bad_shapes():
    rows, latent = make_rows(6, SYSTEMS[:3], seed=18)
    with pytest.raises(ValueError, match="reserved"):
        M.validity_table(
            rows, {"base_words": latent["quality"]}, targets=("consistency",), systems=None, n_boot=5
        )
    with pytest.raises(ValueError, match="one score per row"):
        M.validity_table(rows, {"m": latent["quality"][:5]}, targets=("consistency",), systems=None, n_boot=5)
    without = M.validity_table(
        rows,
        {"base_words": latent["quality"]},
        targets=("consistency",),
        systems=None,
        include_baselines=False,
        n_boot=5,
    )
    assert [r["metric"] for r in without] == ["base_words"] and without[0]["is_baseline"] is False


def test_compare_metrics_prefers_the_clearly_better_metric():
    rows, latent = make_rows(40, seed=19, length_effect=0.5)
    rng = np.random.default_rng(19)
    scores = {
        "good": latent["quality"] + rng.normal(0, 0.2, len(rows)),
        "bad": latent["quality"] + rng.normal(0, 3.0, len(rows)),
        "rand": rng.normal(size=len(rows)),
    }
    res = M.compare_metrics(rows, scores, "consistency", systems=None, n_boot=300, seed=1)
    assert list(res["p_best"]) == ["good", "bad", "rand"]
    assert res["p_best"]["good"] == 1.0 and res["p_best"]["bad"] == 0.0
    assert sum(res["p_best"].values()) == pytest.approx(1.0)
    assert list(res["diff"]) == [("good", "bad"), ("good", "rand"), ("bad", "rand")]
    d = res["diff"][("good", "bad")]
    assert 0 < d["lo"] < d["diff"] < d["hi"]
    assert d["p_value"] == pytest.approx(1 / 300)
    assert (res["statistic"], res["target"], res["n"], res["n_dialogues"], res["n_nan"]) == (
        "partial", "consistency", 360, 40, 0,
    )  # fmt: skip
    for name, s in scores.items():
        conf = M.confirmatory(rows, s, "consistency", systems=None, n_boot=0)
        assert res["estimate"][name] == pytest.approx(conf["partial"], abs=1e-12)
    assert d["diff"] == pytest.approx(res["estimate"]["good"] - res["estimate"]["bad"])
    assert res == M.compare_metrics(rows, scores, "consistency", systems=None, n_boot=300, seed=1)

    # two metrics of the same quality: neither is reliably best and the difference interval covers 0
    twins = {
        "a": latent["quality"] + rng.normal(0, 1.0, len(rows)),
        "b": latent["quality"] + rng.normal(0, 1.0, len(rows)),
    }
    tie = M.compare_metrics(rows, twins, "consistency", systems=None, statistic="plain", n_boot=300, seed=1)
    assert 0.05 < tie["p_best"]["a"] < 0.95
    assert tie["diff"][("a", "b")]["lo"] < 0 < tie["diff"][("a", "b")]["hi"]
    assert tie["estimate"]["a"] == pytest.approx(
        M.confirmatory(rows, twins["a"], "consistency", systems=None, n_boot=0)["plain"], abs=1e-12
    )


def test_compare_metrics_is_paired_on_common_rows():
    rows, latent = make_rows(12, SYSTEMS[:5], seed=20)
    rng = np.random.default_rng(20)
    a = latent["quality"] + rng.normal(0, 0.5, len(rows))
    b = latent["quality"] + rng.normal(0, 2.0, len(rows))
    b[[4, 22]] = np.nan
    n_boot, seed = 25, 9
    res = M.compare_metrics(rows, {"a": a, "b": b}, "consistency", systems=None, n_boot=n_boot, seed=seed)
    assert (res["n"], res["n_nan"]) == (58, 2)
    keep = np.isfinite(b)
    kept_rows = [r for r, f in zip(rows, keep, strict=True) if f]
    assert res["estimate"]["a"] == pytest.approx(
        brute_confirmatory(kept_rows, a[keep], "consistency")["partial"]
    )
    ids = np.unique([r.input_id for r in rows])
    picks = np.random.default_rng(seed).integers(0, ids.size, size=(n_boot, ids.size))
    deltas = []
    for pick in picks:
        ra, sa = rebuilt_resample(kept_rows, a[keep], ids[pick])
        rb, sb = rebuilt_resample(kept_rows, b[keep], ids[pick])
        deltas.append(
            brute_confirmatory(ra, sa, "consistency")["partial"]
            - brute_confirmatory(rb, sb, "consistency")["partial"]
        )
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    assert res["diff"][("a", "b")]["lo"] == pytest.approx(lo, abs=1e-9)
    assert res["diff"][("a", "b")]["hi"] == pytest.approx(hi, abs=1e-9)
    assert res["p_best"]["a"] == pytest.approx(np.mean(np.array(deltas) > 0))
    with pytest.raises(ValueError, match="statistic"):
        M.compare_metrics(rows, {"a": a}, "consistency", systems=None, statistic="k_star")
    with pytest.raises(ValueError):
        M.compare_metrics(rows, {}, "consistency", systems=None)


def table_row(metric: str, target: str, partial: float, lo: float, is_baseline: bool = False) -> dict:
    return {
        "metric": metric,
        "target": target,
        "partial": partial,
        "partial_lo": lo,
        "is_baseline": is_baseline,
    }


def test_admission_rule():
    nan = float("nan")
    table = [
        table_row("good", "consistency", 0.40, 0.30),
        table_row("below_surface", "consistency", 0.15, 0.05),
        table_row("uncertain", "consistency", 0.30, -0.02),
        table_row("undefined", "consistency", nan, nan),
        table_row("equal", "consistency", 0.20, 0.10),
        table_row("base_words", "consistency", 0.90, 0.80, is_baseline=True),
        table_row("base_surface", "consistency", 0.20, 0.10, is_baseline=True),
        table_row("good", "relevance", 0.40, 0.30),
        table_row("base_surface", "relevance", nan, nan, is_baseline=True),
        table_row("good", "form", 0.40, 0.30),
    ]
    out = M.admission(table)
    assert [(r["metric"], r["target"], r["admitted"]) for r in out] == [
        ("good", "consistency", True),
        ("below_surface", "consistency", False),
        ("uncertain", "consistency", False),
        ("undefined", "consistency", False),
        ("equal", "consistency", False),  # must be strictly above the baseline
        ("good", "relevance", False),  # no usable baseline: fail closed
        ("good", "form", False),
    ]
    assert set(out[0]) == {
        "metric",
        "target",
        "partial",
        "partial_lo",
        "baseline_partial",
        "admitted",
        "reason",
    }
    assert (out[0]["partial"], out[0]["partial_lo"], out[0]["baseline_partial"]) == (0.40, 0.30, 0.20)
    assert "does not beat base_surface" in out[1]["reason"]
    assert "not above 0" in out[2]["reason"] and "does not beat" not in out[2]["reason"]
    assert "undefined" in out[3]["reason"]
    assert "undefined" in out[5]["reason"]
    assert "no base_surface row" in out[6]["reason"]
    assert all(r["reason"] for r in out)
    # with another pre-declared baseline the bar moves
    strict = M.admission(table, baseline="base_words")
    assert [r["admitted"] for r in strict if r["target"] == "consistency"] == [False] * 5
    assert strict[0]["baseline_partial"] == 0.90


def test_admission_on_a_real_table_rejects_what_does_not_beat_the_surface_baseline():
    rows, latent = make_rows(60, seed=21, length_effect=1.5)
    rng = np.random.default_rng(21)
    scores = {
        "quality": latent["quality"] + rng.normal(0, 0.5, len(rows)),
        "counter": latent["log_words"] + rng.normal(0, 0.02, len(rows)),
        "rand": rng.normal(size=len(rows)),
    }
    table = M.validity_table(rows, scores, targets=("consistency",), systems=None, n_boot=200)
    verdict = {r["metric"]: r for r in M.admission(table)}
    assert list(verdict) == ["quality", "counter", "rand"]
    assert verdict["quality"]["admitted"] is True
    assert verdict["counter"]["admitted"] is False and verdict["rand"]["admitted"] is False
    by = {r["metric"]: r for r in table}
    # the word counter looks as good as the surface model until length is partialled out
    assert by["counter"]["plain"] > 0.45 and by["base_surface"]["plain"] > 0.45
    assert abs(by["counter"]["partial"]) < 0.12 and abs(by["base_surface"]["partial"]) < 0.12
    assert verdict["quality"]["baseline_partial"] == by["base_surface"]["partial"]


def test_bias_table():
    rows, latent = make_rows(40, seed=22)
    rng = np.random.default_rng(22)
    y = M.human_target(rows, "content")
    lw = latent["log_words"]
    scores = {"fair": y + rng.normal(0, 0.5, len(rows)), "likes_length": y + 2.0 * lw}
    scores["fair"][3] = np.nan
    table = M.bias_table(rows, scores, {"log_words": lw, "noise": rng.normal(size=len(rows))})
    assert [(r["metric"], r["covariate"]) for r in table] == [
        ("fair", "log_words"), ("fair", "noise"), ("likes_length", "log_words"), ("likes_length", "noise"),
    ]  # fmt: skip
    by = {(r["metric"], r["covariate"]): r for r in table}
    fair, biased = by[("fair", "log_words")], by[("likes_length", "log_words")]
    assert (fair["n"], biased["n"], fair["target"]) == (359, 360, "content")
    assert biased["raw_rho"] == pytest.approx(st.spearmanr(scores["likes_length"], lw).statistic)
    assert biased["human_rho"] == pytest.approx(st.spearmanr(y, lw).statistic)
    assert abs(biased["human_rho"]) < 0.12  # the humans do not care about length here
    assert biased["raw_rho"] > 0.5 and biased["partial_rho"] > 0.8
    assert abs(fair["partial_rho"]) < 0.12 and abs(fair["raw_rho"]) < 0.12
    sub = M.bias_table(
        rows, {"m": scores["likes_length"]}, {"log_words": lw}, target="consistency", systems=SYSTEMS[:2]
    )
    assert sub[0]["n"] == 80 and sub[0]["target"] == "consistency"


def test_as_markdown():
    rows = [
        {"metric": "rouge_l", "partial": 0.12345, "n": 900, "admitted": True, "note": "a|b"},
        {
            "metric": "judge",
            "partial": float("nan"),
            "n": np.int64(7),
            "admitted": np.bool_(False),
            "note": None,
        },
    ]
    text = M.as_markdown(rows, ["metric", ("partial", "partial r"), "n", "admitted", "note", "missing"])
    assert text.split("\n") == [
        "| metric | partial r | n | admitted | note | missing |",
        "| --- | --- | --- | --- | --- | --- |",
        "| rouge_l | 0.123 | 900 | True | a\\|b |  |",
        "| judge | nan | 7 | False |  |  |",
    ]
    assert M.as_markdown(rows[:1], ["partial"], floatfmt=".1f").split("\n")[-1] == "| 0.1 |"
    assert len(M.as_markdown([], ["metric"]).split("\n")) == 2


def test_source_has_no_long_dashes():
    import pathlib

    for path in (pathlib.Path(M.__file__), pathlib.Path(__file__)):
        text = path.read_text(encoding="utf-8")
        assert chr(0x2013) not in text and chr(0x2014) not in text, path


# -------------------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def dse() -> tuple[RatedOutput, ...]:
    return load_dialsummeval()


@pytest.mark.parametrize(
    ("target", "human_plain", "human_partial"),
    [("consistency", 0.52, 0.52), ("relevance", 0.58, 0.33), ("content", 0.57, 0.51)],
)
def test_real_held_out_human_reference_values(dse, target, human_plain, human_partial):
    res = M.confirmatory(dse, M.length_covariate(dse), target, n_boot=0)
    assert (res["n"], res["n_dialogues"], res["n_nan"]) == (900, 100, 0)
    assert res["human_plain"] == pytest.approx(human_plain, abs=0.03)
    assert res["human_partial"] == pytest.approx(human_partial, abs=0.03)


@pytest.mark.parametrize(("target", "r1"), [("consistency", 0.43), ("relevance", 0.495)])
def test_real_single_rater_reliability(dse, target, r1):
    assert M.confirmatory(dse, M.length_covariate(dse), target, n_boot=0)["r1"] == pytest.approx(r1, abs=0.03)


def test_real_word_counter_is_worth_almost_two_raters_on_relevance(dse):
    w = M.length_covariate(dse)
    res = M.confirmatory(dse, w, "relevance", n_boot=300)
    assert res["q"] == pytest.approx(1.15, abs=0.03)
    assert res["k_star"] == pytest.approx(1.9, abs=0.3)
    assert res["k_star_lo"] < res["k_star"] < res["k_star_hi"]
    assert res["plain_lo"] > res["human_plain"]  # better than a held-out human, until length is controlled
    # the covariate itself has no partial statistic; a near copy of it has none worth reporting
    assert math.isnan(res["partial"])
    near = M.confirmatory(dse, w + np.random.default_rng(0).normal(0, 0.01, len(dse)), "relevance", n_boot=0)
    assert near["plain"] == pytest.approx(res["plain"], abs=0.01)
    assert abs(near["partial"]) < 0.1
    # on consistency length carries nothing
    assert abs(M.confirmatory(dse, w, "consistency", n_boot=0)["plain"]) < 0.1


@pytest.mark.parametrize(
    ("systems", "target", "human_acc"),
    [
        (None, "consistency", 0.83),
        (None, "relevance", 0.87),
        (DSE_NEURAL9, "consistency", 0.74),
        (DSE_NEURAL9, "relevance", 0.80),
    ],
)
def test_real_pairwise_human_reference_values(dse, systems, target, human_acc):
    res = M.loo_pairwise_accuracy(
        dse, M.length_covariate(dse), target, systems=systems, min_gap=1.0, n_boot=0
    )
    assert res["human_acc"] == pytest.approx(human_acc, abs=0.03)
    assert res["n"] == (1400 if systems is None else 900)


def test_real_table_shows_why_pooled_numbers_are_not_evidence(dse):
    rng = np.random.default_rng(0)
    noisy_human = M.human_target(dse, "content") + rng.normal(0, 1.0, len(dse))
    table = M.validity_table(
        dse, {"noisy_human": noisy_human}, targets=("consistency", "relevance"), n_boot=200
    )
    assert len(table) == 2 * 5
    by = {(r["metric"], r["target"]): r for r in table}
    for target in ("consistency", "relevance"):
        lookup = by[("base_system_lookup", target)]
        # a table of system means: strong on every conventional number, weak on the confirmatory one
        assert lookup["pooled_r"] > 0.6 and lookup["system_r"] > 0.99 and lookup["all_within"] > 0.65
        assert lookup["partial"] < 0.3
        assert lookup["partial"] < by[("noisy_human", target)]["partial"]
        assert lookup["pooled_r"] > 2 * lookup["partial"]
    words_row, surface = by[("base_words", "relevance")], by[("base_surface", "relevance")]
    assert words_row["q"] > 1.1 and surface["q"] > 1.0
    assert surface["partial"] < 0.5 * surface["plain"]
    verdict = {(r["metric"], r["target"]): r["admitted"] for r in M.admission(table)}
    assert verdict == {("noisy_human", "consistency"): True, ("noisy_human", "relevance"): True}
