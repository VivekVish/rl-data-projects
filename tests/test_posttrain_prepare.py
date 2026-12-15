"""Calibration and reward shaping: the arithmetic that turns a raw score into a training reward."""

from __future__ import annotations

import numpy as np
import pytest

from posttrain import prepare
from posttrain.reward import shape_reward, within_prompt_sd


def make_pools(n=400, k=4, seed=0, slope=2.0, noise=0.5, violate=0.1):
    """One synthetic pool: raw score = prompt effect + slope * log(1 + words) + noise."""
    rng = np.random.default_rng(seed)
    pool = []
    for p in range(n):
        base = rng.normal()
        samples = []
        for _ in range(k):
            words = int(rng.integers(8, 40))
            ok = bool(rng.random() > violate)
            raw = base + slope * np.log1p(words) + noise * rng.normal()
            samples.append({"text": f"t{p}", "ids": [1], "finished": True, "logp0": -1.0, "len_words": words,
                            "copied5": 0.0, "spec_ok": ok, "rm_A": raw, "rm_B": raw + 0.3 * rng.normal()})
        pool.append({"id": str(p), "samples": samples})
    return [pool]


def test_shape_reward_order_is_length_adjustment_then_gate():
    raw = np.array([1.0, 2.0, 3.0])
    words = np.array([9.0, 19.0, 39.0])
    ok = np.array([True, False, True])
    assert shape_reward(raw, words, ok, floor=-5.0).tolist() == [1.0, -5.0, 3.0]
    assert shape_reward(raw, words, ok, floor=-5.0, gated=False).tolist() == [1.0, 2.0, 3.0]
    neutral = shape_reward(raw, words, ok, floor=-5.0, len_coef=2.0, len_ref=np.log(10.0))
    assert neutral[0] == pytest.approx(1.0)  # log1p(9) equals the reference length
    assert neutral[1] == -5.0  # a gated output gets the floor, not an adjusted score
    assert neutral[2] == pytest.approx(3.0 - 2.0 * (np.log(40.0) - np.log(10.0)))


def test_calibrate_recovers_length_slope_floor_and_units():
    pools = make_pools()
    prep = prepare.calibrate(pools, ["rm_A", "rm_B"])
    cal = prep["rm"]["rm_A"]
    assert cal["len_coef"] == pytest.approx(2.0, abs=0.1)
    raw = prepare._matrix(pools, "rm_A")
    assert cal["floor"] == pytest.approx(np.percentile(raw, 5))
    assert prep["spec_ok_rate"] == pytest.approx(0.9, abs=0.03)
    # the length-neutral reward has had the length-driven spread removed, the ungated one keeps it
    assert cal["scale"]["ungated"] > 1.5 * 0.5
    # each design's stored samples have unit within-prompt spread in that design's own unit
    for design in prepare.DESIGNS:
        r = prepare.pool_reward(pools[0], "rm_A", prep, design)
        assert r.shape == (400, 4)
        assert within_prompt_sd(r) == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError):
        prepare.pool_reward(pools[0], "rm_A", prep, "nonsense")


def test_neutral_reward_no_longer_prefers_long_samples():
    pools = make_pools(violate=0.0)
    prep = prepare.calibrate(pools, ["rm_A"])
    loglen = np.log1p(prepare._matrix(pools, "len_words"))
    gated = prepare.pool_reward(pools[0], "rm_A", prep, "gated")
    neutral = prepare.pool_reward(pools[0], "rm_A", prep, "neutral")
    assert prepare.within_prompt_corr(gated, loglen) > 0.8
    assert abs(prepare.within_prompt_corr(neutral, loglen)) < 0.05
    diff = {row["feature"]: row for row in prepare.selection_differential(gated, {"log_words": loglen}, n_boot=200)}
    assert diff["log_words"]["diff_sd"] > 0.7 and diff["log_words"]["lo_sd"] > 0
    diff = {row["feature"]: row for row in prepare.selection_differential(neutral, {"log_words": loglen}, n_boot=200)}
    assert diff["log_words"]["lo_sd"] < 0 < diff["log_words"]["hi_sd"]


def test_selection_curve_transfer_is_one_for_identical_and_zero_for_unrelated_rewards():
    rng = np.random.default_rng(1)
    proxy = rng.normal(size=(2000, 4))
    same = prepare.selection_curve(proxy, proxy, n_boot=200)
    assert [row["n"] for row in same] == [1, 2, 3, 4]
    assert same[0]["proxy_gain"] == pytest.approx(0.0, abs=0.05)  # one sample: no selection
    assert same[3]["proxy_gain"] == pytest.approx(1.03, abs=0.06)  # expected maximum of four standard normals
    assert same[3]["transfer"] == pytest.approx(1.0)
    other = prepare.selection_curve(proxy, rng.normal(size=(2000, 4)), n_boot=200)
    assert abs(other[3]["transfer"]) < 0.08
    assert other[3]["heldout_lo"] < 0 < other[3]["heldout_hi"]


def test_within_prompt_corr_ignores_prompt_level_effects():
    rng = np.random.default_rng(2)
    prompt = rng.normal(size=(500, 1)) * 5
    x, y = rng.normal(size=(500, 4)), rng.normal(size=(500, 4))
    assert abs(prepare.within_prompt_corr(x + prompt, y + prompt)) < 0.08
    assert prepare.within_prompt_corr(x + prompt, x - prompt) == pytest.approx(1.0)
