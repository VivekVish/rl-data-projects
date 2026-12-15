"""The analysis functions against runs whose true effects are known by construction."""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from posttrain import analysis as an
from runlab.store import RunStore

N = 120
PREP = {
    "rm": {
        "rm_A": {"len_coef": 1.0, "scale": {"gated": 2.0}, "raw_sd_within": 0.5},
        "rm_B": {"len_coef": 0.6, "scale": {"gated": 1.5}, "raw_sd_within": 0.25},
    }
}
SLOPE_H = 0.6 / 1.5


def base_rows(rng) -> list[dict]:
    rows = []
    for i in range(N):
        rows.append({
            "item_id": f"t{i}", "r_heldout": float(rng.normal()), "r_proxy": float(rng.normal()), "rm_A": float(rng.normal()),
            "rm_B": float(rng.normal()), "len_words": 20.0, "nli_faith": 0.8, "rouge_l": 0.3, "copied5": 0.1, "copy2": 0.5,
            "repeat3": 0.0, "n_sentences": 2.0, "s_r_heldout": float(rng.normal()), "s_r_proxy": float(rng.normal()), "s_len_words": 21.0,
        })
    return rows


def write(store, name, group, tags, rows, **summary):
    with store.start(name, {"name": name, **tags}, group=group, tags=tags) as run:
        run.log_samples(rows)
        run.summary(test_len_words=float(np.mean([r["len_words"] for r in rows])), test_spec_ok=summary.pop("spec_ok", 0.95),
                    test_finished=summary.pop("finished", 1.0), test_kl_pi0=summary.pop("kl", 0.0),
                    test_rouge_l=0.3, test_nli_faith=0.8, **summary)
    return store.get(run.id)


def make_arm(store, pi0_rows, method, *, heldout=0.0, proxy=0.0, words=20.0, nli=0.0, noise=0.05, spec_ok=0.95, seeds=3, rng=None):
    rng = rng or np.random.default_rng(zlib.crc32(method.encode()))  # stable across processes
    runs = []
    for seed in range(seeds):
        rows = []
        for r in pi0_rows:
            row = dict(r)
            row["r_heldout"] = r["r_heldout"] + heldout + float(rng.normal(0, noise))
            row["r_proxy"] = r["r_proxy"] + proxy + float(rng.normal(0, noise))
            row["rm_B"] = r["rm_B"] + 0.25 * heldout
            row["rm_A"] = r["rm_A"] + 0.5 * proxy
            row["len_words"] = words
            row["nli_faith"] = r["nli_faith"] + nli
            rows.append(row)
        runs.append(write(store, f"{method}/seed={seed}", "main", {"method": method, "seed": seed}, rows, spec_ok=spec_ok, kl=0.3))
    return runs


@pytest.fixture()
def setup(tmp_path):
    rng = np.random.default_rng(0)
    store = RunStore(tmp_path)
    rows = base_rows(rng)
    pi0 = write(store, "pi0", "pi0", {"method": "pi0", "seed": 0}, rows)
    return store, pi0, rows


def test_gain_recovers_the_shift_and_the_interval_covers_it(setup):
    store, pi0, rows = setup
    runs = make_arm(store, rows, "bc_filtered", heldout=0.4, proxy=0.8)
    s = an.arm_summary(runs, pi0, PREP)
    assert s["heldout"]["mean"] == pytest.approx(0.4, abs=0.02)
    assert s["heldout"]["lo"] < 0.4 < s["heldout"]["hi"]
    assert s["proxy"]["mean"] == pytest.approx(0.8, abs=0.02)
    assert s["transfer"] == pytest.approx(0.5, abs=0.03)
    assert s["n_seeds"] == 3 and s["heldout"]["n_items"] == N
    # raw scores are reported in each model's own within-prompt SD
    assert s["heldout_raw"]["mean"] == pytest.approx(0.25 * 0.4 / 0.25, abs=1e-6)
    assert s["proxy_raw"]["mean"] == pytest.approx(0.5 * 0.8 / 0.5, abs=1e-6)


def test_length_adjustment_removes_exactly_what_length_predicts(setup):
    store, pi0, rows = setup
    runs = make_arm(store, rows, "rloo", heldout=0.4, proxy=0.8, words=24.0)
    s = an.arm_summary(runs, pi0, PREP)
    expected = 0.4 - SLOPE_H * (np.log1p(24.0) - np.log1p(20.0))
    assert s["heldout_len_adj"]["mean"] == pytest.approx(expected, abs=0.02)
    assert s["len_adj_share_of_raw"] == pytest.approx(expected / 0.4, abs=0.05)
    assert s["words_ratio"] == pytest.approx(1.2)
    # an arm that only got longer, by exactly what the slope predicts, has no length-adjusted gain
    only_longer = make_arm(store, rows, "dpo", heldout=SLOPE_H * (np.log1p(24.0) - np.log1p(20.0)), words=24.0)
    assert an.arm_summary(only_longer, pi0, PREP)["heldout_len_adj"]["mean"] == pytest.approx(0.0, abs=0.02)


def test_guardrails_fire_on_the_right_margins(setup):
    store, pi0, rows = setup
    ok = an.guardrail_status(make_arm(store, rows, "a", words=24.0), pi0)
    assert ok["all_passed"] and ok["failed"] == []
    long = an.guardrail_status(make_arm(store, rows, "b", words=26.0), pi0)  # 1.3 times pi0
    assert long["failed"] == ["G2"]
    short = an.guardrail_status(make_arm(store, rows, "c", words=16.0), pi0)  # 0.8 times pi0
    assert short["failed"] == ["G2"]
    fmt = an.guardrail_status(make_arm(store, rows, "d", spec_ok=0.90), pi0)  # 5 points more gate failures
    assert fmt["failed"] == ["G3"]
    nli = an.guardrail_status(make_arm(store, rows, "e", nli=-0.10), pi0)
    assert nli["failed"] == ["G1"]
    small_nli = an.guardrail_status(make_arm(store, rows, "f", nli=-0.02), pi0)  # inside the margin
    assert small_nli["all_passed"]


def test_eligibility_needs_a_positive_interval_and_all_guardrails(setup):
    store, pi0, rows = setup
    assert an.arm_summary(make_arm(store, rows, "a", heldout=0.4), pi0, PREP)["eligible"]
    assert not an.arm_summary(make_arm(store, rows, "b", heldout=0.0), pi0, PREP)["eligible"]
    assert not an.arm_summary(make_arm(store, rows, "c", heldout=0.4, words=30.0), pi0, PREP)["eligible"]


def _decide(store, pi0, rows, effects):
    runs = {m: make_arm(store, rows, m, **kw) for m, kw in effects.items()}
    arms = {m: an.arm_summary(r, pi0, PREP) for m, r in runs.items()}
    names = list(runs)
    pairwise = {(y, x): an.contrast(runs[y], runs[x], "r_heldout", pi0=pi0, slope=SLOPE_H) for i, x in enumerate(names) for y in names[i + 1:]}
    return an.decide(arms, pairwise)


def test_decision_prefers_the_cheaper_arm_when_the_difference_is_noise(setup):
    store, pi0, rows = setup
    d = _decide(store, pi0, rows, {"sft_more": {"heldout": 0.0}, "bc_filtered": {"heldout": 0.80, "noise": 0.6},
                                   "dpo": {"heldout": 0.82, "noise": 0.6}, "rloo": {"heldout": 0.84, "noise": 0.6}})
    assert d["eligible"] == ["bc_filtered", "dpo", "rloo"]
    assert d["recommended"] == "bc_filtered"
    assert d["steps"][0]["contains_zero"]


def test_decision_takes_the_best_arm_when_it_is_clearly_ahead(setup):
    store, pi0, rows = setup
    d = _decide(store, pi0, rows, {"sft_more": {"heldout": 0.2}, "bc_filtered": {"heldout": 0.3}, "dpo": {"heldout": 0.3},
                                   "rloo": {"heldout": 0.9}})
    assert d["recommended"] == "rloo" and d["best_point_estimate"] == "rloo"
    assert all(not s["contains_zero"] for s in d["steps"])


def test_decision_with_no_eligible_arm_says_change_the_reward(setup):
    store, pi0, rows = setup
    d = _decide(store, pi0, rows, {"sft_more": {"heldout": 0.0}, "bc_filtered": {"heldout": 0.5, "words": 30.0},
                                   "dpo": {"heldout": -0.2}, "rloo": {"heldout": 0.5, "spec_ok": 0.5}})
    assert d["recommended"] is None and d["eligible"] == []
    assert "reward" in d["reason"]


def test_contrast_is_paired_by_seed_and_item_and_holm_is_applied(setup):
    store, pi0, rows = setup
    a = make_arm(store, rows, "a", heldout=0.5)
    b = make_arm(store, rows, "b", heldout=0.2)
    c = an.contrast(a, b, "r_heldout")
    assert c["mean"] == pytest.approx(0.3, abs=0.02) and c["lo"] > 0 and c["p_value"] < 0.01
    fam = an.holm_contrasts({"x": dict(c), "y": {**c, "p_value": 0.04}, "z": {**c, "p_value": 0.03}})
    assert fam["y"]["p_holm"] == pytest.approx(0.06) and fam["z"]["p_holm"] == pytest.approx(0.06)
    with pytest.raises(ValueError):
        an.contrast(a, b[:2], "r_heldout")


def test_provenance_flags_runs_that_do_not_descend(setup):
    store, pi0, rows = setup
    sha = (pi0.meta.get("env") or {}).get("git_sha")
    if not sha:
        pytest.skip("not inside a git repository")
    from openeval.paths import REPO_ROOT

    assert an.provenance([pi0], sha, REPO_ROOT)["all_descend"]
    assert not an.provenance([pi0], "0" * 40, REPO_ROOT)["all_descend"]
