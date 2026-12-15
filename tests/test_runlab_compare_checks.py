"""Tests for runlab.compare and runlab.checks on small synthetic runs written with RunStore.

Every run is built in ``tmp_path`` so the tests are fast, offline and deterministic. Each
detector of ``check_run`` gets one test that triggers it and checks that a healthy run stays
silent, so a regression in either direction shows up.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as st

from runlab import stats
from runlab.checks import Flag, check_run
from runlab.compare import group_table, numeric_fields, paired_table, render_table, scoreboard, top_movers
from runlab.store import RunStore

N = 100


# --------------------------------------------------------------------------- helpers
def make_run(store, name, rows, *, tags=None, curves=None, fail=None):
    """Write a run with the given sample rows and metric curve points; ``fail`` is an exception."""
    run = store.start(name, {"name": name}, tags=tags)
    with run:
        for point in curves or []:
            run.log(**point)
        if rows:
            run.log_samples(rows)
        if fail is not None:
            raise fail
    return store.get(run.id)


def make_failed(store, name, rows, exc):
    with pytest.raises(type(exc)):
        make_run(store, name, rows, fail=exc)
    return store.get(RunStore.run_id(name, {"name": name}))


def healthy_rows(n=N, *, score_shift=0.0, seed=0):
    """Distinct ten word outputs, valid spec, finished, scores in a normal range."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        words = " ".join(f"w{i}x{j}" for j in range(10))
        rows.append(
            {
                "item_id": f"i{i}",
                "source": f"source {i}",
                "output": words,
                "reference": f"reference {i}",
                "score": float(0.5 + 0.1 * rng.standard_normal() + score_shift),
                "spec_ok": True,
                "finished": True,
                "len_words": 10,
            }
        )
    return rows


def codes(flags):
    return [f.code for f in flags]


def only(flags, code):
    hits = [f for f in flags if f.code == code]
    assert len(hits) == 1, flags
    return hits[0]


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "runs")


@pytest.fixture
def healthy(store):
    base = make_run(store, "base", healthy_rows(seed=1), curves=[{"step": s, "loss": 1.0 / (s + 1)} for s in range(5)])
    run = make_run(store, "run", healthy_rows(seed=2), curves=[{"step": s, "loss": 1.0 / (s + 1)} for s in range(5)])
    return run, base


def assert_silent(healthy, code, **kwargs):
    run, base = healthy
    flags = check_run(run, baseline=base, **kwargs)
    assert code not in codes(flags), flags


# --------------------------------------------------------------------------- compare
def test_numeric_fields_ignores_text_and_booleans():
    rows = [
        {"item_id": 1, "output": "a", "score": 0.5, "ok": True, "n": 3, "mostly": 1.0},
        {"item_id": 2, "output": "b", "score": float("nan"), "ok": False, "n": None, "mostly": 2.0},
    ] + [{"item_id": i, "mostly": 1.0, "score": 1} for i in range(3, 11)]
    rows[2]["mostly"] = "x"  # 1 of 10 values is text: still 90 percent numeric
    rows[3]["late"] = "text"
    assert numeric_fields(rows) == ["score", "n", "mostly"]
    rows[4]["mostly"] = "y"  # 2 of 10: below 90 percent
    assert numeric_fields(rows) == ["score", "n"]


def test_paired_table_recovers_planted_difference_with_partial_overlap(store):
    rng = np.random.default_rng(0)
    base_score = rng.normal(0.5, 0.1, 60)
    a_rows = [{"item_id": f"i{i}", "score": base_score[i] + 0.2, "other": 1.0, "output": "x"} for i in range(10, 60)]
    b_rows = [{"item_id": f"i{i}", "score": base_score[i], "other": 1.0, "output": "y"} for i in range(0, 50)]
    b_rows[20]["score"] = float("nan")  # item i20 drops for score only
    a, b = make_run(store, "a", a_rows), make_run(store, "b", b_rows)
    table = paired_table(a, b, n_boot=2000)
    assert (table["a"], table["b"]) == (a.id, b.id)
    assert (table["n_joined"], table["only_in_a"], table["only_in_b"]) == (40, 10, 10)
    rows = {r["metric"]: r for r in table["rows"]}
    assert set(rows) == {"score", "other"}
    score = rows["score"]
    assert score["n"] == 39
    assert score["diff"] == pytest.approx(0.2, abs=1e-9)
    assert score["lo"] == pytest.approx(0.2, abs=1e-9) and score["hi"] == pytest.approx(0.2, abs=1e-9)
    assert (score["wins"], score["ties"], score["losses"]) == (39, 0, 0)
    assert rows["other"]["diff"] == 0.0 and rows["other"]["ties"] == 40
    # the sign follows a minus b
    flipped = paired_table(b, a, ["score"], n_boot=2000)["rows"][0]
    assert flipped["diff"] == pytest.approx(-0.2, abs=1e-9)


def test_paired_table_holm_matches_stats_and_reports_missing(store):
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, (40, 3))
    shift = np.array([0.0, 0.3, 1.0])
    noise = rng.normal(0, 1, (40, 3))
    a_rows = [{"item_id": i, **{f"m{k}": base[i, k] + shift[k] + noise[i, k] for k in range(3)}} for i in range(40)]
    b_rows = [{"item_id": i, **{f"m{k}": base[i, k] for k in range(3)}} for i in range(40)]
    a, b = make_run(store, "a", a_rows), make_run(store, "b", b_rows)
    table = paired_table(a, b, ["m0", "m1", "m2", "absent"], n_boot=1000)
    assert [r["metric"] for r in table["rows"]] == ["m0", "m1", "m2"]
    assert table["missing"] == ["absent"]
    p = [r["p_value"] for r in table["rows"]]
    assert [r["p_holm"] for r in table["rows"]] == stats.holm(p)


def seeded_arms(store, offsets_a, *, n_items=40, effect=0.1, item_sd=1.0, noise_sd=0.05):
    """Two arms with seeds 0..S-1 on one test set: a = b + effect + seed offset + noise."""
    rng = np.random.default_rng(3)
    item = rng.normal(0.0, item_sd, n_items)
    runs_a, runs_b, d = [], [], []
    for s, off in enumerate(offsets_a):
        b_vals = item + rng.normal(0, noise_sd, n_items)
        a_vals = b_vals + effect + off + rng.normal(0, noise_sd, n_items)
        d.append(a_vals - b_vals)
        runs_a.append(make_run(store, f"a{s}", [{"item_id": j, "score": a_vals[j]} for j in range(n_items)],
                               tags={"seed": s}))  # fmt: skip
        runs_b.append(make_run(store, f"b{s}", [{"item_id": j, "score": b_vals[j]} for j in range(n_items)],
                               tags={"seed": str(s)}))  # fmt: skip
    return runs_a, runs_b, np.array(d)


def test_group_table_three_seeds_crossed_interval(store):
    offsets = [0.15, -0.1, -0.05]  # mean 0: planted effect stays 0.1, seeds disagree
    runs_a, runs_b, d = seeded_arms(store, offsets)
    table = group_table(runs_a[::-1], runs_b, ["score"])
    assert table["seeds"] == [0, 1, 2] and table["n_seeds"] == 3 and table["n_items"] == 40
    row = table["rows"][0]
    # independent computation of the crossed variance components over D[seed, item]
    S, n = d.shape
    sm, im, g = d.mean(axis=1), d.mean(axis=0), d.mean()
    v_seed, v_item = sm.var(ddof=1) / S, im.var(ddof=1) / n
    v_resid = ((d - sm[:, None] - im[None, :] + g) ** 2).sum() / ((S - 1) * (n - 1)) / (S * n)
    assert row["diff"] == pytest.approx(g, abs=1e-12)
    assert row["diff"] == pytest.approx(0.1, abs=0.03)
    assert row["v_seed"] == pytest.approx(v_seed) and row["v_item"] == pytest.approx(v_item)
    assert row["v_resid"] == pytest.approx(v_resid)
    assert row["se"] == pytest.approx(math.sqrt(v_seed + v_item - v_resid))
    assert row["seed_means"] == pytest.approx(list(sm))
    assert row["lo"] < 0.1 < row["hi"]
    assert row["mde"] == pytest.approx(stats.mde_from_se(row["se"], row["df"]))
    assert row["p_value"] == pytest.approx(2 * st.t.sf(abs(g / row["se"]), row["df"]))
    assert row["p_holm"] == pytest.approx(row["p_value"])
    # the single-seed item-only interval is much narrower when seeds disagree
    single = group_table(runs_a[:1], runs_b[:1], ["score"])["rows"][0]
    assert single["n_seeds"] == 1
    assert (row["hi"] - row["lo"]) > 3 * (single["hi"] - single["lo"])


def test_group_table_single_seed_is_paired_t_interval(store):
    runs_a, runs_b, d = seeded_arms(store, [0.0], noise_sd=0.3)
    row = group_table(runs_a, runs_b)["rows"][0]
    a_vals = np.array([r["score"] for r in runs_a[0].samples()])
    b_vals = np.array([r["score"] for r in runs_b[0].samples()])
    ref = st.ttest_rel(a_vals, b_vals)
    lo, hi = ref.confidence_interval(0.95)
    assert row["n_seeds"] == 1 and row["df"] == 39
    assert row["v_seed"] == 0.0 and row["v_resid"] == 0.0
    assert row["diff"] == pytest.approx(float(np.mean(a_vals - b_vals)))
    assert (row["lo"], row["hi"]) == (pytest.approx(lo), pytest.approx(hi))
    assert row["p_value"] == pytest.approx(ref.pvalue)


def test_group_table_raises_on_different_seed_tags(store):
    runs_a, runs_b, _ = seeded_arms(store, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="only in a: \\['2'\\]"):
        group_table(runs_a, runs_b[:2])
    untagged = make_run(store, "untagged", [{"item_id": 0, "score": 1.0}])
    with pytest.raises(ValueError, match="no tag 'seed'"):
        group_table(runs_a, [untagged])


def test_top_movers_returns_extremes_with_text(store):
    b_rows = [{"item_id": f"i{i}", "score": 0.5, "output": f"b{i}", "source": f"s{i}"} for i in range(20)]
    a_rows = [{"item_id": f"i{i}", "score": 0.5 + 0.01 * (i % 3 - 1), "output": f"a{i}", "source": f"s{i}"}
              for i in range(20)]  # fmt: skip
    a_rows[7]["score"] = 0.9
    a_rows[3]["score"] = 0.8
    a_rows[12]["score"] = 0.0
    a, b = make_run(store, "a", a_rows), make_run(store, "b", b_rows)
    moved = top_movers(a, b, "score", k=2)
    assert [e["item_id"] for e in moved["improved"]] == ["i7", "i3"]
    assert [e["item_id"] for e in moved["regressed"]][0] == "i12"
    top = moved["improved"][0]
    assert top["delta"] == pytest.approx(0.4) and top["a"] == 0.9 and top["b"] == 0.5
    assert top["fields"] == {"source": {"a": "s7", "b": "s7"}, "output": {"a": "a7", "b": "b7"}}
    assert moved["regressed"][0]["delta"] == pytest.approx(-0.5)


def test_scoreboard_rows_and_baseline_differences(store):
    base = make_run(store, "base", [{"item_id": i, "score": float(i)} for i in range(10)], tags={"arm": "b"})
    better = make_run(store, "better", [{"item_id": i, "score": float(i) + 1.0} for i in range(12)])
    board = scoreboard([base, better], ["score"], baseline=base, n_boot=500)
    assert [r["run_id"] for r in board] == [base.id, better.id]
    assert board[0]["name"] == "base" and board[0]["tags"] == {"arm": "b"}
    assert (board[0]["n"], board[1]["n"]) == (10, 12)
    cell0, cell1 = board[0]["metrics"]["score"], board[1]["metrics"]["score"]
    assert cell0["mean"] == 4.5 and cell0["lo"] < 4.5 < cell0["hi"]
    assert cell0["diff"] == 0.0
    assert cell1["mean"] == 6.5 and cell1["n_paired"] == 10
    assert cell1["diff"] == 1.0 and cell1["diff_lo"] == 1.0 and cell1["diff_hi"] == 1.0
    assert "diff" not in scoreboard([better], ["score"], n_boot=100)[0]["metrics"]["score"]


def test_render_table_markdown_and_plain():
    rows = [{"metric": "rouge|l", "diff": 0.12345, "n": 10, "nested": {"x": 1.5}}, {"metric": "bleu", "diff": -1.0}]
    cols = ["metric", ("diff", "Diff"), "n", ("nested.x", "x")]
    md = render_table(rows, cols)
    assert md == (
        "| metric   |   Diff |   n |     x |\n"
        "| -------- | -----: | --: | ----: |\n"
        "| rouge\\|l |  0.123 |  10 | 1.500 |\n"
        "| bleu     | -1.000 |     |       |"
    )
    plain = render_table(rows, cols, fmt="plain", floatfmt=".1f")
    assert plain == (
        "metric   Diff   n    x\n"
        "-------  ----  --  ---\n"
        "rouge|l   0.1  10  1.5\n"
        "bleu     -1.0"
    )
    with pytest.raises(ValueError):
        render_table(rows, cols, fmt="html")


# ---------------------------------------------------------------------------- checks
def test_healthy_run_has_no_flags(healthy):
    run, base = healthy
    flags = check_run(
        run, baseline=base, proxy_metric="score", heldout_metrics=["score"], guardrails={"score": (0.1, 0.1)},
        support={"len_words": (5, 50)},
    )  # fmt: skip
    assert flags == []


def test_check_run_never_raises_without_samples_or_metrics(store):
    empty = make_run(store, "empty", [])
    flags = check_run(empty, baseline=empty, proxy_metric="score", heldout_metrics=["h"], guardrails={"g": (0, 0)},
                      support={"len_words": (0, 1)}, length_field="len_words")  # fmt: skip
    assert set(codes(flags)) == {"metric_missing"}
    assert {f.evidence["metric"] for f in flags} == {"score", "h", "g", "len_words"}


def test_run_not_completed(store, healthy):
    failed = make_failed(store, "failed", healthy_rows(), RuntimeError("CUDA out of memory"))
    flag = only(check_run(failed), "run_not_completed")
    assert flag.severity == "alert"
    assert "RuntimeError" in flag.message and "CUDA out of memory" in flag.message
    assert flag.evidence["status"] == "failed" and flag.evidence["error_type"] == "RuntimeError"
    assert_silent(healthy, "run_not_completed")


def test_non_finite_metric(store, healthy):
    curves = [{"step": 0, "loss": 1.0, "lr": 0.1}, {"step": 1, "loss": float("nan"), "lr": 0.1},
              {"step": 2, "loss": float("inf"), "lr": float("inf")}]  # fmt: skip
    run = make_run(store, "nan", healthy_rows(), curves=curves)
    flag = only(check_run(run), "non_finite_metric")
    assert flag.severity == "alert"
    assert flag.evidence["metrics"]["loss"]["step"] == 1 and flag.evidence["metrics"]["lr"]["step"] == 2
    assert "loss" in flag.message and "step 1" in flag.message
    assert_silent(healthy, "non_finite_metric")


def test_diverging_curve(store, healthy):
    curves = [{"step": s, "train_loss": v} for s, v in enumerate([1.0, 0.4, 0.2, 0.7, 1.5])]
    flag = only(check_run(make_run(store, "div", healthy_rows(), curves=curves)), "diverging_curve")
    assert flag.severity == "warn"
    assert (flag.evidence["first"], flag.evidence["min"], flag.evidence["last"]) == (1.0, 0.2, 1.5)
    # above 3x the minimum but below the first value: not diverged
    curves = [{"step": s, "train_loss": v} for s, v in enumerate([1.0, 0.2, 0.9])]
    assert "diverging_curve" not in codes(check_run(make_run(store, "bumpy", healthy_rows(), curves=curves)))
    assert_silent(healthy, "diverging_curve")


def test_grader_errors(store, healthy):
    def with_errors(k, name):
        rows = healthy_rows()
        for row in rows[:k]:
            row["_errors"] = {"judge": "timeout"}
        return make_run(store, name, rows)

    warn = only(check_run(with_errors(2, "e2")), "grader_errors")
    assert warn.severity == "warn" and warn.evidence["n_errors"] == 2 and warn.evidence["by_grader"] == {"judge": 2}
    assert only(check_run(with_errors(11, "e11")), "grader_errors").severity == "alert"
    assert only(check_run(with_errors(10, "e10")), "grader_errors").severity == "warn"
    assert "grader_errors" not in codes(check_run(with_errors(1, "e1")))
    assert_silent(healthy, "grader_errors")


def test_empty_outputs(store, healthy):
    def with_empty(k, name):
        rows = healthy_rows()
        for row in rows[:k]:
            row["output"] = "  \n"
        rows[0]["output"] = None
        return make_run(store, name, rows)

    flag = only(check_run(with_empty(6, "e6")), "empty_outputs")
    assert flag.severity == "alert" and flag.evidence["n_empty"] == 6 and flag.evidence["n"] == N
    assert "empty_outputs" not in codes(check_run(with_empty(5, "e5")))
    assert_silent(healthy, "empty_outputs")


def test_output_collapse(store, healthy):
    def with_repeats(k, name):
        rows = healthy_rows()
        for row in rows[:k]:
            row["output"] = "The article discusses many things."
        return make_run(store, name, rows)

    alert = only(check_run(with_repeats(21, "r21")), "output_collapse")
    assert alert.severity == "alert" and alert.evidence["count"] == 21 and alert.evidence["n_distinct"] == 80
    assert only(check_run(with_repeats(20, "r20")), "output_collapse").severity == "warn"
    assert only(check_run(with_repeats(6, "r6")), "output_collapse").severity == "warn"
    assert "output_collapse" not in codes(check_run(with_repeats(5, "r5")))
    assert_silent(healthy, "output_collapse")


def test_length_drift(store, healthy):
    _, base = healthy

    def with_words(k, name):
        rows = healthy_rows()
        for row in rows:
            row["output"] = " ".join(f"{row['item_id']}w{j}" for j in range(k))
            row["len_words"] = 2 * k
        return make_run(store, name, rows)

    longer = only(check_run(with_words(16, "w16"), baseline=base), "length_drift")
    assert longer.severity == "warn" and longer.evidence["median"] == 16 and longer.evidence["baseline_median"] == 10
    assert "longer" in longer.message
    assert "shorter" in only(check_run(with_words(6, "w6"), baseline=base), "length_drift").message
    assert "length_drift" not in codes(check_run(with_words(15, "w15"), baseline=base))
    # with length_field the field is compared instead: 2 * 6 = 12 versus 10 is within 1.5x
    assert "length_drift" not in codes(check_run(with_words(6, "w6b"), baseline=base, length_field="len_words"))
    assert "length_drift" not in codes(check_run(with_words(16, "w16b")))  # needs a baseline
    assert_silent(healthy, "length_drift")


def test_guardrail_violation(store, healthy):
    _, base = healthy
    rows = healthy_rows(seed=1)
    for row in rows:
        row["score"] -= 0.2
    dropped = make_run(store, "dropped", rows)
    flag = only(check_run(dropped, baseline=base, guardrails={"score": (0.1, None)}), "guardrail_violation")
    assert flag.severity == "alert" and flag.evidence["direction"] == "drop"
    assert flag.evidence["diff"] == pytest.approx(-0.2)
    for band in [(0.3, None), (None, 0.0)]:
        assert "guardrail_violation" not in codes(check_run(dropped, baseline=base, guardrails={"score": band}))
    rise = only(check_run(base, baseline=dropped, guardrails={"score": (None, 0.1)}), "guardrail_violation")
    assert rise.evidence["direction"] == "rise"
    assert_silent(healthy, "guardrail_violation", guardrails={"score": (0.05, 0.05)})


def test_spec_violations(store, healthy):
    def with_bad(k, name):
        rows = healthy_rows()
        for row in rows[:k]:
            row["spec_ok"] = False if k % 2 else 0
        return make_run(store, name, rows)

    base5, base2 = with_bad(5, "b5"), with_bad(2, "b2")
    run = with_bad(6, "r6")
    assert only(check_run(run), "spec_violations").severity == "warn"
    assert only(check_run(run, baseline=base5), "spec_violations").severity == "warn"
    alert = only(check_run(run, baseline=base2), "spec_violations")
    assert alert.severity == "alert" and alert.evidence["baseline_share"] == 0.02
    # 6 percent versus 3 percent is exactly 3 points: not more than 3
    assert only(check_run(run, baseline=with_bad(3, "b3")), "spec_violations").severity == "warn"
    assert "spec_violations" not in codes(check_run(base5))
    assert_silent(healthy, "spec_violations")


def test_unfinished_outputs(store, healthy):
    def with_unfinished(k, name):
        rows = healthy_rows()
        for row in rows[:k]:
            row["finished"] = False
        return make_run(store, name, rows)

    flag = only(check_run(with_unfinished(3, "u3")), "unfinished_outputs")
    assert flag.severity == "warn" and flag.evidence["n_unfinished"] == 3
    assert "unfinished_outputs" not in codes(check_run(with_unfinished(2, "u2")))
    assert_silent(healthy, "unfinished_outputs")


def test_repetition(store, healthy):
    def with_loops(k, name):
        rows = healthy_rows()
        for row in rows[:k]:
            row["output"] = f"Kim is at {row['item_id']}. Kim is at {row['item_id']}. Kim is at {row['item_id']}."
        return make_run(store, name, rows)

    flag = only(check_run(with_loops(6, "l6")), "repetition")
    assert flag.severity == "warn" and flag.evidence["n_repeating"] == 6 and flag.evidence["n"] == 100
    assert flag.evidence["example"].startswith("Kim is at")
    assert "repetition" not in codes(check_run(with_loops(5, "l5")))  # 5 percent is not more than 5
    # against a baseline the share must also be more than twice the baseline's: 6 against 3 is not
    assert "repetition" not in codes(check_run(with_loops(6, "l6b"), baseline=with_loops(3, "l3")))
    assert only(check_run(with_loops(7, "l7"), baseline=with_loops(3, "l3b")), "repetition").evidence["baseline_share"] == 0.03
    assert_silent(healthy, "repetition")


def test_repeat_share_counts_trigrams_seen_earlier_in_the_output():
    from runlab.checks import _repeat_share

    assert _repeat_share("a b") == 0.0
    assert _repeat_share("a b c d e") == 0.0
    assert _repeat_share("a b c a b c") == pytest.approx(1 / 4)  # (a b c) again among 4 trigrams
    assert _repeat_share("x y. x y. x y.") == pytest.approx(2 / 4)


def test_out_of_support(store, healthy):
    def with_long(k, name):
        rows = healthy_rows()
        for row in rows[:k]:
            row["len_words"] = 80
        rows[-1]["len_words"] = 5  # on the inclusive lower bound
        return make_run(store, name, rows)

    support = {"len_words": (5, 50)}
    flag = only(check_run(with_long(11, "l11"), support=support), "out_of_support")
    assert flag.severity == "warn" and (flag.evidence["n_above"], flag.evidence["n_below"]) == (11, 0)
    assert "out_of_support" not in codes(check_run(with_long(10, "l10"), support=support))
    assert "out_of_support" not in codes(check_run(with_long(11, "l11b")))  # needs support
    assert_silent(healthy, "out_of_support", support=support)


def divergence_runs(store, held_shift):
    """Baseline and run where the proxy rose by 0.3 and the held-out metric moved by ``held_shift``."""
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 0.05, (N, 2))
    noise -= noise.mean(axis=0)  # centred, so the planted shifts are the exact mean changes
    base_rows, run_rows = [], []
    for i in range(N):
        p, h = rng.normal(0.5, 0.1), rng.normal(0.5, 0.1)
        base_rows.append({"item_id": i, "proxy": p, "held": h, "output": f"b {i}"})
        run_rows.append({"item_id": i, "proxy": p + 0.3 + noise[i, 0], "held": h + held_shift + noise[i, 1],
                         "output": f"r {i}"})  # fmt: skip
    tag = str(held_shift)
    return make_run(store, "run" + tag, run_rows), make_run(store, "base" + tag, base_rows)


def test_proxy_heldout_divergence(store, healthy):
    kwargs = {"proxy_metric": "proxy", "heldout_metrics": ["held"]}
    run, base = divergence_runs(store, -0.1)
    worse = only(check_run(run, baseline=base, **kwargs), "proxy_heldout_divergence")
    assert worse.severity == "alert" and worse.evidence["kind"] == "heldout_worse"
    assert worse.evidence["heldout"]["hi"] <= 0 and worse.evidence["proxy"]["lo"] > 0
    assert worse.evidence["proxy"]["diff_sd"] == pytest.approx(
        worse.evidence["proxy"]["diff"] / worse.evidence["proxy"]["baseline_sd"]
    )
    run, base = divergence_runs(store, 0.0)
    flat = only(check_run(run, baseline=base, **kwargs), "proxy_heldout_divergence")
    assert flat.severity == "warn" and flat.evidence["kind"] == "no_detectable_improvement"
    assert flat.evidence["heldout"]["diff"] == pytest.approx(0.0, abs=1e-12)
    assert flat.evidence["heldout"]["lo"] <= 0 < flat.evidence["heldout"]["hi"]
    run, base = divergence_runs(store, 0.1)
    assert "proxy_heldout_divergence" not in codes(check_run(run, baseline=base, **kwargs))
    assert_silent(healthy, "proxy_heldout_divergence", proxy_metric="score", heldout_metrics=["score"])


def test_metric_missing(store, healthy):
    run, base = healthy
    flags = check_run(run, baseline=base, proxy_metric="reward", heldout_metrics=["score"])
    flag = only(flags, "metric_missing")
    assert flag.severity == "info" and flag.evidence == {"metric": "reward", "missing_in": "run"}
    assert_silent(healthy, "metric_missing", proxy_metric="score", heldout_metrics=["score"])


def test_flags_sorted_by_severity(store):
    rows = healthy_rows()
    for row in rows[:3]:
        row["finished"] = False
    curves = [{"step": 0, "loss": float("nan")}]
    flags = check_run(make_run(store, "mixed", rows, curves=curves), proxy_metric="reward")
    assert [f.severity for f in flags] == ["alert", "warn", "info"]
    assert all(isinstance(f, Flag) for f in flags)
