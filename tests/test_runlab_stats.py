import math

import numpy as np
import pytest

from runlab import stats


def test_bootstrap_ci_covers_true_mean_and_is_seeded():
    rng = np.random.default_rng(1)
    x = rng.normal(2.0, 1.0, size=400)
    a = stats.bootstrap_ci(x, n_boot=2000, seed=3)
    b = stats.bootstrap_ci(x, n_boot=2000, seed=3)
    assert a == b
    assert a["lo"] < 2.0 < a["hi"]
    # bootstrap SE should be close to the analytic standard error
    assert a["se"] == pytest.approx(x.std(ddof=1) / math.sqrt(x.size), rel=0.15)


def test_cluster_bootstrap_is_wider_when_rows_are_correlated_within_cluster():
    rng = np.random.default_rng(0)
    cluster_effect = rng.normal(0, 1, size=40)
    clusters = np.repeat(np.arange(40), 10)
    x = cluster_effect[clusters] + rng.normal(0, 0.1, size=400)
    naive = stats.bootstrap_ci(x, n_boot=1000, seed=0)
    clustered = stats.bootstrap_ci(x, clusters=clusters, n_boot=1000, seed=0)
    assert clustered["se"] > 2.5 * naive["se"]


def test_paired_diff_detects_shift_and_reports_direction():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, size=300)
    treat = base + 0.2 + rng.normal(0, 0.3, size=300)
    out = stats.paired_diff(treat, base, n_boot=2000, n_perm=2000)
    assert out["diff"] == pytest.approx(0.2, abs=0.06)
    assert out["lo"] > 0
    assert out["p_value"] < 0.01
    assert out["wins"] + out["ties"] + out["losses"] == 300
    flipped = stats.paired_diff(base, treat, n_boot=2000, n_perm=2000)
    assert flipped["diff"] == pytest.approx(-out["diff"])


def test_paired_diff_null_is_not_significant_and_drops_nans():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, size=200)
    b = a + rng.normal(0, 0.5, size=200)
    a[:3] = np.nan
    out = stats.paired_diff(a, b, n_boot=1000, n_perm=2000)
    assert out["dropped_nan"] == 3 and out["n"] == 197
    assert out["lo"] < 0 < out["hi"]
    assert out["p_value"] > 0.05


def test_sign_flip_pvalue_is_never_zero_and_handles_clusters():
    d = np.full(50, 1.0)
    p = stats.sign_flip_pvalue(d, n_perm=999)
    assert 0 < p <= 1 / 1000 + 1e-9
    # 50 rows but only 2 independent clusters: cannot be significant
    p_clustered = stats.sign_flip_pvalue(d, clusters=np.repeat([0, 1], 25), n_perm=999)
    assert p_clustered > 0.2


def test_hierarchical_bootstrap_shape_and_seed_variation():
    rng = np.random.default_rng(0)
    seed_effect = np.array([0.0, 0.5, 1.0])[:, None]
    m = seed_effect + rng.normal(0, 0.1, size=(3, 200))
    both = stats.hierarchical_bootstrap(m, n_boot=1000)
    fixed = stats.hierarchical_bootstrap(m, n_boot=1000, resample_rows=False)
    assert both["row_means"] == pytest.approx([0.0, 0.5, 1.0], abs=0.05)
    assert both["se"] > 5 * fixed["se"]  # seed variation dominates here
    with pytest.raises(ValueError):
        stats.hierarchical_bootstrap(np.zeros(5))


def test_corr_methods_and_constant_input():
    x = np.arange(20.0)
    assert stats.corr(x, x**3, "kendall") == pytest.approx(1.0)
    assert stats.corr(x, -x, "spearman") == pytest.approx(-1.0)
    assert math.isnan(stats.corr(x, np.ones(20)))
    with pytest.raises(ValueError):
        stats.corr(x, x, "nope")


def test_corr_ci_cluster_and_within_group():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 8)
    difficulty = rng.normal(0, 3, size=30)[groups]  # between-group shift shared by x and y
    signal = rng.normal(0, 1, size=240)
    x = difficulty + signal
    y = difficulty + 0.2 * signal + rng.normal(0, 1, size=240)
    pooled = stats.corr_ci(x, y, groups=groups, n_boot=300)
    within = stats.within_group_corr(x, y, groups, n_boot=300)
    assert pooled["lo"] <= pooled["r"] <= pooled["hi"]
    # the pooled correlation is inflated by shared difficulty; within-group is not
    assert pooled["r"] > within["r"] + 0.2
    assert within["n_groups"] == 30 and within["n_skipped"] == 0


def test_system_level_corr():
    rng = np.random.default_rng(0)
    systems = np.tile(np.arange(6), 50)
    inputs = np.repeat(np.arange(50), 6)
    quality = np.linspace(0, 1, 6)[systems]
    human = quality + rng.normal(0, 0.5, size=300)
    metric = quality + rng.normal(0, 0.5, size=300)
    out = stats.system_level_corr(metric, human, systems, groups=inputs, n_boot=300)
    assert out["n_systems"] == 6 and out["r"] > 0.8


def test_pairwise_accuracy_perfect_random_and_ties():
    groups = np.repeat(np.arange(20), 5)
    target = np.tile(np.arange(5.0), 20)
    perfect = stats.pairwise_accuracy(target * 2, target, groups, n_boot=200)
    assert perfect["accuracy"] == 1.0 and perfect["n_pairs"] == 20 * 10
    inverted = stats.pairwise_accuracy(-target, target, groups, n_boot=200)
    assert inverted["accuracy"] == 0.0
    constant = stats.pairwise_accuracy(np.zeros(100), target, groups, n_boot=200)
    assert constant["accuracy"] == 0.5
    # a larger gap leaves fewer, clearer pairs
    gap3 = stats.pairwise_accuracy(target, target, groups, min_gap=3, n_boot=200)
    assert gap3["n_pairs"] == 20 * 3
    none = stats.pairwise_accuracy(target, target, groups, min_gap=10, n_boot=50)
    assert none["n_pairs"] == 0 and math.isnan(none["accuracy"])


def test_partial_corr_removes_confounder():
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    x = z + rng.normal(0, 0.3, size=500)
    y = z + rng.normal(0, 0.3, size=500)
    assert stats.corr(x, y, "spearman") > 0.8
    assert abs(stats.partial_corr(x, y, z)) < 0.12


def test_holm_matches_known_values():
    adj = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_mde_and_required_n_are_inverse():
    sd = 0.8
    n = stats.required_n(sd, 0.1)
    assert stats.mde(sd, n) <= 0.1 < stats.mde(sd, n - 5)
    assert stats.mde(sd, 0) == float("inf")


def test_crossed_ci_matches_variance_components_and_covers():
    from runlab.stats import crossed_ci, mde_from_se

    rng = np.random.default_rng(0)
    covered = {"seed_noise": 0, "item_noise": 0}
    n_sim = 400
    for regime, (sd_seed, sd_item) in {"seed_noise": (1.0, 0.3), "item_noise": (0.05, 1.0)}.items():
        for _ in range(n_sim):
            d = rng.normal(0, sd_seed, (3, 1)) + rng.normal(0, sd_item, (1, 60)) + rng.normal(0, 1.0, (3, 60))
            out = crossed_ci(d)
            covered[regime] += out["lo"] <= 0 <= out["hi"]
    # nominal 95 percent; projects/3_experiment_tool/coverage_sim.py measures the coverage across regimes
    assert 0.90 <= covered["seed_noise"] / n_sim <= 0.99
    assert 0.90 <= covered["item_noise"] / n_sim <= 0.99

    d = rng.normal(0.5, 1.0, (4, 200))
    out = crossed_ci(d)
    assert out["n_seeds"] == 4 and out["n_items"] == 200 and len(out["seed_means"]) == 4
    assert out["lo"] < out["mean"] < out["hi"] and abs(out["mean"] - d.mean()) < 1e-12
    assert math.isclose(out["se"] ** 2, out["v_seed"] + out["v_item"] - out["v_resid"], rel_tol=1e-9)
    assert mde_from_se(out["se"], out["df"]) > 2.5 * out["se"]


def test_crossed_ci_single_seed_is_item_t_interval_and_drops_nan_columns():
    from scipy import stats as st

    from runlab.stats import crossed_ci

    rng = np.random.default_rng(1)
    x = rng.normal(0.2, 1.0, 50)
    out = crossed_ci(x)
    lo, hi = st.t.interval(0.95, 49, loc=x.mean(), scale=st.sem(x))
    assert out["n_seeds"] == 1 and math.isclose(out["lo"], lo, rel_tol=1e-9) and math.isclose(out["hi"], hi, rel_tol=1e-9)
    d = rng.normal(0, 1, (3, 10))
    d[1, 4] = np.nan
    assert crossed_ci(d)["n_items"] == 9


def test_human_equivalent_raters_and_demean():
    from runlab.stats import demean_by_group, human_equivalent_raters

    assert math.isclose(human_equivalent_raters(1.0, 0.5), 1.0)
    # a mean of k parallel raters has q = sqrt(k / (1 + (k - 1) r1)); the formula inverts it
    for k, r1 in [(2, 0.4), (3, 0.65), (5, 0.2)]:
        q = math.sqrt(k / (1 + (k - 1) * r1))
        assert math.isclose(human_equivalent_raters(q, r1), k, rel_tol=1e-9)
    assert human_equivalent_raters(0.8, 0.43) < 0.6  # a ratio of 0.8 is worth about half a rater
    assert human_equivalent_raters(2.0, 0.5) == float("inf") and human_equivalent_raters(-0.1, 0.5) == 0.0
    out = demean_by_group([1.0, 3.0, 10.0, 20.0, 30.0], ["a", "a", "b", "b", "b"])
    assert np.allclose(out, [-1, 1, -10, 0, 10])
