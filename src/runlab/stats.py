"""Statistics for comparing experiments on per-item results.

Everything here works on plain arrays so it can be used from a notebook, from the
``runlab compare`` command, or from an analysis script. The design assumption is the
common one in evaluation work: results are *paired* (two systems scored on the same
items) and often *clustered* (several rows share one input, or one seed).

Conventions
-----------
* ``paired_diff(treatment, baseline)`` reports ``treatment - baseline``.
* Confidence intervals are percentile bootstrap intervals.
* ``clusters`` / ``groups`` are labels with one entry per row. Resampling is done
  over distinct labels, so rows that share a label always travel together.
* All randomness is seeded. Same inputs and seed give the same output.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats as _st

__all__ = [
    "bootstrap_ci",
    "paired_diff",
    "sign_flip_pvalue",
    "hierarchical_bootstrap",
    "corr",
    "corr_ci",
    "within_group_corr",
    "system_level_corr",
    "pairwise_accuracy",
    "partial_corr",
    "holm",
    "mde",
    "required_n",
]

_METHODS = ("kendall", "spearman", "pearson")


def _arr(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"expected a 1-d array, got shape {a.shape}")
    return a


def _cluster_index(clusters, n: int) -> list[np.ndarray]:
    """Return one index array per distinct cluster label (stable order)."""
    if clusters is None:
        return [np.array([i]) for i in range(n)]
    labels = np.asarray(clusters)
    if labels.shape[0] != n:
        raise ValueError("clusters must have one label per row")
    _, inv = np.unique(labels, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.flatnonzero(np.diff(inv[order])) + 1
    return np.split(order, bounds)


def _percentile_ci(draws: np.ndarray, alpha: float) -> tuple[float, float]:
    draws = draws[~np.isnan(draws)]
    if draws.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def bootstrap_ci(
    values,
    *,
    clusters=None,
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Point estimate and percentile bootstrap CI for ``stat(values)``.

    With ``clusters``, whole clusters are resampled (cluster bootstrap).
    """
    v = _arr(values)
    n = v.size
    if n == 0:
        return {"n": 0, "estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "se": float("nan")}
    rng = np.random.default_rng(seed)
    est = float(stat(v))
    if clusters is None and stat is np.mean:
        idx = rng.integers(0, n, size=(n_boot, n))
        draws = v[idx].mean(axis=1)
    else:
        groups = _cluster_index(clusters, n)
        g = len(groups)
        draws = np.empty(n_boot)
        for b in range(n_boot):
            pick = rng.integers(0, g, size=g)
            draws[b] = stat(v[np.concatenate([groups[k] for k in pick])])
    lo, hi = _percentile_ci(draws, alpha)
    return {"n": int(n), "estimate": est, "lo": lo, "hi": hi, "se": float(np.nanstd(draws, ddof=1))}


def sign_flip_pvalue(diffs, *, clusters=None, n_perm: int = 10_000, seed: int = 0) -> float:
    """Two-sided sign-flip permutation p-value for H0: paired differences are symmetric about 0.

    With ``clusters``, one sign is drawn per cluster.
    """
    d = _arr(diffs)
    n = d.size
    if n == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    observed = abs(d.mean())
    if clusters is None:
        signs = rng.choice((-1.0, 1.0), size=(n_perm, n))
        perm = np.abs((signs * d).mean(axis=1))
    else:
        groups = _cluster_index(clusters, n)
        sums = np.array([d[g].sum() for g in groups])
        signs = rng.choice((-1.0, 1.0), size=(n_perm, len(groups)))
        perm = np.abs((signs * sums).sum(axis=1) / n)
    # the +1 terms make the p-value valid (never exactly zero)
    return float((1 + np.sum(perm >= observed - 1e-12)) / (1 + n_perm))


def paired_diff(
    treatment,
    baseline,
    *,
    clusters=None,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Paired comparison of two systems scored on the same items.

    Returns the mean difference ``treatment - baseline`` with a bootstrap CI, a sign-flip
    permutation p-value, the standardized effect ``d_z`` and win/tie/loss counts.
    """
    t, b = _arr(treatment), _arr(baseline)
    if t.shape != b.shape:
        raise ValueError("treatment and baseline must be the same length (paired)")
    keep = ~(np.isnan(t) | np.isnan(b))
    dropped = int((~keep).sum())
    t, b = t[keep], b[keep]
    cl = None if clusters is None else np.asarray(clusters)[keep]
    d = t - b
    n = d.size
    if n == 0:
        return {"n": 0, "dropped_nan": dropped, "diff": float("nan")}
    ci = bootstrap_ci(d, clusters=cl, n_boot=n_boot, alpha=alpha, seed=seed)
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    return {
        "n": int(n),
        "dropped_nan": dropped,
        "mean_treatment": float(t.mean()),
        "mean_baseline": float(b.mean()),
        "diff": float(d.mean()),
        "lo": ci["lo"],
        "hi": ci["hi"],
        "se": ci["se"],
        "p_value": sign_flip_pvalue(d, clusters=cl, n_perm=n_perm, seed=seed),
        "d_z": float(d.mean() / sd) if sd and sd > 0 else float("nan"),
        "sd_diff": sd,
        "wins": int((d > 0).sum()),
        "ties": int((d == 0).sum()),
        "losses": int((d < 0).sum()),
    }


def hierarchical_bootstrap(
    matrix,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    resample_rows: bool = True,
) -> dict:
    """CI for the grand mean of a ``[n_seeds, n_items]`` matrix.

    Resamples seeds (rows) and items (columns) independently, which reflects both
    sources of variation: a different training seed and a different sample of test
    items. With very few seeds the seed-level variance is itself poorly estimated,
    so also look at the per-seed means, which are returned as ``row_means``.
    Set ``resample_rows=False`` to condition on the seeds actually run.
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError("matrix must be 2-d: [n_seeds, n_items]")
    s, n = m.shape
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        rows = rng.integers(0, s, size=s) if resample_rows else np.arange(s)
        cols = rng.integers(0, n, size=n)
        draws[b] = np.nanmean(m[np.ix_(rows, cols)])
    lo, hi = _percentile_ci(draws, alpha)
    return {
        "n_seeds": int(s),
        "n_items": int(n),
        "estimate": float(np.nanmean(m)),
        "lo": lo,
        "hi": hi,
        "se": float(np.nanstd(draws, ddof=1)),
        "row_means": [float(x) for x in np.nanmean(m, axis=1)],
    }


def corr(x, y, method: str = "kendall") -> float:
    """Kendall tau-b, Spearman rho or Pearson r. Returns nan if either side is constant."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    a, b = _arr(x), _arr(y)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    if a.size < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    if method == "kendall":
        return float(_st.kendalltau(a, b).statistic)
    if method == "spearman":
        return float(_st.spearmanr(a, b).statistic)
    return float(_st.pearsonr(a, b).statistic)


def corr_ci(
    x, y, *, groups=None, method: str = "kendall", n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict:
    """Correlation with a (cluster) bootstrap CI. ``groups`` are resampled whole."""
    a, b = _arr(x), _arr(y)
    n = a.size
    est = corr(a, b, method)
    idx_groups = _cluster_index(groups, n)
    g = len(idx_groups)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, g, size=g)
        idx = np.concatenate([idx_groups[k] for k in pick])
        draws[i] = corr(a[idx], b[idx], method)
    lo, hi = _percentile_ci(draws, alpha)
    return {"n": int(n), "n_groups": int(g), "method": method, "r": est, "lo": lo, "hi": hi}


def within_group_corr(
    x, y, groups, *, method: str = "kendall", n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict:
    """Mean of per-group correlations (e.g. per source document).

    This removes between-input difficulty: it asks whether the metric ranks the
    candidate outputs *for the same input* the way humans do. Groups where either
    side is constant are skipped and counted in ``n_skipped``.
    """
    a, b = _arr(x), _arr(y)
    per = np.array([corr(a[idx], b[idx], method) for idx in _cluster_index(groups, a.size)])
    valid = per[~np.isnan(per)]
    if valid.size == 0:
        return {"r": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_groups": 0, "n_skipped": int(per.size)}
    ci = bootstrap_ci(valid, n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "method": method,
        "r": float(valid.mean()),
        "lo": ci["lo"],
        "hi": ci["hi"],
        "n_groups": int(valid.size),
        "n_skipped": int(per.size - valid.size),
    }


def system_level_corr(
    x, y, systems, *, groups=None, method: str = "kendall", n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict:
    """Correlation between per-system means of ``x`` and ``y``.

    The CI resamples ``groups`` (inputs) and recomputes the system means, so it reflects
    which inputs were sampled, not which systems were chosen.
    """
    a, b = _arr(x), _arr(y)
    sys_labels = np.asarray(systems)
    uniq, inv = np.unique(sys_labels, return_inverse=True)

    def _means(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        counts = np.bincount(inv[idx], minlength=uniq.size).astype(float)
        counts[counts == 0] = np.nan
        ma = np.bincount(inv[idx], weights=a[idx], minlength=uniq.size) / counts
        mb = np.bincount(inv[idx], weights=b[idx], minlength=uniq.size) / counts
        return ma, mb

    all_idx = np.arange(a.size)
    est = corr(*_means(all_idx), method)
    idx_groups = _cluster_index(groups, a.size)
    g = len(idx_groups)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, g, size=g)
        draws[i] = corr(*_means(np.concatenate([idx_groups[k] for k in pick])), method)
    lo, hi = _percentile_ci(draws, alpha)
    return {"method": method, "r": est, "lo": lo, "hi": hi, "n_systems": int(uniq.size)}


def pairwise_accuracy(
    pred, target, groups, *, min_gap: float = 1.0, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict:
    """How often a metric orders two outputs for the same input the way the target does.

    Only pairs within the same group whose target values differ by at least ``min_gap``
    are counted (pairs where the human preference is clear). A tie in ``pred`` earns
    half credit. Chance level is 0.5. The CI is a cluster bootstrap over groups.
    """
    p, t = _arr(pred), _arr(target)
    correct_per_group: list[float] = []
    pairs_per_group: list[int] = []
    for idx in _cluster_index(groups, p.size):
        pi, ti = p[idx], t[idx]
        dt = ti[:, None] - ti[None, :]
        dp = pi[:, None] - pi[None, :]
        mask = np.triu(np.abs(dt) >= min_gap, k=1)
        agree = np.sign(dp) * np.sign(dt)
        credit = np.where(agree > 0, 1.0, np.where(agree == 0, 0.5, 0.0))
        correct_per_group.append(float(credit[mask].sum()))
        pairs_per_group.append(int(mask.sum()))
    c = np.array(correct_per_group)
    k = np.array(pairs_per_group, dtype=float)
    total = k.sum()
    if total == 0:
        return {"accuracy": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_pairs": 0}
    rng = np.random.default_rng(seed)
    g = c.size
    pick = rng.integers(0, g, size=(n_boot, g))
    denom = k[pick].sum(axis=1)
    draws = np.where(denom > 0, c[pick].sum(axis=1) / np.where(denom > 0, denom, 1), np.nan)
    lo, hi = _percentile_ci(draws, alpha)
    return {"accuracy": float(c.sum() / total), "lo": lo, "hi": hi, "n_pairs": int(total), "min_gap": min_gap}


def partial_corr(x, y, covariates, *, method: str = "spearman") -> float:
    """Correlation of ``x`` and ``y`` after linearly removing ``covariates`` from both.

    With ``method="spearman"`` all variables are rank-transformed first, which gives the
    usual partial rank correlation. Used for questions like "does this grader still
    prefer longer outputs once the human rating is held fixed?".
    """
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'")
    a, b = _arr(x), _arr(y)
    z = np.asarray(covariates, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    if method == "spearman":
        a, b = _st.rankdata(a), _st.rankdata(b)
        z = np.column_stack([_st.rankdata(z[:, j]) for j in range(z.shape[1])])
    design = np.column_stack([np.ones(len(a)), z])
    ra = a - design @ np.linalg.lstsq(design, a, rcond=None)[0]
    rb = b - design @ np.linalg.lstsq(design, b, rcond=None)[0]
    if np.allclose(ra, 0) or np.allclose(rb, 0):
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (controls family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return [float(v) for v in adjusted]


def mde(sd_diff: float, n: int, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable paired difference (two-sided test, normal approximation).

    ``sd_diff`` is the standard deviation of per-item paired differences. A true
    difference smaller than the returned value will usually not reach significance
    with ``n`` items, so it is the eval's noise floor for a single comparison.
    """
    if n <= 0:
        return float("inf")
    z = _st.norm.ppf(1 - alpha / 2) + _st.norm.ppf(power)
    return float(z * sd_diff / math.sqrt(n))


def required_n(sd_diff: float, effect: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """Number of paired items needed to detect ``effect`` with the given power."""
    if effect == 0:
        raise ValueError("effect must be non-zero")
    z = _st.norm.ppf(1 - alpha / 2) + _st.norm.ppf(power)
    return int(math.ceil((z * sd_diff / abs(effect)) ** 2))
