"""Meta-evaluation: do the graders agree with human raters beyond what trivial shortcuts explain?

Input: human-rated outputs (``openeval.data.RatedOutput``) and metric columns aligned with
them. No models are loaded here.

Why there is one confirmatory statistic and everything else is descriptive (measured on
DialSummEval with corrected labels):

* Half of the variance of the human scores is between systems, most of it two weak
  systems, so a pooled or system-level correlation cannot tell a quality grader from a
  system recognizer.
* Log word count alone tracks human relevance within a dialogue about as well as one more
  human rater does, so a number without length control cannot tell a quality grader from
  a word counter.
* A reward model has to rank several samples of one policy for the same chat. The matching
  granularity is: same dialogue, similar systems.

Hence the confirmatory statistic of :func:`confirmatory`: the within-dialogue Pearson
correlation with a leave-one-rater-out panel, with log length partialled out, on the nine
pretrained abstractive systems. The grader and the held-out rater are scored against the
same panel, which is what makes "this grader is worth k human raters" a fair statement.

Measurement caveats that a reader of the tables needs:

* The within-dialogue statistic removes dialogue means, not system means. It answers the
  question only on a set of systems of similar quality (``DSE_NEURAL9``); on all systems a
  lookup table of system means scores well on it.
* A metric that is an exact linear function of the length covariate has no partial
  statistic (``nan``), not a partial statistic of 0: nothing is left to correlate.
* A grader fitted on the same ratings it is evaluated against is not held out by the
  leave-one-rater-out panel; that needs a split by dialogue (``data.dse_halves``).
* Bootstrap intervals resample dialogues, so they describe which chats were sampled, not
  which systems or which raters.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from runlab.stats import corr, demean_by_group, holm, human_equivalent_raters, partial_corr, system_level_corr

from .data import DSE_NEURAL9, TARGETS, RatedOutput
from .text import copied_frac, extractive_fragments, speakers, split_sentences, words

__all__ = [
    "human_target",
    "rater_matrix",
    "subset_mask",
    "length_covariate",
    "within_corr",
    "confirmatory",
    "loo_pairwise_accuracy",
    "baseline_scores",
    "validity_table",
    "compare_metrics",
    "admission",
    "bias_table",
    "as_markdown",
    "BASELINES",
    "SURFACE_FEATURES",
]

BASELINES = ("base_words", "base_copied5", "base_system_lookup", "base_surface")
SURFACE_FEATURES = (
    "log_words",
    "compression",
    "copied5",
    "coverage",
    "speaker_share",
    "ends_terminal",
    "n_sentences",
)
_RIDGE_ALPHAS = (0.1, 1.0, 10.0)
_SURFACE_FOLDS = 5
_STATISTICS = ("plain", "partial", "full_plain", "full_partial")

# A demeaned series whose sum of squares is below this share of the raw sum of squares is
# constant within every group up to rounding (a group mean is not always bit-exact).
_FLAT_TOL = 1e-24
# A residual whose sum of squares is below this share of the demeaned sum of squares is an
# exact linear function of the covariate up to rounding.
_COLLINEAR_TOL = 1e-12
# Slack on the panel gap so that 4/3 - 1/3 counts as a gap of 1.
_GAP_EPS = 1e-9


# ------------------------------------------------------------------ targets and raters
def human_target(rows: Sequence[RatedOutput], target: str) -> np.ndarray:
    """Annotator-mean score per row for a rated dimension or a composite target."""
    return np.array([r.mean(target) for r in rows], dtype=float)


def rater_matrix(rows: Sequence[RatedOutput], target: str) -> np.ndarray:
    """``[n_rows, n_raters]`` individual scores. Every row must have the same number of raters."""
    scores = [r.rater_scores(target) for r in rows]
    if not scores:
        return np.zeros((0, 0))
    if len({len(s) for s in scores}) != 1:
        raise ValueError("rows have different numbers of raters")
    return np.array(scores, dtype=float)


def subset_mask(rows: Sequence[RatedOutput], systems: Iterable[str] | None) -> np.ndarray:
    """Boolean mask of the rows whose system is in ``systems`` (``None`` selects every row)."""
    if systems is None:
        return np.ones(len(rows), dtype=bool)
    wanted = {systems} if isinstance(systems, str) else set(systems)
    return np.array([r.system in wanted for r in rows], dtype=bool)


def length_covariate(rows: Sequence[RatedOutput]) -> np.ndarray:
    """log(1 + whitespace word count of the output): the length covariate and ``base_words``."""
    return np.log1p(np.array([len(r.output.split()) for r in rows], dtype=float))


# ------------------------------------------------------- the within-dialogue statistic
def _flat(demeaned: np.ndarray, raw: np.ndarray) -> bool:
    return float(demeaned @ demeaned) <= _FLAT_TOL * float(raw @ raw)


def within_corr(x, y, groups, covariate=None) -> float:
    """Pearson correlation of ``x`` and ``y`` after subtracting each group's mean from both.

    With ``covariate``: its group means are subtracted too, the demeaned ``x`` and the
    demeaned ``y`` are each regressed on it (one pooled slope, least squares without an
    intercept) and the two residuals are correlated. A covariate that is constant within
    every group has nothing to remove and is ignored.

    Rows where ``x``, ``y`` or the covariate is non-finite are dropped. Returns ``nan``
    when fewer than 3 rows remain, when either side is constant within every group, or
    when either side is an exact linear function of the covariate within groups (nothing
    is left to correlate, which is not the same as a correlation of 0).
    """
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    labels = np.asarray(groups)
    if a.ndim != 1 or a.shape != b.shape or labels.shape[0] != a.shape[0]:
        raise ValueError("x, y and groups must be 1-d and of the same length")
    keep = np.isfinite(a) & np.isfinite(b)
    c = None
    if covariate is not None:
        c = np.asarray(covariate, dtype=float)
        if c.shape != a.shape:
            raise ValueError("covariate must have one value per row")
        keep &= np.isfinite(c)
    a, b, labels = a[keep], b[keep], labels[keep]
    if a.size < 3:
        return float("nan")
    ad, bd = demean_by_group(a, labels), demean_by_group(b, labels)
    if _flat(ad, a) or _flat(bd, b):
        return float("nan")
    if c is not None:
        c = c[keep]
        cd = demean_by_group(c, labels)
        if not _flat(cd, c):
            ss = float(cd @ cd)
            ra = ad - (float(ad @ cd) / ss) * cd
            rb = bd - (float(bd @ cd) / ss) * cd
            if float(ra @ ra) <= _COLLINEAR_TOL * float(ad @ ad) or float(rb @ rb) <= _COLLINEAR_TOL * float(
                bd @ bd
            ):
                return float("nan")
            ad, bd = ra, rb
    return corr(ad, bd, "pearson")


# The cluster bootstrap gives every drawn copy of a dialogue its own group label, so a
# copy is demeaned exactly like the original. The statistic in a resample therefore
# depends on the data only through per-dialogue sums of squares and cross products of the
# demeaned series, weighted by how often each dialogue was drawn. The functions below
# compute those sums once; a resample is then one matrix product. Tests check this
# against `within_corr` on explicitly rebuilt resamples.
@dataclass(frozen=True)
class _PairStats:
    sums: np.ndarray  # [n_groups, 6]: xx, yy, xy, xw, yw, ww of the demeaned series
    tol_x: float
    tol_y: float
    tol_w: float
    n: int


def _pair_stats(
    x: np.ndarray, y: np.ndarray, gi: np.ndarray, n_groups: int, w: np.ndarray | None
) -> _PairStats:
    keep = np.isfinite(x) & np.isfinite(y)
    if w is not None:
        keep &= np.isfinite(w)
    count = np.bincount(gi[keep], minlength=n_groups).astype(float)
    count[count == 0] = 1.0

    def demean(v: np.ndarray) -> tuple[np.ndarray, float]:
        v = np.where(keep, v, 0.0)
        mean = np.bincount(gi, weights=v, minlength=n_groups) / count
        return np.where(keep, v - mean[gi], 0.0), _FLAT_TOL * float(v @ v)

    xd, tol_x = demean(x)
    yd, tol_y = demean(y)
    wd, tol_w = demean(w) if w is not None else (np.zeros_like(xd), 0.0)
    products = (xd * xd, yd * yd, xd * yd, xd * wd, yd * wd, wd * wd)
    sums = np.column_stack([np.bincount(gi, weights=p, minlength=n_groups) for p in products])
    return _PairStats(sums, tol_x, tol_y, tol_w, int(keep.sum()))


def _r_from_sums(ps: _PairStats, counts: np.ndarray, partial: bool) -> np.ndarray:
    """Within-group correlation for each row of ``counts`` (how often each group is drawn)."""
    if ps.n < 3:
        return np.full(counts.shape[0], np.nan)
    t = counts @ ps.sums
    xx, yy, xy = t[:, 0], t[:, 1], t[:, 2]
    ok = (xx > ps.tol_x) & (yy > ps.tol_y)
    if partial:
        xw, yw, ww = t[:, 3], t[:, 4], t[:, 5]
        has_w = ww > ps.tol_w
        inv = np.where(has_w, 1.0 / np.where(has_w, ww, 1.0), 0.0)
        exx, eyy, exy = xx - xw * xw * inv, yy - yw * yw * inv, xy - xw * yw * inv
        ok &= (exx > _COLLINEAR_TOL * xx) & (eyy > _COLLINEAR_TOL * yy)
        xx, yy, xy = exx, eyy, exy
    denom = np.sqrt(np.where(ok, xx * yy, 1.0))
    return np.where(ok, np.clip(xy / denom, -1.0, 1.0), np.nan)


def _boot_picks(n_groups: int, n_boot: int, seed: int) -> np.ndarray:
    """``[n_boot, n_groups]`` indices of the groups drawn (with replacement) in each resample."""
    return np.random.default_rng(seed).integers(0, n_groups, size=(n_boot, n_groups))


def _counts(picks: np.ndarray, n_groups: int) -> np.ndarray:
    counts = np.zeros((picks.shape[0], n_groups))
    np.add.at(counts, (np.repeat(np.arange(picks.shape[0]), picks.shape[1]), picks.ravel()), 1.0)
    return counts


def _ci(draws: np.ndarray, alpha: float) -> tuple[float, float]:
    """Percentile interval over the defined draws (``nan`` draws are left out)."""
    d = draws[~np.isnan(draws)]
    if d.size == 0:
        return float("nan"), float("nan")
    # interpolating towards an infinite draw (k_star at the ceiling) would give nan
    method = "inverted_cdf" if np.isinf(d).any() else "linear"
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2], method=method)
    return float(lo), float(hi)


def _two_sided_p(draws: np.ndarray, n_boot: int) -> float:
    d = draws[~np.isnan(draws)]
    if d.size == 0:
        return float("nan")
    p = 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
    return float(min(1.0, max(p, 1.0 / n_boot)))


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """``num / den`` where the denominator is positive, ``nan`` elsewhere."""
    ok = den > 0
    return np.where(ok, num / np.where(ok, den, 1.0), np.nan)


def _k_star(q: float, r1: float) -> float:
    # human_equivalent_raters returns 0 for a positive q with a non-finite r1; undefined is nan
    if not (math.isfinite(q) and math.isfinite(r1)):
        return float("nan")
    return human_equivalent_raters(float(q), float(r1))


@dataclass(frozen=True)
class _Frame:
    """The rows of one analysis subset as arrays."""

    raters: np.ndarray  # [n, n_raters]
    gi: np.ndarray  # dialogue index per row, 0..n_groups-1 in sorted id order
    n_groups: int
    w: np.ndarray  # length covariate

    def take(self, keep: np.ndarray) -> _Frame:
        return _Frame(self.raters[keep], self.gi[keep], self.n_groups, self.w[keep])


def _check_scores(rows: Sequence[RatedOutput], score) -> np.ndarray:
    s = np.asarray(score, dtype=float)
    if s.shape != (len(rows),):
        raise ValueError(f"expected one score per row ({len(rows)}), got shape {s.shape}")
    return s


def _frame(
    rows: Sequence[RatedOutput], target: str, systems: Iterable[str] | None
) -> tuple[_Frame, np.ndarray]:
    """Arrays for the rows of ``systems`` and the mask that selects them from ``rows``."""
    mask = subset_mask(rows, systems)
    sub = [r for r, m in zip(rows, mask, strict=True) if m]
    if not sub:
        raise ValueError(f"no rows for systems={systems!r}")
    raters = rater_matrix(sub, target)
    if raters.shape[1] < 2:
        raise ValueError("a leave-one-rater-out panel needs at least 2 raters")
    uniq, gi = np.unique(np.array([r.input_id for r in sub]), return_inverse=True)
    return _Frame(raters, gi.astype(np.intp), int(uniq.size), length_covariate(sub)), mask


def _loo_draws(
    frame: _Frame, score: np.ndarray, counts: np.ndarray, *, human: bool = True
) -> dict[str, np.ndarray]:
    """Every statistic of :func:`confirmatory` for each row of ``counts``.

    A row of ones is the sample itself. The length covariate is finite by construction,
    so the plain and the partial statistic use the same rows and share one set of sums.
    """
    raters, gi, n_groups, w = frame.raters, frame.gi, frame.n_groups, frame.w
    n_raters = raters.shape[1]
    series: dict[str, list[np.ndarray]] = {"plain": [], "partial": [], "human_plain": [], "human_partial": []}
    for i in range(n_raters):
        panel = np.delete(raters, i, axis=1).mean(axis=1)
        candidates = (("", score), ("human_", raters[:, i])) if human else (("", score),)
        for prefix, x in candidates:
            ps = _pair_stats(x, panel, gi, n_groups, w)
            series[f"{prefix}plain"].append(_r_from_sums(ps, counts, partial=False))
            series[f"{prefix}partial"].append(_r_from_sums(ps, counts, partial=True))
    out = {name: np.mean(vals, axis=0) for name, vals in series.items() if vals}
    full = _pair_stats(score, raters.mean(axis=1), gi, n_groups, w)
    out["full_plain"] = _r_from_sums(full, counts, partial=False)
    out["full_partial"] = _r_from_sums(full, counts, partial=True)
    if human:
        pairs = [
            _r_from_sums(_pair_stats(raters[:, a], raters[:, b], gi, n_groups, None), counts, partial=False)
            for a, b in combinations(range(n_raters), 2)
        ]
        out["r1"] = np.mean(pairs, axis=0)
        out["q"] = _ratio(out["plain"], out["human_plain"])
        out["q_partial"] = _ratio(out["partial"], out["human_partial"])
        out["k_star"] = np.array([_k_star(q, r1) for q, r1 in zip(out["q"], out["r1"], strict=True)])
        out["partial_minus_human"] = out["partial"] - out["human_partial"]
    return out


_POINT_KEYS = (
    "plain",
    "partial",
    "human_plain",
    "human_partial",
    "r1",
    "q",
    "k_star",
    "q_partial",
    "full_plain",
    "full_partial",
    "partial_minus_human",
)
_INTERVAL_KEYS = ("plain", "partial", "k_star", "partial_minus_human")


def _confirmatory(
    frame: _Frame, score: np.ndarray, target: str, n_boot: int, seed: int, alpha: float
) -> dict:
    finite = np.isfinite(score)
    used = frame.take(finite)
    s = score[finite]
    point = _loo_draws(used, s, np.ones((1, frame.n_groups)))
    out: dict = {
        "target": target,
        "n": int(finite.sum()),
        "n_dialogues": int(np.unique(used.gi).size),
        "n_nan": int((~finite).sum()),
    }
    out.update({k: float(point[k][0]) for k in _POINT_KEYS})
    if n_boot > 0:
        # dialogues are drawn from the whole subset (before rows with a non-finite score are
        # dropped), so two metrics with the same seed see the same resampled dialogues
        draws = _loo_draws(used, s, _counts(_boot_picks(frame.n_groups, n_boot, seed), frame.n_groups))
    else:
        draws = {k: np.full(0, np.nan) for k in _POINT_KEYS}
    for k in _INTERVAL_KEYS:
        out[f"{k}_lo"], out[f"{k}_hi"] = _ci(draws[k], alpha)
    out["p_value"] = _two_sided_p(draws["partial"], n_boot) if n_boot > 0 else float("nan")
    return out


def confirmatory(
    rows: Sequence[RatedOutput],
    score,
    target: str,
    *,
    systems: Iterable[str] | None = DSE_NEURAL9,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Agreement of one metric with the human raters on one target, within dialogue.

    Rows are restricted to ``systems`` (``None`` for all). With ``g`` the dialogue ids, ``w``
    = log(1 + word count of the output) and, for each held-out rater ``i``, the panel ``P_i``
    = mean of the other raters:

    * ``plain``: mean over ``i`` of ``within_corr(score, P_i, g)``.
    * ``partial``: the same with ``covariate=w``. This is the confirmatory statistic.
    * ``human_plain``, ``human_partial``: the same two with rater ``i``'s own scores in place
      of ``score`` (how well one more human predicts the panel).
    * ``r1``: mean over rater pairs of their within-dialogue correlation.
    * ``q = plain / human_plain``, ``k_star = human_equivalent_raters(q, r1)``,
      ``q_partial = partial / human_partial`` (``nan`` when the human value is not positive).
    * ``full_plain``, ``full_partial``: against the mean of all raters, the conventional
      number, for context only (it has no human benchmark on the same footing).
    * ``partial_minus_human = partial - human_partial``.
    * ``*_lo`` / ``*_hi`` for ``plain``, ``partial``, ``k_star``, ``partial_minus_human``:
      percentile intervals of a cluster bootstrap over dialogues in which every statistic
      is recomputed (each drawn copy of a dialogue is its own group). ``k_star_hi`` can be
      ``inf``: the resample put the grader at the ceiling a single rater's reliability allows.
    * ``p_value``: two-sided bootstrap p-value of ``partial`` against 0,
      ``2 * min(P(draw <= 0), P(draw >= 0))`` floored at ``1 / n_boot``.
    * ``n`` (rows used), ``n_dialogues``, ``n_nan`` (rows of the subset dropped because the
      score is non-finite), ``target``.

    Rows with a non-finite score are dropped for the human benchmarks as well, so grader
    and held-out rater are always compared on the same rows. ``n_boot=0`` skips the
    bootstrap (intervals and ``p_value`` are ``nan``).
    """
    rows = list(rows)
    s = _check_scores(rows, score)
    frame, mask = _frame(rows, target, systems)
    return _confirmatory(frame, s[mask], target, n_boot, seed, alpha)


# ------------------------------------------------------ pairwise accuracy, no circularity
def _credit(own_gap: np.ndarray, panel_sign: np.ndarray) -> np.ndarray:
    return np.where(own_gap == 0, 0.5, np.where(np.sign(own_gap) == panel_sign, 1.0, 0.0))


def _pair_credits(
    frame: _Frame, score: np.ndarray, min_gap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per dialogue and held-out rater: grader credit, held-out rater credit, number of pairs."""
    raters, gi, n_groups = frame.raters, frame.gi, frame.n_groups
    n_raters = raters.shape[1]
    grader = np.zeros((n_groups, n_raters))
    human = np.zeros((n_groups, n_raters))
    n_pairs = np.zeros((n_groups, n_raters))
    order = np.argsort(gi, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(gi[order])) + 1):
        if idx.size < 2:
            continue
        g = gi[idx[0]]
        upper = np.triu(np.ones((idx.size, idx.size), dtype=bool), k=1)
        own = score[idx][:, None] - score[idx][None, :]
        for i in range(n_raters):
            panel = np.delete(raters[idx], i, axis=1).mean(axis=1)
            gap = panel[:, None] - panel[None, :]
            pick = upper & (np.abs(gap) >= min_gap - _GAP_EPS) & (gap != 0)
            if not pick.any():
                continue
            sign = np.sign(gap[pick])
            held = raters[idx, i][:, None] - raters[idx, i][None, :]
            grader[g, i] = _credit(own[pick], sign).sum()
            human[g, i] = _credit(held[pick], sign).sum()
            n_pairs[g, i] = pick.sum()
    return grader, human, n_pairs


def _micro_then_rater_mean(credit: np.ndarray, n_pairs: np.ndarray) -> np.ndarray:
    """``[n_draws, n_raters]`` totals to one accuracy per draw (raters without pairs are left out)."""
    has = n_pairs > 0
    acc = np.where(has, credit / np.where(has, n_pairs, 1.0), 0.0)
    k = has.sum(axis=1)
    return np.where(k > 0, acc.sum(axis=1) / np.where(k > 0, k, 1), np.nan)


def loo_pairwise_accuracy(
    rows: Sequence[RatedOutput],
    score,
    target: str,
    *,
    systems: Iterable[str] | None = None,
    min_gap: float = 1.0,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """How often a metric orders two outputs for the same dialogue the way a rater panel does.

    For each held-out rater ``i``, the pairs are all same-dialogue pairs of rows (within
    ``systems``) whose gap on the mean of the OTHER raters is at least ``min_gap``. The
    metric gets 1 for ordering a pair like that panel, 0.5 for a tie in its own scores and
    0 otherwise; rater ``i`` is scored on the same pairs the same way. Accuracies are
    micro-averaged over pairs, then averaged over ``i``. Choosing the pairs with a panel
    that excludes the rater being scored keeps the human benchmark from being inflated.

    Returns ``acc``, ``human_acc``, ``n_pairs`` (mean over ``i``), ``acc_lo`` / ``acc_hi``
    and ``human_acc_lo`` / ``human_acc_hi`` (95 percent cluster bootstrap over dialogues),
    ``n``, ``n_dialogues``, ``n_nan``, ``min_gap``, ``target``. Rows with a non-finite score
    are dropped for metric and rater alike. Chance level is 0.5.
    """
    rows = list(rows)
    s = _check_scores(rows, score)
    frame, mask = _frame(rows, target, systems)
    return _loo_pairwise(frame, s[mask], target, min_gap, n_boot, seed)


def _loo_pairwise(
    frame: _Frame, score: np.ndarray, target: str, min_gap: float, n_boot: int, seed: int
) -> dict:
    finite = np.isfinite(score)
    used = frame.take(finite)
    grader, human, n_pairs = _pair_credits(used, score[finite], min_gap)
    ones = np.ones((1, frame.n_groups))
    totals = ones @ n_pairs
    out = {
        "target": target,
        "acc": float(_micro_then_rater_mean(ones @ grader, totals)[0]),
        "human_acc": float(_micro_then_rater_mean(ones @ human, totals)[0]),
        "n_pairs": float(totals.mean()),
        "min_gap": float(min_gap),
        "n": int(finite.sum()),
        "n_dialogues": int(np.unique(used.gi).size),
        "n_nan": int((~finite).sum()),
    }
    if n_boot > 0:
        counts = _counts(_boot_picks(frame.n_groups, n_boot, seed), frame.n_groups)
        drawn = counts @ n_pairs
        out["acc_lo"], out["acc_hi"] = _ci(_micro_then_rater_mean(counts @ grader, drawn), 0.05)
        out["human_acc_lo"], out["human_acc_hi"] = _ci(_micro_then_rater_mean(counts @ human, drawn), 0.05)
    else:
        out.update({k: float("nan") for k in ("acc_lo", "acc_hi", "human_acc_lo", "human_acc_hi")})
    return out


# ------------------------------------------------------------------ trivial baselines
def _surface_features(rows: Sequence[RatedOutput]) -> np.ndarray:
    """``[n_rows, len(SURFACE_FEATURES)]`` features of form that have no access to meaning."""
    feats = np.zeros((len(rows), len(SURFACE_FEATURES)))
    for k, r in enumerate(rows):
        out_words, src_words = len(r.output.split()), len(r.source.split())
        src_tokens, out_tokens = words(r.source), words(r.output)
        names = {tok for name in speakers(r.source) for tok in words(name)}
        n_tokens = len(out_tokens)
        feats[k] = (
            math.log1p(out_words),
            out_words / src_words if src_words else 0.0,
            copied_frac(r.source, r.output),
            sum(extractive_fragments(src_tokens, out_tokens)) / n_tokens if n_tokens else 0.0,
            sum(tok in names for tok in out_tokens) / n_tokens if n_tokens else 0.0,
            float(r.output.rstrip().rstrip("\"')]").endswith((".", "!", "?"))),
            float(len(split_sentences(r.output))),
        )
    return feats


def _system_lookup(rows: Sequence[RatedOutput], y: np.ndarray) -> np.ndarray:
    """Mean ``y`` of the row's system over all other dialogues (``nan`` if there are none)."""
    total: dict[str, list[float]] = {}
    cell: dict[tuple[str, str], list[float]] = {}
    for r, v in zip(rows, y, strict=True):
        for acc in (total.setdefault(r.system, [0.0, 0]), cell.setdefault((r.system, r.input_id), [0.0, 0])):
            acc[0] += float(v)
            acc[1] += 1
    out = np.full(len(rows), np.nan)
    for k, r in enumerate(rows):
        (t_sum, t_n), (c_sum, c_n) = total[r.system], cell[(r.system, r.input_id)]
        if t_n > c_n:
            out[k] = (t_sum - c_sum) / (t_n - c_n)
    return out


def _surface_oof(features: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold ridge predictions of ``y`` from the surface features, folds by dialogue."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = np.full(len(y), np.nan)
    n_splits = min(_SURFACE_FOLDS, int(np.unique(groups).size))
    if n_splits < 2:
        return out
    folds = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, test in folds.split(features, y, groups):
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=_RIDGE_ALPHAS))
        model.fit(features[train], y[train])
        out[test] = model.predict(features[test])
    return out


def _baselines(
    rows: Sequence[RatedOutput], target: str, seed: int, features: np.ndarray
) -> dict[str, np.ndarray]:
    y = human_target(rows, target)
    groups = np.array([r.input_id for r in rows])
    return {
        "base_words": features[:, SURFACE_FEATURES.index("log_words")].copy(),
        "base_copied5": features[:, SURFACE_FEATURES.index("copied5")].copy(),
        "base_system_lookup": _system_lookup(rows, y),
        "base_surface": _surface_oof(features, y, groups, seed),
    }


def baseline_scores(rows: Sequence[RatedOutput], target: str, *, seed: int = 0) -> dict[str, np.ndarray]:
    """The trivial baselines every validity table must include, aligned with ``rows``.

    * ``base_words``: log(1 + word count of the output).
    * ``base_copied5``: share of output tokens inside verbatim source runs of 5 or more.
    * ``base_system_lookup``: the mean human ``target`` of the same system over all OTHER
      dialogues. Knows nothing about the summary; ``nan`` for a system seen in one dialogue.
    * ``base_surface``: out-of-fold predictions (5 folds by dialogue, shuffled with ``seed``)
      of a ridge regression on standardized ``SURFACE_FEATURES``: log words, compression
      (output words / source words), ``copied5``, extractive coverage (share of output
      tokens in any run shared with the source), share of output tokens that are speaker
      names, an ends-with-terminal-punctuation flag and the number of sentences.

    The last two are fitted on the human ratings of ``rows`` (all of them, so pass every
    system), held out by dialogue. A grader that does not beat them has not shown that it
    reads the summary.
    """
    rows = list(rows)
    return _baselines(rows, target, seed, _surface_features(rows))


# ----------------------------------------------------------------------------- tables
def validity_table(
    rows: Sequence[RatedOutput],
    scores: dict[str, np.ndarray],
    *,
    targets: Sequence[str] = TARGETS,
    systems: Iterable[str] | None = DSE_NEURAL9,
    include_baselines: bool = True,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[dict]:
    """One row per (metric, target), targets in the given order, baselines after the metrics.

    Each row holds ``metric``, ``is_baseline``, everything from :func:`confirmatory` (on
    ``systems``, including ``p_value``), ``pair_acc`` / ``pair_human_acc`` / ``pair_n`` from
    :func:`loo_pairwise_accuracy` on the same ``systems``, and three descriptive columns
    computed on ALL rows: ``pooled_r`` (Pearson with the rater mean), ``system_r`` (Pearson
    between per-system means) and ``all_within`` (:func:`within_corr` over all systems).
    The descriptive columns are there to show how much larger the usual numbers are; they
    cannot tell a quality grader from a system recognizer and are not evidence of validity.
    ``p_holm`` adjusts ``p_value`` across the non-baseline metrics within each target
    (``nan`` on baseline rows and where ``p_value`` is undefined).
    """
    rows = list(rows)
    if systems is not None:
        # used once per target, so a one-shot iterable must not be exhausted by the first
        systems = (systems,) if isinstance(systems, str) else tuple(systems)
    columns = {name: _check_scores(rows, s) for name, s in scores.items()}
    clash = sorted(set(columns) & set(BASELINES))
    if clash and include_baselines:
        raise ValueError(f"metric names reserved for baselines: {clash}")
    features = _surface_features(rows) if include_baselines else None
    all_systems = np.array([r.system for r in rows])
    all_groups = np.array([r.input_id for r in rows])
    table: list[dict] = []
    for target in targets:
        frame, mask = _frame(rows, target, systems)
        y_all = human_target(rows, target)
        metrics = [(name, s, False) for name, s in columns.items()]
        if features is not None:
            metrics += [(name, s, True) for name, s in _baselines(rows, target, seed, features).items()]
        block = []
        for name, s, is_baseline in metrics:
            row = {"metric": name, "is_baseline": is_baseline}
            row.update(_confirmatory(frame, s[mask], target, n_boot, seed, 0.05))
            pair = _loo_pairwise(frame, s[mask], target, 1.0, 0, seed)
            row.update(pair_acc=pair["acc"], pair_human_acc=pair["human_acc"], pair_n=pair["n_pairs"])
            finite = np.isfinite(s)
            # corr drops nan but not inf, and one infinite score would turn the whole column into nan
            row["pooled_r"] = corr(s[finite], y_all[finite], "pearson")
            # system_level_corr would lose a whole system to one non-finite score
            row["system_r"] = system_level_corr(
                s[finite], y_all[finite], all_systems[finite], method="pearson", n_boot=0
            )["r"]
            row["all_within"] = within_corr(s, y_all, all_groups)
            row["p_holm"] = float("nan")
            block.append(row)
        # holm does not skip nan, so adjust only the defined p-values
        family = [r for r in block if not r["is_baseline"] and math.isfinite(r["p_value"])]
        for r, p in zip(family, holm([r["p_value"] for r in family]), strict=True):
            r["p_holm"] = p
        table.extend(block)
    return table


def compare_metrics(
    rows: Sequence[RatedOutput],
    scores: dict[str, np.ndarray],
    target: str,
    *,
    systems: Iterable[str] | None = DSE_NEURAL9,
    statistic: str = "partial",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired cluster bootstrap of ``statistic`` across metrics on the same drawn dialogues.

    ``statistic`` is one of ``plain``, ``partial``, ``full_plain``, ``full_partial`` (see
    :func:`confirmatory`). Returns

    * ``p_best``: for each metric, the share of resamples in which it is the highest (a tie
      is split; resamples where no metric is defined are left out),
    * ``diff``: for every pair ``(a, b)`` with ``a`` before ``b`` in the order of ``scores``,
      ``{"diff": a - b, "lo", "hi", "p_value"}`` from the paired resamples,
    * ``estimate`` (point value per metric), ``statistic``, ``target``, ``n``,
      ``n_dialogues``, ``n_nan``.

    Rows where ANY metric is non-finite are dropped for all metrics (``n_nan``), so every
    difference is between numbers computed on the same rows. Overlapping intervals of two
    metrics are not a test of their difference; the interval of the paired difference is.
    """
    if statistic not in _STATISTICS:
        raise ValueError(f"statistic must be one of {_STATISTICS}")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    rows = list(rows)
    names = list(scores)
    if not names:
        raise ValueError("no metrics to compare")
    frame, mask = _frame(rows, target, systems)
    matrix = np.column_stack([_check_scores(rows, scores[name])[mask] for name in names])
    finite = np.isfinite(matrix).all(axis=1)
    used = frame.take(finite)
    ones = np.ones((1, frame.n_groups))
    counts = _counts(_boot_picks(frame.n_groups, n_boot, seed), frame.n_groups)
    estimate, draws = {}, []
    for j, name in enumerate(names):
        s = matrix[finite, j]
        estimate[name] = float(_loo_draws(used, s, ones, human=False)[statistic][0])
        draws.append(_loo_draws(used, s, counts, human=False)[statistic])
    d = np.vstack(draws)
    defined = ~np.isnan(d).all(axis=0)
    filled = np.where(np.isnan(d), -np.inf, d)
    is_best = (filled == filled.max(axis=0)) & ~np.isnan(d)
    share = is_best[:, defined] / np.maximum(is_best[:, defined].sum(axis=0), 1)
    p_best = {name: float(share[j].mean()) if defined.any() else float("nan") for j, name in enumerate(names)}
    diff = {}
    for a, b in combinations(range(len(names)), 2):
        delta = d[a] - d[b]
        lo, hi = _ci(delta, 0.05)
        diff[(names[a], names[b])] = {
            "diff": estimate[names[a]] - estimate[names[b]],
            "lo": lo,
            "hi": hi,
            "p_value": _two_sided_p(delta, n_boot),
        }
    return {
        "p_best": p_best,
        "diff": diff,
        "estimate": estimate,
        "statistic": statistic,
        "target": target,
        "n": int(finite.sum()),
        "n_dialogues": int(np.unique(used.gi).size),
        "n_nan": int((~finite).sum()),
    }


def admission(table: list[dict], *, baseline: str = "base_surface") -> list[dict]:
    """Pre-declared rule for letting a grader into the scorecard.

    For each row of a :func:`validity_table` that is not a baseline:
    ``admitted = partial_lo > 0 and partial > (partial of the baseline row for the same
    target)``. The rule fails closed: a row whose ``partial`` or ``partial_lo`` is not
    finite, or whose target has no finite baseline value, is not admitted, and ``reason``
    says which condition failed. Returns ``{metric, target, partial, partial_lo,
    baseline_partial, admitted, reason}`` in table order.
    """
    base = {row["target"]: row["partial"] for row in table if row["metric"] == baseline}
    out = []
    for row in table:
        if row.get("is_baseline") or row["metric"] == baseline:
            continue
        partial, lo = row["partial"], row["partial_lo"]
        base_partial = base.get(row["target"], float("nan"))
        reasons = []
        if not (math.isfinite(partial) and math.isfinite(lo)):
            reasons.append("partial or its lower bound is undefined")
        elif not lo > 0:
            reasons.append(f"partial_lo {lo:.3f} is not above 0")
        if row["target"] not in base:
            reasons.append(f"no {baseline} row for this target")
        elif not math.isfinite(base_partial):
            reasons.append(f"{baseline} partial is undefined")
        elif math.isfinite(partial) and not partial > base_partial:
            reasons.append(f"partial {partial:.3f} does not beat {baseline} ({base_partial:.3f})")
        out.append(
            {
                "metric": row["metric"],
                "target": row["target"],
                "partial": partial,
                "partial_lo": lo,
                "baseline_partial": base_partial,
                "admitted": not reasons,
                "reason": "; ".join(reasons)
                if reasons
                else f"partial_lo above 0 and partial above {baseline}",
            }
        )
    return out


def bias_table(
    rows: Sequence[RatedOutput],
    scores: dict[str, np.ndarray],
    covariates: dict[str, np.ndarray],
    *,
    target: str = "content",
    systems: Iterable[str] | None = None,
) -> list[dict]:
    """Does a metric move with a nuisance covariate (length, copying) more than humans do?

    One row per (metric, covariate), on the rows of ``systems`` where metric and covariate
    are finite: ``raw_rho`` = Spearman(metric, covariate); ``partial_rho`` = partial rank
    correlation of metric and covariate with the human ``target`` held fixed (a value away
    from 0 means the metric responds to the covariate beyond what the human rating
    explains); ``human_rho`` = Spearman(human target, covariate) on the same rows; ``n``.
    Pooled over rows, not within dialogue: descriptive.
    """
    rows = list(rows)
    mask = subset_mask(rows, systems)
    y = human_target(rows, target)[mask]
    out = []
    for metric, s in scores.items():
        s = _check_scores(rows, s)[mask]
        for name, c in covariates.items():
            c = _check_scores(rows, c)[mask]
            keep = np.isfinite(s) & np.isfinite(c) & np.isfinite(y)
            n = int(keep.sum())
            out.append(
                {
                    "metric": metric,
                    "covariate": name,
                    "target": target,
                    "raw_rho": corr(s[keep], c[keep], "spearman"),
                    "partial_rho": partial_corr(s[keep], c[keep], y[keep]) if n >= 3 else float("nan"),
                    "human_rho": corr(y[keep], c[keep], "spearman"),
                    "n": n,
                }
            )
    return out


def _cell(value, floatfmt: str) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return format(float(value), floatfmt)
    return str(value).replace("|", "\\|").replace("\n", " ")


def as_markdown(rows: list[dict], columns: list[str | tuple[str, str]], floatfmt: str = ".3f") -> str:
    """A markdown table: header, separator, then one line per row.

    A column is a key or ``(key, header)``. Floats use ``floatfmt`` (``nan`` stays visible
    as ``nan``), integers and booleans are printed as they are, a missing key or ``None``
    gives an empty cell.
    """
    keys = [c if isinstance(c, str) else c[0] for c in columns]
    headers = [c if isinstance(c, str) else c[1] for c in columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(" --- " for _ in keys) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row.get(k), floatfmt) for k in keys) + " |")
    return "\n".join(lines)
