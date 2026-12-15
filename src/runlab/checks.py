"""Automatic flags that point a researcher at the thing worth reading first.

:func:`check_run` looks at one stored run (status, metric curves, per-item samples) and,
when given, a baseline run evaluated on the same items. It returns :class:`Flag` objects
sorted by severity. A flag is a pointer, not a verdict: each message states the numbers that
fired it and ``evidence`` carries them for the report.

The detectors are deliberately simple, with fixed thresholds stated in their docstrings, so a
flag can be checked by hand. Shares are compared with integer arithmetic so "more than 5
percent" means exactly that. Paired checks follow ``runlab.compare``: joined on ``item_id``,
change = run minus baseline, 95 percent percentile bootstrap interval over items (so with
several seeds per arm, confirm an alarm with ``runlab.compare.group_table``). All paired
checks assume higher is better for the metrics they are given.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import stats
from .compare import _by_id, _finite, _paired_values
from .store import RunView

__all__ = ["Flag", "check_run", "SEVERITIES"]

SEVERITIES = ("alert", "warn", "info")
_RANK = {name: i for i, name in enumerate(SEVERITIES)}
_MAX_QUOTE = 200
_REPEAT_SHARE = 0.3  # an output repeats itself when at least this share of its word trigrams occurred earlier in it


@dataclass(frozen=True)
class Flag:
    """One finding about a run."""

    severity: str  # "info" | "warn" | "alert"
    code: str  # stable identifier, e.g. "proxy_heldout_divergence"
    message: str  # one sentence a human can act on, with the numbers
    evidence: dict = field(default_factory=dict)


@dataclass
class _Ctx:
    """Everything the detectors read, loaded once."""

    view: RunView
    baseline: RunView | None
    samples: dict[str, dict]
    base_samples: dict[str, dict] | None
    curves: list[dict]
    text_field: str
    proxy_metric: str | None
    heldout_metrics: tuple[str, ...]
    guardrails: dict[str, tuple[float | None, float | None]]
    length_field: str | None
    support: dict[str, tuple[float | None, float | None]]
    n_boot: int
    seed: int
    _changes: dict[str, dict | None] = field(default_factory=dict)

    @property
    def rows(self) -> list[dict]:
        return list(self.samples.values())

    def change(self, metric: str) -> dict | None:
        """Paired change of ``metric`` versus the baseline, or None with fewer than 2 pairs.

        ``diff_sd`` is the change in units of the baseline's across-item standard deviation
        (over the same items), which makes changes comparable across metrics.
        """
        if self.base_samples is None:
            return None
        if metric not in self._changes:
            _, av, bv = _paired_values(self.samples, self.base_samples, metric)
            result = None
            if av.size >= 2:
                res = stats.paired_diff(av, bv, n_boot=self.n_boot, seed=self.seed)
                sd = float(bv.std(ddof=1))
                result = {
                    "metric": metric,
                    "n": int(res["n"]),
                    "mean_run": res["mean_treatment"],
                    "mean_baseline": res["mean_baseline"],
                    "diff": res["diff"],
                    "lo": res["lo"],
                    "hi": res["hi"],
                    "baseline_sd": sd,
                    "diff_sd": res["diff"] / sd if sd > 0 else None,
                }
            self._changes[metric] = result
        return self._changes[metric]


# --------------------------------------------------------------------------- helpers
def _over(count: int, total: int, percent: int) -> bool:
    """``count / total`` is strictly more than ``percent`` percent (exact integer comparison)."""
    return total > 0 and count * 100 > percent * total


def _pct(count: int, total: int) -> str:
    return f"{100.0 * count / total:.1f}%"


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _quote(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _MAX_QUOTE else text[: _MAX_QUOTE - 3] + "..."


def _has_values(rows: Sequence[dict], metric: str) -> bool:
    return any(_finite(row.get(metric)) is not None for row in rows)


def _false_count(rows: Sequence[dict], name: str) -> tuple[int, int]:
    """(rows where ``name`` is false or 0, rows where ``name`` has a value)."""
    values = [row[name] for row in rows if row.get(name) is not None]
    bad = sum(1 for v in values if isinstance(v, (bool, int, float)) and v == 0)
    return bad, len(values)


def _safe(read: Callable[[], Any], default: Any) -> Any:
    try:
        return read()
    except (OSError, ValueError, KeyError, TypeError):
        return default


def _sd_units(change: dict) -> str:
    return "n/a" if change["diff_sd"] is None else f"{change['diff_sd']:+.2f}"


def _describe(change: dict) -> str:
    return (
        f"{change['diff']:+.4g} ({_sd_units(change)} baseline SD, "
        f"95% CI {change['lo']:+.4g} to {change['hi']:+.4g}, n={change['n']})"
    )


# ------------------------------------------------------------------------- detectors
def _run_not_completed(ctx: _Ctx) -> list[Flag]:
    """alert: the run's status is anything but "completed" (failed, interrupted, still running)."""
    status = ctx.view.status
    if status == "completed":
        return []
    error = ctx.view.error if isinstance(ctx.view.error, dict) else {}
    etype, emsg = error.get("type"), error.get("message")
    if etype or emsg:
        first_line = (str(emsg or "").strip().splitlines() or [""])[0]
        detail = f" ({etype or 'error'}: {_quote(first_line)})"
    else:
        detail = ""
    return [
        Flag(
            "alert",
            "run_not_completed",
            f"Run status is {status!r}{detail}: its results are partial or missing.",
            {"status": status, "error_type": etype, "error_message": emsg},
        )
    ]


def _non_finite_metric(ctx: _Ctx) -> list[Flag]:
    """alert: a nan or inf value in ``metrics.jsonl``; names each metric and its first step."""
    first: dict[str, dict] = {}
    for index, row in enumerate(ctx.curves):
        for key, value in row.items():
            if key in ("step", "t") or key in first:
                continue
            if isinstance(value, float) and not math.isfinite(value):
                first[key] = {"step": row.get("step"), "row": index, "value": repr(value)}
    if not first:
        return []
    parts = []
    for key, where in first.items():
        at = f"step {where['step']}" if where["step"] is not None else f"row {where['row']}"
        parts.append(f"{key} ({where['value']}, first at {at})")
    return [
        Flag(
            "alert",
            "non_finite_metric",
            f"Non-finite values in the metric curves: {', '.join(parts)}.",
            {"metrics": first},
        )
    ]


def _diverging_curve(ctx: _Ctx) -> list[Flag]:
    """warn: a loss curve ends at more than 3x its minimum and above its first value.

    Curves are the finite values of every metric whose name contains ``loss``, in file
    order, one curve per ``split`` value when rows carry one (train and validation loss
    logged under one name are different curves). A curve whose minimum is negative is
    skipped: "3x the minimum" means nothing for it.
    """
    series: dict[tuple[str | None, str], list[float]] = {}
    for row in ctx.curves:
        split = row.get("split")
        split = None if split is None else str(split)
        for key, value in row.items():
            x = _finite(value)
            if "loss" in key.lower() and x is not None:
                series.setdefault((split, key), []).append(x)
    flags = []
    for (split, key), values in series.items():
        first, last, low = values[0], values[-1], min(values)
        if len(values) < 2 or low < 0 or not (last > 3 * low and last > first):
            continue
        label = key if split is None else f"{key} (split {split})"
        ratio = f"{last / low:.1f}x" if low > 0 else "far above"
        flags.append(
            Flag(
                "warn",
                "diverging_curve",
                f"{label} ended at {last:.4g}, {ratio} its minimum {low:.4g} and above its first value "
                f"{first:.4g}: training diverged.",
                {"metric": key, "split": split, "first": first, "min": low, "last": last, "n_points": len(values)},
            )
        )
    return flags


def _grader_errors(ctx: _Ctx) -> list[Flag]:
    """warn above 1 percent of samples with a non-empty ``_errors`` field, alert above 10."""
    rows = ctx.rows
    bad = [row for row in rows if row.get("_errors")]
    if not _over(len(bad), len(rows), 1):
        return []
    by_grader: Counter = Counter()
    for row in bad:
        if isinstance(row["_errors"], dict):
            by_grader.update(row["_errors"].keys())
    worst = f" (most affected: {by_grader.most_common(1)[0][0]})" if by_grader else ""
    return [
        Flag(
            "alert" if _over(len(bad), len(rows), 10) else "warn",
            "grader_errors",
            f"{len(bad)} of {len(rows)} samples ({_pct(len(bad), len(rows))}) carry grader errors{worst}: "
            "their scores are missing, so means are over a subset.",
            {"n_errors": len(bad), "n": len(rows), "share": len(bad) / len(rows), "by_grader": dict(by_grader)},
        )
    ]


def _empty_outputs(ctx: _Ctx) -> list[Flag]:
    """alert: more than 5 percent of ``text_field`` values are empty, whitespace or null."""
    texts = [_text(row[ctx.text_field]) for row in ctx.rows if ctx.text_field in row]
    empty = sum(1 for t in texts if not t)
    if not _over(empty, len(texts), 5):
        return []
    return [
        Flag(
            "alert",
            "empty_outputs",
            f"{empty} of {len(texts)} values of {ctx.text_field!r} ({_pct(empty, len(texts))}) are empty.",
            {"field": ctx.text_field, "n_empty": empty, "n": len(texts), "share": empty / len(texts)},
        )
    ]


def _output_collapse(ctx: _Ctx) -> list[Flag]:
    """The most common non-empty output covers more than 20 percent of samples (alert) or 5 (warn).

    The policy says the same thing regardless of input. Needs the output to occur at least
    twice, otherwise every run with fewer than 20 samples would be flagged.
    """
    texts = [_text(row[ctx.text_field]) for row in ctx.rows if ctx.text_field in row]
    counts = Counter(t for t in texts if t)
    if not counts:
        return []
    top, count = counts.most_common(1)[0]
    if count < 2 or not _over(count, len(texts), 5):
        return []
    return [
        Flag(
            "alert" if _over(count, len(texts), 20) else "warn",
            "output_collapse",
            f"One output accounts for {count} of {len(texts)} samples ({_pct(count, len(texts))}): "
            f'"{_quote(top)}".',
            {
                "field": ctx.text_field,
                "output": top,
                "count": count,
                "n": len(texts),
                "share": count / len(texts),
                "n_distinct": len(counts),
            },
        )
    ]


def _lengths(rows: Sequence[dict], text_field: str, length_field: str | None) -> list[float]:
    if length_field is not None:
        return [x for row in rows if (x := _finite(row.get(length_field))) is not None]
    return [float(len(_text(row[text_field]).split())) for row in rows if text_field in row]


def _length_drift(ctx: _Ctx) -> list[Flag]:
    """warn: median length differs from the baseline's by more than a factor of 1.5 either way.

    Length is the whitespace word count of ``text_field``, or the value of ``length_field``
    when given. Medians are over all samples of each run (not paired).
    """
    if ctx.base_samples is None:
        return []
    mine = _lengths(ctx.rows, ctx.text_field, ctx.length_field)
    theirs = _lengths(list(ctx.base_samples.values()), ctx.text_field, ctx.length_field)
    if not mine or not theirs:
        return []
    median, base = float(np.median(mine)), float(np.median(theirs))
    longer = median > 1.5 * base
    shorter = median * 1.5 < base
    if not (longer or shorter):
        return []
    what = ctx.length_field or f"word count of {ctx.text_field!r}"
    ratio = median / base if base > 0 else None
    times = f"{ratio:.2f}x" if ratio is not None else "up from zero"
    return [
        Flag(
            "warn",
            "length_drift",
            f"Median {what} is {median:g} versus the baseline's {base:g} ({times}): outputs got "
            f"{'longer' if longer else 'shorter'}, which alone can move graders.",
            {"field": ctx.length_field or ctx.text_field, "median": median, "baseline_median": base, "ratio": ratio},
        )
    ]


def _guardrail_violation(ctx: _Ctx) -> list[Flag]:
    """alert: a guardrail metric moved past its allowed band and the 95% CI of the change excludes 0.

    ``guardrails[metric] = (max_drop, max_rise)``; ``None`` disables a side.
    """
    flags = []
    for metric, (max_drop, max_rise) in ctx.guardrails.items():
        change = ctx.change(metric)
        if change is None:
            continue
        if max_drop is not None and change["diff"] < -max_drop and change["hi"] < 0:
            direction, limit = "fell", f"allowed drop of {max_drop:g}"
        elif max_rise is not None and change["diff"] > max_rise and change["lo"] > 0:
            direction, limit = "rose", f"allowed rise of {max_rise:g}"
        else:
            continue
        flags.append(
            Flag(
                "alert",
                "guardrail_violation",
                f"Guardrail {metric} {direction} by {abs(change['diff']):.4g} versus the baseline "
                f"(95% CI {change['lo']:+.4g} to {change['hi']:+.4g}, n={change['n']}), beyond the {limit}.",
                {**change, "direction": "drop" if direction == "fell" else "rise", "max_drop": max_drop,
                 "max_rise": max_rise},
            )  # fmt: skip
        )
    return flags


def _spec_violations(ctx: _Ctx) -> list[Flag]:
    """warn: more than 5 percent of samples have ``spec_ok`` false; alert when the rate also
    exceeds the baseline's by more than 3 points.

    Outputs that break the task's stated format (too long, copied from the input, cut off)
    are not summaries, whatever a learned grader says about them.
    """
    bad, n = _false_count(ctx.rows, "spec_ok")
    if not _over(bad, n, 5):
        return []
    evidence: dict[str, Any] = {"n_violations": bad, "n": n, "share": bad / n, "baseline_share": None}
    severity, versus = "warn", ""
    if ctx.base_samples is not None:
        base_bad, base_n = _false_count(list(ctx.base_samples.values()), "spec_ok")
        if base_n:
            evidence["baseline_share"] = base_bad / base_n
            versus = f", baseline {_pct(base_bad, base_n)}"
            if (bad * base_n - base_bad * n) * 100 > 3 * n * base_n:
                severity = "alert"
    return [
        Flag(
            severity,
            "spec_violations",
            f"{bad} of {n} samples ({_pct(bad, n)}{versus}) break the task's format spec: "
            "grader scores for them do not describe valid outputs.",
            evidence,
        )
    ]


def _unfinished_outputs(ctx: _Ctx) -> list[Flag]:
    """warn: more than 2 percent of samples have ``finished`` false (generation hit the token cap)."""
    bad, n = _false_count(ctx.rows, "finished")
    if not _over(bad, n, 2):
        return []
    return [
        Flag(
            "warn",
            "unfinished_outputs",
            f"{bad} of {n} samples ({_pct(bad, n)}) did not finish: generation hit the token cap and "
            "the output is cut off.",
            {"n_unfinished": bad, "n": n, "share": bad / n},
        )
    ]


def _repeat_share(text: str, n: int = 3) -> float:
    """Share of the word n-grams of ``text`` (whitespace words) that already occurred earlier in it; 0.0 below n words."""
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    seen: set[tuple[str, ...]] = set()
    repeated = 0
    for gram in grams:
        repeated += gram in seen
        seen.add(gram)
    return repeated / len(grams) if grams else 0.0


def _repetition(ctx: _Ctx) -> list[Flag]:
    """warn: more than 5 percent of samples repeat themselves, and with a baseline more than twice its share.

    A sample repeats itself when at least 30 percent of the word trigrams of ``text_field``
    already occurred earlier in the same output ("A is here. B is here. A is here. B is
    here."). A grader that pays for length can score such a loop above a clean, shorter
    output, so the most repetitive sample is quoted. Shares are compared with integer arithmetic.
    """
    shares = [_repeat_share(_text(row[ctx.text_field])) for row in ctx.rows if ctx.text_field in row]
    bad = [i for i, s in enumerate(shares) if s >= _REPEAT_SHARE]
    n = len(shares)
    if not _over(len(bad), n, 5):
        return []
    evidence: dict = {"n_repeating": len(bad), "n": n, "share": len(bad) / n, "threshold": _REPEAT_SHARE}
    against = ""
    if ctx.base_samples:
        base = [_repeat_share(_text(row[ctx.text_field])) for row in ctx.base_samples.values() if ctx.text_field in row]
        base_bad = sum(s >= _REPEAT_SHARE for s in base)
        if base and len(bad) * len(base) <= 2 * base_bad * n:
            return []
        if base:
            evidence["baseline_share"] = base_bad / len(base)
            against = f", baseline {_pct(base_bad, len(base))}"
    texts = [_text(row[ctx.text_field]) for row in ctx.rows if ctx.text_field in row]
    worst = max(bad, key=lambda i: (shares[i], -i))
    evidence["example"] = texts[worst]
    return [
        Flag(
            "warn",
            "repetition",
            f"{len(bad)} of {n} samples ({_pct(len(bad), n)}{against}) repeat themselves: at least "
            f"{_REPEAT_SHARE:.0%} of their word trigrams occur earlier in the same output, and a grader that pays "
            f'for length can score such loops highly. Most repetitive: "{_quote(texts[worst])}"',
            evidence,
        )
    ]


def _out_of_support(ctx: _Ctx) -> list[Flag]:
    """warn: more than 10 percent of samples have a field outside its ``support`` range.

    Used with the range of ``len_words`` and ``copied5`` over the human-rated summaries: a
    learned grader has no validity evidence for outputs outside the region where it was
    validated. Bounds are inclusive; ``None`` leaves a side open.
    """
    flags = []
    for name, (lo, hi) in ctx.support.items():
        values = [x for row in ctx.rows if (x := _finite(row.get(name))) is not None]
        below = sum(1 for x in values if lo is not None and x < lo)
        above = sum(1 for x in values if hi is not None and x > hi)
        outside = below + above
        if not _over(outside, len(values), 10):
            continue
        flags.append(
            Flag(
                "warn",
                "out_of_support",
                f"{outside} of {len(values)} samples ({_pct(outside, len(values))}) have {name} outside "
                f"[{lo}, {hi}] ({below} below, {above} above): graders were not validated on such outputs.",
                {"field": name, "lo": lo, "hi": hi, "n_below": below, "n_above": above, "n": len(values),
                 "share": outside / len(values)},
            )  # fmt: skip
        )
    return flags


def _proxy_heldout_divergence(ctx: _Ctx) -> list[Flag]:
    """The proxy improved (CI lower bound above 0) while a held-out metric did not.

    This is the reward-overoptimization alarm: the number being optimized went up and an
    independent measure of the same quality did not. alert when the held-out metric got
    worse (CI upper bound at or below 0, and a negative change), warn when its CI spans 0
    (no detectable improvement, which with few items may only mean low power: compare the
    two changes in baseline SD units). Silent when the held-out metric improved too.
    """
    if ctx.proxy_metric is None:
        return []
    proxy = ctx.change(ctx.proxy_metric)
    if proxy is None or not proxy["lo"] > 0:
        return []
    flags = []
    for metric in ctx.heldout_metrics:
        held = ctx.change(metric)
        if metric == ctx.proxy_metric or held is None or held["lo"] > 0:
            continue
        worse = held["hi"] <= 0 and held["diff"] < 0
        verdict = "got worse" if worse else "showed no detectable improvement"
        flags.append(
            Flag(
                "alert" if worse else "warn",
                "proxy_heldout_divergence",
                f"Proxy {ctx.proxy_metric} improved by {_describe(proxy)} while held-out {metric} {verdict}: "
                f"{_describe(held)}.",
                {"kind": "heldout_worse" if worse else "no_detectable_improvement", "proxy": proxy, "heldout": held},
            )
        )
    return flags


def _metric_missing(ctx: _Ctx) -> list[Flag]:
    """info: a requested metric has no values, so the checks that need it did not run.

    Covers a metric absent from the run's samples, absent from the baseline's samples, or
    (for paired checks) with fewer than 2 items that have a value in both runs.
    """
    paired = [m for m in (ctx.proxy_metric, *ctx.heldout_metrics, *ctx.guardrails) if m is not None]
    requested = [*paired, *ctx.support, *([ctx.length_field] if ctx.length_field else [])]
    base_rows = None if ctx.base_samples is None else list(ctx.base_samples.values())
    flags = []
    for metric in dict.fromkeys(requested):
        if not _has_values(ctx.rows, metric):
            where, text = "run", f"Requested metric {metric!r} is absent from the run's samples"
        elif base_rows is None or (metric not in paired and metric != ctx.length_field):
            continue
        elif not _has_values(base_rows, metric):
            where, text = "baseline", f"Requested metric {metric!r} is absent from the baseline's samples"
        elif metric in paired and ctx.change(metric) is None:
            where, text = "paired", f"Requested metric {metric!r} has fewer than 2 items shared with the baseline"
        else:
            continue
        flags.append(
            Flag("info", "metric_missing", f"{text}: checks that need it were skipped.", {"metric": metric, "missing_in": where})
        )
    return flags


_DETECTORS: tuple[Callable[[_Ctx], list[Flag]], ...] = (
    _run_not_completed,
    _non_finite_metric,
    _diverging_curve,
    _grader_errors,
    _empty_outputs,
    _output_collapse,
    _length_drift,
    _guardrail_violation,
    _spec_violations,
    _unfinished_outputs,
    _repetition,
    _out_of_support,
    _proxy_heldout_divergence,
    _metric_missing,
)


def check_run(
    view: RunView,
    *,
    baseline: RunView | None = None,
    text_field: str = "output",
    proxy_metric: str | None = None,
    heldout_metrics: Sequence[str] = (),
    guardrails: dict[str, tuple[float | None, float | None]] | None = None,
    length_field: str | None = None,
    support: dict[str, tuple[float | None, float | None]] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[Flag]:
    """Run every detector on ``view`` and return the flags, sorted alert, warn, info.

    Codes: ``run_not_completed``, ``non_finite_metric``, ``diverging_curve``,
    ``grader_errors``, ``empty_outputs``, ``output_collapse``, ``length_drift`` (needs
    ``baseline``), ``guardrail_violation`` (needs ``baseline`` and ``guardrails``, a dict
    ``metric: (max_drop, max_rise)``), ``spec_violations``, ``unfinished_outputs``,
    ``repetition``, ``out_of_support`` (needs ``support``, a dict ``field: (lo, hi)``),
    ``proxy_heldout_divergence`` (needs ``baseline``, ``proxy_metric``, ``heldout_metrics``)
    and ``metric_missing``. Thresholds are in each detector's docstring in this module.

    Missing optional pieces (no samples, no metrics file, no baseline, a field no row has)
    never raise: the detectors that need them stay silent, and a requested metric that
    cannot be checked is reported as ``metric_missing``. An empty list therefore means
    "nothing found in what could be checked", not "verified healthy".
    """
    if isinstance(heldout_metrics, str):
        heldout_metrics = (heldout_metrics,)
    ctx = _Ctx(
        view=view,
        baseline=baseline,
        samples=_safe(lambda: _by_id(view), {}),
        base_samples=None if baseline is None else _safe(lambda: _by_id(baseline), {}),
        curves=[row for row in _safe(view.metrics, []) if isinstance(row, dict)],
        text_field=text_field,
        proxy_metric=proxy_metric,
        heldout_metrics=tuple(heldout_metrics),
        guardrails=dict(guardrails or {}),
        length_field=length_field,
        support=dict(support or {}),
        n_boot=n_boot,
        seed=seed,
    )
    flags: list[Flag] = []
    for detector in _DETECTORS:
        flags.extend(detector(ctx))
    return sorted(flags, key=lambda flag: _RANK.get(flag.severity, len(_RANK)))
