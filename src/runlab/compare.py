"""Compare stored runs on their per-item results: what changed, by how much, and where.

Two runs evaluated on the same items are compared *paired* on ``item_id``, which removes
item difficulty from the comparison. Everything here reads :class:`runlab.store.RunView`
objects and returns plain dicts and lists, so the CLI, the HTML report and a notebook all
consume the same tables.

* :func:`paired_table`: run versus run, one row per metric, bootstrap interval, sign-flip
  p-value, Holm adjustment across the metrics of the table.
* :func:`group_table`: several seeds per arm. Seeds scored on one shared test set are
  crossed with items, so the interval comes from ``runlab.stats.crossed_ci``.
* :func:`top_movers`: the items that moved the most, with the text of both runs.
* :func:`scoreboard`: one row per run, means with intervals and differences to a baseline.
* :func:`render_table`: a small text formatter for all of the above.

Convention: the first run (``a``) is the treatment and the second (``b``) the baseline, and
every difference is ``a - b``. A value that is missing, ``null`` or non-finite on either side
drops that item for that metric only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from numbers import Real
from typing import Any

import numpy as np
from scipy import stats as _st

from . import stats
from .store import RunView

__all__ = ["numeric_fields", "paired_table", "group_table", "top_movers", "scoreboard", "render_table"]

_NAN = float("nan")
_GROUP_STATS = (
    "mean_a", "mean_b", "diff", "lo", "hi", "se", "df", "p_value", "p_holm", "v_seed", "v_item", "v_resid", "mde",
)  # fmt: skip


# --------------------------------------------------------------------------- helpers
def _is_number(value: Any) -> bool:
    """A real number that is not a boolean (``True`` is an ``int`` in Python)."""
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_))


def _finite(value: Any) -> float | None:
    """``value`` as a float when it is a finite number, else ``None``."""
    if not _is_number(value):
        return None
    x = float(value)
    return x if math.isfinite(x) else None


def _by_id(view: RunView, table: str = "samples") -> dict[str, dict]:
    """Sample rows keyed by ``item_id`` (later rows win, as in ``RunView.samples_by_id``).

    Unlike the store method this skips rows that are not objects or have no ``item_id``
    (possible in a hand-edited file), so reading a run never raises here.
    """
    return {str(r["item_id"]): r for r in view.samples(table) if isinstance(r, dict) and "item_id" in r}


def _has_field(rows: Iterable[dict], field: str) -> bool:
    return any(field in row for row in rows)


def _paired_values(
    sa: dict[str, dict], sb: dict[str, dict], metric: str, ids: Sequence[str] | None = None
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Ids and aligned values of ``metric`` for items where both sides are finite numbers."""
    if ids is None:
        ids = [i for i in sa if i in sb]
    keep: list[str] = []
    av: list[float] = []
    bv: list[float] = []
    for i in ids:
        x, y = _finite(sa[i].get(metric)), _finite(sb[i].get(metric))
        if x is None or y is None:
            continue
        keep.append(i)
        av.append(x)
        bv.append(y)
    return keep, np.array(av, dtype=float), np.array(bv, dtype=float)


def _holm(p_values: Sequence[float]) -> list[float]:
    """``runlab.stats.holm`` over the finite p-values; undefined p-values stay nan.

    A metric with no usable pairs has no test, so it must not count toward the family size.
    """
    out = [_NAN] * len(p_values)
    idx = [i for i, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    for i, adjusted in zip(idx, stats.holm([p_values[i] for i in idx]), strict=True):
        out[i] = adjusted
    return out


def _t_pvalue(mean: float, se: float, df: float) -> float:
    """Two-sided t-test of ``mean`` against 0 given its standard error and degrees of freedom."""
    if not (math.isfinite(mean) and math.isfinite(se) and math.isfinite(df) and df > 0):
        return _NAN
    if se <= 0:  # every difference identical: the test is degenerate
        return 1.0 if mean == 0 else 0.0
    return float(2.0 * _st.t.sf(abs(mean / se), df))


def _select_metrics(metrics: Sequence[str] | None, tables: Sequence[dict[str, dict]]) -> tuple[list[str], list[str]]:
    """Metrics to report and requested metrics that some run lacks.

    With ``metrics=None`` the numeric fields common to every run, in the order of the first.
    """
    rows = [list(t.values()) for t in tables]
    if metrics is None:
        rest = [set(numeric_fields(r)) for r in rows[1:]]
        return [m for m in numeric_fields(rows[0]) if all(m in s for s in rest)], []
    wanted: list[str] = []
    missing: list[str] = []
    for metric in dict.fromkeys(metrics):
        (wanted if all(_has_field(r, metric) for r in rows) else missing).append(metric)
    return wanted, missing


# ---------------------------------------------------------------------------- tables
def numeric_fields(rows: list[dict]) -> list[str]:
    """Names of the numeric fields of sample rows, in order of first appearance.

    A field counts as numeric when at least 90 percent of its values are ``int`` or ``float``
    (not ``bool``); ``nan`` is a float, so a metric with failed cells still qualifies.
    ``item_id`` is excluded. ``null`` is read as "no value here", not as a non-numeric value.
    """
    present: dict[str, int] = {}
    numeric: dict[str, int] = {}
    for row in rows:
        for key, value in row.items():
            if key == "item_id":
                continue
            present.setdefault(key, 0)
            if value is None:
                continue
            present[key] += 1
            if _is_number(value):
                numeric[key] = numeric.get(key, 0) + 1
    return [k for k, n in present.items() if n > 0 and 10 * numeric.get(k, 0) >= 9 * n]


def paired_table(
    a: RunView,
    b: RunView,
    metrics: Sequence[str] | None = None,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    table: str = "samples",
) -> dict:
    """Paired comparison of run ``a`` (treatment) against run ``b`` (baseline), one row per metric.

    Items are joined on ``item_id``; ``n_joined``, ``only_in_a`` and ``only_in_b`` are item
    counts. Each row is ``runlab.stats.paired_diff`` on the joined items where both values
    are finite: ``metric, n, mean_a, mean_b, diff, lo, hi, p_value, p_holm, d_z, wins, ties,
    losses`` with ``diff = a - b``. ``p_holm`` is the Holm adjustment across the rows of this
    table, so adding metrics to a comparison costs power, as it should.

    ``metrics=None`` compares every numeric field the two runs share. Requested metrics that
    one of the runs does not have are listed under ``missing`` instead of getting a row.
    The interval and the p-value treat items as the only source of variation: for a training
    comparison with several seeds use :func:`group_table`.
    """
    sa, sb = _by_id(a, table), _by_id(b, table)
    joined = [i for i in sa if i in sb]
    wanted, missing = _select_metrics(metrics, [sa, sb])
    rows: list[dict] = []
    for metric in wanted:
        _, av, bv = _paired_values(sa, sb, metric, joined)
        res = stats.paired_diff(av, bv, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "metric": metric,
                "n": int(res["n"]),
                "mean_a": res.get("mean_treatment", _NAN),
                "mean_b": res.get("mean_baseline", _NAN),
                "diff": res.get("diff", _NAN),
                "lo": res.get("lo", _NAN),
                "hi": res.get("hi", _NAN),
                "p_value": res.get("p_value", _NAN),
                "p_holm": _NAN,
                "d_z": res.get("d_z", _NAN),
                "wins": int(res.get("wins", 0)),
                "ties": int(res.get("ties", 0)),
                "losses": int(res.get("losses", 0)),
            }
        )
    for row, adjusted in zip(rows, _holm([r["p_value"] for r in rows]), strict=True):
        row["p_holm"] = adjusted
    return {
        "a": a.id,
        "b": b.id,
        "n_joined": len(joined),
        "only_in_a": len(sa) - len(joined),
        "only_in_b": len(sb) - len(joined),
        "missing": missing,
        "rows": rows,
    }


def _tag_sort_key(value: str) -> tuple[int, float, str]:
    try:
        return (0, float(value), value)
    except ValueError:
        return (1, 0.0, value)


def _arm_by_tag(runs: Sequence[RunView], pair_on: str, arm: str) -> dict[str, RunView]:
    out: dict[str, RunView] = {}
    for run in runs:
        if pair_on not in run.tags:
            raise ValueError(f"run {run.id!r} (arm {arm}) has no tag {pair_on!r}, so it cannot be paired")
        key = str(run.tags[pair_on])
        if key in out:
            raise ValueError(
                f"arm {arm} has two runs with {pair_on}={key} ({out[key].id!r} and {run.id!r}); "
                "pairing needs one run per value"
            )
        out[key] = run
    return out


def group_table(
    runs_a: list[RunView], runs_b: list[RunView], metrics: Sequence[str] | None = None, *, pair_on: str = "seed"
) -> dict:
    """Compare two arms that each have several runs (seeds), on one shared test set.

    Runs are paired by ``tags[pair_on]`` (compared as strings, so ``0`` and ``"0"`` match);
    both arms must have the same set of values, otherwise ``ValueError``. For each metric
    the matrix ``D[seed, item]`` of paired differences (``a - b``) is built over the items
    common to every run and summarised with ``runlab.stats.crossed_ci``: ``diff, lo, hi, se,
    df, v_seed, v_item, v_resid``, plus ``seed_means`` (per-seed mean differences, in the
    order of the top-level ``seeds``; descriptive only), ``mde`` (``mde_from_se(se, df)``),
    ``p_value`` (two-sided t-test of the mean against 0 with that ``se`` and ``df``) and
    ``p_holm`` across the metrics of the table.

    Why this and nothing else: seeds scored on one test set are crossed with items. A
    bootstrap over items alone ignores seed variance, and a "positive in every seed" rule
    passes pure noise about one time in eight with three seeds, so neither is offered.
    With one run per arm the interval reduces to the paired t-interval over items and the
    result says ``n_seeds == 1``: it then describes those two runs, not the two training
    procedures.

    A metric with fewer than 2 items that are finite in every run gets a row of nan. The
    ``v_*`` components show whether more seeds or more items would tighten the interval.
    """
    arm_a, arm_b = _arm_by_tag(runs_a, pair_on, "a"), _arm_by_tag(runs_b, pair_on, "b")
    if not arm_a or not arm_b:
        raise ValueError("group_table needs at least one run in each arm")
    if set(arm_a) != set(arm_b):
        only_a = sorted(set(arm_a) - set(arm_b), key=_tag_sort_key)
        only_b = sorted(set(arm_b) - set(arm_a), key=_tag_sort_key)
        raise ValueError(
            f"cannot pair runs on tag {pair_on!r}: the arms have different values "
            f"(only in a: {only_a}, only in b: {only_b})"
        )
    keys = sorted(arm_a, key=_tag_sort_key)
    tables_a = [_by_id(arm_a[k]) for k in keys]
    tables_b = [_by_id(arm_b[k]) for k in keys]
    others = tables_a[1:] + tables_b
    common = [i for i in tables_a[0] if all(i in t for t in others)]
    wanted, missing = _select_metrics(metrics, tables_a + tables_b)

    rows: list[dict] = []
    for metric in wanted:
        va = np.full((len(keys), len(common)), _NAN)
        vb = np.full((len(keys), len(common)), _NAN)
        for s, (ta, tb) in enumerate(zip(tables_a, tables_b, strict=True)):
            for j, item in enumerate(common):
                x, y = _finite(ta[item].get(metric)), _finite(tb[item].get(metric))
                if x is not None and y is not None:
                    va[s, j], vb[s, j] = x, y
        ok = np.isfinite(va).all(axis=0)
        n_items = int(ok.sum())
        row: dict[str, Any] = {"metric": metric, "n_seeds": len(keys), "n_items": n_items}
        row.update(dict.fromkeys(_GROUP_STATS, _NAN), seed_means=[_NAN] * len(keys))
        if n_items >= 2:
            va, vb = va[:, ok], vb[:, ok]
            ci = stats.crossed_ci(va - vb)
            row.update(
                mean_a=float(va.mean()),
                mean_b=float(vb.mean()),
                diff=ci["mean"],
                lo=ci["lo"],
                hi=ci["hi"],
                se=ci["se"],
                df=ci["df"],
                p_value=_t_pvalue(ci["mean"], ci["se"], ci["df"]),
                v_seed=ci["v_seed"],
                v_item=ci["v_item"],
                v_resid=ci["v_resid"],
                seed_means=ci["seed_means"],
                mde=stats.mde_from_se(ci["se"], ci["df"]),
            )
        rows.append(row)
    for row, adjusted in zip(rows, _holm([r["p_value"] for r in rows]), strict=True):
        row["p_holm"] = adjusted
    return {
        "a": [arm_a[k].id for k in keys],
        "b": [arm_b[k].id for k in keys],
        "pair_on": pair_on,
        "seeds": [arm_a[k].tags[pair_on] for k in keys],
        "n_seeds": len(keys),
        "n_items": len(common),
        "missing": missing,
        "rows": rows,
    }


def top_movers(
    a: RunView,
    b: RunView,
    metric: str,
    k: int = 10,
    *,
    text_fields: Sequence[str] = ("source", "output", "reference"),
) -> dict:
    """The items whose ``metric`` moved the most between ``b`` (baseline) and ``a``.

    Returns ``{"improved": [...], "regressed": [...]}``: up to ``k`` items with the largest
    positive ``a - b`` (largest first) and up to ``k`` with the most negative (most negative
    first). Each entry is ``{item_id, delta, a, b, fields}`` where ``a`` and ``b`` are the
    metric values and ``fields[name] = {"a": ..., "b": ...}`` holds the text fields of both
    runs, so a researcher can read why the number moved. Items that did not move appear in
    neither list; ties keep the item order of run ``a``.
    """
    sa, sb = _by_id(a), _by_id(b)
    ids, av, bv = _paired_values(sa, sb, metric)
    delta = av - bv

    def entry(j: int) -> dict:
        item = ids[j]
        fields = {
            name: {"a": sa[item].get(name), "b": sb[item].get(name)}
            for name in text_fields
            if name in sa[item] or name in sb[item]
        }
        return {"item_id": item, "delta": float(delta[j]), "a": float(av[j]), "b": float(bv[j]), "fields": fields}

    k = max(int(k), 0)
    up = [int(j) for j in np.argsort(-delta, kind="stable") if delta[j] > 0][:k]
    down = [int(j) for j in np.argsort(delta, kind="stable") if delta[j] < 0][:k]
    return {"improved": [entry(j) for j in up], "regressed": [entry(j) for j in down]}


def scoreboard(
    runs: list[RunView],
    metrics: list[str],
    *,
    baseline: RunView | None = None,
    n_boot: int = 5000,
    seed: int = 0,
) -> list[dict]:
    """One row per run: ``run_id, name, tags, n`` and ``metrics[name]`` for each metric.

    ``n`` is the number of sample rows of the run. ``metrics[name]`` holds ``n`` (finite
    values of that metric), ``mean, lo, hi`` (``runlab.stats.bootstrap_ci`` over the run's
    own items) and, when ``baseline`` is given, ``diff, diff_lo, diff_hi, p_value, n_paired``
    from ``runlab.stats.paired_diff`` on the items the run shares with the baseline. The
    baseline's own row therefore shows a difference of exactly 0.

    The intervals describe item sampling for that one run. They are not corrected for the
    number of runs or metrics on the board, and the difference of two rows is not their
    paired difference: read ``diff`` for that.
    """
    base = _by_id(baseline) if baseline is not None else None
    board: list[dict] = []
    for run in runs:
        samples = _by_id(run)
        cells: dict[str, dict] = {}
        for metric in metrics:
            values = [x for row in samples.values() if (x := _finite(row.get(metric))) is not None]
            ci = stats.bootstrap_ci(np.array(values, dtype=float), n_boot=n_boot, seed=seed)
            cell: dict[str, Any] = {"n": int(ci["n"]), "mean": ci["estimate"], "lo": ci["lo"], "hi": ci["hi"]}
            if base is not None:
                _, av, bv = _paired_values(samples, base, metric)
                res = stats.paired_diff(av, bv, n_boot=n_boot, seed=seed)
                cell.update(
                    diff=res.get("diff", _NAN),
                    diff_lo=res.get("lo", _NAN),
                    diff_hi=res.get("hi", _NAN),
                    p_value=res.get("p_value", _NAN),
                    n_paired=int(res["n"]),
                )
            cells[metric] = cell
        board.append({"run_id": run.id, "name": run.name, "tags": dict(run.tags), "n": len(samples), "metrics": cells})
    return board


# ------------------------------------------------------------------------- rendering
def _lookup(row: dict, key: str) -> Any:
    """``row[key]``, or a dotted path into nested dicts (``"metrics.rouge_l.mean"``)."""
    if key in row:
        return row[key]
    value: Any = row
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _cell(value: Any, floatfmt: str) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (float, np.floating)):
        return format(float(value), floatfmt)
    if isinstance(value, dict):
        return ", ".join(f"{k}={_cell(v, floatfmt)}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(_cell(v, floatfmt) for v in value)
    return " ".join(str(value).split())


def render_table(
    rows: list[dict],
    columns: list[str | tuple[str, str]],
    *,
    fmt: str = "markdown",
    floatfmt: str = ".3f",
) -> str:
    """Format rows of dicts as an aligned text table (``fmt`` is ``"markdown"`` or ``"plain"``).

    A column is a key or ``(key, header)``; a key may be a dotted path into nested dicts.
    Floats use ``floatfmt``, ``None`` and absent keys render empty, lists and dicts render
    inline, and line breaks inside a cell collapse to one space. Columns whose values are
    all numbers are right-aligned. No trailing newline.
    """
    if fmt not in ("markdown", "plain"):
        raise ValueError("fmt must be 'markdown' or 'plain'")
    cols = [(c, c) if isinstance(c, str) else (c[0], c[1]) for c in columns]
    values = [[_lookup(row, key) for key, _ in cols] for row in rows]
    cells = [[_cell(v, floatfmt) for v in line] for line in values]
    headers = [str(header) for _, header in cols]
    if fmt == "markdown":
        cells = [[c.replace("|", "\\|") for c in line] for line in cells]
        headers = [h.replace("|", "\\|") for h in headers]
    right = []
    for j in range(len(cols)):
        present = [line[j] for line in values if line[j] is not None]
        right.append(bool(present) and all(_is_number(v) for v in present))
    floor = 3 if fmt == "markdown" else 1
    widths = [max([floor, len(headers[j]), *(len(line[j]) for line in cells)]) for j in range(len(cols))]

    def pad(parts: list[str]) -> list[str]:
        return [p.rjust(w) if r else p.ljust(w) for p, w, r in zip(parts, widths, right, strict=True)]

    if fmt == "markdown":
        rule = ["-" * (w - 1) + ":" if r else "-" * w for w, r in zip(widths, right, strict=True)]
        lines = [pad(headers), rule, *(pad(line) for line in cells)]
        return "\n".join("| " + " | ".join(parts) + " |" for parts in lines)
    lines = [pad(headers), ["-" * w for w in widths], *(pad(line) for line in cells)]
    return "\n".join("  ".join(parts).rstrip() for parts in lines)
