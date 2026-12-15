"""One self-contained HTML report for a finished sweep: what changed, whether it is real, what to read.

:func:`build_report` reads the completed runs of a group from a :class:`runlab.store.RunStore`,
splits them into arms by a tag, and lays out, in order: provenance, automatic flags
(``runlab.checks``), arm-versus-baseline statistics (``runlab.compare.group_table``), a forest
plot of the primary metric, training curves, the items that moved the most, a run list, and
the equivalent command line.

The page is one HTML string with inline CSS and hand-written inline SVG: no JavaScript and no
external resources, so it can be mailed, archived, or opened offline years later. Every piece
of text that comes from a run is HTML-escaped. Missing optional pieces (no curves, a metric
some runs lack, an arm with a missing seed) produce a visible note instead of an exception.
The clock is never read here: pass ``generated_at`` to stamp the page, so that the same store
always gives the same bytes.

Colors follow the validated categorical palette (fixed slot order, light and dark steps chosen
separately); identity is never color alone, every chart has a legend or direct labels and the
numbers are also in tables.
"""

from __future__ import annotations

import html
import math
import os
import shlex
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .checks import check_run
from .compare import _finite, _tag_sort_key, group_table, top_movers
from .store import RunStore, RunView

__all__ = ["build_report", "write_report"]

# Categorical slots in fixed order (light, dark); a 9th arm folds to gray rather than a new hue.
_SLOTS_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_SLOTS_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
_SEVERITY_ORDER = {"alert": 0, "warn": 1, "info": 2}


def _slot_css(slots: Sequence[str]) -> str:
    return " ".join(f"--arm-{i}: {c};" for i, c in enumerate(slots)) + " --arm-other: #8a8a8a;"


_CSS = f"""
.rl {{ color-scheme: light; --surface: #ffffff; --surface-2: #f6f6f6; --text: #191919; --text-2: #666666;
  --rule: #e2e2e2; --grid: #ececec; --up: #006c10; --down: #b42324; {_slot_css(_SLOTS_LIGHT)} }}
@media (prefers-color-scheme: dark) {{
  .rl {{ color-scheme: dark; --surface: #191919; --surface-2: #232323; --text: #efefef; --text-2: #9c9c9c;
    --rule: #383838; --grid: #2c2c2c; --up: #4cc760; --down: #f07a7a; {_slot_css(_SLOTS_DARK)} }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; }}
.rl {{ background: var(--surface); color: var(--text); min-height: 100vh;
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
.rl main {{ max-width: 1120px; margin: 0 auto; padding: 24px 20px 48px; }}
.rl h1 {{ font-size: 22px; margin: 0 0 4px; overflow-wrap: anywhere; }}
.rl h2 {{ font-size: 17px; margin: 32px 0 8px; padding-top: 12px; border-top: 1px solid var(--rule); }}
.rl h3 {{ font-size: 14px; margin: 16px 0 6px; overflow-wrap: anywhere; }}
.rl .prov, .rl .note, .rl .muted {{ color: var(--text-2); }}
.rl .prov {{ margin: 0; overflow-wrap: anywhere; }}
.rl .note {{ margin: 6px 0; font-style: italic; }}
.rl .scroll {{ overflow-x: auto; max-width: 100%; }}
.rl table {{ border-collapse: collapse; font-variant-numeric: tabular-nums; }}
.rl th, .rl td {{ padding: 4px 10px; border-bottom: 1px solid var(--rule); text-align: left;
  vertical-align: top; white-space: nowrap; }}
.rl th {{ color: var(--text-2); font-weight: 600; }}
.rl td.num, .rl th.num {{ text-align: right; }}
.rl td.wrap {{ white-space: normal; overflow-wrap: anywhere; min-width: 120px; max-width: 300px; }}
.rl tr.grp th {{ color: var(--text); background: var(--surface-2); }}
.rl .up {{ color: var(--up); font-weight: 600; }}
.rl .down {{ color: var(--down); font-weight: 600; }}
.rl .sev {{ display: inline-block; min-width: 44px; font-weight: 700; text-transform: uppercase; font-size: 11px; }}
.rl .sev-alert {{ color: var(--down); }}
.rl ul.flags {{ padding-left: 18px; }}
.rl ul.flags li {{ margin: 4px 0; overflow-wrap: anywhere; }}
.rl .legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 6px 0 10px; }}
.rl .key {{ display: inline-flex; align-items: center; gap: 6px; }}
.rl .sw {{ display: inline-block; width: 14px; height: 3px; border-radius: 2px; }}
.rl .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 12px 20px; }}
.rl svg {{ display: block; max-width: 100%; height: auto; overflow: visible; }}
.rl svg text {{ fill: var(--text-2); font-size: 11px; }}
.rl svg text.lab {{ fill: var(--text); font-size: 12px; }}
.rl svg .ax {{ stroke: var(--rule); stroke-width: 1; }}
.rl svg .gl {{ stroke: var(--grid); stroke-width: 1; }}
.rl svg .zero {{ stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 3 3; }}
.rl .mover {{ border: 1px solid var(--rule); border-radius: 6px; padding: 8px 10px; margin: 8px 0; }}
.rl .mover .hd {{ display: flex; flex-wrap: wrap; gap: 4px 16px; overflow-wrap: anywhere; }}
.rl .pair {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; margin-top: 6px; }}
.rl .pair div {{ background: var(--surface-2); border-radius: 4px; padding: 6px 8px; }}
.rl .txt {{ white-space: pre-wrap; overflow-wrap: anywhere; margin: 2px 0 0; font: inherit; }}
.rl details {{ margin-top: 6px; }}
.rl details pre {{ white-space: pre-wrap; overflow-wrap: anywhere; font: 12px/1.4 ui-monospace, Menlo, Consolas, monospace;
  background: var(--surface-2); padding: 6px 8px; border-radius: 4px; margin: 4px 0 0; }}
.rl code.cmd {{ display: block; white-space: pre-wrap; overflow-wrap: anywhere; background: var(--surface-2);
  padding: 8px 10px; border-radius: 4px; font: 12px/1.4 ui-monospace, Menlo, Consolas, monospace; }}
"""


# --------------------------------------------------------------------------- helpers
def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _num(value: Any) -> str:
    x = _finite(value)
    if x is None:
        return "n/a"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.2f}"
    return f"{x:.3f}"


def _p(value: Any) -> str:
    x = _finite(value)
    if x is None:
        return "n/a"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _dur(seconds: Any) -> str:
    x = _finite(seconds)
    if x is None:
        return ""
    if x < 60:
        return f"{x:.1f}s"
    if x < 3600:
        return f"{x / 60:.1f}m"
    return f"{x / 3600:.2f}h"


def _short(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "..."


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round tick values covering ``[lo, hi]`` (about ``n`` of them)."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return []
    if hi <= lo:
        pad = abs(lo) * 0.1 or 1.0
        lo, hi = lo - pad, hi + pad
    raw = (hi - lo) / max(n - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks = []
    t = start
    while t <= hi + step * 1e-9:
        ticks.append(round(t, 12))
        t += step
    if ticks[-1] < hi:
        ticks.append(round(t, 12))
    return ticks


def _tick_label(t: float, step: float) -> str:
    decimals = max(0, -math.floor(math.log10(step)) + (1 if step / 10 ** math.floor(math.log10(step)) == 2.5 else 0))
    return f"{t:.{min(decimals, 6)}f}"


def _arm_color(index: int) -> str:
    return f"var(--arm-{index})" if index < len(_SLOTS_LIGHT) else "var(--arm-other)"


def _section(sid: str, title: str, body: str) -> str:
    return f'<section id="{sid}"><h2>{_e(title)}</h2>\n{body}\n</section>'


def _note(text: str) -> str:
    return f'<p class="note">{_e(text)}</p>'


def _table(headers: Sequence[tuple[str, bool]], rows: Sequence[str]) -> str:
    head = "".join(f'<th class="num">{_e(h)}</th>' if num else f"<th>{_e(h)}</th>" for h, num in headers)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _td(value: str, num: bool = False, cls: str = "") -> str:
    classes = " ".join(c for c in (("num" if num else ""), cls) if c)
    return f'<td class="{classes}">{value}</td>' if classes else f"<td>{value}</td>"


# --------------------------------------------------------------------------- sections
def _flags_section(arms, order, baseline, pair_on, proxy_metric, heldout_metrics, guardrails) -> str:
    base_by = {str(r.tags.get(pair_on)): r for r in arms[baseline]}
    items: list[tuple[int, str, str]] = []
    notes: list[str] = []
    for arm in order:
        if arm == baseline:
            continue
        runs = arms[arm]
        grouped: dict[tuple[str, str], list[tuple[RunView, Any]]] = {}
        for run in runs:
            base = base_by.get(str(run.tags.get(pair_on)))
            if base is None:
                notes.append(f"{arm}: run {run.id} has no baseline run with {pair_on}={run.tags.get(pair_on)}, "
                             "so paired checks were skipped for it.")
            flags = check_run(run, baseline=base, proxy_metric=proxy_metric, heldout_metrics=heldout_metrics,
                              guardrails=guardrails)
            for flag in flags:
                grouped.setdefault((flag.severity, flag.code), []).append((run, flag))
        for (severity, code), hits in grouped.items():
            run_ids = sorted({r.id for r, _ in hits})
            count = f"{len(run_ids)} of {len(runs)} {pair_on}s"
            example = hits[0][1].message
            text = (f'<span class="sev sev-{_e(severity)}">{_e(severity)}</span> <b>{_e(arm)}</b>: '
                    f"<code>{_e(code)}</code> in {_e(count)}. {_e(example)}"
                    f' <span class="muted">(runs: {_e(", ".join(run_ids))})</span>')
            items.append((_SEVERITY_ORDER.get(severity, 3), arm, f"<li>{text}</li>"))
    items.sort(key=lambda t: (t[0], order.index(t[1])))
    body = "".join(_note(n) for n in notes)
    if not items:
        return body + "<p>No flags: the automatic checks found nothing in what could be checked.</p>"
    return body + '<ul class="flags">' + "".join(i for _, _, i in items) + "</ul>"


def _paired_arms(arms, arm, baseline, pair_on) -> tuple[list[RunView], list[RunView], str | None]:
    """Runs of ``arm`` and the baseline restricted to shared ``pair_on`` values, and a note if any were dropped."""
    a = {str(r.tags.get(pair_on)): r for r in arms[arm] if pair_on in r.tags}
    b = {str(r.tags.get(pair_on)): r for r in arms[baseline] if pair_on in r.tags}
    shared = sorted(set(a) & set(b), key=_tag_sort_key)
    note = None
    only_a = sorted(set(a) - set(b), key=_tag_sort_key)
    only_b = sorted(set(b) - set(a), key=_tag_sort_key)
    if only_a or only_b:
        parts = []
        if only_b:
            parts.append(f"{arm} is missing {pair_on} {', '.join(only_b)}")
        if only_a:
            parts.append(f"baseline is missing {pair_on} {', '.join(only_a)}")
        note = f"{'; '.join(parts)}; compared on {pair_on} {', '.join(shared) or '(none)'} only."
    return [a[k] for k in shared], [b[k] for k in shared], note


def _verdict(row: dict) -> str:
    lo, hi = _finite(row.get("lo")), _finite(row.get("hi"))
    if lo is not None and lo > 0:
        return '<span class="up">up</span>'
    if hi is not None and hi < 0:
        return '<span class="down">down</span>'
    return '<span class="muted">no clear change</span>'


def _compare_all(arms, order, baseline, metrics, pair_on) -> tuple[dict[str, dict], list[str]]:
    tables: dict[str, dict] = {}
    notes: list[str] = []
    for arm in order:
        if arm == baseline:
            continue
        ra, rb, note = _paired_arms(arms, arm, baseline, pair_on)
        if note:
            notes.append(note)
        if not ra:
            notes.append(f"{arm}: no run shares a {pair_on} with the baseline, so it cannot be compared.")
            continue
        try:
            tables[arm] = group_table(ra, rb, None if metrics is None else list(metrics), pair_on=pair_on)
        except ValueError as exc:
            notes.append(f"{arm}: comparison failed: {exc}")
            continue
        if tables[arm]["missing"]:
            notes.append(f"{arm}: metric(s) {', '.join(tables[arm]['missing'])} absent from these runs.")
    return tables, notes


def _arms_section(tables, order, baseline, notes) -> str:
    headers = [("metric", False), ("change", False), ("diff", True), ("95% interval", True), ("p (Holm)", True),
               ("mean arm", True), ("mean base", True), ("per-seed diff", True), ("MDE", True),
               ("seeds", True), ("items", True)]
    rows: list[str] = []
    for arm in order:
        if arm not in tables:
            continue
        t = tables[arm]
        rows.append(f'<tr class="grp"><th colspan="{len(headers)}">{_e(arm)} versus {_e(baseline)}</th></tr>')
        for row in t["rows"]:
            seeds = ", ".join(_num(x) for x in row["seed_means"])
            rows.append(
                "<tr>" + _td(_e(row["metric"])) + _td(_verdict(row)) + _td(_num(row["diff"]), True)
                + _td(f"[{_num(row['lo'])}, {_num(row['hi'])}]", True) + _td(_p(row["p_holm"]), True)
                + _td(_num(row["mean_a"]), True) + _td(_num(row["mean_b"]), True) + _td(_e(seeds), True)
                + _td(_num(row["mde"]), True) + _td(str(row["n_seeds"]), True) + _td(str(row["n_items"]), True)
                + "</tr>"
            )
            if row["n_items"] < 2:
                notes.append(f"{arm}: {row['metric']} has fewer than 2 items scored in every run; no interval.")
    body = "".join(_note(n) for n in notes)
    if not rows:
        return body + _note("No arm could be compared with the baseline.")
    caption = ('<p class="muted">Difference is arm minus baseline over seeds crossed with items '
               "(runlab.compare.group_table). \"up\" / \"down\" means the 95% interval excludes 0; "
               "p is Holm-adjusted across the metrics of each arm. MDE is the smallest true change "
               "detectable with 80% power at this noise level.</p>")
    return caption + body + _table(headers, rows)


def _forest_svg(tables, order, baseline, primary, colors) -> str:
    rows = []
    for arm in order:
        if arm not in tables:
            continue
        row = next((r for r in tables[arm]["rows"] if r["metric"] == primary), None)
        if row is None:
            continue
        d, lo, hi = _finite(row["diff"]), _finite(row["lo"]), _finite(row["hi"])
        if d is None or lo is None or hi is None:
            continue
        rows.append((arm, d, lo, hi))
    if not rows:
        return _note(f"No arm has an interval for {primary}, so there is no forest plot.")
    vmin = min(0.0, *(r[2] for r in rows))
    vmax = max(0.0, *(r[3] for r in rows))
    ticks = _nice_ticks(vmin, vmax, 6)
    step = ticks[1] - ticks[0] if len(ticks) > 1 else 1.0
    lo_ax, hi_ax = ticks[0], ticks[-1]
    width, left, right, top, row_h = 760, 170, 150, 14, 32
    plot_w = width - left - right
    height = top + row_h * len(rows) + 44

    def x(v: float) -> float:
        return left + (v - lo_ax) / (hi_ax - lo_ax) * plot_w

    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" '
             f'aria-label="Forest plot of the change in {_e(primary)} versus {_e(baseline)}">']
    axis_y = top + row_h * len(rows) + 4
    for t in ticks:
        parts.append(f'<line class="gl" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 4}" y2="{axis_y}"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{axis_y + 16}" text-anchor="middle">{_tick_label(t, step)}</text>')
    parts.append(f'<line class="ax" x1="{left}" x2="{left + plot_w}" y1="{axis_y}" y2="{axis_y}"/>')
    parts.append(f'<line class="zero" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top - 4}" y2="{axis_y}"/>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{axis_y + 30}" text-anchor="middle">'
                 f"change in {_e(primary)} (arm minus {_e(baseline)})</text>")
    for i, (arm, d, lo, hi) in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        color = colors[arm]
        tip = f"{arm}: {_num(d)} [{_num(lo)}, {_num(hi)}]"
        parts.append(f"<g><title>{_e(tip)}</title>")
        parts.append(f'<rect x="{left}" y="{cy - row_h / 2:.1f}" width="{plot_w}" height="{row_h}" fill="transparent"/>')
        parts.append(f'<text class="lab" x="{left - 10}" y="{cy + 4:.1f}" text-anchor="end">{_e(_short(arm, 24))}</text>')
        parts.append(f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="{color}" '
                     'stroke-width="2" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{x(d):.1f}" cy="{cy:.1f}" r="5" fill="{color}" stroke="var(--surface)" '
                     'stroke-width="2"/>')
        parts.append(f'<text x="{left + plot_w + 10}" y="{cy + 4:.1f}">{_e(tip.split(": ", 1)[1])}</text></g>')
    parts.append("</svg>")
    return f'<div class="scroll">{"".join(parts)}</div>'


def _curves_section(runs, arm_of, order, colors, curves) -> str:
    if not curves:
        return _note("No curves were requested.")
    series: dict[str, list[tuple[RunView, list[tuple[float, float]]]]] = {name: [] for name in curves}
    for run in runs:
        try:
            points = run.metrics()
        except (OSError, ValueError):
            points = []
        for name in curves:
            xy = []
            for i, row in enumerate(points):
                if not isinstance(row, dict):
                    continue
                yv = _finite(row.get(name))
                if yv is None:
                    continue
                xv = _finite(row.get("step"))
                xy.append((float(i) if xv is None else xv, yv))
            if xy:
                series[name].append((run, xy))
    found = [n for n in curves if series[n]]
    notes = [_note(f"Curve {n!r} was not found in any metrics.jsonl.") for n in curves if not series[n]]
    if not found:
        return "".join(notes)
    present_arms = [a for a in order if any(arm_of[r.id] == a for n in found for r, _ in series[n])]
    legend = '<div class="legend">' + "".join(
        f'<span class="key"><span class="sw" style="background:{colors[a]}"></span>{_e(a)}</span>'
        for a in present_arms
    ) + "</div>"
    panels = []
    for name in found:
        panels.append(f"<div><h3>{_e(name)}</h3>{_panel_svg(name, series[name], arm_of, colors)}</div>")
    return "".join(notes) + legend + '<div class="grid">' + "".join(panels) + "</div>"


def _panel_svg(name, lines, arm_of, colors) -> str:
    width, height, left, right, top, bottom = 340, 210, 48, 12, 8, 34
    pw, ph = width - left - right, height - top - bottom
    xs = [p[0] for _, xy in lines for p in xy]
    ys = [p[1] for _, xy in lines for p in xy]
    xt = _nice_ticks(min(xs), max(xs), 5)
    yt = _nice_ticks(min(ys), max(ys), 5)
    xstep = xt[1] - xt[0] if len(xt) > 1 else 1.0
    ystep = yt[1] - yt[0] if len(yt) > 1 else 1.0

    def sx(v: float) -> float:
        return left + (v - xt[0]) / (xt[-1] - xt[0]) * pw

    def sy(v: float) -> float:
        return top + ph - (v - yt[0]) / (yt[-1] - yt[0]) * ph

    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" aria-label="{_e(name)} by step">']
    for t in yt:
        parts.append(f'<line class="gl" x1="{left}" x2="{left + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>')
        parts.append(f'<text x="{left - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{_tick_label(t, ystep)}</text>')
    for t in xt:
        parts.append(f'<text x="{sx(t):.1f}" y="{top + ph + 16}" text-anchor="middle">{_tick_label(t, xstep)}</text>')
    parts.append(f'<line class="ax" x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}"/>')
    parts.append(f'<text x="{left + pw / 2:.1f}" y="{height - 2}" text-anchor="middle">step</text>')
    for run, xy in lines:
        pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in sorted(xy))
        tip = f"{run.id} ({arm_of[run.id]}): last {_num(sorted(xy)[-1][1])}"
        color = colors[arm_of[run.id]]
        if len(xy) == 1:
            (a, b), = xy
            parts.append(f'<circle cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="4" fill="{color}"><title>{_e(tip)}</title></circle>')
        else:
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
                         f'stroke-linejoin="round" stroke-linecap="round"><title>{_e(tip)}</title></polyline>')
    parts.append("</svg>")
    return "".join(parts)


def _text_of(fields: dict, name: str, side: str) -> str | None:
    value = fields.get(name, {}).get(side)
    return None if value is None else str(value)


def _movers_section(arms, order, baseline, pair_on, metric, k) -> str:
    out: list[str] = []
    for arm in order:
        if arm == baseline:
            continue
        ra, rb, _ = _paired_arms(arms, arm, baseline, pair_on)
        out.append(f"<h3>{_e(arm)} versus {_e(baseline)}</h3>")
        if not ra:
            out.append(_note(f"{arm}: no {pair_on} shared with the baseline."))
            continue
        a, b = ra[0], rb[0]
        moved = top_movers(a, b, metric, k)
        out.append(f'<p class="muted">{_e(pair_on)} {_e(a.tags.get(pair_on))}: {_e(a.id)} against {_e(b.id)}, '
                   f"by {_e(metric)}.</p>")
        if not moved["improved"] and not moved["regressed"]:
            out.append(_note(f"No item moved on {metric} (or the metric is absent)."))
            continue
        for label, entries in (("Most improved", moved["improved"]), ("Most regressed", moved["regressed"])):
            if not entries:
                out.append(_note(f"{label}: none."))
                continue
            out.append(f"<h3>{label}</h3>")
            for entry in entries:
                fields = entry["fields"]
                cls = "up" if entry["delta"] > 0 else "down"
                src = _text_of(fields, "source", "a") or _text_of(fields, "source", "b")
                block = [f'<div class="mover"><div class="hd"><b>item {_e(entry["item_id"])}</b>'
                         f'<span class="{cls}">change {entry["delta"]:+.3f}</span>'
                         f"<span>{_e(arm)} {_num(entry['a'])}</span><span>{_e(baseline)} {_num(entry['b'])}</span>"
                         "</div>"]
                if src is not None:
                    block.append(f"<details><summary>source</summary><pre>{_e(src)}</pre></details>")
                block.append('<div class="pair">')
                for side, who, val in (("a", arm, entry["a"]), ("b", baseline, entry["b"])):
                    text = _text_of(fields, "output", side)
                    shown = _e(text) if text is not None else '<span class="note">no output text</span>'
                    block.append(f'<div><span class="muted">{_e(who)} ({_num(val)})</span>'
                                 f'<p class="txt">{shown}</p></div>')
                block.append("</div></div>")
                out.append("".join(block))
    return "".join(out) or _note("No arm to compare.")


def _run_env(run) -> dict:
    env = run.meta.get("env")
    return env if isinstance(env, dict) else {}


def _commits_text(all_runs) -> str | None:
    """The commits the runs started from, with run counts: the first run's commit does not speak for the others."""
    counts: Counter = Counter()
    dirty = 0
    for run in all_runs:
        env = _run_env(run)
        if env.get("git_sha"):
            counts[str(env["git_sha"])[:9]] += 1
            dirty += bool(env.get("git_dirty"))
    if not counts:
        return None
    total = sum(counts.values())
    if len(counts) == 1:
        text = f"commit {next(iter(counts))}"
    else:
        text = f"{len(counts)} commits (" + ", ".join(f"{sha}: {n} runs" for sha, n in counts.most_common()) + ")"
    if dirty:
        text += f", {dirty} of {total} runs started with uncommitted files (listed per run below)"
    return text


def _run_metric(run, metric: str, rows_of: dict) -> Any:
    """A run's value for a metric: its summary when it stored one, else the mean of that column over its samples."""
    summary = run.summary if isinstance(run.summary, dict) else {}
    if summary.get(metric) is not None:
        return summary[metric]
    if run.id not in rows_of:
        rows_of[run.id] = run.samples()
    values = [x for row in rows_of[run.id] if (x := _finite(row.get(metric))) is not None]
    return sum(values) / len(values) if values else None


def _runs_section(all_runs, by, pair_on, metrics) -> str:
    headers = [("id", False), ("arm", False), (pair_on, False), ("status", False), ("duration", True), ("commit", False)]
    headers += [(m, True) for m in metrics]
    rows = []
    rows_of: dict = {}
    for run in all_runs:
        env = _run_env(run)
        files = env.get("git_dirty_files") or []
        commit = str(env.get("git_sha") or "")[:9]
        if files:
            commit += f" (+{len(files)} uncommitted: {_short(', '.join(str(f) for f in files), 60)})"
        elif env.get("git_dirty"):
            commit += " (+uncommitted files)"
        cells = [_td(_e(run.id), cls="wrap"), _td(_e(run.tags.get(by, "")), cls="wrap"),
                 _td(_e(run.tags.get(pair_on, ""))),
                 _td(_e(run.status)), _td(_dur(run.duration_s), True), _td(_e(commit), cls="wrap")]
        for m in metrics:
            value = _run_metric(run, m, rows_of)
            cells.append(_td("" if value is None else (_num(value) if _finite(value) is not None else _e(value)), True))
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return _table(headers, rows) + _note(
        "commit: the commit a run started from and the files that differed from it at that moment. A metric is the run's "
        "summary value when it stored one, otherwise the mean of that column over its samples.")


def _command(groups, by, baseline, metrics, pair_on, primary, proxy_metric, heldout_metrics, curves, title) -> str:
    args = ["runlab", "report"]
    for g in groups:
        args += ["--group", g]
    args += ["--by", by, "--baseline", baseline, "--metrics", ",".join(metrics)]
    if pair_on != "seed":
        args += ["--pair-on", pair_on]
    if primary:
        args += ["--primary", primary]
    if proxy_metric:
        args += ["--proxy", proxy_metric]
    if heldout_metrics:
        args += ["--heldout", ",".join(heldout_metrics)]
    if curves:
        args += ["--curves", ",".join(curves)]
    if title:
        args += ["--title", title]
    args += ["--out", "report.html"]
    return " ".join(shlex.quote(str(a)) for a in args)


# --------------------------------------------------------------------------- public
def build_report(
    store: RunStore,
    *,
    group: str | Sequence[str],
    by: str,
    baseline: str,
    metrics: Sequence[str],
    pair_on: str = "seed",
    primary: str | None = None,
    proxy_metric: str | None = None,
    heldout_metrics: Sequence[str] = (),
    guardrails: dict | None = None,
    curves: Sequence[str] = (),
    movers_metric: str | None = None,
    k: int = 4,
    title: str | None = None,
    notes: str = "",
    generated_at: str | None = None,
) -> str:
    """Return the report for the completed runs of ``group``, split into arms by ``tags[by]``.

    Raises ``ValueError`` only for a request that cannot describe anything: no metrics, no
    completed runs, or a ``baseline`` arm that does not exist. Everything else that is missing
    becomes a visible note in the page.
    """
    groups = [group] if isinstance(group, str) else list(group)
    metrics = [metrics] if isinstance(metrics, str) else list(metrics)
    heldout_metrics = [heldout_metrics] if isinstance(heldout_metrics, str) else list(heldout_metrics)
    curves = [curves] if isinstance(curves, str) else list(curves)
    if not metrics:
        raise ValueError("build_report needs at least one metric")
    primary = primary or metrics[0]
    movers_metric = movers_metric or primary

    all_runs = [r for g in groups for r in store.list(group=g)]
    completed = [r for r in all_runs if r.status == "completed"]
    if not completed:
        raise ValueError(f"no completed runs in group(s) {groups} under {store.root}")
    arms: dict[str, list[RunView]] = {}
    untagged = []
    for run in completed:
        if by not in run.tags:
            untagged.append(run.id)
            continue
        arms.setdefault(str(run.tags[by]), []).append(run)
    if baseline not in arms:
        raise ValueError(f"baseline arm {baseline!r} not found; arms by {by!r} are {sorted(arms)}")
    for runs in arms.values():
        runs.sort(key=lambda r: _tag_sort_key(str(r.tags.get(pair_on, ""))))
    order = [baseline] + sorted((a for a in arms if a != baseline), key=_tag_sort_key)
    colors = {a: _arm_color(i) for i, a in enumerate(order)}
    arm_of = {r.id: str(r.tags[by]) for runs in arms.values() for r in runs}

    title = title or f"runlab report: {', '.join(groups)}"
    status_counts = Counter(str(r.status) for r in all_runs)
    status_text = ", ".join(f"{n} {s}" for s, n in sorted(status_counts.items()))
    prov = [f"group {', '.join(groups)}", f"{len(all_runs)} runs ({status_text})",
            f"{len(order)} arms by {by}, baseline {baseline}"]
    commits = _commits_text(all_runs)
    if commits:
        prov.append(commits)
    if generated_at:
        prov.append(f"generated {generated_at}")
    header = f'<header><h1>{_e(title)}</h1><p class="prov">{_e("; ".join(prov))}</p>'
    if untagged:
        header += _note(f"{len(untagged)} completed run(s) have no tag {by!r} and are left out: "
                        f"{', '.join(untagged)}.")
    if len(order) > len(_SLOTS_LIGHT):
        header += _note(f"More than {len(_SLOTS_LIGHT)} arms: arms after the 8th share one gray in the charts.")
    header += "</header>"

    tables, cmp_notes = _compare_all(arms, order, baseline, metrics, pair_on)
    sections = [
        header,
        _section("flags", "Read this first",
                 _flags_section(arms, order, baseline, pair_on, proxy_metric, heldout_metrics, guardrails)),
        _section("arms", "Arms versus baseline", _arms_section(tables, order, baseline, list(cmp_notes))),
        _section("forest", f"Forest plot: {primary}", _forest_svg(tables, order, baseline, primary, colors)),
        _section("curves", "Training curves", _curves_section(completed, arm_of, order, colors, curves)),
        _section("movers", f"Biggest movers: {movers_metric}",
                 _movers_section(arms, order, baseline, pair_on, movers_metric, k)),
        _section("runs", "Runs", _runs_section(all_runs, by, pair_on, metrics)),
    ]
    cmd = _command(groups, by, baseline, metrics, pair_on, primary if primary != metrics[0] else None,
                   proxy_metric, heldout_metrics, curves, title if title != f"runlab report: {', '.join(groups)}"
                   else None)
    footer = "<footer>"
    if notes:
        footer += f'<h2>Notes</h2><p class="txt">{_e(notes)}</p>'
    footer += f'<h2>Reproduce</h2><code class="cmd">{_e(cmd)}</code></footer>'
    sections.append(footer)
    body = "\n".join(sections)
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f"<title>{_e(title)}</title><style>{_CSS}</style></head>"
        f'<body><div class="rl"><main>\n{body}\n</main></div></body></html>\n'
    )


def write_report(path: str | os.PathLike, store: RunStore, **kwargs: Any) -> Path:
    """Build the report and write it to ``path`` (parent directories are created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(store, **kwargs), encoding="utf-8")
    return path
