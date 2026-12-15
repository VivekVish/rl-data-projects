"""The ``runlab`` command line: list, inspect, compare, check, sweep, report, label.

Every command reads a :class:`runlab.store.RunStore` (``--store``, default ``$RUNLAB_DIR`` or
``runs``) and prints plain-text tables through ``runlab.compare.render_table``. A RUN argument
is a run id, a unique run name, or a unique id prefix. User errors (unknown or ambiguous run,
missing file, malformed option) print one line to stderr and exit with code 2, never a
traceback. ``check`` exits 1 on an alert flag and ``sweep`` exits 1 on a failed trial, so a
shell script can stop on either.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click

from .cache import Cache
from .checks import check_run
from .compare import _tag_sort_key, paired_table, render_table, top_movers
from .label import label_loop, read_labels, read_pack, score_pack
from .report import _compare_all, write_report
from .store import RunStore, RunView
from .sweep import SweepError, run_sweep

__all__ = ["main", "resolve_run"]


class UserError(click.ClickException):
    """A mistake in the invocation: one line on stderr, exit code 2."""

    exit_code = 2

    def show(self, file: Any = None) -> None:
        click.echo(f"runlab: {self.format_message()}", err=True)


class _Group(click.Group):
    """Turns the expected failure types into :class:`UserError` so no traceback is printed."""

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError) as exc:
            raise UserError(f"{exc.strerror or exc}: {exc.filename}") from exc
        except (SweepError, ValueError, KeyError, json.JSONDecodeError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            raise UserError(str(msg)) from exc


def _store(ctx: click.Context) -> RunStore:
    return ctx.obj["store"]


def _csv(value: str | None) -> list[str]:
    return [p.strip() for p in value.split(",") if p.strip()] if value else []


def _echo_table(rows: list[dict], columns: Sequence[Any]) -> None:
    click.echo(render_table(rows, list(columns), fmt="plain"))


def resolve_run(store: RunStore, ref: str) -> RunView:
    """The run named by ``ref``: an exact id, else a unique run name, else a unique id prefix.

    Raises :class:`UserError` (exit 2) listing the candidates when ``ref`` is unknown or
    ambiguous.
    """
    if store.exists(ref):
        return store.get(ref)
    runs = store.list()
    by_name = [r for r in runs if r.name == ref]
    if len(by_name) == 1:
        return by_name[0]
    by_prefix = [r for r in runs if r.id.startswith(ref)]
    if not by_name and len(by_prefix) == 1:
        return by_prefix[0]
    candidates = sorted({r.id for r in by_name + by_prefix})
    if candidates:
        raise UserError(f"run reference {ref!r} is ambiguous; candidates: {', '.join(candidates)}")
    raise UserError(f"no run matches {ref!r} under {store.root}")


def _parse_tags(pairs: Sequence[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        if "=" not in pair or not pair.split("=", 1)[0]:
            raise UserError(f"bad --tag {pair!r}: expected key=value")
        key, value = pair.split("=", 1)
        out[key] = value
    return out


def _duration(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)):
        return ""
    return f"{seconds:.1f}s" if seconds < 60 else f"{seconds / 60:.1f}m"


def _print_flags(flags: list) -> None:
    if not flags:
        click.echo("no flags")
        return
    _echo_table([{"severity": f.severity, "code": f.code, "message": f.message} for f in flags],
                ["severity", "code", "message"])


@click.group(cls=_Group)
@click.option("--store", "store_path", envvar="RUNLAB_DIR", default="runs", show_default=True,
              type=click.Path(file_okay=False), help="Run store directory (env RUNLAB_DIR).")
@click.pass_context
def main(ctx: click.Context, store_path: str) -> None:
    """runlab: inspect, compare and report experiment runs."""
    ctx.ensure_object(dict)
    ctx.obj["store"] = RunStore(store_path)


@main.command("ls")
@click.option("--group", default=None)
@click.option("--status", default=None)
@click.option("--tag", "tags", multiple=True, help="key=value, repeatable.")
@click.option("--metrics", default=None, help="Comma-separated summary metrics to show.")
@click.pass_context
def ls_cmd(ctx: click.Context, group: str | None, status: str | None, tags: tuple[str, ...], metrics: str | None) -> None:
    """Table of runs."""
    wanted = _parse_tags(tags)
    names = _csv(metrics)
    rows = []
    for run in _store(ctx).list(group=group, status=status):
        if any(str(run.tags.get(k)) != v for k, v in wanted.items()):
            continue
        row = {"id": run.id, "name": run.name, "status": run.status, "duration": _duration(run.duration_s)}
        row.update({m: run.summary.get(m) for m in names})
        rows.append(row)
    if not rows:
        click.echo("no runs")
        return
    _echo_table(rows, ["id", "name", "status", "duration", *names])


@main.command("show")
@click.argument("run")
@click.pass_context
def show_cmd(ctx: click.Context, run: str) -> None:
    """Config, tags, status, summary, error and flags of one run."""
    view = resolve_run(_store(ctx), run)
    click.echo(f"id: {view.id}\nname: {view.name}\ngroup: {view.group}\nstatus: {view.status}")
    click.echo(f"duration: {_duration(view.duration_s)}")
    click.echo("tags: " + json.dumps(view.tags, sort_keys=True, ensure_ascii=False))
    click.echo("config:\n" + json.dumps(view.config, indent=2, sort_keys=True, ensure_ascii=False))
    click.echo("summary:\n" + json.dumps(view.summary, indent=2, sort_keys=True, ensure_ascii=False))
    if view.error:
        err = view.error if isinstance(view.error, dict) else {"message": str(view.error)}
        click.echo(f"error: {err.get('type', '')}: {err.get('message', '')}")
    click.echo("flags:")
    _print_flags(check_run(view))


@main.command("diff")
@click.argument("a")
@click.argument("b")
@click.option("--metrics", default=None)
@click.option("--movers", default=None, help="Metric whose top movers to show, with texts.")
@click.option("-k", "k", default=5, show_default=True, type=int)
@click.pass_context
def diff_cmd(ctx: click.Context, a: str, b: str, metrics: str | None, movers: str | None, k: int) -> None:
    """Paired comparison of run A against run B (A minus B)."""
    store = _store(ctx)
    va, vb = resolve_run(store, a), resolve_run(store, b)
    table = paired_table(va, vb, _csv(metrics) or None)
    click.echo(f"{va.id} minus {vb.id}: {table['n_joined']} joined items "
               f"(only in A {table['only_in_a']}, only in B {table['only_in_b']})")
    _echo_table(table["rows"], ["metric", "n", "mean_a", "mean_b", "diff", "lo", "hi", "p_value", "p_holm",
                                "wins", "ties", "losses"])
    if table["missing"]:
        click.echo(f"missing: {', '.join(table['missing'])}")
    if movers:
        moved = top_movers(va, vb, movers, k)
        for label in ("improved", "regressed"):
            click.echo(f"\n{label} on {movers}:")
            if not moved[label]:
                click.echo("  none")
            for e in moved[label]:
                out = e["fields"].get("output", {})
                click.echo(f"  {e['item_id']}  delta {e['delta']:+.3f}  (A {e['a']:.3f}, B {e['b']:.3f})")
                click.echo(f"    A: {' '.join(str(out.get('a', '')).split())}")
                click.echo(f"    B: {' '.join(str(out.get('b', '')).split())}")


def _arms(store: RunStore, group: str, by: str) -> dict[str, list[RunView]]:
    arms: dict[str, list[RunView]] = {}
    for run in store.list(group=group, status="completed"):
        if by in run.tags:
            arms.setdefault(str(run.tags[by]), []).append(run)
    return arms


@main.command("compare")
@click.option("--group", required=True)
@click.option("--by", required=True)
@click.option("--baseline", required=True)
@click.option("--pair-on", default="seed", show_default=True)
@click.option("--metrics", default=None)
@click.pass_context
def compare_cmd(ctx: click.Context, group: str, by: str, baseline: str, pair_on: str, metrics: str | None) -> None:
    """Each arm against the baseline arm, seeds crossed with items."""
    arms = _arms(_store(ctx), group, by)
    if baseline not in arms:
        raise UserError(f"baseline arm {baseline!r} not found in group {group!r}; arms: {sorted(arms)}")
    order = [baseline] + sorted((a for a in arms if a != baseline), key=_tag_sort_key)
    tables, notes = _compare_all(arms, order, baseline, _csv(metrics) or None, pair_on)
    for note in notes:
        click.echo(f"note: {note}")
    rows = []
    for arm, table in tables.items():
        for row in table["rows"]:
            lo, hi = row["lo"], row["hi"]
            change = "up" if lo > 0 else "down" if hi < 0 else ""
            rows.append({"arm": arm, **row, "change": change})
    if not rows:
        click.echo("nothing to compare")
        return
    _echo_table(rows, ["arm", "metric", "n_seeds", "n_items", "mean_a", "mean_b", "diff", "lo", "hi", "p_holm",
                       "mde", "change"])


@main.command("check")
@click.argument("run")
@click.option("--baseline", default=None)
@click.option("--proxy", default=None)
@click.option("--heldout", default=None)
@click.pass_context
def check_cmd(ctx: click.Context, run: str, baseline: str | None, proxy: str | None, heldout: str | None) -> None:
    """Print the automatic flags; exit 1 if any is an alert."""
    store = _store(ctx)
    view = resolve_run(store, run)
    base = resolve_run(store, baseline) if baseline else None
    flags = check_run(view, baseline=base, proxy_metric=proxy, heldout_metrics=_csv(heldout))
    _print_flags(flags)
    if any(f.severity == "alert" for f in flags):
        ctx.exit(1)


@main.command("sweep")
@click.argument("spec", type=click.Path(dir_okay=False))
@click.option("--workers", default=1, show_default=True, type=int)
@click.option("--retry-failed", is_flag=True)
@click.option("--dry-run", is_flag=True)
@click.pass_context
def sweep_cmd(ctx: click.Context, spec: str, workers: int, retry_failed: bool, dry_run: bool) -> None:
    """Run a sweep spec; exit 1 if any trial failed."""
    if not Path(spec).exists():
        raise UserError(f"no such sweep spec: {spec}")

    def on_event(ev: dict) -> None:
        where = f"[{ev['index'] + 1}/{ev['total']}]"
        if ev["event"] == "start":
            click.echo(f"{where} start {ev['name']} ({ev['run_id']})")
        elif ev["event"] == "end":
            click.echo(f"{where} {ev['status']} {ev['name']} in {ev['duration_s']:.1f}s")
        else:
            click.echo(f"{where} skip {ev['name']} ({ev['status']}, was {ev['previous']})")

    records = run_sweep(spec, _store(ctx), workers=workers, retry_failed=retry_failed, dry_run=dry_run,
                        on_event=on_event)
    if dry_run:
        for rec in records:
            if rec["status"] == "dry_run":
                click.echo(f"would run {rec['name']} ({rec['run_id']})")
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
    click.echo("done: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    if counts.get("failed"):
        ctx.exit(1)


@main.command("report")
@click.option("--group", "groups", required=True, multiple=True)
@click.option("--by", required=True)
@click.option("--baseline", required=True)
@click.option("--metrics", required=True)
@click.option("--out", required=True, type=click.Path(dir_okay=False))
@click.option("--pair-on", default="seed", show_default=True)
@click.option("--primary", default=None)
@click.option("--proxy", default=None)
@click.option("--heldout", default=None)
@click.option("--curves", default=None)
@click.option("--title", default=None)
@click.pass_context
def report_cmd(ctx: click.Context, groups: tuple[str, ...], by: str, baseline: str, metrics: str, out: str,
               pair_on: str, primary: str | None, proxy: str | None, heldout: str | None, curves: str | None,
               title: str | None) -> None:
    """Write the self-contained HTML report."""
    path = write_report(
        out, _store(ctx), group=list(groups) if len(groups) > 1 else groups[0], by=by, baseline=baseline,
        metrics=_csv(metrics), pair_on=pair_on, primary=primary, proxy_metric=proxy,
        heldout_metrics=_csv(heldout), curves=_csv(curves), title=title,
    )
    click.echo(f"wrote {path}")


@main.command("cache")
@click.pass_context
def cache_cmd(ctx: click.Context) -> None:
    """Disk usage of the cache under the store."""
    rows = Cache(_store(ctx).root / "_cache").disk_usage()
    if not rows:
        click.echo("cache is empty")
        return
    _echo_table(rows, ["namespace", "entries", "bytes"])


@main.command("label")
@click.argument("pack", type=click.Path(dir_okay=False))
@click.option("--out", "labels", required=True, type=click.Path(dir_okay=False))
@click.option("--instruction", default="", help="Shown above every pair.")
def label_cmd(pack: str, labels: str, instruction: str) -> None:
    """Label a blind pairwise pack in the terminal (resumable)."""
    rows = read_pack(pack)
    n = label_loop(rows, labels, read=input, write=click.echo, instruction=instruction)
    click.echo(f"labelled {n} pair(s) in this session; {len(read_labels(labels))} of {len(rows)} done")


@main.command("label-score")
@click.argument("labels", type=click.Path(dir_okay=False))
@click.argument("key", type=click.Path(dir_okay=False))
@click.option("--target", required=True)
def label_score_cmd(labels: str, key: str, target: str) -> None:
    """Win rate of TARGET from labels and the unblinding key."""
    if not os.path.exists(labels):
        raise UserError(f"no such labels file: {labels}")
    key_obj = json.loads(Path(key).read_text(encoding="utf-8"))
    res = score_pack(read_labels(labels), key_obj, target=target)
    _echo_table([res], ["target", "n", "wins", "losses", "ties", "tie_rate", "win_rate", "lo", "hi", "p_value",
                        "n_unlabelled"])


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
