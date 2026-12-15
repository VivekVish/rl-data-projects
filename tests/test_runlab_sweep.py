"""Tests for runlab.sweep and runlab.worker: expansion, validation, and real subprocess sweeps.

The entrypoint is a tiny module written to a temp directory that becomes the working
directory, so it is found the same way a project-local module is (the worker puts the cwd
on ``sys.path``). No ML is involved; every trial takes a few milliseconds plus interpreter
start-up.
"""

from __future__ import annotations

import json
import os
import textwrap
import time

import pytest

from runlab.store import RunStore
from runlab.sweep import LOG_TAIL_LINES, SweepError, Trial, expand, load_spec, run_sweep

ENTRY_SRC = textwrap.dedent(
    """
    import os
    import sys
    import time


    def entry(config, run):
        x = config["x"]
        print(f"hello from x={x}", flush=True)
        time.sleep(config.get("sleep", 0.005))
        run.log(0, y=x * 2)
        run.summary(y=x * 2, env_var=os.environ.get("SWEEP_TEST_VAR"))
        if os.environ.get("SWEEP_BOOM") == str(x) or config.get("boom"):
            raise RuntimeError(f"boom at x={x}")
        if config.get("exit"):
            for i in range(60):
                print(f"line {i}", flush=True)
            os._exit(3)
    """
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A temp working directory holding the entry module, and a store inside it."""
    (tmp_path / "sweep_entry_mod.py").write_text(ENTRY_SRC, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return RunStore(tmp_path / "runs")


def _spec(**changes) -> dict:
    spec = {
        "name": "t",
        "entrypoint": "sweep_entry_mod:entry",
        "base": {"v": 1},
        "grid": {"x": [1, 2, 3, 4]},
        "env": {"SWEEP_TEST_VAR": "from-env"},
    }
    spec.update(changes)
    return spec


def _collect():
    events: list[dict] = []
    return events, events.append


# ---------------------------------------------------------------------------- expand
def test_expand_order_names_tags_seeds_and_overrides():
    spec = {
        "name": "p2",
        "entrypoint": "pkg.mod:run",
        "base": {"model": "m", "steps": 64},
        "grid": {"method": ["sft", "rloo"], "lr": [0.1, 0.2]},
        "seeds": [0, 1],
        "overrides": [{"when": {"method": "rloo"}, "set": {"lr2": 3.0e-5}}],
    }
    trials = expand(spec)
    assert all(isinstance(t, Trial) for t in trials)
    assert [t.name for t in trials] == [
        "p2/method=sft/lr=0.1/seed=0",
        "p2/method=sft/lr=0.1/seed=1",
        "p2/method=sft/lr=0.2/seed=0",
        "p2/method=sft/lr=0.2/seed=1",
        "p2/method=rloo/lr=0.1/seed=0",
        "p2/method=rloo/lr=0.1/seed=1",
        "p2/method=rloo/lr=0.2/seed=0",
        "p2/method=rloo/lr=0.2/seed=1",
    ]
    assert trials[0].config == {"model": "m", "steps": 64, "method": "sft", "lr": 0.1, "seed": 0}
    assert trials[-1].config == {"model": "m", "steps": 64, "method": "rloo", "lr": 0.2, "seed": 1, "lr2": 3.0e-5}
    assert trials[-1].tags == {"method": "rloo", "lr": 0.2, "seed": 1}  # default: grid keys + seed
    assert all(t.run_id == RunStore.run_id(t.name, t.config) for t in trials)
    assert [t.run_id for t in expand(spec)] == [t.run_id for t in trials]  # deterministic
    assert len({t.run_id for t in trials}) == 8


def test_explicit_tags_and_chained_overrides():
    spec = _spec(
        tags=["x", "v"],
        overrides=[
            {"when": {"x": 2}, "set": {"lr": 1}},
            {"when": {"lr": 1}, "set": {"extra": True}},
        ],
    )
    trials = expand(spec)
    assert trials[0].tags == {"x": 1, "v": 1}
    assert trials[1].config == {"v": 1, "x": 2, "lr": 1, "extra": True}
    assert "lr" not in trials[0].config


def test_load_spec_from_yaml_matches_dict(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "name: y\nentrypoint: a.b:c\nbase: {k: 1}\ngrid:\n  m: [p, q]\nseeds: [0]\nenv: {T: 2}\n", encoding="utf-8"
    )
    spec = load_spec(path)
    assert spec["env"] == {"T": "2"}
    assert load_spec(spec) == spec
    assert [t.name for t in expand(path)] == ["y/m=p/seed=0", "y/m=q/seed=0"]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"entrypoint": None}, "'entrypoint' is missing"),
        ({"entrypoint": "pkg.mod.run"}, "not of the form 'module:function'"),
        ({"overrides": [{"when": {"nope": 1}, "set": {"lr": 1}}]}, r"unknown key\(s\) \['nope'\]"),
        ({"grid": {"x": [1, 1]}}, "duplicate run id"),
        ({"tags": ["nope"]}, "unknown config key"),
        ({"bogus": 1}, "unknown key"),
        ({"overrides": [{"when": {"x": 1}, "set": {"x": 5}}]}, "grid/seed key"),
    ],
)
def test_validation_errors(changes, match):
    spec = _spec(**changes)
    if spec["entrypoint"] is None:
        del spec["entrypoint"]
    with pytest.raises(SweepError, match=match):
        expand(spec)


# ---------------------------------------------------------------------------- executor
def test_sweep_completes_then_resumes_without_subprocesses(project):
    events, on_event = _collect()
    records = run_sweep(_spec(), project, on_event=on_event)
    assert [r["status"] for r in records] == ["completed"] * 4
    assert [r["returncode"] for r in records] == [0] * 4
    assert sum(e["event"] == "start" for e in events) == 4
    runs = {project.get(r["run_id"]).config["x"]: project.get(r["run_id"]) for r in records}
    for x, view in runs.items():
        assert view.status == "completed"
        assert view.group == "t"
        assert view.tags == {"x": x}
        assert view.summary == {"y": 2 * x, "env_var": "from-env"}  # the env block reached the worker
        assert view.metrics()[0]["y"] == 2 * x
        assert f"hello from x={x}" in (view.dir / "log.txt").read_text()
    assert len(project.list(group="t", status="completed")) == 4

    events, on_event = _collect()
    again = run_sweep(_spec(), project, on_event=on_event)
    assert [r["status"] for r in again] == ["skipped"] * 4
    assert [r["returncode"] for r in again] == [None] * 4
    assert [r["duration_s"] for r in again] == [0.0] * 4
    assert [e["event"] for e in events] == ["skip"] * 4


def test_failure_is_isolated_and_retry_reruns_only_it(project):
    spec = _spec(env={"SWEEP_TEST_VAR": "from-env", "SWEEP_BOOM": "3"})
    records = run_sweep(spec, project)
    assert [r["status"] for r in records] == ["completed", "completed", "failed", "completed"]
    assert records[2]["returncode"] == 1
    error = project.get(records[2]["run_id"]).error
    assert error["type"] == "RuntimeError"  # the worker's own error is kept
    assert "boom at x=3" in error["message"]
    assert "Traceback" in error["traceback"] and "RuntimeError: boom at x=3" in error["traceback"]
    assert error["returncode"] == 1
    assert "RuntimeError: boom at x=3" in error["log_tail"]

    # Without retry_failed the failure stays as it is and nothing is launched.
    events, on_event = _collect()
    again = run_sweep(_spec(), project, on_event=on_event)
    assert [r["status"] for r in again] == ["skipped", "skipped", "failed", "skipped"]
    assert not any(e["event"] == "start" for e in events)

    events, on_event = _collect()
    retried = run_sweep(_spec(), project, retry_failed=True, on_event=on_event)
    assert [r["status"] for r in retried] == ["skipped", "skipped", "completed", "skipped"]
    assert [e["name"] for e in events if e["event"] == "start"] == ["t/x=3"]
    assert retried[2]["previous"] == "failed"
    view = project.get(retried[2]["run_id"])
    assert view.status == "completed" and view.error is None and view.summary["y"] == 6


def test_two_workers_give_the_same_results(project, tmp_path):
    serial = run_sweep(_spec(base={"v": 1, "sleep": 0.3}), project)
    other = RunStore(tmp_path / "runs2")
    events, on_event = _collect()
    parallel = run_sweep(_spec(base={"v": 1, "sleep": 0.3}), other, workers=2, on_event=on_event)
    assert [r["run_id"] for r in parallel] == [r["run_id"] for r in serial]
    assert [r["status"] for r in parallel] == ["completed"] * 4
    for a, b in zip(serial, parallel, strict=True):
        va, vb = project.get(a["run_id"]), other.get(b["run_id"])
        assert va.summary == vb.summary and va.config == vb.config and va.tags == vb.tags
    # Two were in flight at once: the second start came before the first end.
    kinds = [e["event"] for e in events]
    assert kinds[:2] == ["start", "start"]


def test_dry_run_lists_without_running(project):
    events, on_event = _collect()
    records = run_sweep(_spec(), project, dry_run=True, on_event=on_event)
    assert [r["status"] for r in records] == ["dry_run"] * 4
    assert events == []
    assert not project.root.exists() or project.list() == []
    only = run_sweep(_spec(), project, dry_run=True, only=lambda t: t.config["x"] % 2 == 0)
    assert [r["name"] for r in only] == ["t/x=2", "t/x=4"]


def test_killed_worker_is_failed_with_returncode_and_log_tail(project):
    spec = _spec(grid={"x": [1, 2]}, overrides=[{"when": {"x": 1}, "set": {"exit": True}}])
    records = run_sweep(spec, project)
    assert [r["status"] for r in records] == ["failed", "completed"]
    assert records[0]["returncode"] == 3
    view = project.get(records[0]["run_id"])
    assert view.status == "failed"
    assert view.error["type"] == "WorkerExit"
    assert "return code 3" in view.error["message"]
    assert view.error["returncode"] == 3
    tail = view.error["log_tail"].splitlines()
    assert len(tail) == LOG_TAIL_LINES
    assert tail[-1] == "line 59" and tail[0] == "line 20"
    assert view.meta["finished_at"] is not None


def test_stale_running_run_is_marked_failed_and_rerun_only_on_retry(project):
    trial = expand(_spec(grid={"x": [5]}))[0]
    run = project.start(trial.name, trial.config, group="t", tags=trial.tags, run_id=trial.run_id)
    assert run.meta["status"] == "running"  # left behind by a dead sweep, no worker.json

    records = run_sweep(_spec(grid={"x": [5]}), project)
    assert records[0]["status"] == "failed" and records[0]["previous"] == "stale"
    view = project.get(trial.run_id)
    assert view.status == "failed" and view.error["type"] == "StaleRun"

    records = run_sweep(_spec(grid={"x": [5]}), project, retry_failed=True)
    assert records[0]["status"] == "completed" and records[0]["previous"] == "failed"


def test_keyboard_interrupt_stops_workers_and_settles_their_runs(project):
    spec = _spec(grid={"x": [1, 2, 3]}, base={"v": 1, "sleep": 60})
    pids: list[int] = []

    def on_event(event: dict) -> None:
        if event["event"] == "start":
            pids.append(event["pid"])
            if len(pids) == 2:
                time.sleep(0.5)  # let the workers get into entry()
                raise KeyboardInterrupt

    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run_sweep(spec, project, workers=2, on_event=on_event)
    assert time.monotonic() - t0 < 20
    assert len(pids) == 2
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    trials = expand(spec)
    for trial in trials[:2]:
        meta = json.loads((project.root / trial.run_id / "run.json").read_text())
        assert meta["status"] in ("failed", "interrupted")
        assert meta["error"]["returncode"] is not None
        # The worker got SIGINT and recorded its own traceback before exiting.
        assert meta["error"]["type"] == "KeyboardInterrupt"
        assert "KeyboardInterrupt" in meta["error"]["traceback"]
    assert not project.exists(trials[2].run_id)  # never launched

    # The interrupted runs are re-run on retry; nothing is left looking live.
    records = run_sweep(spec, project, dry_run=True)
    assert [r["previous"] for r in records] == ["failed", "failed", None]


def test_worker_that_cannot_import_entry_records_failure(project):
    records = run_sweep(_spec(grid={"x": [1]}, entrypoint="no_such_module_xyz:entry"), project)
    assert records[0]["status"] == "failed" and records[0]["returncode"] == 1
    error = project.get(records[0]["run_id"]).error
    assert error["type"] == "ModuleNotFoundError"
    assert "no_such_module_xyz" in error["log_tail"]
