"""Sweeps: run a grid of configurations as isolated, resumable runs.

A researcher writes one function ``entry(config: dict, run: runlab.store.Run) -> None`` and
one spec (YAML file or dict)::

    name: p2_main                       # becomes the run "group"
    entrypoint: posttrain.train:run     # "module:function" taking (config, run)
    base: {model: google/flan-t5-small, steps: 64}
    grid: {method: [sft_more, bc_filtered, dpo, rloo]}      # cartesian product
    seeds: [0, 1, 2]                    # optional; adds config["seed"], innermost
    overrides:                          # optional; applied in order when all "when" items match
      - when: {method: rloo}
        set: {lr: 3.0e-5}
    tags: [method, seed]                # optional; default: grid keys + "seed"
    env: {RLDATA_THREADS: "2"}          # optional; extra environment for workers

``expand(spec)`` turns it into :class:`Trial` objects with deterministic run ids, and
``run_sweep(spec, store)`` executes them, each in a fresh ``python -m runlab.worker``
subprocess. Subprocess isolation is deliberate: memory goes back to the OS between runs,
and a segfault or OOM kill takes down one trial instead of the sweep.

Resuming is by run id: a completed run is skipped, a failed one is re-run only with
``retry_failed=True``. Because the id hashes the config only, editing the entrypoint's code
does not invalidate finished runs: put a ``version`` key in ``base`` and bump it.

Caveats worth knowing:

* PyYAML reads ``3e-5`` as a string (YAML 1.1 wants ``3.0e-5``). The spec is not "fixed up"
  here, so such a value reaches the entrypoint as text.
* Whether a run in status ``"running"`` is live is known only through the ``worker.json``
  that ``runlab.worker`` writes (pid and host). A pid recycled by the OS makes a dead run
  look live, and a run on another host is always assumed live.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .cache import _atomic_write_text, _jsonable, canonical_json
from .store import RunStore
from .worker import WORKER_FILE

__all__ = ["Trial", "SweepError", "load_spec", "expand", "run_sweep", "LOG_TAIL_LINES", "WORKER_FILE"]

LOG_TAIL_LINES = 40
POLL_INTERVAL_S = 0.02

_SPEC_KEYS = ("name", "entrypoint", "base", "grid", "seeds", "overrides", "tags", "env")
_IDENT = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
_ENTRYPOINT_RE = re.compile(rf"{_IDENT}:{_IDENT}")
_TAIL_MAX_BYTES = 256 * 1024


class SweepError(ValueError):
    """A sweep spec that cannot be expanded; the message names the offending field."""


@dataclass(frozen=True)
class Trial:
    """One point of the grid, fully resolved."""

    name: str  # sweep name + "key=value" parts of the grid point, e.g. "p2_main/method=rloo/seed=0"
    config: dict  # base + grid point + seed + matching overrides
    tags: dict
    run_id: str  # RunStore.run_id(name, config)


# --------------------------------------------------------------------------- spec
def _require_mapping(value: Any, field: str, where: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise SweepError(f"{where}: '{field}' must be a mapping, got {type(value).__name__}")
    return value


def load_spec(path_or_dict: str | os.PathLike | dict) -> dict:
    """Read and validate a sweep spec; return it normalised with every optional key filled in.

    The result has exactly the keys ``name, entrypoint, base, grid, seeds, overrides, tags, env``
    (``seeds`` is ``None`` when absent) and plain JSON values, and loading it again is a no-op.
    The entrypoint is checked for shape only: importing it here could pull torch into the
    sweep process.
    """
    if isinstance(path_or_dict, (str, os.PathLike)):
        where = f"sweep spec {os.fspath(path_or_dict)}"
        try:
            with open(path_or_dict, encoding="utf-8") as f:
                raw = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise SweepError(f"{where}: invalid YAML: {exc}") from exc
    else:
        where = "sweep spec"
        raw = path_or_dict
    if not isinstance(raw, dict):
        raise SweepError(f"{where}: expected a mapping at the top level, got {type(raw).__name__}")
    try:
        raw = json.loads(json.dumps(raw, default=_jsonable))  # plain JSON types, and a private copy
    except (TypeError, ValueError) as exc:
        raise SweepError(f"{where}: values must be plain data (numbers, strings, lists, mappings): {exc}") from exc

    unknown = sorted(set(raw) - set(_SPEC_KEYS))
    if unknown:
        raise SweepError(f"{where}: unknown key(s) {unknown}; allowed keys are {list(_SPEC_KEYS)}")

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SweepError(f"{where}: 'name' is missing or not a non-empty string")

    entrypoint = raw.get("entrypoint")
    if entrypoint is None:
        raise SweepError(f"{where}: 'entrypoint' is missing (expected 'module:function')")
    if not isinstance(entrypoint, str) or not _ENTRYPOINT_RE.fullmatch(entrypoint):
        raise SweepError(f"{where}: entrypoint {entrypoint!r} is not of the form 'module:function'")

    base = _require_mapping(raw.get("base"), "base", where)
    grid = _require_mapping(raw.get("grid"), "grid", where)
    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            raise SweepError(f"{where}: grid.{key} must be a non-empty list of values, got {values!r}")

    seeds = raw.get("seeds")
    if seeds is not None:
        if not isinstance(seeds, list) or not seeds:
            raise SweepError(f"{where}: 'seeds' must be a non-empty list of integers, got {seeds!r}")
        if any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
            raise SweepError(f"{where}: 'seeds' must contain only integers, got {seeds!r}")
        if "seed" in grid:
            raise SweepError(f"{where}: 'seed' is in the grid and 'seeds' is given; use one of them")

    # Keys whose value is the identity of a trial: an override may not rewrite them, or the
    # trial name ("method=rloo") would stop describing the config that actually ran.
    axes = set(grid) | ({"seed"} if seeds is not None else set())
    known = set(base) | axes
    overrides = raw.get("overrides")
    if overrides is None:
        overrides = []
    if not isinstance(overrides, list):
        raise SweepError(f"{where}: 'overrides' must be a list of {{when, set}} items")
    for i, item in enumerate(overrides):
        if not isinstance(item, dict) or set(item) != {"when", "set"}:
            raise SweepError(f"{where}: overrides[{i}] must be a mapping with exactly the keys 'when' and 'set'")
        when = _require_mapping(item["when"], f"overrides[{i}].when", where)
        to_set = _require_mapping(item["set"], f"overrides[{i}].set", where)
        if not to_set:
            raise SweepError(f"{where}: overrides[{i}].set is empty")
        missing = sorted(k for k in when if k not in known)
        if missing:
            raise SweepError(
                f"{where}: overrides[{i}].when references unknown key(s) {missing}; "
                f"known config keys at that point are {sorted(known)}"
            )
        clash = sorted(k for k in to_set if k in axes)
        if clash:
            raise SweepError(
                f"{where}: overrides[{i}].set changes grid/seed key(s) {clash}, "
                "which would make the trial name disagree with its config"
            )
        overrides[i] = {"when": when, "set": to_set}
        known |= set(to_set)

    tags = raw.get("tags")
    if tags is None:
        tags = list(grid) + (["seed"] if "seed" in known and "seed" not in grid else [])
    else:
        if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
            raise SweepError(f"{where}: 'tags' must be a list of config key names, got {tags!r}")
        missing = sorted(t for t in tags if t not in known)
        if missing:
            raise SweepError(f"{where}: tags references unknown config key(s) {missing}; known keys are {sorted(known)}")
        tags = list(dict.fromkeys(tags))

    env = {}
    for key, value in _require_mapping(raw.get("env"), "env", where).items():
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise SweepError(f"{where}: env.{key} must be a string or a number, got {value!r}")
        env[key] = str(value)

    return {
        "name": name,
        "entrypoint": entrypoint,
        "base": base,
        "grid": grid,
        "seeds": seeds,
        "overrides": overrides,
        "tags": tags,
        "env": env,
    }


def _compact(value: Any) -> str:
    return value if isinstance(value, str) else canonical_json(value)


def expand(spec: str | os.PathLike | dict) -> list[Trial]:
    """All trials of a sweep, in a deterministic order: grid keys in file order, seeds innermost.

    Each override is matched against the config as resolved so far (base, grid point, seed and
    earlier overrides), by plain equality on every ``when`` item.
    """
    spec = load_spec(spec)
    keys = list(spec["grid"])
    axes = [spec["grid"][k] for k in keys]
    if spec["seeds"] is not None:
        keys.append("seed")
        axes.append(spec["seeds"])

    trials: list[Trial] = []
    seen: dict[str, str] = {}
    for point in itertools.product(*axes):
        config = copy.deepcopy(spec["base"])
        config.update(copy.deepcopy(dict(zip(keys, point, strict=True))))
        for override in spec["overrides"]:
            if all(k in config and config[k] == v for k, v in override["when"].items()):
                config.update(copy.deepcopy(override["set"]))
        name = "/".join([spec["name"], *(f"{k}={_compact(v)}" for k, v in zip(keys, point, strict=True))])
        tags = {k: copy.deepcopy(config[k]) for k in spec["tags"] if k in config}
        run_id = RunStore.run_id(name, config)
        if run_id in seen:
            raise SweepError(
                f"sweep {spec['name']!r}: duplicate run id {run_id!r} for trials {seen[run_id]!r} and {name!r} "
                "(a value is probably repeated in the grid or in seeds)"
            )
        seen[run_id] = name
        trials.append(Trial(name=name, config=config, tags=tags, run_id=run_id))
    return trials


# ----------------------------------------------------------------------- run state
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None


def _worker_alive(run_dir: Path) -> bool:
    """Whether the worker that last opened this run still exists, as far as can be told from here."""
    try:
        info = json.loads((run_dir / WORKER_FILE).read_text(encoding="utf-8"))
        pid = int(info["pid"])
        host = info.get("host")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False  # not launched by a worker, so nothing vouches for it
    if host != socket.gethostname() or os.name != "posix":
        return True  # cannot be checked from this machine: never clobber a run that may be live
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _previous(store: RunStore, run_id: str) -> str | None:
    """How the store sees a trial before the sweep touches it.

    ``None`` (no run), ``"completed"``, ``"failed"``, ``"interrupted"``, ``"running"`` (a live
    worker has it) or ``"stale"`` (says running, but no live worker). An unreadable
    ``run.json`` or an unknown status counts as ``"failed"``.
    """
    if not store.exists(run_id):
        return None
    if store.is_completed(run_id):
        return "completed"
    try:
        status = json.loads((store.root / run_id / "run.json").read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError, AttributeError):
        return "failed"
    if status == "running":
        return "running" if _worker_alive(store.root / run_id) else "stale"
    return "interrupted" if status == "interrupted" else "failed"


def _log_tail(path: Path, offset: int = 0, lines: int = LOG_TAIL_LINES) -> str:
    """The last ``lines`` lines written to the log at or after byte ``offset``."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(offset, size - _TAIL_MAX_BYTES))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def _describe_exit(returncode: int) -> str:
    if returncode < 0:
        try:
            sig = signal.Signals(-returncode).name
        except ValueError:
            sig = "unknown signal"
        return f"was killed by signal {-returncode} ({sig}), return code {returncode}"
    return f"exited with return code {returncode}"


def _write_failed(run_dir: Path, meta: dict, default_error: dict, extra: dict, duration_s: float | None) -> None:
    """Set ``run.json`` to failed, keeping whatever error the worker itself recorded."""
    error = meta.get("error")
    if error is None:
        error = dict(default_error)
    elif not isinstance(error, dict):
        error = {"type": default_error["type"], "message": str(error)}
    meta["status"] = "failed"
    meta["error"] = {**error, **extra}
    if meta.get("finished_at") is None:
        meta["finished_at"] = _now()
    if meta.get("duration_s") is None:
        meta["duration_s"] = duration_s
    _atomic_write_text(run_dir / "run.json", json.dumps(meta, indent=2, ensure_ascii=False, default=_jsonable))


def _mark_stale(store: RunStore, run_id: str) -> None:
    run_dir = store.root / run_id
    text = _read_text(run_dir / "run.json")
    try:
        meta = json.loads(text) if text is not None else None
    except ValueError:
        meta = None
    if not isinstance(meta, dict) or meta.get("status") != "running":
        return
    default = {
        "type": "StaleRun",
        "message": "stale: the run was left in status 'running' and its worker process is gone",
    }
    _write_failed(run_dir, meta, default, {"returncode": None, "log_tail": _log_tail(run_dir / "log.txt")}, None)


# ------------------------------------------------------------------------ executor
@dataclass
class _Active:
    index: int
    trial: Trial
    previous: str | None
    proc: subprocess.Popen
    t0: float
    log_offset: int  # where this attempt's output starts in log.txt
    before: str | None  # run.json text before launch: tells whether the worker rewrote it


def _worker_env(extra: dict[str, str]) -> dict[str, str]:
    env = {**os.environ}
    # Unbuffered, so that output printed just before a hard crash still reaches log.txt.
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.update(extra)
    # The worker must import the same runlab as this process, whatever `python` is.
    package_parent = str(Path(__file__).resolve().parent.parent)
    paths = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if package_parent not in paths:
        env["PYTHONPATH"] = os.pathsep.join([package_parent, *paths])
    return env


def _launch(
    spec: dict,
    store: RunStore,
    index: int,
    trial: Trial,
    previous: str | None,
    python: str,
    tmp: Path,
    env: dict[str, str],
) -> _Active:
    run_dir = store.root / trial.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config_file = tmp / f"{index:05d}_config.json"
    tags_file = tmp / f"{index:05d}_tags.json"
    config_file.write_text(json.dumps(trial.config, ensure_ascii=False), encoding="utf-8")
    tags_file.write_text(json.dumps(trial.tags, ensure_ascii=False), encoding="utf-8")
    cmd = [
        os.fspath(python), "-m", "runlab.worker",
        "--store", str(store.root),
        "--entrypoint", spec["entrypoint"],
        "--name", trial.name,
        "--group", spec["name"],
        "--run-id", trial.run_id,
        "--config-file", str(config_file),
        "--tags-file", str(tags_file),
    ]  # fmt: skip
    before = _read_text(run_dir / "run.json")
    with open(run_dir / "log.txt", "ab") as log:
        log.write(f"[runlab.sweep] {_now()} start {trial.name} (run {trial.run_id})\n".encode())
        log.flush()
        offset = os.fstat(log.fileno()).st_size
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
    return _Active(index, trial, previous, proc, time.monotonic(), offset, before)


def _settle(spec: dict, store: RunStore, active: _Active, returncode: int, duration_s: float) -> str:
    """After a worker exits: return ``"completed"``, or make ``run.json`` say failed and return ``"failed"``.

    What decides is the stored status, not the exit code: a run that completed and then
    crashed at interpreter shutdown is still completed, and a worker that exits 0 without
    finishing its run has failed.
    """
    trial = active.trial
    run_dir = store.root / trial.run_id
    text = _read_text(run_dir / "run.json")
    meta = None
    if text is not None and text != active.before:  # this worker opened the run
        try:
            meta = json.loads(text)
        except ValueError:
            meta = None
    if isinstance(meta, dict) and meta.get("status") == "completed":
        return "completed"
    extra = {"returncode": returncode, "log_tail": _log_tail(run_dir / "log.txt", active.log_offset)}
    how = _describe_exit(returncode)
    if not isinstance(meta, dict):
        # The worker died before it opened the run (bad interpreter, crash at import), so any
        # run.json here is from an earlier attempt: replace it with a record of this one.
        run = store.start(trial.name, trial.config, group=spec["name"], tags=trial.tags, run_id=trial.run_id)
        error = {"type": "WorkerExit", "message": f"worker {how} before it opened the run", **extra}
        run.finish("failed", error=error)
        return "failed"
    default = {"type": "WorkerExit", "message": f"worker {how} without finishing the run"}
    _write_failed(run_dir, meta, default, extra, duration_s)
    return "failed"


def _wait_all(active: list[_Active], timeout_s: float) -> list[_Active]:
    """Wait up to ``timeout_s`` in total for the workers to exit; return the ones still alive."""
    deadline = time.monotonic() + timeout_s
    for a in active:
        try:
            a.proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    return [a for a in active if a.proc.poll() is None]


def _abort(active: list[_Active], interrupted: bool) -> None:
    """Stop workers that are still alive, escalating until every one of them has exited.

    On Ctrl-C the terminal already sent SIGINT to the workers, so they first get a moment to
    record "interrupted" themselves. A KeyboardInterrupt raised in-process reaches no worker,
    so survivors are then sent SIGINT explicitly (the run records its own traceback), then
    SIGTERM, then SIGKILL. Any other exception skips the polite steps.
    """
    alive = list(active)
    if interrupted:
        alive = _wait_all(alive, 1.0)
        for a in alive:
            try:
                a.proc.send_signal(signal.SIGINT)
            except OSError:
                pass
        alive = _wait_all(alive, 5.0)
    for a in alive:
        a.proc.terminate()
    for a in _wait_all(alive, 5.0):
        a.proc.kill()
        a.proc.wait()


def run_sweep(
    spec: str | os.PathLike | dict,
    store: RunStore,
    *,
    workers: int = 1,
    retry_failed: bool = False,
    dry_run: bool = False,
    only: Callable[[Trial], bool] | None = None,
    on_event: Callable[[dict], None] | None = None,
    python: str | os.PathLike = sys.executable,
) -> list[dict]:
    """Run every trial of a sweep that still needs running, ``workers`` subprocesses at a time.

    Returns one record per trial (per trial selected by ``only``, when given), in ``expand``
    order::

        {"run_id", "name", "status", "duration_s", "returncode", "previous"}

    ``status`` is the state of the trial when the sweep returns: ``"completed"`` or
    ``"failed"`` for a trial that was launched, ``"skipped"`` for one left alone because it is
    already completed (or because a live worker of another sweep is running it), ``"failed"``
    with ``returncode None`` for a run that had failed before and was not retried, and
    ``"dry_run"`` for one that would be launched. ``previous`` is what the store said before:
    ``None`` (new), ``"completed"``, ``"failed"``, ``"interrupted"``, ``"running"`` or
    ``"stale"`` (marked running, but its worker is gone). ``returncode`` is ``None`` exactly
    when no subprocess was started.

    A failed, interrupted or stale run is launched again only with ``retry_failed=True``. A
    stale run that is not retried is rewritten as failed in the store, so that nothing stays
    "running" forever. ``on_event`` receives ``{"event": "start" | "end" | "skip", "run_id",
    "name", "index", "total", ...}``; "skip" and "end" events also carry the record fields,
    "start" carries the worker ``pid``.

    Each worker's stdout and stderr are appended to ``<store>/<run_id>/log.txt`` after a one
    line header. If the sweep itself is interrupted or raises, running workers are stopped and
    their runs are recorded as failed before the exception propagates.
    """
    spec = load_spec(spec)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    trials = expand(spec)
    if only is not None:
        trials = [t for t in trials if only(t)]
    total = len(trials)
    emit = on_event if on_event is not None else (lambda event: None)
    env = _worker_env(spec["env"])

    records: list[dict | None] = [None] * total
    queue = deque(enumerate(trials))
    active: list[_Active] = []
    tmp: Path | None = None

    def ident(index: int, trial: Trial) -> dict:
        return {"run_id": trial.run_id, "name": trial.name, "index": index, "total": total}

    def close(index: int, trial: Trial, event: str | None, **fields: Any) -> None:
        """Store the record of a trial and, unless ``event`` is None, announce it."""
        records[index] = {"run_id": trial.run_id, "name": trial.name, **fields}
        if event is not None:
            emit({"event": event, **ident(index, trial), **fields})

    def unlaunched(status: str, previous: str | None) -> dict:
        return {"status": status, "duration_s": 0.0, "returncode": None, "previous": previous}

    try:
        while queue or active:
            while queue and len(active) < workers:
                index, trial = queue.popleft()
                previous = _previous(store, trial.run_id)
                if previous in ("completed", "running"):
                    close(index, trial, "skip", **unlaunched("skipped", previous))
                elif previous is not None and not retry_failed:
                    if previous == "stale" and not dry_run:
                        _mark_stale(store, trial.run_id)
                    close(index, trial, "skip", **unlaunched("failed", previous))
                elif dry_run:
                    close(index, trial, None, **unlaunched("dry_run", previous))
                else:
                    if tmp is None:
                        tmp = Path(tempfile.mkdtemp(prefix="runlab_sweep_"))
                    launched = _launch(spec, store, index, trial, previous, python, tmp, env)
                    active.append(launched)
                    emit({"event": "start", **ident(index, trial), "pid": launched.proc.pid})
            finished = [a for a in active if a.proc.poll() is not None]
            for a in finished:
                duration_s = round(time.monotonic() - a.t0, 3)
                status = _settle(spec, store, a, a.proc.returncode, duration_s)
                active.remove(a)  # only once settled, so an interrupt here still settles it below
                close(
                    a.index, a.trial, "end",
                    status=status, duration_s=duration_s, returncode=a.proc.returncode, previous=a.previous,
                )  # fmt: skip
            if active and not finished:
                time.sleep(POLL_INTERVAL_S)
    except BaseException as exc:
        _abort(active, interrupted=isinstance(exc, KeyboardInterrupt))
        for a in active:
            _settle(spec, store, a, a.proc.returncode, round(time.monotonic() - a.t0, 3))
        raise
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    return [r for r in records if r is not None]
