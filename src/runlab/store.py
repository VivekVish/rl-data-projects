"""Run registry: one directory per run, plain JSON and JSONL, no server.

Layout of ``<root>/<run_id>/``::

    run.json        identity, config, status, timing, environment, summary scalars, error
    metrics.jsonl   time series: {"step": 12, "t": 34.5, "split": "val", "reward": 0.31, ...}
    samples.jsonl   one row per evaluated item: {"item_id": "...", "output": "...", "rm": 0.4, ...}
    artifacts/      anything else the run wants to keep (tables, figures, small JSON)
    log.txt         stdout/stderr when the run was launched by ``runlab sweep``

Writing::

    store = RunStore("runs")
    with store.start("rloo", config, group="p2_main", tags={"method": "rloo", "seed": 0}) as run:
        run.log(step=0, split="val", reward=0.12)
        run.log_samples([{"item_id": "13862856", "output": "...", "rm_heldout": 0.4}])
        run.summary(rm_heldout=0.41)

Reading::

    view = store.get("rloo-3fa2c1d0")
    view.config, view.summary, view.metrics(), view.samples()

Run ids are deterministic (``<name>-<hash of config>``) so a sweep can tell that a
configuration has already been run. Samples are keyed by ``item_id`` so two runs can
be joined for a paired comparison.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .cache import _atomic_write_text, _jsonable, digest

__all__ = ["RunStore", "Run", "RunView", "RunExists", "SCHEMA_VERSION"]

SCHEMA_VERSION = 1
_TRACKED_PACKAGES = ("torch", "transformers", "datasets", "numpy", "scipy", "anthropic")


class RunExists(Exception):
    """Raised by :meth:`RunStore.start` when the run id already exists and ``exist="error"``."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(args: list[str], cwd: Path, strip: bool = True) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, timeout=5, encoding="utf-8", errors="replace"
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() if strip else out.stdout


def _porcelain_paths(status: str) -> list[str]:
    """Paths from ``git status --porcelain -z``. Each entry is ``XY path``, NUL-terminated, and a
    rename or copy is followed by one more entry holding the original path. Status must not be
    stripped: a leading space is the X column of the first entry (" M path")."""
    entries = status.split("\0")
    paths, i = [], 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        paths.append(entry[3:])
        if "R" in entry[:2] or "C" in entry[:2]:
            i += 1  # the original path of the rename or copy
    return paths


def capture_env(cwd: Path | None = None, exclude: Path | None = None) -> dict:
    """What is needed to interpret a result later: code version, library versions, machine.

    ``git_dirty`` answers "does the code differ from the commit": ``exclude`` (the run store
    itself, when it lives inside the repository) is left out, otherwise every run of a
    sweep would look dirty because the runs before it wrote their results.
    """
    cwd = cwd or Path.cwd()
    packages = {}
    for name in _TRACKED_PACKAGES:
        mod = sys.modules.get(name)
        if mod is not None:
            packages[name] = getattr(mod, "__version__", "?")
    sha = _git(["rev-parse", "HEAD"], cwd)
    args = ["status", "--porcelain", "-z"]
    top = _git(["rev-parse", "--show-toplevel"], cwd)
    if exclude is not None and top:
        try:
            inside = Path(exclude).resolve().relative_to(Path(top).resolve())
            args += ["--", ".", f":(top,exclude){inside.as_posix()}"]
        except ValueError:
            pass  # the store is outside the repository: nothing to exclude
    status = _git(args, top or cwd, strip=False)
    dirty_files = _porcelain_paths(status) if status else []
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "argv": list(sys.argv),
        "git_sha": sha,
        "git_dirty": bool(dirty_files) if status is not None else None,
        # which files differed, so a reader can tell an edited README from edited training code
        "git_dirty_files": dirty_files[:50],
        "packages": packages,
    }


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=_jsonable)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn final line of a run that is still writing or was killed
    return rows


class Run:
    """Writer handle for one run. Use as a context manager so failures are recorded."""

    def __init__(self, store: RunStore, meta: dict):
        self.store = store
        self.meta = meta
        self.id: str = meta["id"]
        self.dir: Path = store.root / self.id
        self.config: dict = meta["config"]
        self._t0 = time.time()
        self._closed = False

    # ---------------------------------------------------------------- logging
    def log(self, step: int | None = None, **metrics: Any) -> None:
        """Append one point to the metric time series."""
        rec = {"step": step, "t": round(time.time() - self._t0, 3), **metrics}
        with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(_dumps(rec) + "\n")

    def log_samples(self, rows: Iterable[dict], table: str = "samples") -> int:
        """Append per-item rows. Every row needs an ``item_id`` so runs can be joined."""
        n = 0
        with open(self.dir / f"{table}.jsonl", "a", encoding="utf-8") as f:
            for row in rows:
                if "item_id" not in row:
                    raise ValueError("each sample row needs an 'item_id' so runs can be joined")
                f.write(_dumps(row) + "\n")
                n += 1
        return n

    def summary(self, **scalars: Any) -> None:
        """Merge final scalar results into ``run.json``."""
        self.meta["summary"].update(json.loads(_dumps(scalars)))
        self._flush()

    def set_tags(self, **tags: Any) -> None:
        self.meta["tags"].update(tags)
        self._flush()

    def artifact_path(self, name: str) -> Path:
        path = self.dir / "artifacts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def save_json(self, name: str, obj: Any) -> Path:
        path = self.artifact_path(name)
        _atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=_jsonable))
        return path

    # -------------------------------------------------------------- lifecycle
    def _flush(self) -> None:
        _atomic_write_text(self.dir / "run.json", json.dumps(self.meta, indent=2, ensure_ascii=False, default=_jsonable))

    def finish(self, status: str = "completed", error: dict | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        self.meta["status"] = status
        self.meta["finished_at"] = _now()
        self.meta["duration_s"] = round(time.time() - self._t0, 3)
        self.meta["error"] = error
        self._flush()

    def __enter__(self) -> Run:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.finish("completed")
        else:
            status = "interrupted" if issubclass(exc_type, KeyboardInterrupt) else "failed"
            self.finish(
                status,
                error={
                    "type": exc_type.__name__,
                    "message": str(exc),
                    "traceback": "".join(traceback.format_exception(exc_type, exc, tb))[-8000:],
                },
            )
        return False  # never swallow the exception


class RunView:
    """Read-only access to a stored run."""

    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)
        self.meta: dict = json.loads((self.dir / "run.json").read_text(encoding="utf-8"))

    id = property(lambda self: self.meta["id"])
    name = property(lambda self: self.meta["name"])
    group = property(lambda self: self.meta.get("group"))
    tags = property(lambda self: self.meta.get("tags", {}))
    status = property(lambda self: self.meta.get("status"))
    config = property(lambda self: self.meta.get("config", {}))
    summary = property(lambda self: self.meta.get("summary", {}))
    error = property(lambda self: self.meta.get("error"))
    duration_s = property(lambda self: self.meta.get("duration_s"))

    def metrics(self) -> list[dict]:
        return _read_jsonl(self.dir / "metrics.jsonl")

    def samples(self, table: str = "samples") -> list[dict]:
        return _read_jsonl(self.dir / f"{table}.jsonl")

    def samples_by_id(self, table: str = "samples") -> dict[str, dict]:
        """Samples keyed by ``item_id`` (later rows win, so a resumed run can overwrite)."""
        return {str(r["item_id"]): r for r in self.samples(table)}

    def artifact(self, name: str) -> Path:
        return self.dir / "artifacts" / name

    def load_json(self, name: str) -> Any:
        return json.loads(self.artifact(name).read_text(encoding="utf-8"))

    def __repr__(self) -> str:
        return f"RunView({self.id!r}, status={self.status!r})"


class RunStore:
    """All runs under one root directory."""

    def __init__(self, root: str | os.PathLike = "runs"):
        self.root = Path(root)

    @staticmethod
    def run_id(name: str, config: dict) -> str:
        """Deterministic id: the same name and config always map to the same run."""
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        return f"{safe}-{digest(config, length=8)}"

    def start(
        self,
        name: str,
        config: dict,
        *,
        group: str | None = None,
        tags: dict | None = None,
        run_id: str | None = None,
        exist: str = "overwrite",
    ) -> Run:
        """Create a run directory and return a writer.

        ``exist`` controls what happens when the id is already present:
        ``"overwrite"`` (default) clears its logs and starts again, ``"error"`` raises
        :class:`RunExists`. Use :meth:`is_completed` first to skip finished work.
        """
        if exist not in ("overwrite", "error"):
            raise ValueError("exist must be 'overwrite' or 'error'")
        config = json.loads(_dumps(config))  # normalise to plain JSON types up front
        rid = run_id or self.run_id(name, config)
        run_dir = self.root / rid
        if (run_dir / "run.json").exists():
            if exist == "error":
                raise RunExists(rid)
            for stale in ("metrics.jsonl", "samples.jsonl"):
                if (run_dir / stale).exists():
                    (run_dir / stale).unlink()
        run_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema": SCHEMA_VERSION,
            "id": rid,
            "name": name,
            "group": group,
            "tags": dict(tags or {}),
            "status": "running",
            "config": config,
            "config_hash": digest(config, length=16),
            "created_at": _now(),
            "finished_at": None,
            "duration_s": None,
            "env": capture_env(exclude=self.root),
            "summary": {},
            "error": None,
        }
        run = Run(self, meta)
        run._flush()
        return run

    def exists(self, run_id: str) -> bool:
        return (self.root / run_id / "run.json").exists()

    def is_completed(self, run_id: str) -> bool:
        if not self.exists(run_id):
            return False
        try:
            return self.get(run_id).status == "completed"
        except (json.JSONDecodeError, OSError):
            return False

    def get(self, run_id: str) -> RunView:
        path = self.root / run_id
        if not (path / "run.json").exists():
            matches = [p for p in self.root.glob(f"{run_id}*") if (p / "run.json").exists()]
            if len(matches) == 1:
                path = matches[0]
            elif len(matches) > 1:
                raise KeyError(f"run id prefix {run_id!r} is ambiguous: {sorted(p.name for p in matches)}")
            else:
                raise KeyError(f"no run {run_id!r} under {self.root}")
        return RunView(path)

    def list(
        self,
        *,
        name: str | None = None,
        group: str | None = None,
        status: str | None = None,
        tags: dict | None = None,
    ) -> list[RunView]:
        """All runs matching the filters, oldest first."""
        out = []
        if not self.root.exists():
            return out
        for path in sorted(self.root.iterdir()):
            if not (path / "run.json").exists():
                continue
            try:
                view = RunView(path)
            except (json.JSONDecodeError, OSError):
                continue
            if name is not None and view.name != name:
                continue
            if group is not None and view.group != group:
                continue
            if status is not None and view.status != status:
                continue
            if tags and any(view.tags.get(k) != v for k, v in tags.items()):
                continue
            out.append(view)
        out.sort(key=lambda v: v.meta.get("created_at") or "")
        return out
