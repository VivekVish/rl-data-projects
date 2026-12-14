"""Content-addressed caching for expensive experiment stages.

Two levels, both stored as plain files under one directory:

* **Stage level** (:meth:`Cache.memo`): one JSON value per ``(namespace, spec)``.
  Use for "train this reward model" or "compute this table".
* **Row level** (:meth:`Cache.map`): one JSONL table per ``(namespace, spec)`` with one
  line per item. Use for "generate one output per prompt" or "grade one output".
  Only missing rows are computed, rows are appended as soon as each batch finishes,
  and a crash loses at most the batch in flight.

The ``spec`` is whatever determines the result besides the item itself: model id and
revision, decoding parameters, prompt template text, grader version, dtype. If any
of it changes, the key changes, so a stale result is never served. Specs are hashed
from canonical JSON; objects without a stable JSON form are rejected instead of
being stringified, because ``str(obj)`` often contains a memory address.

Typical use::

    cache = Cache("runs/_cache")
    scores = cache.map(
        "grade/reward_model",
        spec=grader.spec(),                      # model id, version, max_length, ...
        items=rows,
        key_fn=lambda r: (r["dialogue"], r["summary"]),
        compute_batch=grader.score_batch,        # list[item] -> list[json value]
        batch_size=32,
    )
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

__all__ = ["Cache", "canonical_json", "digest", "source_fingerprint"]

_MISSING = object()


def _jsonable(obj: Any) -> Any:
    """``json.dumps`` default hook: convert the few stable non-JSON types, reject the rest."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(_jsonable(x) if not isinstance(x, (str, int, float, bool)) else x for x in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    # numpy scalars and arrays, without importing numpy here
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    raise TypeError(
        f"{type(obj).__name__} has no stable JSON form and cannot be part of a cache key. "
        "Put the values that determine the result (ids, parameters, text) in the spec instead."
    )


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, non-ASCII preserved."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_jsonable)


def digest(obj: Any, length: int = 16) -> str:
    """Short hex SHA-256 of the canonical JSON of ``obj``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:length]


def source_fingerprint(*objects: Any) -> str:
    """Hash of the source code of functions/classes, to put in a spec.

    Including it means editing the code of a stage invalidates that stage's cache
    without anyone remembering to bump a version string.
    """
    parts = []
    for obj in objects:
        try:
            parts.append(inspect.getsource(obj))
        except (OSError, TypeError):
            parts.append(repr(getattr(obj, "__qualname__", obj)))
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:12]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class _Table:
    """Append-only JSONL table: ``{"k": key, "v": value}`` per line, last write wins."""

    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[str, Any] = {}
        self._loaded_bytes = 0
        self.refresh()

    def refresh(self) -> None:
        """Read rows appended since the last read (possibly by another process)."""
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self._loaded_bytes)
            data = f.read()
        # only consume complete lines; a torn final line is left for the next refresh
        end = data.rfind(b"\n") + 1
        for line in data[:end].splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                self.rows[rec["k"]] = rec["v"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue  # a corrupted line is treated as a miss, never as a result
        self._loaded_bytes += end

    def append(self, items: Sequence[tuple[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(
            json.dumps({"k": k, "v": v}, ensure_ascii=False, default=_jsonable) + "\n" for k, v in items
        ).encode("utf-8")
        # one write() on an O_APPEND descriptor: concurrent writers do not interleave
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        for k, v in items:
            self.rows[k] = v


class Cache:
    """File-backed cache rooted at ``root``. Safe to share between processes."""

    def __init__(self, root: str | os.PathLike, *, enabled: bool = True):
        self.root = Path(root)
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        self._tables: dict[Path, _Table] = {}
        self.log: list[dict] = []  # one record per map()/memo() call, for run metadata

    # ------------------------------------------------------------------ helpers
    def _dir(self, namespace: str) -> Path:
        safe = namespace.strip("/").replace("..", "_")
        return self.root / safe

    def _write_spec(self, namespace: str, key: str, spec: Any) -> None:
        """Keep the human-readable spec next to the data so a hash can be explained."""
        path = self._dir(namespace) / f"{key}.spec.json"
        if not path.exists():
            _atomic_write_text(path, json.dumps(spec, indent=2, sort_keys=True, ensure_ascii=False, default=_jsonable))

    def _table(self, namespace: str, spec: Any) -> _Table:
        key = digest(spec)
        path = self._dir(namespace) / f"{key}.jsonl"
        table = self._tables.get(path)
        if table is None:
            table = self._tables[path] = _Table(path)
            self._write_spec(namespace, key, spec)
        else:
            table.refresh()
        return table

    def _record(self, kind: str, namespace: str, hits: int, misses: int, seconds: float) -> None:
        self.hits += hits
        self.misses += misses
        self.log.append(
            {"kind": kind, "namespace": namespace, "hits": hits, "computed": misses, "seconds": round(seconds, 3)}
        )

    # --------------------------------------------------------------- stage level
    def memo(self, namespace: str, spec: Any, fn: Callable[[], Any]) -> Any:
        """Return the cached JSON value for ``(namespace, spec)``, computing it once with ``fn``."""
        key = digest(spec)
        path = self._dir(namespace) / f"{key}.json"
        start = time.perf_counter()
        if self.enabled and path.exists():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))["value"]
                self._record("memo", namespace, 1, 0, time.perf_counter() - start)
                return value
            except (json.JSONDecodeError, KeyError):
                pass  # unreadable entry: recompute and overwrite
        value = fn()
        if self.enabled:
            _atomic_write_text(path, json.dumps({"value": value}, ensure_ascii=False, default=_jsonable))
            self._write_spec(namespace, key, spec)
        self._record("memo", namespace, 0, 1, time.perf_counter() - start)
        return value

    def path_for(self, namespace: str, spec: Any, suffix: str = "") -> Path:
        """Deterministic path for a large artifact (a checkpoint directory, an ``.npy`` file).

        The caller checks existence and writes the artifact; the spec is recorded alongside.
        """
        key = digest(spec)
        self._write_spec(namespace, key, spec)
        return self._dir(namespace) / f"{key}{suffix}"

    # ----------------------------------------------------------------- row level
    def map(
        self,
        namespace: str,
        spec: Any,
        items: Iterable[Any],
        *,
        key_fn: Callable[[Any], Any],
        compute_batch: Callable[[list[Any]], Sequence[Any]],
        batch_size: int = 32,
        progress: Callable[[int, int], None] | None = None,
        skip_if: Callable[[Any], bool] | None = None,
    ) -> list[Any]:
        """Apply ``compute_batch`` to the items not already cached; return values in input order.

        ``key_fn(item)`` must return something JSON-serializable that identifies the
        item's inputs (for example ``(dialogue, summary)``). Duplicate items within one
        call are computed once. Values must be JSON-serializable.

        ``skip_if(value)`` marks values that must not be persisted (for example a row
        recording a transient API error). They are returned to the caller for this call
        and recomputed on the next one, so an infrastructure failure is never cached as
        if it were a result.
        """
        items = list(items)
        keys = [digest(key_fn(it), length=24) for it in items]
        start = time.perf_counter()
        if not self.enabled:
            values: dict[str, Any] = {}
            todo = list(dict.fromkeys(keys))
            first = {k: i for i, k in reversed(list(enumerate(keys)))}
            for s in range(0, len(todo), batch_size):
                chunk = todo[s : s + batch_size]
                out = list(compute_batch([items[first[k]] for k in chunk]))
                if len(out) != len(chunk):
                    raise ValueError(f"compute_batch returned {len(out)} values for {len(chunk)} items")
                values.update(zip(chunk, out, strict=True))
                if progress:
                    progress(min(s + batch_size, len(todo)), len(todo))
            self._record("map", namespace, 0, len(todo), time.perf_counter() - start)
            return [values[k] for k in keys]

        table = self._table(namespace, spec)
        first_index: dict[str, int] = {}
        for i, k in enumerate(keys):
            if k not in table.rows and k not in first_index:
                first_index[k] = i
        todo = list(first_index)
        transient: dict[str, Any] = {}  # values computed now but deliberately not persisted
        for s in range(0, len(todo), batch_size):
            chunk = todo[s : s + batch_size]
            out = list(compute_batch([items[first_index[k]] for k in chunk]))
            if len(out) != len(chunk):
                raise ValueError(f"compute_batch returned {len(out)} values for {len(chunk)} items")
            pairs = list(zip(chunk, out, strict=True))
            if skip_if is not None:
                transient.update((k, v) for k, v in pairs if skip_if(v))
                pairs = [(k, v) for k, v in pairs if k not in transient]
            if pairs:
                table.append(pairs)
            if progress:
                progress(min(s + batch_size, len(todo)), len(todo))
        distinct = len(set(keys))
        self._record("map", namespace, distinct - len(todo), len(todo), time.perf_counter() - start)
        return [transient[k] if k in transient else table.rows[k] for k in keys]

    # ------------------------------------------------------------------- reports
    def summary(self) -> dict:
        """Totals for this process, to store in run metadata."""
        return {"hits": self.hits, "computed": self.misses, "calls": list(self.log)}

    def disk_usage(self) -> list[dict]:
        """Per-namespace entry counts and bytes, for ``runlab cache``."""
        out = []
        if not self.root.exists():
            return out
        by_ns: dict[str, dict] = {}
        for path in self.root.rglob("*"):
            if not path.is_file() or path.name.endswith(".spec.json") or path.name.endswith(".tmp"):
                continue
            ns = str(path.parent.relative_to(self.root))
            rec = by_ns.setdefault(ns, {"namespace": ns, "entries": 0, "bytes": 0})
            rec["entries"] += 1
            rec["bytes"] += path.stat().st_size
        out.extend(sorted(by_ns.values(), key=lambda r: r["namespace"]))
        return out
