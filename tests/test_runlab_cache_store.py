import json
import multiprocessing as mp
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from runlab.cache import Cache, canonical_json, digest, source_fingerprint
from runlab.store import RunExists, RunStore, capture_env


# ----------------------------------------------------------------------------- keys
def test_canonical_json_is_order_independent_and_handles_numpy():
    a = {"b": 1, "a": [1, 2, {"z": 1, "y": 2}]}
    b = {"a": [1, 2, {"y": 2, "z": 1}], "b": 1}
    assert canonical_json(a) == canonical_json(b)
    assert digest({"x": np.float64(0.5), "n": np.int64(3)}) == digest({"x": 0.5, "n": 3})
    assert digest({"p": Path("a/b")}) == digest({"p": "a/b"})
    assert digest({"x": 1}) != digest({"x": 2})


def test_objects_without_stable_json_are_rejected():
    class Thing:
        pass

    with pytest.raises(TypeError, match="cache key"):
        digest({"model": Thing()})


def test_source_fingerprint_changes_with_code():
    def f(x):
        return x + 1

    def g(x):
        return x + 2

    assert source_fingerprint(f) == source_fingerprint(f)
    assert source_fingerprint(f) != source_fingerprint(g)


# ---------------------------------------------------------------------------- memo
def test_memo_computes_once_and_spec_change_recomputes(tmp_path):
    cache = Cache(tmp_path)
    calls = []

    def fn():
        calls.append(1)
        return {"value": len(calls)}

    assert cache.memo("stage", {"lr": 1e-4}, fn) == {"value": 1}
    assert cache.memo("stage", {"lr": 1e-4}, fn) == {"value": 1}
    assert cache.memo("stage", {"lr": 3e-4}, fn) == {"value": 2}
    assert len(calls) == 2
    assert Cache(tmp_path).memo("stage", {"lr": 1e-4}, fn) == {"value": 1}  # survives a new process
    specs = sorted(p.name for p in (tmp_path / "stage").glob("*.spec.json"))
    assert len(specs) == 2  # each hash is explainable from disk


def test_memo_recovers_from_corrupt_entry(tmp_path):
    cache = Cache(tmp_path)
    spec = {"a": 1}
    cache.memo("s", spec, lambda: 1)
    path = tmp_path / "s" / f"{digest(spec)}.json"
    path.write_text("{not json")
    assert cache.memo("s", spec, lambda: 2) == 2


# ----------------------------------------------------------------------------- map
def test_map_only_computes_missing_rows_and_preserves_order(tmp_path):
    cache = Cache(tmp_path)
    seen = []

    def compute(batch):
        seen.extend(batch)
        return [x * 10 for x in batch]

    spec = {"grader": "times10", "version": 1}
    assert cache.map("g", spec, [3, 1, 2], key_fn=lambda x: x, compute_batch=compute, batch_size=2) == [30, 10, 20]
    assert sorted(seen) == [1, 2, 3]
    seen.clear()
    # a new system adds two items: only those are computed, duplicates computed once
    out = cache.map("g", spec, [1, 4, 4, 2, 5], key_fn=lambda x: x, compute_batch=compute, batch_size=8)
    assert out == [10, 40, 40, 20, 50]
    assert sorted(seen) == [4, 5]
    assert cache.log[-1]["hits"] == 2 and cache.log[-1]["computed"] == 2
    # a different spec (e.g. a new grader version) shares nothing
    seen.clear()
    cache.map("g", {"grader": "times10", "version": 2}, [1], key_fn=lambda x: x, compute_batch=compute)
    assert seen == [1]


def test_map_resumes_after_crash_mid_run(tmp_path):
    cache = Cache(tmp_path)
    done = []

    def flaky(batch):
        if len(done) >= 4:
            raise RuntimeError("out of memory")
        done.extend(batch)
        return [x + 1 for x in batch]

    with pytest.raises(RuntimeError):
        cache.map("gen", {"m": "a"}, list(range(10)), key_fn=lambda x: x, compute_batch=flaky, batch_size=2)
    assert done == [0, 1, 2, 3]

    recomputed = []

    def fine(batch):
        recomputed.extend(batch)
        return [x + 1 for x in batch]

    out = Cache(tmp_path).map("gen", {"m": "a"}, list(range(10)), key_fn=lambda x: x, compute_batch=fine, batch_size=2)
    assert out == [x + 1 for x in range(10)]
    assert recomputed == [4, 5, 6, 7, 8, 9]  # the first two batches were kept


def test_map_ignores_torn_last_line_and_bad_batch_size(tmp_path):
    cache = Cache(tmp_path)
    spec = {"s": 1}
    cache.map("t", spec, ["a", "b"], key_fn=lambda x: x, compute_batch=lambda b: [s.upper() for s in b])
    table = tmp_path / "t" / f"{digest(spec)}.jsonl"
    with open(table, "a") as f:
        f.write('{"k": "deadbeef", "v": "half-writ')  # a writer died mid-line
    calls = []
    out = Cache(tmp_path).map(
        "t", spec, ["a", "b", "c"], key_fn=lambda x: x, compute_batch=lambda b: calls.extend(b) or [s.upper() for s in b]
    )
    assert out == ["A", "B", "C"] and calls == ["c"]
    with pytest.raises(ValueError, match="returned 1 values for 2 items"):
        cache.map("t", {"s": 2}, ["x", "y"], key_fn=lambda x: x, compute_batch=lambda b: ["only one"])


def test_map_skip_if_returns_but_does_not_persist_errors(tmp_path):
    cache = Cache(tmp_path)
    attempts = []

    def judge(batch):
        attempts.append(list(batch))
        return [{"_error": "RateLimitError"} if (x == "b" and len(attempts) == 1) else {"score": len(x)} for x in batch]

    kw = dict(key_fn=lambda x: x, compute_batch=judge, skip_if=lambda v: "_error" in v)
    first = cache.map("judge", {"m": 1}, ["a", "b", "c"], **kw)
    assert first == [{"score": 1}, {"_error": "RateLimitError"}, {"score": 1}]
    second = cache.map("judge", {"m": 1}, ["a", "b", "c"], **kw)
    assert second == [{"score": 1}, {"score": 1}, {"score": 1}]
    assert attempts == [["a", "b", "c"], ["b"]]  # only the failed row was retried


def test_map_disabled_cache_still_dedupes_and_orders(tmp_path):
    cache = Cache(tmp_path, enabled=False)
    calls = []
    out = cache.map("n", {}, [2, 1, 2], key_fn=lambda x: x, compute_batch=lambda b: calls.extend(b) or [x * 2 for x in b])
    assert out == [4, 2, 4] and sorted(calls) == [1, 2]
    assert not any(tmp_path.iterdir())


def _worker(args):
    root, start = args
    cache = Cache(root)
    return cache.map(
        "shared", {"v": 1}, list(range(start, start + 40)), key_fn=lambda x: x, compute_batch=lambda b: [x * x for x in b], batch_size=5
    )


def test_map_concurrent_writers_do_not_corrupt_table(tmp_path):
    with mp.get_context("spawn").Pool(3) as pool:
        results = pool.map(_worker, [(str(tmp_path), s) for s in (0, 20, 40)])
    assert results[0] == [x * x for x in range(0, 40)]
    table = next((tmp_path / "shared").glob("*.jsonl"))
    for line in table.read_text().splitlines():
        json.loads(line)  # every line is intact
    merged = Cache(tmp_path).map(
        "shared", {"v": 1}, list(range(80)), key_fn=lambda x: x, compute_batch=lambda b: pytest.fail("should be cached")
    )
    assert merged == [x * x for x in range(80)]


# --------------------------------------------------------------------------- store
def test_run_lifecycle_and_views(tmp_path):
    store = RunStore(tmp_path)
    config = {"method": "rloo", "lr": 3e-5, "seed": 0}
    with store.start("rloo", config, group="p2_main", tags={"method": "rloo", "seed": 0}) as run:
        run.log(step=0, split="val", reward=0.1)
        run.log(step=8, split="val", reward=np.float32(0.25))
        run.log_samples([{"item_id": "a", "output": "x", "rm": 0.5}, {"item_id": "b", "output": "y", "rm": 0.7}])
        run.summary(rm=0.6)
        run.save_json("table.json", {"k": [1, 2]})
        rid = run.id
    assert rid == RunStore.run_id("rloo", config) and rid.startswith("rloo-")
    view = store.get(rid)
    assert view.status == "completed" and view.summary == {"rm": 0.6}
    assert view.config == config and view.group == "p2_main"
    assert [m["reward"] for m in view.metrics()] == pytest.approx([0.1, 0.25])
    assert view.samples_by_id()["b"]["rm"] == 0.7
    assert view.load_json("table.json") == {"k": [1, 2]}
    assert view.meta["env"]["python"] and view.duration_s is not None
    assert store.is_completed(rid)
    assert store.get(rid[:8]).id == rid  # unique prefix lookup


def test_failed_run_records_traceback_and_does_not_swallow(tmp_path):
    store = RunStore(tmp_path)
    with pytest.raises(ZeroDivisionError):
        with store.start("boom", {"x": 1}) as run:
            run.log(step=0, loss=1.0)
            raise ZeroDivisionError("boom")
    view = store.get(run.id)
    assert view.status == "failed"
    assert view.error["type"] == "ZeroDivisionError" and "ZeroDivisionError" in view.error["traceback"]
    assert not store.is_completed(run.id)
    assert len(view.metrics()) == 1  # partial logs are kept for debugging


def test_same_config_same_id_and_rerun_semantics(tmp_path):
    store = RunStore(tmp_path)
    cfg = {"a": 1, "b": {"c": 2}}
    with store.start("r", cfg) as run:
        run.log_samples([{"item_id": "1", "v": 1}])
    assert RunStore.run_id("r", {"b": {"c": 2}, "a": 1}) == run.id  # key order does not matter
    assert RunStore.run_id("r", {"a": 2, "b": {"c": 2}}) != run.id
    with pytest.raises(RunExists):
        store.start("r", cfg, exist="error")
    with store.start("r", cfg) as again:  # overwrite clears stale rows
        again.log_samples([{"item_id": "2", "v": 2}])
    assert list(store.get(run.id).samples_by_id()) == ["2"]
    with pytest.raises(ValueError, match="item_id"):
        with store.start("bad", {}) as bad:
            bad.log_samples([{"v": 1}])


def test_list_filters(tmp_path):
    store = RunStore(tmp_path)
    for method in ("dpo", "rloo"):
        for seed in (0, 1):
            with store.start(method, {"seed": seed}, group="main", tags={"method": method, "seed": seed}):
                pass
    with store.start("pilot", {"x": 1}, group="pilot"):
        pass
    assert len(store.list()) == 5
    assert {v.name for v in store.list(group="main")} == {"dpo", "rloo"}
    assert len(store.list(tags={"method": "rloo"})) == 2
    assert len(store.list(tags={"method": "rloo", "seed": 1})) == 1
    assert store.list(status="failed") == []
    with pytest.raises(KeyError):
        store.get("nope")


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_capture_env_lists_dirty_files_exactly(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "runs").mkdir()

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    (repo / "src" / "model.py").write_text("a\n")
    (repo / "zz old.txt").write_text("b\n")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    clean = capture_env(repo, exclude=repo / "runs")
    assert clean["git_dirty"] is False and clean["git_dirty_files"] == []

    # " M src/model.py" sorts first, so git's output starts with a space: stripping it used to
    # cut the first path to "rc/model.py"
    (repo / "src" / "model.py").write_text("changed\n")
    git("mv", "zz old.txt", "zz new.txt")  # a rename, and a path with a space
    (repo / "notes.md").write_text("untracked\n")
    (repo / "runs" / "run.json").write_text("{}")  # the run store itself is left out
    env = capture_env(repo, exclude=repo / "runs")
    assert env["git_dirty"] is True
    assert sorted(env["git_dirty_files"]) == ["notes.md", "src/model.py", "zz new.txt"]
