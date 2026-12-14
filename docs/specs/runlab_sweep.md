# Spec: runlab sweeps (run many configurations, resumably)

Files you own: `src/runlab/sweep.py`, `src/runlab/worker.py`, `tests/test_runlab_sweep.py`.

`runlab` must not import torch or anything from `openeval` / `posttrain`. Read `src/runlab/store.py` and `src/runlab/cache.py` first.

Purpose: a researcher writes one function `entry(config: dict, run: runlab.store.Run) -> None` and one YAML file, and gets a grid of runs that is resumable (finished runs are skipped), failure-isolated (one crash does not stop the sweep, and the traceback is stored) and parallelizable on a small machine.

## Sweep spec (YAML or dict)
```yaml
name: p2_main                       # becomes the run "group"
entrypoint: posttrain.train:run     # "module:function" taking (config, run)
base:                               # config shared by all runs
  model: google/flan-t5-small
  steps: 64
grid:                               # cartesian product
  method: [sft_more, bc_filtered, dpo, rloo]
seeds: [0, 1, 2]                    # optional; adds config["seed"]
overrides:                          # optional; applied in order when all "when" items match
  - when: {method: rloo}
    set: {lr: 3.0e-5}
tags: [method, seed]                # optional; config keys copied into run tags (default: grid keys + "seed")
env: {RLDATA_THREADS: "2"}          # optional; extra environment for workers
```
```python
@dataclass(frozen=True)
class Trial:
    name: str          # run name: sweep name + compact "key=value" parts of the grid point, e.g. "p2_main/method=rloo/seed=0"
    config: dict       # fully resolved
    tags: dict
    run_id: str        # RunStore.run_id(name, config), deterministic

def load_spec(path_or_dict) -> dict
def expand(spec) -> list[Trial]     # deterministic order: grid keys in file order, seeds innermost
```
Validation errors must be clear (`entrypoint` missing or not `module:function`, an override whose `when` references an unknown key, duplicate run ids).

## Executor
```python
def run_sweep(spec, store: RunStore, *, workers=1, retry_failed=False, dry_run=False, only: Callable[[Trial], bool] | None = None,
              on_event: Callable[[dict], None] | None = None, python=sys.executable) -> list[dict]
```
- For each trial: if `store.is_completed(run_id)`, skip it (status `"skipped"`). If a run exists with status failed/interrupted/running, re-run it only when `retry_failed` is true or its status is `"running"` with no live process (treat stale `"running"` as failed: record `"stale"` and re-run only with `retry_failed`). New trials always run.
- Each trial runs in a fresh subprocess: `python -m runlab.worker --store <root> --entrypoint <ep> --name <name> --group <sweep name> --run-id <id> --config-file <tmp json> --tags-file <tmp json>`, with stdout and stderr appended to `<store>/<run_id>/log.txt` and `env` merged into the environment. Subprocess isolation is deliberate: memory is returned to the OS between runs and a segfault or OOM kill cannot take down the sweep.
- `workers > 1` runs that many subprocesses at a time (simple polling loop over `subprocess.Popen`; no thread pools needed).
- After a worker exits: if the run's status is not `"completed"` (crash, kill, non-zero exit), make sure `run.json` says `"failed"` with an `error` that includes the exit code and the last 40 lines of `log.txt`, without overwriting an error the worker already recorded.
- Returns one record per trial: `{"run_id", "name", "status": "completed" | "failed" | "skipped" | "dry_run", "duration_s", "returncode"}`. `on_event` receives `{"event": "start" | "end" | "skip", ...}` dicts for progress display.
- `dry_run=True` only lists what would run.

## Worker (`python -m runlab.worker`)
- Imports the entrypoint (`importlib`), opens the run with `store.start(name, config, group=..., tags=..., run_id=..., exist="overwrite")` inside a `with` block, calls `entry(config, run)`. Exceptions are recorded by the `Run` context manager and re-raised so the exit code is non-zero.
- The current working directory is added to `sys.path` so project-local modules resolve.

## Tests (fast, no ML)
Use a tiny entrypoint defined in a temp module on `sys.path`/`PYTHONPATH` (for example one that logs a metric equal to `config["x"] * 2`, sleeps a few milliseconds, and raises when `config.get("boom")`). Cover: `expand` order, tags, overrides, seeds, deterministic run ids, validation errors; a sweep of 4 trials completes and writes 4 completed runs with the right summaries; re-running skips all 4 (no subprocess started: check via `on_event` or durations); a failing trial is recorded as failed with a traceback and does not stop the others; `retry_failed=True` re-runs only the failed one; `workers=2` produces the same results; `dry_run`; a worker killed mid-run (entry calls `os._exit(3)`) ends with status failed and an error mentioning the return code; `log.txt` captures the worker's stdout.
