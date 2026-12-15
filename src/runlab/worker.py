"""Run one trial of a sweep in its own process: ``python -m runlab.worker ...``.

Launched by :func:`runlab.sweep.run_sweep`, one fresh interpreter per trial, so that memory
is returned to the OS between runs and a hard crash cannot take down the sweep::

    python -m runlab.worker --store runs --entrypoint posttrain.train:run \\
        --name p2_main/method=rloo/seed=0 --group p2_main --run-id <id> \\
        --config-file config.json --tags-file tags.json

The entrypoint is imported before the run is opened, so that the library versions it pulls
in (torch, transformers) are captured in the run's ``env``. The run is opened with
``exist="overwrite"`` and the entry is called inside the ``with`` block: an exception is
recorded in ``run.json`` by the ``Run`` context manager and re-raised, so the exit code is
non-zero and the traceback also reaches the log.
"""

from __future__ import annotations

import argparse
import copy
import faulthandler
import importlib
import json
import os
import socket
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

from .cache import _atomic_write_text
from .store import RunStore

__all__ = ["load_entrypoint", "main", "WORKER_FILE"]

WORKER_FILE = "worker.json"  # read by runlab.sweep to tell a live "running" run from a stale one


def load_entrypoint(entrypoint: str) -> Callable:
    """Resolve ``"module:function"`` (the function part may be dotted) to the callable."""
    module_name, sep, attr = entrypoint.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"entrypoint {entrypoint!r} is not of the form 'module:function'")
    obj = importlib.import_module(module_name)
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise AttributeError(f"entrypoint {entrypoint!r}: module {module_name!r} has no attribute {attr!r}") from None
    if not callable(obj):
        raise TypeError(f"entrypoint {entrypoint!r} is not callable")
    return obj


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m runlab.worker", description="Run one trial of a sweep.")
    parser.add_argument("--store", required=True, help="root directory of the run store")
    parser.add_argument("--entrypoint", required=True, help="'module:function' taking (config, run)")
    parser.add_argument("--name", required=True, help="run name")
    parser.add_argument("--group", default=None, help="run group (the sweep name)")
    parser.add_argument("--run-id", default=None, help="run id (default: derived from name and config)")
    parser.add_argument("--config-file", required=True, help="JSON file holding the resolved config")
    parser.add_argument("--tags-file", default=None, help="JSON file holding the run tags")
    args = parser.parse_args(argv)

    faulthandler.enable()  # a segfault leaves a Python traceback in the log
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)  # project-local modules resolve, even with PYTHONSAFEPATH set

    config = json.loads(Path(args.config_file).read_text(encoding="utf-8"))
    tags = json.loads(Path(args.tags_file).read_text(encoding="utf-8")) if args.tags_file else {}
    store = RunStore(args.store)
    run_id = args.run_id or store.run_id(args.name, config)
    _atomic_write_text(
        store.root / run_id / WORKER_FILE,
        json.dumps(
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        ),
    )

    def open_run():
        return store.start(args.name, config, group=args.group, tags=tags, run_id=run_id, exist="overwrite")

    try:
        entry = load_entrypoint(args.entrypoint)
    except Exception:
        with open_run():  # record the import failure as this run's error, with its traceback
            raise
    with open_run() as run:
        # A copy, so that an entry which edits its config cannot change the stored one.
        entry(copy.deepcopy(run.config), run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
