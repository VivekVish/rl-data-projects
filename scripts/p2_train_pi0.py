"""Train the starting policy pi0 (FLAN-T5-small, supervised on SAMSum references that meet the task format).

Usage: python scripts/p2_train_pi0.py [--steps N]
The checkpoint goes to runs/models/pi0 and the loss curve to the run store (group p2_setup).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace

from openeval.hf import set_threads
from openeval.paths import RUNS_DIR
from posttrain.sft import PI0_DIR, SFTConfig, train_pi0
from runlab.store import RunStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=SFTConfig().steps)
    args = ap.parse_args()
    set_threads()
    cfg = replace(SFTConfig(), steps=args.steps)
    store = RunStore(RUNS_DIR)
    with store.start("pi0_sft", asdict(cfg), group="p2_setup", tags={"stage": "pi0"}) as run:
        meta = train_pi0(cfg, PI0_DIR, log=lambda m: print(m, flush=True))
        for point in meta["curve"]:
            run.log(point["step"], **{k: v for k, v in point.items() if k != "step"})
        run.summary(
            val_nll_start=meta["curve"][0]["val_nll"],
            val_nll_end=meta["curve"][-1]["val_nll"],
            n_train_used=meta["n_train_used"],
            n_train_pool=meta["n_train_pool"],
            train_seconds=meta["train_seconds"],
            checkpoint=str(PI0_DIR),
        )
    print(f"pi0 saved to {PI0_DIR}")


if __name__ == "__main__":
    main()
