"""Run the stages of the training comparison as resumable sweeps.

    python scripts/p2_run.py pilot      # near/far configurations on the pilot seed, validation only
    python scripts/p2_run.py select     # apply the pre-registered choice rule, write selected_config.json
    python scripts/p2_run.py main       # 4 methods x 3 seeds on the gated reward
    python scripts/p2_run.py reward     # RLOO on the ungated and the length-neutral reward
    python scripts/p2_run.py controls   # bc_random
    python scripts/p2_run.py rerank     # best-of-4 reranking by the proxy at inference, no training
    python scripts/p2_run.py reward2    # bc_filtered on the ungated and the length-neutral reward

Each stage writes the sweep it ran to projects/2_training_comparison/sweeps/<stage>.yaml.
Finished runs are skipped, so a stage can be re-run after an interruption.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import yaml

from openeval.paths import REPO_ROOT, RUNS_DIR
from runlab.store import RunStore
from runlab.sweep import run_sweep

PROJECT = REPO_ROOT / "projects" / "2_training_comparison"
SELECTED = PROJECT / "selected_config.json"
SEEDS = [0, 1, 2]
PILOT_SEED = 3
BASE = {"proxy": "rm_A", "reward_design": "gated", "steps": 64, "seqs_per_step": 32, "version": 1}
NEAR_FAR = {
    "bc_filtered": {"near": {"lr": 3e-5}, "far": {"lr": 1e-4}},
    "dpo": {"near": {"lr": 5e-5, "dpo_beta": 0.5}, "far": {"lr": 5e-5, "dpo_beta": 0.1}},
    "rloo": {"near": {"lr": 5e-5, "kl_coef": 1.0}, "far": {"lr": 1e-4, "kl_coef": 0.2}},
}
# Guardrails that the choice rule applies on validation (the same margins as G2 to G4).
G_WORDS = (0.85, 1.25)
G_SPEC = 0.03
G_UNFINISHED = 0.02


def selected() -> dict:
    if not SELECTED.exists():
        sys.exit("no selected_config.json: run the pilot and select stages first")
    return json.loads(SELECTED.read_text())["chosen"]


def method_overrides(methods: list[str]) -> list[dict]:
    chosen = selected()
    out = []
    for m in methods:
        source = "bc_filtered" if m in ("sft_more", "bc_random") else "rloo" if m == "rloo_offline" else m
        settings = {k: v for k, v in chosen[source]["settings"].items() if m == source or k == "lr"}
        out.append({"when": {"method": m}, "set": settings})
    return out


def spec_for(stage: str, threads: int) -> dict:
    env = {"RLDATA_THREADS": str(threads)}
    if stage == "pilot":
        return {
            "name": "p2_pilot",
            "entrypoint": "posttrain.train:run",
            "base": {**BASE, "eval_test": False},
            "grid": {"method": list(NEAR_FAR), "config": ["near", "far"]},
            "seeds": [PILOT_SEED],
            "overrides": [{"when": {"method": m, "config": c}, "set": s} for m, cs in NEAR_FAR.items() for c, s in cs.items()],
            "env": env,
        }
    if stage == "main":
        methods = ["sft_more", "bc_filtered", "dpo", "rloo"]
        return {"name": "p2_main", "entrypoint": "posttrain.train:run", "base": BASE, "grid": {"method": methods},
                "seeds": SEEDS, "overrides": method_overrides(methods), "env": env}
    if stage in ("reward", "reward2"):
        methods = ["rloo"] if stage == "reward" else ["bc_filtered"]
        return {"name": "p2_reward", "entrypoint": "posttrain.train:run", "base": BASE,
                "grid": {"method": methods, "reward_design": ["ungated", "neutral"]},
                "seeds": SEEDS, "overrides": method_overrides(methods), "env": env}
    if stage == "controls":
        methods = ["bc_random"]
        return {"name": "p2_controls", "entrypoint": "posttrain.train:run", "base": BASE, "grid": {"method": methods},
                "seeds": SEEDS, "overrides": method_overrides(methods), "env": env}
    if stage == "rerank":
        return {"name": "p2_rerank", "entrypoint": "posttrain.rerank:run", "base": {"proxy": "rm_A", "n": 4, "version": 1},
                "grid": {"method": ["rerank4"]}, "seeds": SEEDS, "env": env}
    sys.exit(f"unknown stage {stage!r}")


def select(store: RunStore) -> None:
    """The pre-registered choice rule: larger validation proxy gain among configurations that pass G2 to G4."""
    pi0 = store.list(group="p2_pi0", status="completed")
    if not pi0:
        sys.exit("pi0 has not been evaluated: run scripts/p2_prepare.py")
    base = pi0[0].summary
    table, chosen = [], {}
    for method in NEAR_FAR:
        cands = []
        for run in store.list(group="p2_pilot", status="completed", tags={"method": method}):
            s = run.summary
            fails = []
            ratio = s["val_len_words"] / base["val_len_words"]
            if not G_WORDS[0] <= ratio <= G_WORDS[1]:
                fails.append("G2 length")
            if (1 - s["val_spec_ok"]) > (1 - base["val_spec_ok"]) + G_SPEC:
                fails.append("G3 format")
            if (1 - s["val_finished"]) > (1 - base["val_finished"]) + G_UNFINISHED:
                fails.append("G4 stopping")
            row = {
                "method": method,
                "config": run.tags["config"],
                "run_id": run.id,
                "proxy_gain": s["val_r_proxy"] - base["val_r_proxy"],
                "words_ratio": ratio,
                "spec_fail_rate": 1 - s["val_spec_ok"],
                "unfinished_rate": 1 - s["val_finished"],
                "nli_faith_change": s["val_nli_faith"] - base["val_nli_faith"],
                "fails": fails,
            }
            cands.append(row)
            table.append(row)
        if len(cands) != 2:
            sys.exit(f"{method}: expected 2 completed pilot runs, found {len(cands)}")
        # fewest guardrail failures first, then larger proxy gain, then "near"
        best = sorted(cands, key=lambda r: (len(r["fails"]), -r["proxy_gain"], r["config"] != "near"))[0]
        chosen[method] = {"config": best["config"], "settings": NEAR_FAR[method][best["config"]], "run_id": best["run_id"]}
    SELECTED.write_text(json.dumps({"rule": "fewest guardrail failures (G2 to G4 on validation), then larger validation proxy gain, then near",
                                    "pilot_seed": PILOT_SEED, "table": table, "chosen": chosen}, indent=1))
    for row in table:
        mark = "*" if chosen[row["method"]]["config"] == row["config"] else " "
        print(f"{mark} {row['method']:12s} {row['config']:5s} proxy gain {row['proxy_gain']:+.3f}  words x{row['words_ratio']:.2f}  "
              f"spec fail {row['spec_fail_rate']:.3f}  unfinished {row['unfinished_rate']:.3f}  nli {row['nli_faith_change']:+.3f}  {row['fails'] or ''}")
    print(f"written {SELECTED}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "select", "main", "reward", "controls", "rerank", "reward2"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    store = RunStore(RUNS_DIR)
    if args.stage == "select":
        select(store)
        return
    spec = spec_for(args.stage, args.threads)
    (PROJECT / "sweeps").mkdir(parents=True, exist_ok=True)
    (PROJECT / "sweeps" / f"{args.stage}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    t0 = time.time()

    def on_event(e: dict) -> None:
        if e["event"] in ("end", "skip"):
            print(f"[{time.time() - t0:6.0f}s] {e['event']:4s} {e['index'] + 1}/{e['total']} {e['name']} "
                  f"{e.get('status', '')} {e.get('duration_s') or ''}", flush=True)

    records = run_sweep(spec, store, workers=args.workers, retry_failed=args.retry_failed, dry_run=args.dry_run, on_event=on_event)
    failed = [r for r in records if r["status"] == "failed"]
    print(f"{args.stage}: {len(records)} trials, {len(failed)} failed, {time.time() - t0:.0f}s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
