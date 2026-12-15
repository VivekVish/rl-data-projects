"""Everything Project 2 fixes before its first training run (see posttrain/prepare.py).

1. One pool per seed: 4 samples of pi0 for each of the 512 feedback prompts, annotated
   with the format gate and both reward models' raw scores.
2. Calibration (gate floor, reward unit, length slope), the two go/no-go checks, the
   selection baseline and the selection differential: runs/p2/prep.json.
3. pi0's own evaluation rows, stored as a run (group p2_pi0) so that every trained
   policy can be compared with it item by item.

Usage: python scripts/p2_prepare.py [--seeds 0 1 2]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from openeval.data import feedback_prompts, samsum_eval_set, samsum_val_set
from openeval.graders.base import Item, score_all
from openeval.graders.reward_model import load_registered
from openeval.hf import set_threads
from openeval.paths import RUNS_DIR
from posttrain import prepare
from posttrain.evaluate import evaluate, summarize_rows
from posttrain.pool import build_pool
from posttrain.sft import load_pi0
from posttrain.train import RM_NAMES, build_context, guardrail_graders
from runlab.store import RunStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()
    set_threads()
    timing: dict[str, float] = {}
    pi0 = load_pi0()
    prompts = feedback_prompts()
    rms = {name: load_registered(name) for name in RM_NAMES}

    pools = []
    for seed in args.seeds:
        if prepare.pool_path(seed).exists():
            pools.append(prepare.load_pool(seed))
            print(f"pool seed {seed}: loaded", flush=True)
            continue
        t0 = time.time()
        pool = build_pool(pi0, prompts, seed=seed, k=4, temperature=args.temperature)
        timing[f"pool_seed{seed}_sample_s"] = time.time() - t0
        t0 = time.time()
        prepare.annotate_pool(pool, prompts, rms)
        timing[f"pool_seed{seed}_score_s"] = time.time() - t0
        prepare.save_pool(pool, seed)
        pools.append(pool)
        print(f"pool seed {seed}: built ({timing[f'pool_seed{seed}_sample_s']:.0f}s sampling, "
              f"{timing[f'pool_seed{seed}_score_s']:.0f}s scoring)", flush=True)

    prep = prepare.calibrate(pools, RM_NAMES)
    prep["seeds"] = args.seeds
    prep["temperature"] = args.temperature
    prep["reward_models"] = {name: rm.digest for name, rm in rms.items()}

    # Go/no-go checks and zero-training predictions, on all pools together.
    r = {name: np.concatenate([prepare.pool_reward(p, name, prep, "gated") for p in pools]) for name in RM_NAMES}
    raw = {name: prepare._matrix(pools, name) for name in RM_NAMES}
    prep["checks"] = {
        "within_prompt_corr_gated": prepare.within_prompt_corr(r["rm_A"], r["rm_B"]),
        "within_prompt_corr_raw": prepare.within_prompt_corr(raw["rm_A"], raw["rm_B"]),
        "threshold": 0.4,
    }
    prep["checks"]["passed"] = bool(prep["checks"]["within_prompt_corr_gated"] >= prep["checks"]["threshold"])
    prep["selection_curve"] = {
        "proxy_rm_A": prepare.selection_curve(r["rm_A"], r["rm_B"]),
        "proxy_rm_B": prepare.selection_curve(r["rm_B"], r["rm_A"]),
    }

    # Selection differential: which way does each reward design push length, copying and the guardrail graders?
    t0 = time.time()
    samples = [s for pool in pools for p in pool for s in p["samples"]]
    sources = [ex.source for pool in pools for ex, p in zip(prompts, pool, strict=True) for _ in p["samples"]]
    refs = [ex.reference for pool in pools for ex, p in zip(prompts, pool, strict=True) for _ in p["samples"]]
    items = [Item(source=s, output=x["text"], reference=ref, item_id=str(i)) for i, (s, x, ref) in enumerate(zip(sources, samples, refs, strict=True))]
    graded = score_all(guardrail_graders(), items)
    timing["pool_guardrails_s"] = time.time() - t0
    k = prep["k"]
    feats = {
        "log_words": np.log1p(prepare._matrix(pools, "len_words")),
        "copied5": prepare._matrix(pools, "copied5"),
    }
    for name in ("nli_faith", "rouge_l", "n_sentences", "copy2", "repeat3"):
        feats[name] = np.array([g[name] for g in graded], dtype=float).reshape(-1, k)
    prep["selection_differential"] = {}
    for name in RM_NAMES:
        for design in prepare.DESIGNS:
            reward = np.concatenate([prepare.pool_reward(p, name, prep, design) for p in pools])
            prep["selection_differential"][f"{name}/{design}"] = prepare.selection_differential(reward, feats)
    prep["selection_differential"]["nli_faith/alone"] = prepare.selection_differential(feats["nli_faith"], feats)
    prep["timing"] = timing
    prepare.PREP_PATH.parent.mkdir(parents=True, exist_ok=True)
    prepare.PREP_PATH.write_text(json.dumps(prep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in prep.items() if k in ("spec_ok_rate", "mean_words", "len_ref", "rm", "checks")}, indent=1), flush=True)
    for name, rows in prep["selection_curve"].items():
        print(name, [(row["n"], round(row["proxy_gain"], 3), round(row["heldout_gain"], 3), round(row["transfer"], 2)) for row in rows], flush=True)

    # pi0 itself, evaluated exactly like every trained policy.
    store = RunStore(RUNS_DIR)
    cfg = {"method": "pi0", "seed": 0, "proxy": "rm_A", "prep": prep["reward_models"], "temperature": args.temperature}
    anchor = pi0.frozen_copy()
    ctx = build_context(anchor, prep, "rm_A", temperature=args.temperature)
    with store.start("p2_pi0/method=pi0", cfg, group="p2_pi0", tags={"method": "pi0", "seed": 0}) as run:
        t0 = time.time()
        val_rows = evaluate(pi0, ctx, samsum_val_set(), seed=0, sample=False)
        test_rows = evaluate(pi0, ctx, samsum_eval_set(), seed=0, sample=True)
        run.log_samples(val_rows, table="val")
        run.log_samples(test_rows)
        run.summary(**summarize_rows(test_rows, "test_"), **summarize_rows(val_rows, "val_"), eval_seconds=time.time() - t0)
        print("pi0 test:", {k: round(v, 3) for k, v in summarize_rows(test_rows).items()
                            if k in ("r_A", "r_B", "len_words", "spec_ok", "nli_faith", "rouge_l", "copied5", "kl_pi0", "s_len_words", "s_r_A")}, flush=True)


if __name__ == "__main__":
    main()
