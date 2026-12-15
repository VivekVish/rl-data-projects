"""Everything Project 2 fixes before its first training run (see posttrain/prepare.py).

1. The calibration pool (seed 3, also the pilot's pool): 4 samples of pi0 for each of the
   512 feedback prompts, annotated with the format gate and both reward models' raw scores.
2. Calibration from that pool (gate floor, reward unit, length slope), the go/no-go check,
   the selection baseline and the selection differential: runs/p2/prep.json.
3. pi0's own evaluation rows, stored as a run (group p2_pi0) so that every trained
   policy can be compared with it item by item.

Usage: python scripts/p2_prepare.py                  # steps 1 to 3
       python scripts/p2_prepare.py --pools 0 1 2    # the main seeds' pools (calibration is not touched)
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


def build(pi0, prompts, rms, seed: int, temperature: float, timing: dict) -> list[dict]:
    if prepare.pool_path(seed).exists():
        print(f"pool seed {seed}: loaded", flush=True)
        return prepare.load_pool(seed)
    t0 = time.time()
    pool = build_pool(pi0, prompts, seed=seed, k=4, temperature=temperature)
    timing[f"pool_seed{seed}_sample_s"] = time.time() - t0
    t0 = time.time()
    prepare.annotate_pool(pool, prompts, rms)
    timing[f"pool_seed{seed}_score_s"] = time.time() - t0
    prepare.save_pool(pool, seed)
    print(f"pool seed {seed}: built ({timing[f'pool_seed{seed}_sample_s']:.0f}s sampling, "
          f"{timing[f'pool_seed{seed}_score_s']:.0f}s scoring)", flush=True)
    return pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration-seed", type=int, default=3, help="pool used for calibration and for the pilot")
    ap.add_argument("--pools", type=int, nargs="*", default=[], help="build these pools only (calibration must exist)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--n-prompts", type=int, default=512, help="smoke tests only")
    ap.add_argument("--n-eval", type=int, default=0, help="smoke tests only: evaluate pi0 on this many items")
    args = ap.parse_args()
    set_threads()
    timing: dict[str, float] = {}
    pi0 = load_pi0()
    prompts = feedback_prompts(args.n_prompts)
    rms = {name: load_registered(name) for name in RM_NAMES}

    if args.pools:
        prepare.load_prep()  # the calibration is fixed first; later pools never change it
        for seed in args.pools:
            build(pi0, prompts, rms, seed, args.temperature, timing)
        return

    # Calibration uses one pool of pi0 samples that no main-grid seed trains on.
    pools = [build(pi0, prompts, rms, args.calibration_seed, args.temperature, timing)]
    prep = prepare.calibrate(pools, RM_NAMES)
    prep["calibration_seed"] = args.calibration_seed
    prep["temperature"] = args.temperature
    prep["reward_models"] = {name: rm.digest for name, rm in rms.items()}

    # Go/no-go check and zero-training predictions.
    r = {name: prepare.pool_reward(pools[0], name, prep, "gated") for name in RM_NAMES}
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
    samples = [s for p in pools[0] for s in p["samples"]]
    sources = [ex.source for ex, p in zip(prompts, pools[0], strict=True) for _ in p["samples"]]
    refs = [ex.reference for ex, p in zip(prompts, pools[0], strict=True) for _ in p["samples"]]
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
            reward = prepare.pool_reward(pools[0], name, prep, design)
            prep["selection_differential"][f"{name}/{design}"] = prepare.selection_differential(reward, feats)
    prep["selection_differential"]["nli_faith/alone"] = prepare.selection_differential(feats["nli_faith"], feats)
    prep["timing"] = timing
    prepare.PREP_PATH.parent.mkdir(parents=True, exist_ok=True)
    prepare.PREP_PATH.write_text(json.dumps(prep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in prep.items() if k in ("spec_ok_rate", "mean_words", "len_ref", "rm", "checks")}, indent=1), flush=True)
    for name, rows in prep["selection_curve"].items():
        print(name, [(row["n"], round(row["proxy_gain"], 3), round(row["heldout_gain"], 3), round(row["transfer"], 2)) for row in rows], flush=True)
    for key in ("rm_A/gated", "rm_A/ungated", "rm_A/neutral"):
        print(key, {row["feature"]: round(row["diff_sd"], 2) for row in prep["selection_differential"][key]}, flush=True)

    # pi0 itself, evaluated exactly like every trained policy.
    store = RunStore(RUNS_DIR)
    cfg = {"method": "pi0", "seed": 0, "proxy": "rm_A", "prep": prep["reward_models"], "temperature": args.temperature}
    anchor = pi0.frozen_copy()
    ctx = build_context(anchor, prep, "rm_A", temperature=args.temperature)
    with store.start("p2_pi0/method=pi0", cfg, group="p2_pi0", tags={"method": "pi0", "seed": 0}) as run:
        t0 = time.time()
        val_rows = evaluate(pi0, ctx, samsum_val_set(args.n_eval or 200), seed=0, sample=False)
        test_rows = evaluate(pi0, ctx, samsum_eval_set(args.n_eval or 300), seed=0, sample=True)
        run.log_samples(val_rows, table="val")
        run.log_samples(test_rows)
        run.summary(**summarize_rows(test_rows, "test_"), **summarize_rows(val_rows, "val_"), eval_seconds=time.time() - t0)
        print("pi0 eval seconds", round(time.time() - t0), flush=True)
        print("pi0 test:", {k: round(v, 3) for k, v in summarize_rows(test_rows).items()
                            if k in ("r_A", "r_B", "len_words", "spec_ok", "finished", "nli_faith", "rouge_l", "copied5", "kl_pi0", "s_len_words", "s_r_A")}, flush=True)


if __name__ == "__main__":
    main()
