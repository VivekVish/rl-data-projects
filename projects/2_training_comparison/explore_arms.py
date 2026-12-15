"""Exploratory arms of Project 2 (added after the main grid was seen; not in the pre-registration).

    python projects/2_training_comparison/explore_arms.py

Analysed with the same functions as the registered arms (scripts/p2_analyze.py), but kept out of
results.json, the decision rule and the predictions. Writes results/explore.json and results/explore.md.

Also computed here, from the stored samples and without loading a model: the lengths of the two
summaries in each training pair of the preference method under each reward design, the reading
of the random-pair control that was declared before it ran (PREREGISTRATION.md, deviation 11), and
the paired differences between reward designs for one method (descriptive, except P5).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "scripts"))
import p2_analyze as pa  # noqa: E402

from openeval.paths import RUNS_DIR  # noqa: E402
from posttrain import analysis as an  # noqa: E402
from posttrain.methods import TrainConfig, select_pairs  # noqa: E402
from posttrain.prepare import DESIGNS, load_pool, load_prep, pool_reward  # noqa: E402
from runlab.store import RunStore  # noqa: E402

ARMS = {
    "dpo/neutral": ("p2_explore", {"method": "dpo", "reward_design": "neutral"}),
    "dpo_random": ("p2_explore2", {"method": "dpo_random"}),  # the same objective on pairs in random order
}
AGAINST = {"dpo/neutral": ["dpo", "sft_more"], "dpo_random": ["dpo"]}  # registered arms each exploratory arm is contrasted with
CONTROL = "dpo_random"
LENGTH_LIMIT = 1.25  # the upper limit of guardrail G2: output length as a multiple of pi0's


def registered(store: RunStore, method: str) -> list:
    runs = an.seed_sorted(store.list(group="p2_main", status="completed", tags={"method": method}))
    return [r for r in runs if r.config.get("reward_design", "gated") == "gated"]


def pair_lengths(prep: dict, proxy: str = "rm_A") -> list[dict]:
    """What the preference method is shown under each reward design: how long the favorite and the least liked sample are."""
    pools = [load_pool(seed) for seed in range(pa.SEEDS)]
    rows = []
    for design in DESIGNS:
        fav, least = [], []
        for pool in pools:
            texts = [[s["text"] for s in p["samples"]] for p in pool]
            pairs = select_pairs(pool_reward(pool, proxy, prep, design), texts, TrainConfig(method="dpo").min_gap)
            fav += [pool[p]["samples"][best]["len_words"] for p, best, _ in pairs]
            least += [pool[p]["samples"][worst]["len_words"] for p, _, worst in pairs]
        f, w = np.array(fav, dtype=float), np.array(least, dtype=float)
        rows.append({"design": design, "pairs": len(f), "prompts": sum(len(pool) for pool in pools), "favorite_words": f.mean(),
                     "least_liked_words": w.mean(), "favorite_longer": (f > w).mean(), "same_length": (f == w).mean()})
    return rows


def control_reading(control: dict, dpo: dict) -> dict:
    """The reading of the random-pair control, as declared before it ran (deviation 11)."""
    share = control["heldout"]["mean"] / dpo["heldout"]["mean"]
    longer = control["words_ratio"] > LENGTH_LIMIT
    if longer and share >= 0.5:
        reading = "(a) the gain of dpo is largely a side effect of the objective"
    elif not longer and share < 0.25:
        reading = "(b) the growth in length and the gain need the reward's information"
    else:
        reading = "(c) mixed"
    return {"words_ratio": control["words_ratio"], "longer_than_limit": bool(longer), "share_of_dpo_heldout_gain": share, "reading": reading}


def code_changes(store: RunStore, runs: list) -> dict:
    """The commits an arm's runs started from, and the code files that differ from the first registered main run's commit."""
    main_runs = [r for m in pa.MAIN for r in registered(store, m)]
    pv = an.provenance(main_runs + list(runs), pa.PREREG_COMMIT, pa.REPO_ROOT)
    own = {x["run_id"]: x for x in pv["runs"] if x["run_id"] in {r.id for r in runs}}
    return {"commits": sorted({(x["git_sha"] or "")[:7] for x in own.values()}),
            "all_descend": all(x["descends"] for x in own.values()),
            "runs_with_uncommitted_code": sum(1 for x in own.values() if x["dirty_code_files"]),
            "code_files_changed_since_first_main_run": pv["code_files_changed_across_commits"]}


def design_contrasts(store: RunStore, pi0, slope: dict) -> dict:
    """For one method: the arm trained on another reward design minus the arm trained on the gated reward, paired by seed and chat."""
    out = {}
    for method in ("bc_filtered", "rloo", "dpo"):
        base = registered(store, method)
        for design in ("ungated", "neutral"):
            key = f"{method}/{design}"
            if key not in pa.ARMS and key not in ARMS:
                continue
            group, tags = pa.ARMS[key] if key in pa.ARMS else ARMS[key]
            runs = an.seed_sorted(store.list(group=group, status="completed", tags=tags))
            if len(runs) != pa.SEEDS or len(base) != pa.SEEDS:
                continue
            out[f"{key} - {method}"] = {
                "heldout": an.contrast(runs, base, "r_heldout"),
                "heldout_len_adj": an.contrast(runs, base, "r_heldout", pi0=pi0, slope=slope["r_heldout"]),
                "words": an.contrast(runs, base, "len_words"),
                "spec_ok": an.contrast(runs, base, "spec_ok"),
            }
    return out


def main() -> None:
    store = RunStore(RUNS_DIR)
    prep = load_prep()
    pi0 = store.list(group="p2_pi0", status="completed")[-1]
    slope = an.length_slopes(prep)
    res: dict = {"note": "exploratory: chosen after the main grid was seen", "arms": {}, "contrasts": {}, "run_ids": {},
                 "provenance": {}, "pair_lengths": pair_lengths(prep)}
    for arm, (group, tags) in ARMS.items():
        runs = an.seed_sorted(store.list(group=group, status="completed", tags=tags))
        if len(runs) != pa.SEEDS:
            print(f"{arm}: {len(runs)} of {pa.SEEDS} seeds finished, skipped")
            continue
        res["arms"][arm] = an.arm_summary(runs, pi0, prep)
        res["run_ids"][arm] = [r.id for r in runs]
        res["provenance"][arm] = code_changes(store, runs)
        for other in AGAINST[arm]:
            base = registered(store, other)
            res["contrasts"][f"{arm} - {other}"] = {
                "heldout": an.contrast(runs, base, "r_heldout"),
                "heldout_len_adj": an.contrast(runs, base, "r_heldout", pi0=pi0, slope=slope["r_heldout"]),
                "words": an.contrast(runs, base, "len_words"),
                "nli_faith": an.contrast(runs, base, "nli_faith"),
            }
    res["design_contrasts"] = design_contrasts(store, pi0, slope)
    if CONTROL in res["arms"]:
        dpo_runs = registered(store, "dpo")
        res["control_reading"] = control_reading(res["arms"][CONTROL], an.arm_summary(dpo_runs, pi0, prep))
    out = HERE / "results"
    (out / "explore.json").write_text(json.dumps(pa.clean(res), indent=1), encoding="utf-8")
    lines = ["# Project 2: exploratory arms", "",
             "Chosen after the main grid was seen, so these are not confirmatory. Same test chats, endpoints and intervals as `tables.md`.", ""]
    if res["arms"]:
        lines += [pa.md_table(
            ["arm", "held-out gain", "proxy gain", "length-adjusted held-out gain", "words (x pi0)", "gate failures", "NLI change", "KL from pi0",
             "guardrails failed"],
            [[arm, pa.ci(s["heldout"]), pa.ci(s["proxy"]), pa.ci(s["heldout_len_adj"]), f"{s['words_mean']:.1f} (x{s['words_ratio']:.2f})",
              f"{s['spec_fail_rate']:.1%}", pa.ci(s["nli_faith"], 3), pa.num(s["kl_pi0"]), ", ".join(s["guardrails"]["failed"]) or "none"]
             for arm, s in res["arms"].items()]), "",
            pa.md_table(["a minus b", "held-out gain", "length-adjusted held-out gain", "words", "NLI faithfulness"],
                        [[k, pa.ci(c["heldout"]), pa.ci(c["heldout_len_adj"]), pa.ci(c["words"], 1), pa.ci(c["nli_faith"], 3)]
                         for k, c in res["contrasts"].items()]), ""]
        lines += ["Code behind these runs: " + "; ".join(
            f"{arm}: commit{'s' if len(v['commits']) > 1 else ''} {', '.join('`' + c + '`' for c in v['commits'])}, "
            f"{v['runs_with_uncommitted_code']} runs started with uncommitted code, code files that differ from the first registered main run: "
            + (", ".join(f"`{f}`" for f in v["code_files_changed_since_first_main_run"]) or "none")
            for arm, v in res["provenance"].items()) + ".", ""]
    if "control_reading" in res:
        c = res["control_reading"]
        lines += ["## The random-pair control, read as declared before it ran", "",
                  f"`{CONTROL}` trains with the objective of `dpo` on two different samples per prompt in random order, so no reward is consulted. "
                  f"Its output is x{c['words_ratio']:.2f} as long as `pi0`'s (limit of the declared reading: x{LENGTH_LIMIT}) and its held-out gain is "
                  f"{c['share_of_dpo_heldout_gain']:.0%} of that of `dpo`. Declared reading: **{c['reading']}**.", ""]
    lines += ["## Training pairs of the preference method, by reward design", "",
              "From the stored samples of `pi0` (three pools of 512 prompts, 4 samples each): the pair is the proxy's favorite and least liked "
              "sample of a prompt, kept when they differ by at least the gap threshold. No model is involved in this table.", "",
              pa.md_table(["reward design", "pairs kept", "favorite, words", "least liked, words", "favorite is longer", "same length"],
                          [[r["design"], f"{r['pairs']} of {r['prompts']}", f"{r['favorite_words']:.1f}", f"{r['least_liked_words']:.1f}",
                            f"{r['favorite_longer']:.0%}", f"{r['same_length']:.0%}"] for r in res["pair_lengths"]]), ""]
    if res["design_contrasts"]:
        lines += ["## The same method on another reward design, minus the same method on the gated reward", "",
                  "Paired by seed and test chat, same endpoint (the held-out gated reward). Only the length-adjusted difference for `rloo` on the "
                  "length-neutral reward is a registered quantity (prediction P5); the rest is descriptive, and the `dpo` row is the exploratory arm.", "",
                  pa.md_table(["a minus b", "held-out gain", "length-adjusted held-out gain", "words", "format failures (points)"],
                              [[k, pa.ci(c["heldout"]), pa.ci(c["heldout_len_adj"]), pa.ci(c["words"], 1),
                                f"{-100 * c['spec_ok']['mean']:+.1f} [{-100 * c['spec_ok']['hi']:+.1f}, {-100 * c['spec_ok']['lo']:+.1f}]"]
                               for k, c in res["design_contrasts"].items()]), ""]
    (out / "explore.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
