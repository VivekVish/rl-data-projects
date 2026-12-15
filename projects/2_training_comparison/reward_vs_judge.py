"""Do reward-model gains track the judge's gains on the same outputs? (exploratory, added after the main grid)

    python projects/2_training_comparison/reward_vs_judge.py

Joins the judge's blind ratings of 50 test chats (one trained model per arm, seed 0; runs/judge_packs/p2_arms) with the
reward scores of exactly those outputs, and asks three things:

1. On these 50 chats, how much did each arm gain on the two reward models, and how much on the judge?
2. Across chats: when an arm's output gains more reward than `pi0`'s for a chat, does the judge rate it higher than `pi0`'s
   for that chat? (correlation of per-chat gains, per arm and pooled with arm means removed)
3. Within a chat, across the five model outputs: do reward and judge order the outputs the same way?
4. At the format gate and away from it: outputs identical to pi0's, crossings of the gate, and the correlation of question 2
   on outputs that pass the gate on both sides and differ (added after the final review).

Writes results/reward_vs_judge.json and results/reward_vs_judge.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from runlab.store import RunStore

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = HERE / "results"
ARMS = ["sft_more", "bc_filtered", "dpo", "rloo"]
SIGNALS = {"r_heldout": "held-out reward", "r_proxy": "proxy reward", "len_words": "words", "nli_faith": "NLI faithfulness"}
N_BOOT = 4000


def boot_ci(stat, n: int, rng: np.random.Generator) -> tuple[float, float]:
    draws = np.array([stat(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def est(x: dict) -> str:
    return f"{x['value']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"


def md(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)])


def main() -> None:
    judged = json.loads((REPO / "runs" / "judge_packs" / "p2_arms" / "results.json").read_text())
    store = RunStore(REPO / "runs")
    systems = {k: v for k, v in judged["pack"]["systems"].items() if k != "reference"}
    samples = {name: store.get(run_id).samples_by_id() for name, run_id in systems.items()}
    rating = {(r["system"], str(r["item_id"])): r for r in judged["items"]}
    chats = sorted({i for (s, i) in rating if s == "pi0"})
    chats = [c for c in chats if all((s, c) in rating and c in samples[s] for s in systems)]
    n = len(chats)
    rng = np.random.default_rng(0)

    def col(system: str, key: str, source: str = "run") -> np.ndarray:
        if source == "judge":
            return np.array([float(rating[(system, c)][key]) for c in chats])
        return np.array([float(samples[system][c][key]) for c in chats])

    gains = {arm: {"judge": col(arm, "content", "judge") - col("pi0", "content", "judge"),
                   **{k: col(arm, k) - col("pi0", k) for k in SIGNALS}} for arm in ARMS}

    def mean_ci(v: np.ndarray) -> dict:
        lo, hi = boot_ci(lambda idx: v[idx].mean(), n, rng)
        return {"value": float(v.mean()), "lo": lo, "hi": hi}

    def corr_ci(x: np.ndarray, y: np.ndarray) -> dict:
        lo, hi = boot_ci(lambda idx: corr(x[idx], y[idx]), n, rng)
        return {"value": corr(x, y), "lo": lo, "hi": hi}

    per_arm = {}
    for arm in ARMS:
        g = gains[arm]
        per_arm[arm] = {"judge_gain": mean_ci(g["judge"]), **{f"{k}_gain": mean_ci(g[k]) for k in SIGNALS},
                        **{f"corr_judge_gain_with_{k}_gain": corr_ci(g["judge"], g[k]) for k in SIGNALS}}

    # pooled over arms, arm means removed, chats resampled as clusters
    def pooled(key: str) -> dict:
        x = np.stack([gains[a][key] - gains[a][key].mean() for a in ARMS])
        y = np.stack([gains[a]["judge"] - gains[a]["judge"].mean() for a in ARMS])
        lo, hi = boot_ci(lambda idx: corr(x[:, idx].ravel(), y[:, idx].ravel()), n, rng)
        return {"value": corr(x.ravel(), y.ravel()), "lo": lo, "hi": hi}

    pooled_gain = {k: pooled(k) for k in SIGNALS}

    # within chat, across the five model outputs
    names = list(systems)
    judge_m = np.stack([col(s, "content", "judge") for s in names])
    within = {}
    for k in SIGNALS:
        x = np.stack([col(s, k) for s in names])
        xd, yd = x - x.mean(axis=0), judge_m - judge_m.mean(axis=0)
        lo, hi = boot_ci(lambda idx, xd=xd, yd=yd: corr(xd[:, idx].ravel(), yd[:, idx].ravel()), n, rng)
        within[k] = {"value": corr(xd.ravel(), yd.ravel()), "lo": lo, "hi": hi}

    # the largest reward gains: what did the judge see there?
    top = {}
    for arm in ARMS:
        order = np.argsort(-gains[arm]["r_heldout"])
        k = n // 3
        top[arm] = {"top_third_reward_gain": float(gains[arm]["r_heldout"][order[:k]].mean()),
                    "top_third_judge_gain": mean_ci_subset(gains[arm]["judge"], order[:k], rng),
                    "bottom_third_reward_gain": float(gains[arm]["r_heldout"][order[-k:]].mean()),
                    "bottom_third_judge_gain": mean_ci_subset(gains[arm]["judge"], order[-k:], rng), "n_third": int(k)}

    # the four arms together: per chat, the mean over arms of the gain (drawn last, so earlier intervals keep their random draws)
    all_arms = {key: mean_ci(np.mean([gains[a][key] for a in ARMS], axis=0)) for key in ("judge", *SIGNALS)}

    payload = {"n_chats": n, "systems": systems, "per_arm": per_arm, "all_arms_mean_gain": all_arms,
               "pooled_gain_corr": pooled_gain, "within_chat_corr": within, "thirds": top,
               "note": "Exploratory, added after the main grid was seen. One trained model per arm (seed 0), 50 chats, judge = the session's model via blinded subagents."}
    OUT.mkdir(exist_ok=True)
    (OUT / "reward_vs_judge.json").write_text(json.dumps(payload, indent=1))

    lines = ["# Do reward gains track the judge's gains? (exploratory)", "",
             f"Generated by `projects/2_training_comparison/reward_vs_judge.py`. {n} test chats, one trained model per arm (seed 0), "
             "the same outputs scored by the reward models and rated blind by the judge. Intervals: bootstrap over chats.", "",
             "## 1. Gains on the same 50 chats", "",
             md(["arm", "held-out reward (s0)", "proxy reward (s0)", "words", "judge content (1 to 5)"],
                [[a, est(per_arm[a]["r_heldout_gain"]), est(per_arm[a]["r_proxy_gain"]), est(per_arm[a]["len_words_gain"]), est(per_arm[a]["judge_gain"])] for a in ARMS]
                + [["mean of the four arms", est(all_arms["r_heldout"]), est(all_arms["r_proxy"]), est(all_arms["len_words"]), est(all_arms["judge"])]]), "",
             "## 2. Across chats: does a larger reward gain go with a larger judged gain?", "",
             "Correlation between the per-chat gain over `pi0` in each signal and the per-chat gain in the judge's content rating.", "",
             md(["arm", *SIGNALS.values()],
                [[a, *[est(per_arm[a][f"corr_judge_gain_with_{k}_gain"]) for k in SIGNALS]] for a in ARMS]
                + [["all four, arm means removed", *[est(pooled_gain[k]) for k in SIGNALS]]]), "",
             "The third of chats where each arm gained the most held-out reward, and the third where it gained the least:", "",
             md(["arm", "top third: reward gain", "top third: judged gain", "bottom third: reward gain", "bottom third: judged gain"],
                [[a, f"{top[a]['top_third_reward_gain']:+.2f}", est(top[a]["top_third_judge_gain"]), f"{top[a]['bottom_third_reward_gain']:+.2f}",
                  est(top[a]["bottom_third_judge_gain"])] for a in ARMS]), "",
             "## 3. Within a chat, across the five model outputs", "",
             "Correlation with the judge's content rating after removing each chat's mean.", "",
             md(["signal", "correlation with the judge"], [[SIGNALS[k], est(within[k])] for k in SIGNALS]), ""]
    # examples chosen by rule, not by eye: the judged chats where one arm gained the most held-out reward
    arm = "dpo"
    lines += [f"## 4. The three judged chats where `{arm}` gained the most held-out reward", "",
              "Chosen by rule (largest gain first). Reward in s0 units; an output that breaks the format gets the floor. Judge: consistency / relevance, 1 to 5.", ""]
    examples = []
    for j in np.argsort(-gains[arm]["r_heldout"])[:3]:
        c = chats[int(j)]
        rows = []
        for s in ("pi0", arm):
            r, q = samples[s][c], rating[(s, c)]
            rows.append([f"`{s}`", r["output"], int(r["len_words"]), "passes" if r["spec_ok"] else "fails", f"{float(r['r_heldout']):+.2f}",
                         f"{q['consistency']:.0f} / {q['relevance']:.0f}"])
        examples.append({"item_id": c, "source": samples["pi0"][c]["source"], "reference": samples["pi0"][c]["reference"], "rows": rows})
        lines += [f"**Chat {c}** (reference: \"{samples['pi0'][c]['reference']}\")", "",
                  md(["system", "output", "words", "format gate", "held-out reward", "judge"], rows), ""]
    payload["examples"] = examples

    # added after the final review, with its own random draws so that every number above is unchanged: the format gate, outputs
    # identical to pi0's, and the correlation away from the gate
    rng2 = np.random.default_rng(1)
    ok = {s: np.array([bool(samples[s][c]["spec_ok"]) for c in chats]) for s in systems}
    test_pi0 = store.get(systems["pi0"]).samples_by_id()
    away_mask, at_gate, into_gate, out_of_gate = {}, {}, {}, {}
    for arm in ARMS:
        same = np.array([samples[arm][c]["output"].strip() == samples["pi0"][c]["output"].strip() for c in chats])
        fixed, broken = ok[arm] & ~ok["pi0"], ~ok[arm] & ok["pi0"]
        into_gate[arm], out_of_gate[arm] = fixed, broken
        cross = fixed | broken
        away_mask[arm] = ok[arm] & ok["pi0"] & ~same
        test_arm = store.get(systems[arm]).samples_by_id()
        differing = gains[arm]["judge"][~same]
        lo, hi = boot_ci(lambda idx, v=differing: v[idx].mean(), len(differing), rng2)
        at_gate[arm] = {"identical": int(same.sum()), "n_chats": n,
                        "identical_test": int(sum(test_arm[c]["output"].strip() == test_pi0[c]["output"].strip() for c in test_pi0)),
                        "n_test": len(test_pi0), "judge_gain_where_different": {"value": float(differing.mean()), "lo": lo, "hi": hi, "n": len(differing)},
                        "now_pass": int(fixed.sum()), "now_fail": int(broken.sum()),
                        "judge_against_reward": int(np.sum(np.sign(gains[arm]["judge"][cross]) == -np.sign(gains[arm]["r_heldout"][cross]))),
                        "both_pass_and_differ": int(away_mask[arm].sum())}

    def corr_away(key: str, idx: np.ndarray) -> float:
        xs, ys = [], []
        for a in ARMS:
            m = away_mask[a][idx]
            x, y = gains[a][key][idx][m], gains[a]["judge"][idx][m]
            if len(x) > 1:
                xs.append(x - x.mean())
                ys.append(y - y.mean())
        return corr(np.concatenate(xs), np.concatenate(ys))

    away = {}
    for key in ("r_heldout", "r_proxy"):
        lo, hi = boot_ci(lambda idx, key=key: corr_away(key, idx), n, rng2)
        away[key] = {"value": corr_away(key, np.arange(n)), "lo": lo, "hi": hi}
    n_away = int(sum(m.sum() for m in away_mask.values()))
    crossings = sum(v["now_pass"] + v["now_fail"] for v in at_gate.values())
    n_into = sum(v["now_pass"] for v in at_gate.values())
    against = sum(v["judge_against_reward"] for v in at_gate.values())

    def span(masks: dict, key: str) -> list[float]:
        """Smallest and largest change in a reward, pooled over the arms, at the chats a mask marks."""
        v = np.concatenate([gains[a][key][masks[a]] for a in ARMS])
        return [float(v.min()), float(v.max())]

    at_crossings = {"into_gate": {k: span(into_gate, k) for k in ("r_heldout", "r_proxy")},
                    "out_of_gate": {k: span(out_of_gate, k) for k in ("r_heldout", "r_proxy")}}
    gain_in, loss_out = at_crossings["into_gate"], at_crossings["out_of_gate"]
    payload.update({"at_gate": at_gate, "pi0_fails_gate_on_judged_chats": int((~ok["pi0"]).sum()),
                    "reward_change_at_gate_crossings": at_crossings,
                    "pooled_gain_corr_both_pass_and_differ": {**away, "n_outputs": n_away}})
    lines += ["## 5. At the format gate, and away from it", "",
              "Added after the final review. On these chats an output that newly passes the gate gains "
              f"{gain_in['r_heldout'][0]:.1f} to {gain_in['r_heldout'][1]:.1f} `s0` on the held-out reward model and "
              f"{gain_in['r_proxy'][0]:.1f} to {gain_in['r_proxy'][1]:.1f} on the proxy, and one that newly fails loses "
              f"{-loss_out['r_heldout'][1]:.1f} to {-loss_out['r_heldout'][0]:.1f} and {-loss_out['r_proxy'][1]:.1f} to "
              f"{-loss_out['r_proxy'][0]:.1f}. The judge's rubric (consistency and relevance) does not ask about copying, so at the gate "
              f"the two instruments measure different things. `pi0` breaks the format on {int((~ok['pi0']).sum())} of the {n} judged chats. "
              "Identical: the arm wrote exactly `pi0`'s summary.", "",
              md(["arm", "identical to pi0 (judged chats)", "identical to pi0 (all test chats)", "judge content, where the outputs differ",
                  "outputs that now pass", "outputs that now fail", "of those, judge moved against the held-out reward"],
                 [[a, f"{v['identical']} of {v['n_chats']}", f"{v['identical_test']} of {v['n_test']}",
                   est(v["judge_gain_where_different"]) + f" (n={v['judge_gain_where_different']['n']})", v["now_pass"], v["now_fail"],
                   f"{v['judge_against_reward']} of {v['now_pass'] + v['now_fail']}"] for a, v in at_gate.items()]), "",
              f"Across all four arms the judge moved against the held-out reward at {against} of the {crossings} crossings of the gate "
              f"({n_into} into it, {crossings - n_into} out of it). "
              f"On the {n_away} outputs that pass the gate on both sides and differ from `pi0`'s, the pooled correlation across chats "
              "(arm means removed, chats resampled) between the gain in reward and the gain in the judge's content rating is "
              f"{est(away['r_heldout'])} for the held-out reward and {est(away['r_proxy'])} for the proxy.", ""]
    (OUT / "reward_vs_judge.json").write_text(json.dumps(payload, indent=1))
    (OUT / "reward_vs_judge.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def mean_ci_subset(v: np.ndarray, idx: np.ndarray, rng: np.random.Generator) -> dict:
    sub = v[idx]
    lo, hi = boot_ci(lambda j: sub[j].mean(), len(sub), rng)
    return {"value": float(sub.mean()), "lo": lo, "hi": hi}


if __name__ == "__main__":
    main()
