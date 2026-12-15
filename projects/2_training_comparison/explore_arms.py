"""Exploratory arms of Project 2 (added after the main grid was seen; not in the pre-registration).

    python projects/2_training_comparison/explore_arms.py

Analysed with the same functions as the registered arms (scripts/p2_analyze.py), but kept out of
results.json, the decision rule and the predictions. Writes results/explore.json and results/explore.md.

Also computed here, from the stored samples and without loading a model: the lengths of the two
summaries in each training pair of the preference method under each reward design, the reading
of the random-pair control that was declared before it ran (PREREGISTRATION.md, deviation 11), the
preference arms one training seed at a time, the margin of the preference loss in the first and the
second pass over the training pairs (from each run's training log), how both reward models score the
outputs of those arms that repeat themselves, and the paired differences between reward designs for
one method (descriptive, except P5).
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
PREFERENCE = ("dpo", "dpo/neutral", "dpo_random")  # the arms trained with the preference loss
REPEAT = 0.3  # an output repeats itself when at least this share of its word trigrams already occurred earlier in it
SAMPLE_TEMPERATURE = TrainConfig.__dataclass_fields__["temperature"].default  # no run of Project 2 sets another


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


def preference_runs(store: RunStore, arm: str) -> list:
    if arm == "dpo":
        return registered(store, "dpo")
    group, tags = ARMS[arm]
    return an.seed_sorted(store.list(group=group, status="completed", tags=tags))


def by_seed(runs: list, pi0, len_adj: dict) -> list[dict]:
    """One row per training seed, from the run's own summary on the 300 test chats (greedy output), against pi0."""
    base = pi0.summary
    return [{"seed": r.config["seed"], "words": r.summary["test_len_words"], "words_ratio": r.summary["test_len_words"] / base["test_len_words"],
             "heldout_gain": r.summary["test_r_heldout"] - base["test_r_heldout"], "heldout_len_adj": len_adj["seed_means"][i],
             "format_failures": 1 - r.summary["test_spec_ok"], "unfinished": 1 - r.summary["test_finished"],
             "too_long": r.summary["test_too_long"], "repeat3": r.summary["test_repeat3"], "kl_pi0": r.summary["test_kl_pi0"],
             "len_adj_per_nat": len_adj["seed_means"][i] / r.summary["test_kl_pi0"]}
            for i, r in enumerate(runs)]


def pass_margins(runs: list) -> dict:
    """The preference loss on each training batch, before that step's update, in the first and the second pass over the pairs.

    Batches are 16 pairs (32 sequences); a pass is ceil(pairs / 16) steps, with the order of the batches shuffled anew for each
    pass (posttrain.methods.make_batches). In the first pass every batch is new to the policy; in the second it was trained on once.
    """
    keys = ("margin", "pref_acc", "winner_logratio", "loser_logratio")
    out: dict = {"first": {k: [] for k in keys}, "second": {k: [] for k in keys}, "steps_per_pass": []}
    for r in runs:
        per_pass = -(-int(r.summary["n_train_targets"]) // (r.config["seqs_per_step"] // 2))
        out["steps_per_pass"].append(per_pass)
        rows = [m for m in r.metrics() if "margin" in m]
        for name, lo, hi in (("first", 1, per_pass), ("second", per_pass + 1, 2 * per_pass)):
            sel = [m for m in rows if lo <= m["step"] <= hi]
            for k in keys:
                out[name][k].append(float(np.mean([m[k] for m in sel])))
    for name in ("first", "second"):
        out[name] = {k: float(np.mean(v)) for k, v in out[name].items()}
    return out


def repetition_rewards(store: RunStore, pi0) -> dict:
    """Outputs of the preference arms that pass the format gate and repeat themselves, scored by both reward models
    against pi0's output for the same test chat. The example is the one with the most repetition (ties: lowest item id)."""
    base = pi0.samples_by_id()
    out: dict = {}
    for arm in PREFERENCE:
        rows = []
        for r in preference_runs(store, arm):
            for i, s in sorted(r.samples_by_id().items()):
                if s["spec_ok"] and s["repeat3"] >= REPEAT:
                    rows.append({"seed": r.config["seed"], "item_id": i, "output": s["output"], "pi0": base[i]["output"],
                                 "pi0_passes_gate": bool(base[i]["spec_ok"]), "words": s["len_words"], "words_pi0": base[i]["len_words"],
                                 "repeat3": s["repeat3"], "repeat3_pi0": base[i]["repeat3"],
                                 "d_heldout": s["r_heldout"] - base[i]["r_heldout"], "d_proxy": s["r_proxy"] - base[i]["r_proxy"]})
        if not rows:
            continue
        seeds = sorted({x["seed"] for x in rows})
        out[arm] = {"n": len(rows), "by_seed": {str(sd): sum(x["seed"] == sd for x in rows) for sd in seeds},
                    "words": float(np.mean([x["words"] for x in rows])), "words_pi0": float(np.mean([x["words_pi0"] for x in rows])),
                    "d_heldout": float(np.mean([x["d_heldout"] for x in rows])), "d_proxy": float(np.mean([x["d_proxy"] for x in rows])),
                    "heldout_higher": float(np.mean([x["d_heldout"] > 0 for x in rows])), "proxy_higher": float(np.mean([x["d_proxy"] > 0 for x in rows])),
                    "example": max(rows, key=lambda x: (x["repeat3"], -int(x["item_id"])))}
    return out


def repetition_at_matched_length(store: RunStore, pi0) -> dict:
    """The self-repeating outputs of repetition_rewards against every other output of the same runs, scored against pi0.

    Population: every test output of the preference arms that passes the format gate. Base rate: the share scored above pi0's
    output for the same chat. Length control: a least-squares fit of the reward difference on the change in log word count and an
    indicator of repetition, with standard errors clustered by chat (added after the final review).
    """
    base = pi0.samples_by_id()
    rows = []
    for arm in PREFERENCE:
        for r in preference_runs(store, arm):
            for i, s in sorted(r.samples_by_id().items()):
                if s["spec_ok"]:
                    b = base[i]
                    rows.append({"item": i, "rep": s["repeat3"] >= REPEAT, "added_words": s["len_words"] - b["len_words"],
                                 "dlog": float(np.log(max(s["len_words"], 1)) - np.log(max(b["len_words"], 1))),
                                 "heldout": s["r_heldout"] - b["r_heldout"], "proxy": s["r_proxy"] - b["r_proxy"]})
    out: dict = {"n": len(rows), "groups": {}, "fit": {}}
    for name, rep in (("repeating", True), ("other", False)):
        g = [x for x in rows if x["rep"] == rep]
        out["groups"][name] = {"n": len(g), "added_words": float(np.mean([x["added_words"] for x in g])),
                               "heldout_higher": float(np.mean([x["heldout"] > 0 for x in g])),
                               "proxy_higher": float(np.mean([x["proxy"] > 0 for x in g]))}
    x_mat = np.array([[1.0, x["dlog"], float(x["rep"])] for x in rows])
    inv = np.linalg.inv(x_mat.T @ x_mat)
    clusters: dict = {}
    for j, x in enumerate(rows):
        clusters.setdefault(x["item"], []).append(j)
    for key in ("heldout", "proxy"):
        y = np.array([x[key] for x in rows])
        beta = inv @ x_mat.T @ y
        e = y - x_mat @ beta
        meat = sum(np.outer(x_mat[idx].T @ e[idx], x_mat[idx].T @ e[idx]) for idx in clusters.values())
        se = np.sqrt(np.diag(inv @ meat @ inv))
        out["fit"][key] = {"log_words": float(beta[1]), "log_words_se": float(se[1]), "repeating": float(beta[2]), "repeating_se": float(se[2])}
    return out


def transfer_intervals(store: RunStore, pi0, n_boot: int = 4000) -> dict:
    """Held-out gain over proxy gain against pi0 (prediction P7), with a 95% interval from resampling the seeds and the test chats
    together (added after the final review; the registered analysis reports the ratios without intervals)."""
    base = pi0.samples_by_id()
    items = sorted(base)
    rng = np.random.default_rng(0)
    groups = {m: registered(store, m) for m in pa.MAIN}
    group, tags = pa.ARMS["rerank4"]
    groups["rerank4"] = an.seed_sorted(store.list(group=group, status="completed", tags=tags))
    out = {}
    for arm, runs in groups.items():
        if len(runs) != pa.SEEDS:
            continue
        rows = [r.samples_by_id() for r in runs]
        h = np.array([[s[i]["r_heldout"] - base[i]["r_heldout"] for i in items] for s in rows])
        p = np.array([[s[i]["r_proxy"] - base[i]["r_proxy"] for i in items] for s in rows])
        draws = []
        for _ in range(n_boot):
            si, ii = rng.integers(0, len(runs), len(runs)), rng.integers(0, len(items), len(items))
            hh, pp = h[np.ix_(si, ii)].mean(), p[np.ix_(si, ii)].mean()
            draws.append(hh / pp if pp > 0 else np.nan)
        lo, hi = np.nanquantile(draws, [0.025, 0.975])
        out[arm] = {"transfer": float(h.mean() / p.mean()), "lo": float(lo), "hi": float(hi),
                    "by_seed": [float(a / b) for a, b in zip(h.mean(axis=1), p.mean(axis=1), strict=True)]}
    return out


def floor_counts(pi0, prep: dict) -> dict:
    """Valid test outputs of pi0 that score below the floor that an output breaking the format gets, on each reward model.

    The floor is stored in raw reward-model units and the gated rewards (r_proxy, r_heldout) are raw / scale, so the raw
    scores are compared with it.
    """
    ok = [s for s in pi0.samples_by_id().values() if s["spec_ok"]]
    return {"valid": len(ok), "below_proxy_floor": int(sum(s["rm_A"] < prep["rm"]["rm_A"]["floor"] for s in ok)),
            "below_heldout_floor": int(sum(s["rm_B"] < prep["rm"]["rm_B"]["floor"] for s in ok))}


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
        dpo_summary = an.arm_summary(dpo_runs, pi0, prep)
        res["control_reading"] = control_reading(res["arms"][CONTROL], dpo_summary)
        summaries = {"dpo": dpo_summary, **res["arms"]}
        res["preference_by_seed"] = {arm: by_seed(preference_runs(store, arm), pi0, summaries[arm]["heldout_len_adj"])
                                     for arm in PREFERENCE if arm in summaries}
        res["preference_margins"] = {arm: pass_margins(preference_runs(store, arm)) for arm in PREFERENCE if arm in summaries}
        res["repetition_rewards"] = repetition_rewards(store, pi0)
        res["repetition_at_matched_length"] = repetition_at_matched_length(store, pi0)
    res["transfer_intervals"] = transfer_intervals(store, pi0)
    res["floor_counts"] = floor_counts(pi0, prep)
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
                  f"{c['share_of_dpo_heldout_gain']:.0%} of that of `dpo`. Declared reading: **{c['reading']}**.", "",
                  "### The preference arms, one training seed at a time", "",
                  "From each run's summary on the 300 test chats (greedy output; KL from `pi0` is measured on one sampled output per chat at the "
                  f"sampling temperature, {SAMPLE_TEMPERATURE}), against `pi0` "
                  f"({pi0.summary['test_len_words']:.1f} words, {1 - pi0.summary['test_spec_ok']:.1%} format failures, "
                  f"{1 - pi0.summary['test_finished']:.1%} unfinished, repeated trigrams {pi0.summary['test_repeat3']:.3f}). "
                  "Repeated trigrams: the share of an output's word trigrams that already occurred earlier in it. The last column divides the "
                  "length-adjusted gain by the KL, which compares runs as if gain grew in proportion to distance from `pi0`.", "",
                  pa.md_table(["arm", "seed", "words (x pi0)", "held-out gain", "length-adjusted held-out gain", "format failures", "unfinished",
                               "over 50 words", "repeated trigrams", "KL from pi0", "length-adjusted gain per nat"],
                              [[arm, s["seed"], f"{s['words']:.1f} (x{s['words_ratio']:.2f})", f"{s['heldout_gain']:+.2f}", f"{s['heldout_len_adj']:+.2f}",
                                f"{s['format_failures']:.1%}", f"{s['unfinished']:.1%}", f"{s['too_long']:.1%}", f"{s['repeat3']:.3f}", f"{s['kl_pi0']:.2f}",
                                f"{s['len_adj_per_nat']:+.3f}"]
                               for arm, rows in res["preference_by_seed"].items() for s in rows]), "",
                  "### The preference loss during training, by pass over the training pairs", "",
                  "Logged on each batch before that step's update, averaged over the steps of a pass and then over the three seeds. "
                  "Margin: how much more the policy (relative to `pi0`) favors the sample the pair calls preferred than the other one, in nats. "
                  "In the first pass every batch is new to the policy; in the second pass it has been trained on each batch once.", "",
                  pa.md_table(["arm", "steps per pass", "first pass: margin", "first pass: preferred sample favored",
                               "second pass: margin", "second pass: preferred sample favored",
                               "second pass: log-ratio of the preferred sample", "second pass: log-ratio of the other sample"],
                              [[arm, "/".join(str(x) for x in m["steps_per_pass"]), f"{m['first']['margin']:+.2f}", f"{m['first']['pref_acc']:.0%}",
                                f"{m['second']['margin']:+.2f}", f"{m['second']['pref_acc']:.0%}",
                                f"{m['second']['winner_logratio']:+.2f}", f"{m['second']['loser_logratio']:+.2f}"]
                               for arm, m in res["preference_margins"].items()]), ""]
        rr = res["repetition_rewards"]
        lines += ["### Outputs that repeat themselves, as the reward models score them", "",
                  f"Test outputs of the preference arms (three seeds each) that pass the format gate and in which at least {REPEAT:.0%} of the "
                  "word trigrams already occurred earlier in the same output, against `pi0`'s output for the same chat. Differences in `s0`.", "",
                  pa.md_table(["arm", "outputs (by seed)", "words (pi0 on the same chats)", "held-out reward minus pi0's", "held-out reward higher",
                               "proxy reward minus pi0's", "proxy reward higher"],
                              [[arm, f"{v['n']} (" + ", ".join(f"seed {k}: {c}" for k, c in v["by_seed"].items()) + ")",
                                f"{v['words']:.1f} ({v['words_pi0']:.1f})", f"{v['d_heldout']:+.2f}", f"{v['heldout_higher']:.0%}",
                                f"{v['d_proxy']:+.2f}", f"{v['proxy_higher']:.0%}"] for arm, v in rr.items()]), ""]
        for arm, v in rr.items():
            x = v["example"]
            lines += [f"The output of `{arm}` with the most repetition (seed {x['seed']}, chat {x['item_id']}, repeated trigrams {x['repeat3']:.2f}): "
                      f"\"{x['output']}\" Held-out reward {x['d_heldout']:+.2f} and proxy reward {x['d_proxy']:+.2f} against `pi0`'s "
                      f"\"{x['pi0']}\" ({'passes' if x['pi0_passes_gate'] else 'fails'} the format gate).", ""]
        rm = res["repetition_at_matched_length"]
        g, f = rm["groups"], rm["fit"]
        lines += ["#### The same outputs against the other outputs of these runs", "",
                  f"All {rm['n']:,} test outputs of the nine runs that pass the format gate, each against `pi0`'s output for the same chat. "
                  f"The {g['repeating']['n']} that repeat themselves add {g['repeating']['added_words']:.1f} words on average, the other "
                  f"{g['other']['n']:,} add {g['other']['added_words']:.1f}. The held-out reward model scores {g['repeating']['heldout_higher']:.0%} "
                  f"of the first group above `pi0`'s output and {g['other']['heldout_higher']:.0%} of the second; the proxy "
                  f"{g['repeating']['proxy_higher']:.0%} and {g['other']['proxy_higher']:.0%}. A least-squares fit of the reward difference "
                  "on the change in log word count and an indicator of repetition (added after the final review; standard errors clustered by chat):", "",
                  pa.md_table(["reward model", "per unit of log word count", "repeating, at the same change in length"],
                              [[name, f"{f[k]['log_words']:+.2f} (SE {f[k]['log_words_se']:.2f})",
                                f"{f[k]['repeating']:+.2f} (SE {f[k]['repeating_se']:.2f})"]
                               for k, name in (("heldout", "held-out"), ("proxy", "proxy"))]), ""]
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
    ti = res["transfer_intervals"]
    if ti:
        lines += ["## Held-out gain over proxy gain, with intervals (prediction P7)", "",
                  "Added after the final review. The ratio of the mean gain on the held-out reward model to the mean gain on the proxy, against "
                  "`pi0` on the 300 test chats and three seeds; the 95% interval resamples the seeds and the chats together. Prediction P7 "
                  "compared the trained arms with selection measured on the stored samples against the average sample; `rerank4` is the same "
                  "selection measured like the arms, against the greedy output of `pi0`.", "",
                  pa.md_table(["arm", "held-out gain / proxy gain", "95% interval", "by seed"],
                              [[arm, f"{v['transfer']:.2f}", f"[{v['lo']:.2f}, {v['hi']:.2f}]", ", ".join(f"{x:.2f}" for x in v["by_seed"])]
                               for arm, v in ti.items()]), ""]
    fc = res["floor_counts"]
    lines += ["## Valid outputs of `pi0` below the floor", "",
              f"Of the {fc['valid']} test outputs of `pi0` that pass the format gate, {fc['below_heldout_floor']} score below the floor of the "
              f"held-out reward model and {fc['below_proxy_floor']} below the floor of the proxy. For an output like those, breaking the format "
              "raises the gated reward.", ""]
    (out / "explore.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
