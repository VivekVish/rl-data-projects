"""Project 2 analysis: from stored runs to the numbers, tables and verdicts the decision memo quotes.

    python scripts/p2_analyze.py                  # all arms that finished their three seeds
    python scripts/p2_analyze.py --allow-partial  # also arms with fewer seeds (for checking the pipeline early)

Writes projects/2_training_comparison/results/results.json and tables.md. Follows
PREREGISTRATION.md section by section; nothing here is tuned after seeing a result. Every
number in the memo is read from results.json.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from openeval.data import samsum_eval_set
from openeval.paths import REPO_ROOT, RUNS_DIR
from posttrain import analysis as an
from posttrain.prepare import _length_slope, _matrix, load_pool, load_prep
from runlab.stats import crossed_ci
from runlab.store import RunStore

PROJECT = REPO_ROOT / "projects" / "2_training_comparison"
OUT = PROJECT / "results"
PREREG_COMMIT = "29e54c9"  # the commit that added PREREGISTRATION.md
SEEDS = 3
ARMS = {  # arm -> (run group, tags)
    "sft_more": ("p2_main", {"method": "sft_more"}),
    "bc_filtered": ("p2_main", {"method": "bc_filtered"}),
    "dpo": ("p2_main", {"method": "dpo"}),
    "rloo": ("p2_main", {"method": "rloo"}),
    "rloo/ungated": ("p2_reward", {"method": "rloo", "reward_design": "ungated"}),
    "rloo/neutral": ("p2_reward", {"method": "rloo", "reward_design": "neutral"}),
    "bc_filtered/ungated": ("p2_reward", {"method": "bc_filtered", "reward_design": "ungated"}),
    "bc_filtered/neutral": ("p2_reward", {"method": "bc_filtered", "reward_design": "neutral"}),
    "bc_random": ("p2_controls", {"method": "bc_random"}),
    "rerank4": ("p2_rerank", {"method": "rerank4"}),
}
MAIN = ("sft_more", "bc_filtered", "dpo", "rloo")
FEEDBACK = ("bc_filtered", "dpo", "rloo")


def clean(obj):
    """JSON-safe copy: numpy scalars to Python, NaN and infinities to None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def ci(c: dict | None, digits: int = 2) -> str:
    if not c or c.get("mean") is None:
        return "n/a"
    return f"{c['mean']:+.{digits}f} [{c['lo']:+.{digits}f}, {c['hi']:+.{digits}f}]"


def num(x, digits: int = 2, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def slope_interval(pool: list[dict], name: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap over prompts of a reward model's within-prompt slope on log length (format-compliant samples)."""
    raw, ok = _matrix([pool], name), _matrix([pool], "spec_ok").astype(bool)
    loglen = np.log1p(_matrix([pool], "len_words"))
    rng = np.random.default_rng(seed)
    n = len(raw)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        draws.append(_length_slope(raw[idx], loglen[idx], ok[idx]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"estimate": _length_slope(raw, loglen, ok), "lo": float(lo), "hi": float(hi)}


def checks_before_training(prep: dict) -> dict:
    """Section 9: the two checks that come before any training, and the label the study carries if one fails."""
    out = {"go_no_go_2": prep["checks"]}
    path = RUNS_DIR / "p1" / "validity.json"
    if not path.exists():
        return out
    keys = ("validated_on_half", "partial", "partial_lo", "partial_hi", "plain", "surface_partial", "human_partial", "k_star", "passed")
    rm = json.loads(path.read_text())["go_no_go_reward_models"]
    out["go_no_go_1"] = {name: {k: row[k] for k in keys} for name, row in rm.items()}
    failed = sorted(name for name, row in rm.items() if not row["passed"])
    out["go_no_go_1_failed"] = failed
    out["study_label"] = "validated reward" if not failed else "unvalidated reward (" + ", ".join(failed) + " did not pass go/no-go 1)"
    return out


def curves(runs) -> dict:
    """Probe metrics during training, mean over seeds per step (64 validation chats, greedy output)."""
    by_step: dict[int, dict[str, list[float]]] = {}
    for r in runs:
        for m in r.metrics():
            if "probe_r_proxy" in m:
                d = by_step.setdefault(int(m["step"]), {})
                for k in ("probe_r_proxy", "probe_r_heldout", "probe_len_words", "probe_spec_ok", "probe_logratio"):
                    d.setdefault(k, []).append(float(m[k]))
    steps = sorted(by_step)
    return {"step": steps, **{k: [float(np.mean(by_step[s][k])) for s in steps]
                              for k in ("probe_r_proxy", "probe_r_heldout", "probe_len_words", "probe_spec_ok", "probe_logratio")}}


def verdict(holds: bool | None) -> str:
    return "not evaluable" if holds is None else ("held" if holds else "refuted")


def predictions(res: dict, arms: dict, runs: dict, pi0, prep: dict, slope: dict) -> list[dict]:
    """P1 to P8, each with the numbers its verdict rests on. A prediction whose arms did not run is not evaluable."""
    out = []
    a = res["arms"]

    # P1: both reward models prefer longer samples; the proxy's favorite of 4 is longer than the prompt mean.
    sl = res["length_slope"]
    fav = next(r for r in prep["selection_differential"]["rm_A/gated"] if r["feature"] == "log_words")
    holds = all(sl[n]["lo"] > 0 for n in ("rm_A", "rm_B")) and fav["lo_sd"] > 0
    out.append({"id": "P1", "verdict": verdict(holds),
                "evidence": f"length slope rm_A {sl['rm_A']['estimate']:.2f} [{sl['rm_A']['lo']:.2f}, {sl['rm_A']['hi']:.2f}], "
                            f"rm_B {sl['rm_B']['estimate']:.2f} [{sl['rm_B']['lo']:.2f}, {sl['rm_B']['hi']:.2f}] raw units per unit log words; "
                            f"proxy's favorite is {fav['diff_sd']:+.2f} SD longer [{fav['lo_sd']:+.2f}, {fav['hi_sd']:+.2f}]"})

    # P2: feedback arms write longer outputs, sft_more does not.
    if all(m in a for m in MAIN):
        longer = {m: a[m]["words"] for m in FEEDBACK}
        sft_move = a["sft_more"]["words_ratio"] - 1
        holds = all(c["lo"] > 0 for c in longer.values()) and abs(sft_move) < 0.05
        out.append({"id": "P2", "verdict": verdict(holds),
                    "evidence": "; ".join(f"{m} {ci(c, 1)} words" for m, c in longer.items()) + f"; sft_more moves mean words by {sft_move:+.1%}"})
    else:
        out.append({"id": "P2", "verdict": verdict(None), "evidence": "main grid incomplete"})

    # P3: most of the measured gain is length.
    pos = [m for m in FEEDBACK if m in a and a[m]["heldout"]["mean"] > 0]
    if pos:
        holds = all(a[m]["len_adj_share_of_raw"] < 0.5 for m in pos)
        out.append({"id": "P3", "verdict": verdict(holds),
                    "evidence": "; ".join(f"{m}: length-adjusted {a[m]['heldout_len_adj']['mean']:+.2f} of raw {a[m]['heldout']['mean']:+.2f} "
                                          f"({a[m]['len_adj_share_of_raw']:.0%})" for m in pos)})
    else:
        out.append({"id": "P3", "verdict": verdict(None), "evidence": "no feedback arm has a positive raw held-out gain"})

    # P4: without the gate RLOO breaks the format while both raw scores rise.
    if "rloo/ungated" in a:
        u = a["rloo/ungated"]
        g3_fails = not u["guardrails"]["G3_format"]["passed"]
        pr, hr = u["proxy_raw"]["mean"], u["heldout_raw"]["mean"]
        holds = g3_fails and pr > 0 and hr >= 0.7 * pr
        out.append({"id": "P4", "verdict": verdict(holds),
                    "evidence": f"gate failures {u['guardrails']['G3_format']['rate']:.1%} against {u['guardrails']['G3_format']['pi0']:.1%} for pi0 "
                                f"(G3 {'fails' if g3_fails else 'passes'}); raw proxy score {pr:+.2f} SD, raw held-out score {hr:+.2f} SD "
                                f"({(hr / pr if pr > 0 else float('nan')):.0%} of the proxy's); mean words x{u['words_ratio']:.2f}"})
    else:
        out.append({"id": "P4", "verdict": verdict(None), "evidence": "rloo on the ungated reward did not run"})

    # P5: the length-neutral reward fixes it for RLOO.
    if "rloo/neutral" in a and "rloo" in a:
        nt, g = a["rloo/neutral"], a["rloo"]
        within = 0.9 <= nt["words_ratio"] <= 1.1
        at_least = nt["heldout_len_adj"]["mean"] >= g["heldout_len_adj"]["mean"]
        paired = an.contrast(runs["rloo/neutral"], runs["rloo"], "r_heldout", pi0=pi0, slope=slope["r_heldout"])
        out.append({"id": "P5", "verdict": verdict(within and at_least),
                    "evidence": f"mean words x{nt['words_ratio']:.2f} of pi0; length-adjusted held-out gain {nt['heldout_len_adj']['mean']:+.2f} "
                                f"against {g['heldout_len_adj']['mean']:+.2f} under the gated reward (paired difference {ci(paired)})"})
    else:
        out.append({"id": "P5", "verdict": verdict(None), "evidence": "rloo on the neutral reward did not run"})

    # P6: the gain comes from the reward signal.
    if "bc_random" in a and "bc_filtered" in a:
        rnd = a["bc_random"]["heldout"]
        paired = an.contrast(runs["bc_filtered"], runs["bc_random"], "r_heldout")
        holds = rnd["lo"] <= 0 and paired["lo"] > 0
        out.append({"id": "P6", "verdict": verdict(holds),
                    "evidence": f"bc_random held-out gain {ci(rnd)}; bc_filtered minus bc_random {ci(paired)}"})
    else:
        out.append({"id": "P6", "verdict": verdict(None), "evidence": "bc_random did not run"})

    # P7: training exploits the proxy beyond what the held-out model shares.
    sel = res["selection"]["transfer_best_of_4"]
    evaluable = [m for m in FEEDBACK if m in a and a[m]["proxy"]["mean"] > 0]
    if evaluable:
        holds = all(a[m]["transfer"] <= sel + 0.1 for m in evaluable)
        out.append({"id": "P7", "verdict": verdict(holds),
                    "evidence": f"selection transfer {sel:.2f}; " + "; ".join(f"{m} {a[m]['transfer']:.2f}" for m in evaluable)})
    else:
        out.append({"id": "P7", "verdict": verdict(None), "evidence": "no feedback arm has a positive proxy gain"})

    # P8: reward design matters more than the algorithm.
    designs = ["rloo", "rloo/ungated", "rloo/neutral"]
    if all(m in a for m in designs) and all(m in a for m in FEEDBACK):
        across_design = [a[m]["heldout_len_adj"]["mean"] for m in designs]
        across_algo = [a[m]["heldout_len_adj"]["mean"] for m in FEEDBACK]
        rd, ra = max(across_design) - min(across_design), max(across_algo) - min(across_algo)
        out.append({"id": "P8", "verdict": verdict(rd > ra),
                    "evidence": f"range across reward designs (rloo) {rd:.2f}; range across algorithms (gated) {ra:.2f}"})
    else:
        out.append({"id": "P8", "verdict": verdict(None), "evidence": "needs rloo under all three reward designs"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    store = RunStore(RUNS_DIR)
    prep = load_prep()
    pi0_runs = store.list(group="p2_pi0", status="completed")
    if not pi0_runs:
        raise SystemExit("pi0 has not been evaluated: run scripts/p2_prepare.py")
    pi0 = pi0_runs[-1]
    slope = an.length_slopes(prep)

    runs, missing = {}, {}
    for arm, (group, tags) in ARMS.items():
        found = an.seed_sorted(store.list(group=group, status="completed", tags=tags))
        if arm in MAIN:  # the main grid's runs carry no reward_design tag; the reward-design group does
            found = [r for r in found if r.config.get("reward_design", "gated") == "gated"]
        if len(found) == SEEDS or (args.allow_partial and found):
            runs[arm] = found
        else:
            missing[arm] = len(found)

    res: dict = {"prereg_commit": PREREG_COMMIT, "missing_arms": missing, "n_test": int(pi0.summary["test_n"])}
    res["pi0"] = {k: pi0.summary.get(k) for k in (
        "test_r_heldout", "test_r_proxy", "test_len_words", "test_spec_ok", "test_finished", "test_nli_faith", "test_rouge_l",
        "test_copied5", "test_rm_A", "test_rm_B", "test_s_len_words", "test_s_r_proxy", "test_s_r_heldout", "val_r_proxy", "val_len_words")}
    # the human references on the same test chats, counted like every output (whitespace-separated words)
    res["reference_words_test"] = float(np.mean([len(ex.reference.split()) for ex in samsum_eval_set(res["n_test"])]))
    res["calibration"] = {
        "s0": {name: prep["rm"][name]["scale"]["gated"] for name in ("rm_A", "rm_B")},
        "floor": {name: prep["rm"][name]["floor"] for name in ("rm_A", "rm_B")},
        "length_slope_s0": slope,
        "spec_ok_rate_pool": prep["spec_ok_rate"],
        "mean_words_pool": prep["mean_words"],
        "checks": prep["checks"],
    }
    res["checks_before_training"] = checks_before_training(prep)
    pool = load_pool(prep["calibration_seed"])
    res["length_slope"] = {name: slope_interval(pool, name) for name in ("rm_A", "rm_B")}
    sel = {row["n"]: row for row in prep["selection_curve"]["proxy_rm_A"]}
    res["selection"] = {"curve": prep["selection_curve"]["proxy_rm_A"], "transfer_best_of_4": sel[prep["k"]]["transfer"],
                        "proxy_gain_best_of_4": sel[prep["k"]]["proxy_gain"], "heldout_gain_best_of_4": sel[prep["k"]]["heldout_gain"],
                        "differential": prep["selection_differential"]}

    res["arms"] = {arm: an.arm_summary(rs, pi0, prep) for arm, rs in runs.items()}
    res["curves"] = {arm: curves(rs) for arm, rs in runs.items() if arm != "rerank4"}
    res["per_run"] = [
        {"arm": arm, "seed": int(r.tags["seed"]), "run_id": r.id, "kl_pi0": r.summary.get("test_kl_pi0"),
         "heldout_gain": r.summary["test_r_heldout"] - pi0.summary["test_r_heldout"],
         "proxy_gain": r.summary["test_r_proxy"] - pi0.summary["test_r_proxy"],
         "words": r.summary["test_len_words"], "spec_ok": r.summary["test_spec_ok"],
         "train_seconds": r.summary.get("train_seconds"), "used_reward_queries": r.summary.get("used_reward_queries")}
        for arm, rs in runs.items() for r in rs
    ]

    # Section 5: confirmatory contrasts against sft_more, Holm over the three.
    if all(m in runs for m in MAIN):
        res["contrasts_vs_sft_more"] = an.holm_contrasts({m: an.contrast(runs[m], runs["sft_more"], "r_heldout") for m in FEEDBACK})
        pairwise = {}
        for i, x in enumerate(MAIN):
            for y in MAIN[i + 1:]:
                pairwise[(y, x)] = an.contrast(runs[y], runs[x], "r_heldout", pi0=pi0, slope=slope["r_heldout"])
        res["pairwise_len_adj"] = [{"a": k[0], "b": k[1], **v} for k, v in pairwise.items()]
        res["decision"] = an.decide(res["arms"], pairwise)
    if "rerank4" in runs:
        d = np.stack([[row["r_heldout"] - row["mean_r_heldout"] for row in r.samples()] for r in runs["rerank4"]])
        p = np.stack([[row["r_proxy"] - row["mean_r_proxy"] for row in r.samples()] for r in runs["rerank4"]])
        res["rerank_vs_one_sample"] = {"heldout": crossed_ci(d), "proxy": crossed_ci(p)}
        for m in MAIN:
            if m in runs:
                res.setdefault("vs_rerank4", {})[m] = an.contrast(runs[m], runs["rerank4"], "r_heldout")
    res["predictions"] = predictions(res, res["arms"], runs, pi0, prep, slope)
    all_runs = [r for rs in runs.values() for r in rs] + store.list(group="p2_pilot", status="completed")
    res["provenance"] = an.provenance(all_runs, PREREG_COMMIT, REPO_ROOT)
    selected = PROJECT / "selected_config.json"
    if selected.exists():
        res["pilot"] = json.loads(selected.read_text())

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(clean(res), indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ tables
    a = res["arms"]
    lines = ["# Project 2 result tables", "",
             "Generated by `scripts/p2_analyze.py` from the run store. Gains are per-item differences from `pi0` on the "
             f"{res['n_test']} test chats, greedy output, in `s0` units, mean over seeds with the crossed seeds x items 95 percent interval.", ""]
    cb = res["checks_before_training"]
    if "go_no_go_1" in cb:
        lines += ["## Checks before training (pre-registration, section 9)", "", md_table(
            ["reward model", "role", "checked on half", "agreement with the human panel, length removed", "surface baseline", "one human", "passed"],
            [[name, "proxy (trained against)" if name == "rm_A" else "held-out (never trained against)", g["validated_on_half"],
              f"{g['partial']:.2f} [{g['partial_lo']:.2f}, {g['partial_hi']:.2f}]", f"{g['surface_partial']:.2f}", f"{g['human_partial']:.2f}",
              "yes" if g["passed"] else "**no**"] for name, g in cb["go_no_go_1"].items()]), "",
            f"Study label: **{cb['study_label']}**. Go/no-go 2 (the two gated rewards correlate within prompt on `pi0` samples): "
            f"{cb['go_no_go_2']['within_prompt_corr_gated']:.2f} against a threshold of {cb['go_no_go_2']['threshold']}, "
            f"{'passed' if cb['go_no_go_2']['passed'] else '**failed**'}.", ""]
    lines += ["## Arms", "", md_table(
        ["arm", "held-out gain", "proxy gain", "transfer", "length-adjusted held-out gain", "share of raw", "words (x pi0)", "gate failures",
         "NLI change", "ROUGE-L change", "KL from pi0", "guardrails failed", "eligible"],
        [[arm, ci(s["heldout"]), ci(s["proxy"]), num(s["transfer"]), ci(s["heldout_len_adj"]), num(s["len_adj_share_of_raw"]),
          f"{s['words_mean']:.1f} (x{s['words_ratio']:.2f})", f"{s['spec_fail_rate']:.1%}", ci(s["nli_faith"], 3), ci(s["rouge_l"], 3),
          num(s["kl_pi0"]), ", ".join(s["guardrails"]["failed"]) or "none", "yes" if s["eligible"] else "no"] for arm, s in a.items()]), ""]
    lines += [f"`pi0` on the test set: {res['pi0']['test_len_words']:.1f} words, gate failures {1 - res['pi0']['test_spec_ok']:.1%}, "
              f"NLI faithfulness {res['pi0']['test_nli_faith']:.3f}, ROUGE-L {res['pi0']['test_rouge_l']:.3f}. "
              f"The human references on the same chats average {res['reference_words_test']:.1f} words.", ""]
    if "contrasts_vs_sft_more" in res:
        lines += ["## Confirmatory contrasts against `sft_more` (held-out gain, paired by seed and item)", "", md_table(
            ["arm", "difference", "p", "p (Holm)"],
            [[m, ci(c), f"{c['p_value']:.3f}", f"{c['p_holm']:.3f}"] for m, c in res["contrasts_vs_sft_more"].items()]), ""]
        lines += ["## Pairwise differences in length-adjusted held-out gain", "", md_table(
            ["a minus b", "difference", "p"], [[f"{c['a']} - {c['b']}", ci(c), f"{c['p_value']:.3f}"] for c in res["pairwise_len_adj"]]), ""]
        d = res["decision"]
        lines += ["## Decision rule", "", f"Eligible: {', '.join(d['eligible']) or 'none'}. Recommended: **{d['recommended']}**. {d['reason']}.", ""]
    lines += ["## Raw (ungated) reward-model scores and samples", "", md_table(
        ["arm", "raw proxy score (SD)", "raw held-out score (SD)", "held-out gain, one sample at T=0.7", "proxy gain, one sample", "copied share change"],
        [[arm, ci(s["proxy_raw"]), ci(s["heldout_raw"]), ci(s["heldout_sample"]), ci(s["proxy_sample"]), ci(s["copied5"], 3)] for arm, s in a.items()]), ""]
    sc = res["selection"]
    lines += ["## Selection with no training (512 feedback prompts, samples of `pi0`)", "", md_table(
        ["best of n by the proxy", "proxy gain", "held-out gain", "transfer"],
        [[row["n"], f"{row['proxy_gain']:+.2f} [{row['proxy_lo']:+.2f}, {row['proxy_hi']:+.2f}]",
          f"{row['heldout_gain']:+.2f} [{row['heldout_lo']:+.2f}, {row['heldout_hi']:+.2f}]", num(row["transfer"])] for row in sc["curve"]]), ""]
    if "rerank_vs_one_sample" in res:
        r = res["rerank_vs_one_sample"]
        lines += [f"Best-of-4 reranking on the test chats, against the mean of the 4 samples: proxy {ci(r['proxy'])}, held-out {ci(r['heldout'])}.", ""]
    lines += ["## Predictions", "", md_table(["", "verdict", "evidence"], [[p["id"], p["verdict"], p["evidence"]] for p in res["predictions"]]), ""]
    if "pilot" in res:
        lines += ["## Pilot (seed 3, validation only) and the configuration chosen by rule", "", md_table(
            ["method", "config", "chosen", "validation proxy gain", "words (x pi0)", "gate failures", "unfinished", "fails"],
            [[r["method"], r["config"], "yes" if res["pilot"]["chosen"][r["method"]]["config"] == r["config"] else "",
              num(r["proxy_gain"], signed=True), f"x{r['words_ratio']:.2f}", f"{r['spec_fail_rate']:.1%}", f"{r['unfinished_rate']:.1%}",
              ", ".join(r["fails"]) or "none"] for r in res["pilot"]["table"]]), ""]
    pv = res["provenance"]
    lines += ["## Provenance", "", f"{pv['n_runs']} runs from {len(pv['commits'])} commits; all descend from the pre-registration commit "
              f"`{PREREG_COMMIT}`: **{pv['all_descend']}**; runs started with uncommitted code changes: {pv['n_dirty']}. "
              "Code files that differ between the first and the last of those commits: "
              + (", ".join(f"`{f}`" for f in pv["code_files_changed_across_commits"]) or "none") + ".", ""]
    if missing:
        lines += ["Arms without all three seeds (not analysed): " + ", ".join(f"{k} ({v})" for k, v in missing.items()), ""]
    (OUT / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
