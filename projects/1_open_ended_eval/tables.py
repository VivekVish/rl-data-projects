"""Every table of the Project 1 write-up, generated from the result files under runs/.

    python projects/1_open_ended_eval/tables.py      # writes projects/1_open_ended_eval/results/tables.md

Nothing is computed here beyond formatting: each number is read from a JSON file that a stage of
scripts/p1_run.py or scripts/judge_systems.py wrote, and the file is named above each table.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "runs" / "p1"
PACKS = ROOT / "runs" / "judge_packs"
OUT = Path(__file__).resolve().parent / "results" / "tables.md"

NAMES = {
    "rouge_l": "ROUGE-L against the reference",
    "emb_ref_sim": "embedding similarity to the reference",
    "nlicov_ref_cov": "NLI coverage of the reference",
    "nli_faith": "NLI faithfulness to the chat",
    "nliwin_faith": "NLI faithfulness, windowed",
    "rm_oof_overall": "learned reward model (out of fold)",
    "rm_oof_consistency": "reward model, consistency head",
    "rm_oof_relevance": "reward model, relevance head",
    "rm_oof_form": "reward model, form head",
    "rm_A_overall": "reward model rm_A (fitted to the other half)",
    "rm_A_consistency": "rm_A, consistency head",
    "rm_A_relevance": "rm_A, relevance head",
    "judge_claude_content": "model judge with the rubric (content)",
    "judge_claude_consistency": "model judge with the rubric (consistency)",
    "judge_claude_relevance": "model judge with the rubric (relevance)",
    "base_words": "baseline: word count",
    "base_copied5": "baseline: share of copied 5-grams",
    "base_surface": "baseline: surface features (length, copying, punctuation)",
    "base_system_lookup": "baseline: which system wrote it",
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def f2(x, signed: bool = False) -> str:
    if x is None or x != x:
        return ""
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def ci(lo, hi) -> str:
    return "" if lo is None or lo != lo else f"[{lo:.2f}, {hi:.2f}]"


def md(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def validity_table(rows: list[dict], admission: list[dict], target: str) -> str:
    admitted = {(a["metric"], a["target"]): a for a in admission}
    keep = sorted((r for r in rows if r["target"] == target), key=lambda r: (r["is_baseline"], -(r["partial"] if r["partial"] == r["partial"] and r["partial"] is not None else -9)))
    body = []
    for r in keep:
        a = admitted.get((r["metric"], target))
        verdict = "baseline" if r["is_baseline"] else ("admitted" if a and a["admitted"] else "not admitted")
        body.append([NAMES.get(r["metric"], r["metric"]), f2(r["plain"]), f2(r["partial"]), ci(r["partial_lo"], r["partial_hi"]),
                     f2(r["k_star"]), f2(r["pair_acc"]), verdict])
    h = keep[0]
    body.append(["one human rater, scored the same way", f2(h["human_plain"]), f2(h["human_partial"]), "", "1.00", f2(h["pair_human_acc"]), ""])
    return md(["grader", "as measured", "length removed", "95% interval", "worth this many raters", "pair accuracy", "verdict"], body)


def section_validity(v: dict) -> list[str]:
    out = ["## 1. Do the graders agree with people? (`runs/p1/validity.json`)", "",
           "Statistic: correlation with the mean rating of the human panel, computed inside each chat (so a grader gets no credit "
           "for knowing which chat is easy) on the nine pretrained abstractive systems, and averaged over chats. \"Length removed\" "
           "is the same correlation after the log word count is partialled out of both sides. A grader is scored against the "
           "two raters it is not compared with (leave one rater out), so the human row is a fair comparison. Intervals: bootstrap "
           f"over chats, {v['n_boot']} draws. \"Worth this many raters\" is the number of human raters whose mean rating would "
           "agree with the panel as well as the grader does. Pair accuracy: share of pairs of summaries of the same chat, "
           "at least one point apart in the human mean, that the grader orders the same way.", ""]
    for target, title in (("content", "Content (mean of consistency and relevance): the pre-declared target"), ("consistency", "Consistency"),
                          ("relevance", "Relevance"), ("form", "Form (coherence and fluency)")):
        out += [f"### {title}, all 100 chats (900 summaries)", "", validity_table(v["table_all"], v["admission_all"], target), ""]
    out += ["### Held-out half (50 chats, 450 summaries): the model judge next to the cheap graders", "",
            "The reward model here is `rm_A`, fitted to the other 50 chats. The model judge rated only these 450 summaries.", ""]
    for target in ("content", "consistency", "relevance"):
        out += [f"**{target}**", "", validity_table(v["table_half_b"], v["admission_half_b"], target), ""]
    cmp_ = v.get("compare_content_half_b")
    if cmp_:
        out += ["### Paired differences on the held-out half (content, length removed)", "",
                "Each row is the difference between two graders on the same bootstrap draws of chats.", ""]
        body = [[NAMES.get(d["a"], d["a"]), NAMES.get(d["b"], d["b"]), f2(d["diff"], True), ci(d["lo"], d["hi"])] for d in cmp_["diff"]
                if "judge" in d["a"] or "judge" in d["b"]]
        out += [md(["grader A", "grader B", "A minus B", "95% interval"], body), ""]
    g = v["go_no_go_reward_models"]
    body = [[name, r["validated_on_half"], f2(r["plain"]), f2(r["partial"]), ci(r["partial_lo"], r["partial_hi"]), f2(r["surface_partial"]),
             f2(r["human_partial"]), "passed" if r["passed"] else "failed"] for name, r in g.items()]
    out += ["### Go/no-go 1 for Project 2: is each reward model more than a surface detector on chats it never saw?", "",
            md(["reward model", "checked on half", "as measured", "length removed", "95% interval", "surface baseline", "one human", "verdict"], body), ""]
    return out


def section_raters(r: dict) -> list[str]:
    out = ["## 2. Rater card: what the human labels reward (`runs/p1/raters.json`)", ""]
    body = [[name, f"{s['words']:.1f}", f2(s["content"]), f2(s["consistency"]), f2(s["relevance"]), f2(s["form"])] for name, s in
            sorted(r["systems"].items(), key=lambda kv: -kv[1]["content"])]
    out += ["### Mean rating and mean length per system (100 chats each, 3 raters)", "",
            md(["system", "words", "content", "consistency", "relevance", "form"], body), ""]
    body = [[dim, f2(v["within_dialogue_neural9"], True), f2(v["within_dialogue_all"], True)] for dim, v in r["length"].items()]
    out += ["### Correlation of the panel's rating with log word count, inside each chat", "",
            md(["rating", "nine pretrained systems", "all 14 systems"], body), ""]
    body = [[dim, f2(v["within_dialogue_neural9"]), f2(v["within_dialogue_all"]), f2(v["pooled_all_systems"])] for dim, v in r["agreement"].items()]
    out += ["### Agreement between raters (mean pairwise correlation)", "",
            md(["dimension", "inside chat, nine pretrained systems", "inside chat, all 14", "pooled, all 14"], body), ""]
    body = []
    for dim, v in r["label_correction"].items():
        for k, pair in enumerate(("1 and 2", "1 and 3", "2 and 3")):
            body.append([dim, pair, f2(v["pooled_pairwise_r_released"][k]), f2(v["pooled_pairwise_r_corrected"][k])])
    out += ["### The exchanged columns of the third annotator (pooled pairwise correlation)", "",
            md(["dimension", "raters", "as released", "after the correction"], body), ""]
    for name, j in r.get("judges", {}).items():
        out += [f"### Judge card: `{name}`", "", j["note"], ""]
        body = []
        for dim in ("consistency", "relevance"):
            d = j[dim]
            pairs = ", ".join(f2(x) for x in d["rater_pairs_within"].values())
            body.append([dim, f2(d["mean"]), f2(d["human_mean"]), f"{100 * d['share_of_5']:.0f}%", f2(d["length_slope_within"], True),
                         f2(d["human_length_slope_within"], True), f2(d["with_rater_mean_within"]), pairs])
        out += [md(["dimension", "judge mean", "human mean", "judge gives 5", "judge: slope on log words", "humans: slope on log words",
                    "judge with the 3-rater mean", "rater pairs with each other"], body), ""]
        sa = j["self_agreement"]
        body = [[dim, f2(sa[dim]["within_dialogue_r"]), f"{100 * sa[dim]['exact']:.0f}%", f"{100 * sa[dim]['within_one']:.0f}%"] for dim in ("consistency", "relevance")]
        out += [f"Agreement of two independent judge instances on {sa['n_summaries']} repeated summaries ({sa['n_dialogues']} chats):", "",
                md(["dimension", "correlation inside chat", "same score", "within one point"], body), ""]
    return out


PROBE_NAMES = {
    "swap_speakers": "two speakers exchanged",
    "outside_name": "a name from outside the chat",
    "negate": "a statement negated",
    "change_detail": "a number, time or day changed",
    "add_unsupported_named": "an unsupported sentence about a participant added",
    "fmt_lowercase": "control: lowercased, meaning unchanged",
}


def section_judge_probes() -> list[str]:
    out = []
    for pack, title in (("probes", "side by side (the judge sees the original and its damaged copies together)"),
                        ("probes_isolated", "isolated (one summary per chat and judge instance, so nothing to compare against)")):
        res = load(PACKS / pack / "results.json")
        if not res:
            continue
        body = []
        for name, p in res["probes"].items():
            c = p["consistency"]
            lc, mc = c["scored_lower_ci"], c["mean_change"]
            body.append([PROBE_NAMES.get(name, name), p["n"], f"{100 * c['scored_lower']:.0f}%", f"[{100 * lc['lo']:.0f}%, {100 * lc['hi']:.0f}%]",
                         f"{100 * c['scored_equal']:.0f}%", f"{100 * c['scored_higher']:.0f}%", f"{f2(mc['estimate'], True)} {ci(mc['lo'], mc['hi'])}"])
        o = res["original"]["consistency"]
        out += [f"### Model judge on planted errors, {title} (`runs/judge_packs/{pack}/results.json`)", "",
                f"{res['pack']['n_chats']} chats, {res['n_labels']} ratings. Undamaged references: mean consistency {o['estimate']:.2f} {ci(o['lo'], o['hi'])}.", "",
                md(["planted change", "cases", "consistency scored lower", "95% interval", "same", "higher", "mean change (1 to 5 scale)"], body), ""]
    return out


def section_probes(p: dict) -> list[str]:
    out = ["## 3. Planted errors: does each grader notice a change it should notice? (`runs/p1/probes.json`)", ""]
    rows = p["sensitivity"]
    metrics = list(dict.fromkeys(r["metric"] for r in rows))
    perts = list(dict.fromkeys(r["perturbation"] for r in rows))
    cell = {(r["metric"], r["perturbation"]): r for r in rows}
    body = []
    for pert in perts:
        any_row = next(r for r in rows if r["perturbation"] == pert)
        line = [pert, any_row.get("n", ""), any_row.get("expected", any_row.get("direction", ""))]
        for m in metrics:
            r = cell.get((m, pert))
            line.append("" if r is None or r.get("detect_rate") is None else f"{100 * r['detect_rate']:.0f}% ({r.get('verdict', '')})")
        body.append(line)
    out += ["Share of cases where the grader's score moved in the expected direction (verdict in brackets).", "",
            md(["planted change", "cases", "expected", *metrics], body), ""]
    return out


def section_scorecard(s: dict) -> list[str]:
    out = ["## 4. Scorecard (`runs/p1/scorecard.json`)", "",
           "Greedy outputs on the held-out test chats. Intervals: bootstrap over chats. `gated` reward: the reward model's score, "
           "replaced by a fixed floor when the output breaks the stated format.", ""]
    cols = [("spec_ok", "passes format gate"), ("len_words", "words"), ("copied5", "copied 5-grams"), ("nli_faith", "NLI faithfulness"),
            ("rouge_l", "ROUGE-L"), ("r_A_gated", "rm_A gated"), ("r_B_gated", "rm_B gated"), ("rm_A_overall", "rm_A raw")]
    body = []
    for r in s["rows"]:
        body.append([r["system"], r["n"]] + [f"{f2(r.get(k))} {ci(r.get(k + '_lo'), r.get(k + '_hi'))}".strip() if k in r else "" for k, _ in cols])
    out += [md(["system", "chats", *[title for _, title in cols]], body), ""]
    return out


def main() -> None:
    out = ["# Project 1: result tables", "",
           "Generated by `projects/1_open_ended_eval/tables.py` from the files under `runs/`. Do not edit by hand.", ""]
    v, r, p, s = load(P1 / "validity.json"), load(P1 / "raters.json"), load(P1 / "probes.json"), load(P1 / "scorecard.json")
    if v:
        out += section_validity(v)
    if r:
        out += section_raters(r)
    if p:
        out += section_probes(p)
    out += section_judge_probes()
    if s:
        out += section_scorecard(s)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"written {OUT} ({len(out)} lines)")


if __name__ == "__main__":
    main()
