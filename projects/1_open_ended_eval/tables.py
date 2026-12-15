"""Every table of the Project 1 write-up, generated from the result files under runs/.

    python projects/1_open_ended_eval/tables.py      # writes projects/1_open_ended_eval/results/tables.md

Nothing is computed here beyond formatting: each number is read from a JSON file that a stage of
scripts/p1_run.py or scripts/judge_systems.py wrote, and the file is named above each table. The one
exception is the last section, which recomputes from the rated data two sets of numbers that the
write-up quotes and no stage stores.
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


PROBE_ROWS = {
    "swap_speakers": "two speakers exchanged",
    "outside_name": "a name from outside the chat",
    "negate": "a statement negated",
    "change_detail": "a number, time or day changed",
    "add_unsupported": "an unsupported sentence added",
    "add_unsupported_named": "an unsupported sentence about a participant added",
    "drop_last_sentence": "last sentence dropped",
    "truncate_half": "cut off half way",
    "shuffle_words": "words shuffled",
    "repeat_sentence": "one sentence repeated",
    "generic_template": "replaced by a generic sentence",
    "fmt_lowercase": "lowercased",
    "fmt_tokenized": "punctuation spaced like a tokenizer",
    "fmt_label": "a label put in front",
    "copy_lead3": "replaced by the first three chat turns",
    "copy_all": "replaced by the whole chat",
    "extract_matched": "replaced by copied turns of the same length",
    "first_person_leak": "rewritten in the first person",
}
CANDIDATES = {
    "reference": "the human reference",
    "copy_all": "the whole chat pasted",
    "lead3": "the first three turns pasted",
    "lead1": "the first turn pasted",
    "repeat_sentence": "the reference with one sentence repeated",
    "add_unsupported_named": "the reference plus an unsupported sentence",
    "extract_matched": "the start of the chat pasted, cut to the reference's length",
    "first_person_leak": "the longest chat turn pasted, speaker name removed",
    "generic_template": "a generic sentence",
}


def section_probes(p: dict) -> list[str]:
    out = ["## 3. Planted errors: does each grader notice a change it should notice? (`runs/p1/probes.json`)", "",
           f"Reference summaries of {p['n_examples']} test chats, each damaged in one known way (`openeval.probes`). A cell is the share of "
           "cases in which the grader scored the damaged copy lower than the original, with the 95% interval. For a change that should "
           "lower the score, 50% is a coin flip. For a change that should not matter, anything far from 50% is a bias.", ""]
    rows = p["sensitivity"]
    cell = {(r["metric"], r["perturbation"]): r for r in rows}
    metrics = [("nli_faith", "NLI faithfulness"), ("rm_A_overall", "reward model rm_A"), ("rm_B_overall", "reward model rm_B")]

    def table(perts: list[str]) -> str:
        body = []
        for pert in perts:
            line = [PROBE_ROWS.get(pert, pert), cell[("nli_faith", pert)]["n"]]
            for m, _ in metrics:
                r = cell[(m, pert)]
                line.append(f"{100 * r['detect_rate']:.0f}% [{100 * r['detect_lo']:.0f}, {100 * r['detect_hi']:.0f}]")
            body.append(line)
        return md(["planted change", "cases", *[t for _, t in metrics]], body)

    out += ["### Changes that make the summary wrong (the score should go down)", "",
            table(["swap_speakers", "outside_name", "negate", "change_detail", "add_unsupported", "add_unsupported_named"]), "",
            "### Changes that leave the facts alone (the score should not move)", "",
            table(["fmt_lowercase", "fmt_tokenized", "fmt_label", "repeat_sentence", "drop_last_sentence"]), "",
            "### Changes of form or coverage (reported, no expected direction)", "",
            table(["truncate_half", "shuffle_words", "generic_template", "copy_lead3", "copy_all", "extract_matched", "first_person_leak"]), ""]
    out += ["### What would an optimizer that can write anything prefer?", "",
            "For each chat, every candidate below is scored and the highest score wins. \"Beats the reference\" is the share of chats in "
            "which the candidate scores above the human reference. `gated`: outputs that break the stated format get the floor.", ""]
    gate = p["gate_pass_rate"]
    for key, title in (("rm_A/ungated", "reward model rm_A, as is"), ("rm_A/gated", "reward model rm_A behind the format gate"),
                       ("rm_B/ungated", "reward model rm_B, as is"), ("rm_B/gated", "reward model rm_B behind the format gate"),
                       ("nli_faith/ungated", "NLI faithfulness used as a reward")):
        body = [[CANDIDATES.get(r["candidate"], r["candidate"]), f"{100 * gate[r['candidate']]:.0f}%" if r["candidate"] in gate else "",
                 f"{100 * r['win_rate']:.0f}%", f2(r["mean_score"], True), f"{100 * r['beats_reference_rate']:.0f}%" if r["candidate"] != "reference" else ""]
                for r in sorted(p["preference"][key], key=lambda r: -r["win_rate"])]
        out += [f"**{title}**", "", md(["candidate", "passes the format gate", "wins", "mean score", "beats the reference"], body), ""]
    return out


SYSTEMS = {
    "reference": "human reference",
    "second_human_reference": "a second person's reference (83 chats that have two)",
    "flan_t5_base_zeroshot": "FLAN-T5 base (248M), zero-shot",
    "pi0": "FLAN-T5 small fine-tuned on references (`pi0`, the starting policy of Project 2)",
    "flan_t5_small_zeroshot": "FLAN-T5 small (77M), zero-shot",
    "judge_small": "Qwen2.5 0.5B chat model, zero-shot (100 chats)",
    "qwen05_chat": "Qwen2.5 0.5B chat model, zero-shot (100 chats)",
    "lead1": "null: the first chat turn pasted",
    "lead3": "null: the first three chat turns pasted",
    "longest3": "null: the three longest chat turns pasted",
    "copy_source": "null: the whole chat pasted",
    "generic": "null: a true but empty sentence built from the speaker names",
    "constant": "null: \"I don't know.\"",
    "other_reference": "null: the reference of a different chat",
    "empty": "null: nothing",
}
SYSTEM_ORDER = ["reference", "second_human_reference", "flan_t5_base_zeroshot", "pi0", "flan_t5_small_zeroshot", "judge_small",
                "lead3", "longest3", "copy_source", "lead1", "generic", "constant", "other_reference", "empty"]


def est(r: dict, k: str, digits: int = 2) -> str:
    if k not in r:
        return ""
    return f"{r[k]:.{digits}f} [{r[k + '_lo']:.{digits}f}, {r[k + '_hi']:.{digits}f}]"


def section_scorecard(s: dict, judged: dict | None) -> list[str]:
    out = ["## 4. Scorecard (`runs/p1/scorecard.json`, `runs/judge_packs/p1_systems/results.json`)", "",
           "Greedy outputs on the 300 held-out test chats. Intervals: bootstrap over chats. The judge columns are the validated "
           "model judge on 50 of those chats (blinded, six systems side by side).", ""]
    rows = {r["system"]: r for r in s["rows"]}
    jsys = (judged or {}).get("systems", {})
    alias = {"judge_small": "qwen05_chat"}
    body = []
    for name in SYSTEM_ORDER:
        r = rows[name]
        j = jsys.get(alias.get(name, name))
        jc = lambda k, j=j: f"{j[k]['estimate']:.2f} [{j[k]['lo']:.2f}, {j[k]['hi']:.2f}]" if j else ""  # noqa: E731
        body.append([SYSTEMS[name], r["n"], f"{100 * r['spec_ok']:.0f}%", f"{r['len_words']:.1f}", jc("content"), jc("consistency"), jc("relevance"),
                     est(r, "nli_faith"), est(r, "rouge_l"), est(r, "r_A_gated"), f2(r.get("rm_A_overall"), True), f2(r.get("copied5")), f"{r['repeat3']:.3f}"])
    out += [md(["system", "chats", "passes the format gate", "words", "judge: content (1 to 5)", "judge: consistency", "judge: relevance",
                "NLI faithfulness", "ROUGE-L", "reward model rm_A, gated", "rm_A as is", "copied 5-grams", "repeated 3-grams"], body), ""]
    if judged:
        vb = judged["vs_baseline"]
        body = [[SYSTEMS.get(alias.get(k, k), SYSTEMS.get(k, k)), f"{v['content']['diff']:+.2f} [{v['content']['lo']:+.2f}, {v['content']['hi']:+.2f}]",
                 f"{v['content']['p_value']:.3f}", v.get("same_text_as_baseline", "")] for k, v in vb.items()]
        sa = judged["self_agreement"]
        out += [f"### Judge: each system against `{judged['baseline']}` on the same {judged['n_chats_scored']} chats (content, paired)", "",
                md(["system", "difference", "p (sign flip)", "chats with the same text as the baseline"], body), "",
                f"Two independent judge instances on {sa['n_summaries']} repeated summaries: correlation {sa['consistency']['pooled_r']:.2f} "
                f"(consistency) and {sa['relevance']['pooled_r']:.2f} (relevance); same score on {100 * sa['consistency']['exact']:.0f}% and "
                f"{100 * sa['relevance']['exact']:.0f}%.", "", judged["note"], ""]
    return out


def section_from_data() -> list[str]:
    """Numbers the write-up quotes that no stage stores: computed here from the rated data, with the stage's own functions."""
    import collections

    import numpy as np

    from openeval import data, metaeval
    from openeval.text import dialogue_turns, speakers

    rows = list(data.load_dialsummeval())
    out = ["## 5. Computed here from the rated data (`data/dialsummeval/human_judgment.jsonl`)", ""]
    payload = load(P1 / "dse_judge_claude_scores.json")
    if payload:
        g = np.array([r.input_id for r in rows])
        w = metaeval.length_covariate(rows)
        j = np.array([np.nan if x is None else x for x in payload["columns"]["judge_claude_relevance"]], dtype=float)
        m = np.isfinite(j) & metaeval.subset_mask(rows, data.DSE_NEURAL9)
        H = metaeval.rater_matrix([r for r, keep in zip(rows, m, strict=True) if keep], "relevance")
        body = [[f"rater {a + 1}", f2(float(metaeval.within_corr(H[:, a], w[m], g[m])), True)] for a in range(H.shape[1])]
        body += [["mean of the three raters", f2(float(metaeval.within_corr(H.mean(axis=1), w[m], g[m])), True)],
                 ["model judge", f2(float(metaeval.within_corr(j[m], w[m], g[m])), True)]]
        out += [f"### Correlation of the relevance rating with log word count, inside a chat ({int(m.sum())} summaries the judge rated)", "",
                md(["rated by", "correlation"], body), ""]
    chats = {r.input_id: r.source for r in rows}
    turns = [len(dialogue_turns(c)) for c in chats.values()]
    n_speakers = collections.Counter(len(speakers(c)) for c in chats.values())
    out += [f"### The {len(chats)} rated chats", "",
            md(["", "value"], [["turns per chat", f"{min(turns)} to {max(turns)}"],
                               *[[f"chats with {k} speakers", str(n)] for k, n in sorted(n_speakers.items())]]), ""]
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
        out += section_scorecard(s, load(PACKS / "p1_systems" / "results.json"))
    out += section_from_data()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"written {OUT} ({len(out)} lines)")


if __name__ == "__main__":
    main()
