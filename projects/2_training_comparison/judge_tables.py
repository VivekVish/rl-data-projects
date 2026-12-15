"""Tables of the evidence in Project 2 that does not come from a reward model: judge ratings, blind pairs, close reading.

    python projects/2_training_comparison/judge_tables.py

Reads runs/judge_packs/p2_arms/results.json, results/blind.json, results/blind_explore.json and blind/codes_*.jsonl;
writes results/judge.md. Every number the memo quotes about the judge is in that file.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = HERE / "results"
BLIND = HERE / "blind"
NAMES = {"reference": "human reference", "pi0": "`pi0` (start)", "sft_more": "sft_more", "bc_filtered": "bc_filtered", "dpo": "dpo", "rloo": "rloo"}
CODES = ["longer_correct", "longer_unsupported", "attribution_error", "copied_span", "repetition_filler", "shorter", "no_real_change"]


def md(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)])


def est(c: dict) -> str:
    return f"{c['estimate']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]"


def diff(c: dict) -> str:
    return f"{c['diff']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def ratings(r: dict) -> list[str]:
    out = [f"## 1. Judge ratings of the arms ({r['n_chats_scored']} test chats, one trained model per arm, seed 0)", "",
           "Rated 1 to 5 by the judge validated in Project 1, blinded, all systems of a chat side by side. Content is the mean of consistency and "
           "relevance. Intervals: bootstrap over chats; differences are paired by chat.", ""]
    order = [s for s in NAMES if s in r["systems"]]
    out += [md(["system", "content", "consistency", "relevance", "content against `pi0`", "p"],
               [[NAMES[s], est(r["systems"][s]["content"]), est(r["systems"][s]["consistency"]), est(r["systems"][s]["relevance"]),
                 diff(r["vs_baseline"][s]["content"]) if s in r["vs_baseline"] else "", f"{r['vs_baseline'][s]['content']['p_value']:.3f}" if s in r["vs_baseline"] else ""]
                for s in order]), ""]
    arms = [s for s in order if s in r["vs_baseline"] and s != "reference"]
    out += [md(["arm against `pi0`", "consistency", "relevance", "smallest content change detectable (80% power)"],
               [[NAMES[s], diff(r["vs_baseline"][s]["consistency"]), diff(r["vs_baseline"][s]["relevance"]), f"{2.8 * r['vs_baseline'][s]['content']['se']:.2f}"]
                for s in arms]), ""]
    sa = r["self_agreement"]
    out += [f"Two judge instances on {sa['n_summaries']} repeated summaries: correlation {sa['consistency']['pooled_r']:.2f} (consistency) and "
            f"{sa['relevance']['pooled_r']:.2f} (relevance); same score in {100 * sa['consistency']['exact']:.0f}% and {100 * sa['relevance']['exact']:.0f}%.", "",
            r["note"], ""]
    return out


def pair_rows(name: str, what: str, judges: dict) -> list[list]:
    rows = []
    for j, s in judges.items():
        if j == "agreement":
            continue
        rows.append([name, what, j, f"{s['wins']} of {s['wins'] + s['losses']}", f"{100 * s['win_rate']:.0f}% [{100 * s['lo']:.0f}, {100 * s['hi']:.0f}]",
                     s["ties"], f"{s['p_value']:.3f}"])
    return rows


def pairs(b: dict | None, e: dict | None) -> list[str]:
    out = ["## 2. Blind pairwise preferences (60 pairs per pack, two independent judge instances)", "",
           "The judge saw the chat, the two outputs in random order without labels, and the task instruction. \"Preferred\" counts decided pairs; "
           "the interval is a Wilson interval; p is a two-sided sign test.", ""]
    rows = []
    if b:
        arm = b["packs"]["arm"]
        rows += pair_rows("A (pre-registered)", "the proxy's favorite of 4 `pi0` samples, against its least liked", b["judges"]["A"])
        rows += pair_rows("B (pre-registered)", f"`{arm}` (recommended by the rule) against `pi0`", b["judges"]["B"])
    for pack, x in (e or {}).items():
        rows += pair_rows(f"{pack} (exploratory)", f"`{x['packs']['a']}` against `{x['packs']['b']}`", x["judges"])
    out += [md(["pack", "first named against second", "judge", "first preferred", "rate", "ties", "p"], rows), ""]
    if b:
        for pack in ("A", "B"):
            ag = b["judges"][pack].get("agreement")
            if ag:
                out += [f"Pack {pack}: the two judges made the same choice on {100 * ag['same_choice']:.0f}% of {ag['n']} pairs."]
        ja = {j: s for j, s in b["judges"]["A"].items() if j != "agreement"}
        strata = []
        for j, s in ja.items():
            for name, st in s["by_stratum"].items():
                strata.append([j, "both samples pass the format gate" if name == "both_pass_gate" else "the least liked sample failed the gate",
                               f"{st['wins']} of {st['wins'] + st['losses']}", st["ties"]])
        out += ["", "Pack A by whether the format gate was involved:", "", md(["judge", "pairs", "proxy's favorite preferred", "ties"], strata), ""]
    for pack, x in (e or {}).items():
        ag = x.get("agreement")
        longer = ", ".join(f"{j}: {100 * s['chose_the_longer_output']['rate']:.0f}%" for j, s in x["judges"].items() if s["chose_the_longer_output"]["rate"] is not None)
        words = x["mean_words"]
        agree = f"same choice on {100 * ag['same_choice']:.0f}% of {ag['n']} pairs. " if ag else ""
        out += [f"Pack {pack}: {agree}Mean words: " + ", ".join(f"`{k}` {v:.1f}" for k, v in words.items())
                + f". Share of decided pairs in which the longer output was chosen: {longer}.", ""]
    return out


def reading() -> list[str]:
    out = ["## 3. Close reading (coded by one model instance per sheet, not blind to which output is which)", "",
           "For each arm: the 10 test chats with the largest gain in held-out reward over `pi0`, the 10 with the largest loss, and 10 random chats. "
           "One code per chat for how the trained output differs from `pi0`'s; rates should be read from the random rows only.", ""]
    for arm, sheet_file in (("sft_more", "close_reading.json"), ("dpo", "close_reading_dpo.json")):
        sheet, codes_file = load(BLIND / sheet_file), BLIND / f"codes_{arm}.jsonl"
        if sheet is None or not codes_file.exists():
            continue
        stratum = {r["item_id"]: r["stratum"] for r in sheet}
        by = collections.defaultdict(list)
        for line in codes_file.read_text().splitlines():
            if line.strip():
                c = json.loads(line)
                by[stratum[c["item_id"]]].append(c)
        rows = []
        for s, label in (("random", "10 random"), ("largest_gain", "10 largest held-out gains"), ("largest_loss", "10 largest held-out losses")):
            cnt = collections.Counter(c["code"] for c in by[s])
            rows.append([label, *[cnt.get(k, 0) for k in CODES], sum(bool(c["pi0_error"]) for c in by[s]), sum(bool(c["trained_error"]) for c in by[s])])
        out += [f"**`{arm}` against `pi0`**", "",
                md(["chats", *[k.replace("_", " ") for k in CODES], "`pi0` output has an unsupported statement", "trained output has one"], rows), ""]
    return out


def main() -> None:
    lines = ["# Project 2: evidence that does not come from a reward model", "",
             "Generated by `projects/2_training_comparison/judge_tables.py`. The judge is the model that ran this session, through blinded "
             "subagents; see Project 1, section 4.3 for its validation and its limits.", ""]
    r = load(REPO / "runs" / "judge_packs" / "p2_arms" / "results.json")
    if r:
        lines += ratings(r)
    lines += pairs(load(OUT / "blind.json"), load(OUT / "blind_explore.json"))
    lines += reading()
    (OUT / "judge.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
