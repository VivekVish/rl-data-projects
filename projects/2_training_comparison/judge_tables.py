"""Tables of the evidence in Project 2 that does not come from a reward model: judge ratings, blind pairs, close reading.

    python projects/2_training_comparison/judge_tables.py

Reads runs/judge_packs/p2_arms/results.json and runs/judge_packs/p2_arms2/results.json (the two ratings packs),
results/blind.json, results/blind_explore.json, results/blind_declared.json and blind/codes_*.jsonl; writes
results/judge.md and results/judge.json.
Every number the memo quotes about the judge is in those files.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = HERE / "results"
BLIND = HERE / "blind"
NAMES = {"reference": "human reference", "pi0": "`pi0` (start)", "sft_more": "sft_more", "bc_filtered": "bc_filtered", "dpo": "dpo", "rloo": "rloo",
         "rerank4": "rerank4 (no training: the proxy's favorite of 4 samples)", "dpo_neutral": "dpo/neutral (exploratory arm)"}
CODES = ["longer_correct", "longer_unsupported", "attribution_error", "copied_span", "repetition_filler", "shorter", "no_real_change"]


def md(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)])


def est(c: dict) -> str:
    return f"{c['estimate']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]"


def diff(c: dict) -> str:
    return f"{c['diff']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def ratings(r: dict, heading: str, intro: str) -> list[str]:
    out = [heading, "", intro, ""]
    order = [s for s in NAMES if s in r["systems"]]
    out += [md(["system", "content", "consistency", "relevance", "content against `pi0`", "p"],
               [[NAMES[s], est(r["systems"][s]["content"]), est(r["systems"][s]["consistency"]), est(r["systems"][s]["relevance"]),
                 diff(r["vs_baseline"][s]["content"]) if s in r["vs_baseline"] else "", f"{r['vs_baseline'][s]['content']['p_value']:.3f}" if s in r["vs_baseline"] else ""]
                for s in order]), ""]
    arms = [s for s in order if s in r["vs_baseline"] and s != "reference"]
    out += [md(["arm against `pi0`", "consistency", "relevance", "smallest content change detectable (80% power)"],
               [[NAMES[s], diff(r["vs_baseline"][s]["consistency"]), diff(r["vs_baseline"][s]["relevance"]), f"{2.8 * r['vs_baseline'][s]['content']['se']:.2f}"]
                for s in arms]), ""]
    sa = r.get("self_agreement")
    if sa:
        out += [f"Two judge instances on {sa['n_summaries']} repeated summaries: correlation {sa['consistency']['pooled_r']:.2f} (consistency) and "
                f"{sa['relevance']['pooled_r']:.2f} (relevance); same score in {100 * sa['consistency']['exact']:.0f}% and {100 * sa['relevance']['exact']:.0f}%.", ""]
    out += [r["note"], ""]
    return out


def retest(first: dict, second: dict) -> tuple[list[str], dict]:
    """The outputs that both ratings packs contain, rated in two separate judge sessions with different company."""
    a = {(x["system"], x["item_id"]): x for x in first["items"]}
    b = {(x["system"], x["item_id"]): x for x in second["items"]}
    shared = sorted(set(a) & set(b))
    systems = [s for s in NAMES if any(k[0] == s for k in shared)]
    res: dict = {"n_outputs": len(shared), "systems": {}}
    rows = []
    for s in systems:
        keys = [k for k in shared if k[0] == s]
        x = np.array([a[k]["content"] for k in keys])
        y = np.array([b[k]["content"] for k in keys])
        r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
        exact = {d: float(np.mean([a[k][d] == b[k][d] for k in keys])) for d in ("consistency", "relevance")}
        res["systems"][s] = {"n": len(keys), "mean_first": float(x.mean()), "mean_second": float(y.mean()), "r_content": r,
                             "mean_abs_diff": float(np.abs(x - y).mean()), "exact": exact}
        rows.append([NAMES[s], len(keys), f"{x.mean():.2f}", f"{y.mean():.2f}", "n/a" if r is None else f"{r:.2f}", f"{np.abs(x - y).mean():.2f}",
                     f"{100 * exact['consistency']:.0f}% / {100 * exact['relevance']:.0f}%"])
    out = ["### The same outputs in both packs", "",
           f"{len(shared)} outputs were rated in both packs: by different judge instances, and next to different other summaries of the same chat. "
           "The correlation is across chats inside one system, so it is not inflated by the distance between systems.", "",
           md(["system", "outputs", "content, pack 1", "content, pack 2", "correlation across chats", "mean absolute difference", "same score (consistency / relevance)"], rows), ""]
    models = [s for s in systems if s != "reference" and s != "pi0"]
    for s in models:
        if s in first["vs_baseline"] and s in second["vs_baseline"]:
            v1, v2 = first["vs_baseline"][s]["content"], second["vs_baseline"][s]["content"]
            res["systems"][s]["vs_pi0_first"], res["systems"][s]["vs_pi0_second"] = v1["diff"], v2["diff"]
            out += [f"`{s}` against `pi0`, content: {diff(v1)} in pack 1 and {diff(v2)} in pack 2.", ""]
    return out, res


def pair_rows(name: str, what: str, judges: dict) -> list[list]:
    rows = []
    for j, s in judges.items():
        if j == "agreement":
            continue
        rows.append([name, what, j, f"{s['wins']} of {s['wins'] + s['losses']}", f"{100 * s['win_rate']:.0f}% [{100 * s['lo']:.0f}, {100 * s['hi']:.0f}]",
                     s["ties"], f"{s['p_value']:.3f}"])
    return rows


def pairs(b: dict | None, e: dict | None, rep_: dict | None = None) -> list[str]:
    out = ["## 2. Blind pairwise preferences (60 pairs per pack; two independent judge instances for packs A to E, one per pack of a declared test)", "",
           "The judge saw the chat, the two outputs in random order without labels, and the task instruction. \"Preferred\" counts decided pairs; "
           "the interval is a Wilson interval; p is a two-sided sign test.", ""]
    rows = []
    if b:
        arm = b["packs"]["arm"]
        rows += pair_rows("A (pre-registered)", "the proxy's favorite of 4 `pi0` samples, against its least liked", b["judges"]["A"])
        rows += pair_rows("B (pre-registered)", f"`{arm}` (recommended by the rule) against `pi0`", b["judges"]["B"])
    for pack, x in (e or {}).items():
        kind = (f"replication of {x['packs']['replicates']}" if x["packs"].get("replicates")
                else f"declared test, note {x['packs']['test']}" if x["packs"].get("test") else "exploratory")
        seed = f" (seed {x['packs']['model_seed']})" if "model_seed" in x["packs"] else ""
        rows += pair_rows(f"{pack} ({kind})", f"`{x['packs']['a']}`{seed} against `{x['packs']['b']}`", x["judges"])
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
    for name, g in (rep_ or {}).items():
        by = ", ".join(f"{k} (seed {v['model_seed']}): {v['wins']} of {v['wins'] + v['losses']}" for k, v in g["packs"].items())
        result = (f"`{g['a']}` preferred to `{g['b']}` in {g['wins']} of {g['decided']} decided pairs: "
                  f"{100 * g['win_rate']:.0f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}], one-sided p {g['p_one_sided']:.2f}, {g['ties']} ties. By pack: {by}.")
        if g.get("kind", "replication") == "replication":
            out += [f"**Replication of pack {name}** (the test was written down before the packs were made: new chats, one pack per training seed, "
                    f"one judge instance per pack). {result}", ""]
        else:
            reading = {"passed": f"under the declared level of {g['level']}: the test passed",
                       "failed": "at or above 0.05: the test failed",
                       "suggestive": f"between the declared level of {g['level']} and 0.05: suggestive, by the reading declared in advance"}[g["verdict"]]
            out += [f"**Declared test of deviation {name}** (written down before the packs were made: chats that differ between the packs, one pack per "
                    f"training seed, one judge instance per pack). {result} The one-sided p is {reading}.", ""]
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
    stored: dict = {}
    how = ("Rated 1 to 5 by the judge validated in Project 1, blinded, all systems of a chat side by side. Content is the mean of consistency and "
           "relevance. Intervals: bootstrap over chats; differences are paired by chat.")
    r = load(REPO / "runs" / "judge_packs" / "p2_arms" / "results.json")
    if r:
        lines += ratings(r, f"## 1. Judge ratings of the arms ({r['n_chats_scored']} test chats, one trained model per arm, seed 0)", how)
    r2 = load(REPO / "runs" / "judge_packs" / "p2_arms2" / "results.json")
    if r2:
        lines += ratings(r2, f"## 1b. A second ratings pack: the controls and the exploratory arm (the same {r2['n_chats_scored']} chats, seed 0)",
                         "Made after the first pack was read, so exploratory. Same rubric and protocol, new judge instances. The human reference, `pi0` and "
                         "`dpo` are in both packs, which gives a retest.")
        if r:
            text, stored["retest"] = retest(r, r2)
            lines += text
    lines += pairs(load(OUT / "blind.json"), load(OUT / "blind_explore.json"), load(OUT / "blind_declared.json"))
    lines += reading()
    (OUT / "judge.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "judge.json").write_text(json.dumps(stored, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
