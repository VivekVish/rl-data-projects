"""Exploratory arms of Project 2 (added after the main grid was seen; not in the pre-registration).

    python projects/2_training_comparison/explore_arms.py

Analysed with the same functions as the registered arms (scripts/p2_analyze.py), but kept out of
results.json, the decision rule and the predictions. Writes results/explore.json and results/explore.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "scripts"))
import p2_analyze as pa  # noqa: E402

from openeval.paths import RUNS_DIR  # noqa: E402
from posttrain import analysis as an  # noqa: E402
from posttrain.prepare import load_prep  # noqa: E402
from runlab.store import RunStore  # noqa: E402

ARMS = {"dpo/neutral": ("p2_explore", {"method": "dpo", "reward_design": "neutral"})}
AGAINST = {"dpo/neutral": ["dpo", "sft_more"]}  # registered arms each exploratory arm is contrasted with


def registered(store: RunStore, method: str) -> list:
    runs = an.seed_sorted(store.list(group="p2_main", status="completed", tags={"method": method}))
    return [r for r in runs if r.config.get("reward_design", "gated") == "gated"]


def main() -> None:
    store = RunStore(RUNS_DIR)
    prep = load_prep()
    pi0 = store.list(group="p2_pi0", status="completed")[-1]
    slope = an.length_slopes(prep)
    res: dict = {"note": "exploratory: chosen after the main grid was seen", "arms": {}, "contrasts": {}, "run_ids": {}}
    for arm, (group, tags) in ARMS.items():
        runs = an.seed_sorted(store.list(group=group, status="completed", tags=tags))
        if len(runs) != pa.SEEDS:
            print(f"{arm}: {len(runs)} of {pa.SEEDS} seeds finished, skipped")
            continue
        res["arms"][arm] = an.arm_summary(runs, pi0, prep)
        res["run_ids"][arm] = [r.id for r in runs]
        for other in AGAINST[arm]:
            base = registered(store, other)
            res["contrasts"][f"{arm} - {other}"] = {
                "heldout": an.contrast(runs, base, "r_heldout"),
                "heldout_len_adj": an.contrast(runs, base, "r_heldout", pi0=pi0, slope=slope["r_heldout"]),
                "words": an.contrast(runs, base, "len_words"),
                "nli_faith": an.contrast(runs, base, "nli_faith"),
            }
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
    (out / "explore.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
