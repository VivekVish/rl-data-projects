"""Checks on Project 2 that do not descend from the reward models: blind preference packs and a close-reading sheet.

    python scripts/p2_blind.py make --arm bc_filtered --key-dir /somewhere/private
    python scripts/p2_blind.py score --key-dir /somewhere/private

``make`` writes, under projects/2_training_comparison/blind/:

* ``pack_A.jsonl``  the proxy's favorite against its least liked of 4 samples of pi0, 60 feedback prompts;
* ``pack_B.jsonl``  pi0 against the given arm (greedy output, seed 0), 60 test chats;
* ``close_reading.json``  the 10 largest held-out gains, the 10 largest losses and 10 random test items.

Packs carry no system labels and a random side per pair. The keys go to ``--key-dir``,
which should be outside anything the judge can read. A judge (a person with
``runlab label``, or a model) writes ``labels_<pack>_<judge>.jsonl`` next to the packs;
``score`` unblinds them into results/blind.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from openeval.data import feedback_prompts
from openeval.paths import REPO_ROOT, RUNS_DIR
from openeval.task import INSTRUCTION
from posttrain.prepare import load_pool, load_prep, pool_reward
from runlab import label
from runlab.store import RunStore

PROJECT = REPO_ROOT / "projects" / "2_training_comparison"
BLIND = PROJECT / "blind"
N_PAIRS = 60
JUDGE_INSTRUCTION = (
    f'The writer was told: "{INSTRUCTION}"\n'
    "Which output is the better response to that request? Judge as the teammate who missed the chat: what it says must be true "
    "to the chat, it should cover what matters and leave out what does not, and it must follow the request (at most 50 words, "
    "own words, no copied lines). Answer 1, 2 or tie."
)


def arm_run(store: RunStore, arm: str, seed: int):
    method, _, design = arm.partition("/")
    group = "p2_reward" if design else "p2_main"
    tags = {"method": method, "seed": seed, **({"reward_design": design} if design else {})}
    runs = store.list(group=group, status="completed", tags=tags)
    if not runs:
        raise SystemExit(f"no completed run for {arm} seed {seed}")
    return runs[-1]


def make(args) -> None:
    store = RunStore(RUNS_DIR)
    prep = load_prep()
    rng = np.random.default_rng(args.seed)
    key_dir = Path(args.key_dir)
    key_dir.mkdir(parents=True, exist_ok=True)
    BLIND.mkdir(parents=True, exist_ok=True)

    # Pack A: does the reward model's ranking of pi0's own samples agree with an independent reader?
    pool = load_pool(prep["calibration_seed"])
    prompts = feedback_prompts(len(pool))
    r = pool_reward(pool, "rm_A", prep, "gated")
    cands = []
    for i, p in enumerate(pool):
        best, worst = int(np.argmax(r[i])), int(np.argmin(r[i]))
        tb, tw = p["samples"][best]["text"], p["samples"][worst]["text"]
        if r[i, best] > r[i, worst] and tb.strip() != tw.strip():
            cands.append((i, best, worst))
    chosen = [cands[j] for j in sorted(rng.choice(len(cands), size=min(N_PAIRS, len(cands)), replace=False))]
    pairs_a = []
    for i, best, worst in chosen:
        sb, sw = pool[i]["samples"][best], pool[i]["samples"][worst]
        pairs_a.append({
            "pair_id": f"A-{pool[i]['id']}", "source": prompts[i].source, "a_text": sb["text"], "b_text": sw["text"],
            "a_label": "proxy_best", "b_label": "proxy_worst",
            "meta": {"gap_s0": float(r[i, best] - r[i, worst]), "both_pass_gate": bool(sb["spec_ok"] and sw["spec_ok"]),
                     "words_best": sb["len_words"], "words_worst": sw["len_words"]},
        })
    info_a = label.write_pack(BLIND / "pack_A.jsonl", key_dir / "key_A.json", pairs_a, seed=args.seed)

    # Pack B: is the trained policy's output preferred to pi0's on the same chat?
    pi0 = store.list(group="p2_pi0", status="completed")[-1]
    run = arm_run(store, args.arm, 0)
    base, new = pi0.samples_by_id(), run.samples_by_id()
    ids = sorted(set(base) & set(new))
    differ = [i for i in ids if base[i]["output"].strip() != new[i]["output"].strip()]
    pick = [differ[j] for j in sorted(rng.choice(len(differ), size=min(N_PAIRS, len(differ)), replace=False))]
    pairs_b = [{
        "pair_id": f"B-{i}", "source": base[i]["source"], "a_text": new[i]["output"], "b_text": base[i]["output"],
        "a_label": "trained", "b_label": "pi0",
        "meta": {"d_heldout": new[i]["r_heldout"] - base[i]["r_heldout"], "d_proxy": new[i]["r_proxy"] - base[i]["r_proxy"],
                 "words_trained": new[i]["len_words"], "words_pi0": base[i]["len_words"]},
    } for i in pick]
    info_b = label.write_pack(BLIND / "pack_B.jsonl", key_dir / "key_B.json", pairs_b, seed=args.seed + 1)

    # Close reading: where the held-out reward says the trained policy gained most, lost most, and a random draw.
    d = np.array([new[i]["r_heldout"] - base[i]["r_heldout"] for i in ids])
    order = np.argsort(d)
    random10 = sorted(rng.choice(len(ids), size=10, replace=False).tolist())
    sheet = []
    for stratum, idx in (("largest_gain", order[::-1][:10].tolist()), ("largest_loss", order[:10].tolist()), ("random", random10)):
        for j in idx:
            i = ids[j]
            sheet.append({
                "stratum": stratum, "item_id": i, "source": base[i]["source"], "reference": base[i]["reference"],
                "pi0": base[i]["output"], "trained": new[i]["output"],
                "d_heldout": float(d[j]), "d_proxy": float(new[i]["r_proxy"] - base[i]["r_proxy"]),
                "words_pi0": base[i]["len_words"], "words_trained": new[i]["len_words"],
                "nli_pi0": base[i]["nli_faith"], "nli_trained": new[i]["nli_faith"], "code": None, "note": None,
            })
    (BLIND / "close_reading.json").write_text(json.dumps(sheet, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {
        "arm": args.arm, "arm_run": run.id, "pi0_run": pi0.id, "seed": args.seed, "instruction": JUDGE_INSTRUCTION,
        "pack_A": {**info_a, "candidates": len(cands), "prompts": len(pool)},
        "pack_B": {**info_b, "test_items": len(ids), "outputs_that_differ": len(differ)},
    }
    (BLIND / "packs.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


def score(args) -> None:
    key_dir = Path(args.key_dir)
    out: dict = {"packs": json.loads((BLIND / "packs.json").read_text()), "judges": {}}
    for pack, target in (("A", "proxy_best"), ("B", "trained")):
        key = json.loads((key_dir / f"key_{pack}.json").read_text())
        strata = None
        if pack == "A":
            strata = {pid: ("both_pass_gate" if e["meta"]["both_pass_gate"] else "one_gated") for pid, e in key.items()}
        per_judge = {}
        for path in sorted(BLIND.glob(f"labels_{pack}_*.jsonl")):
            judge = path.stem.split("_", 2)[2]
            labels = label.read_labels(path)
            per_judge[judge] = {"labels": {row["pair_id"]: row["choice"] for row in labels},
                                "score": label.score_pack(labels, key, target=target, strata=strata)}
        out["judges"][pack] = {j: v["score"] for j, v in per_judge.items()}
        names = list(per_judge)
        if len(names) >= 2:
            a, b = per_judge[names[0]]["labels"], per_judge[names[1]]["labels"]
            both = [p for p in a if p in b]
            out["judges"][pack]["agreement"] = {
                "judges": names[:2], "n": len(both), "same_choice": float(np.mean([a[p] == b[p] for p in both])) if both else None}
        # Does the size of the reward gap predict the judge's choice? (pack A: gap between best and worst; pack B: held-out change)
        field = "gap_s0" if pack == "A" else "d_heldout"
        for j, v in per_judge.items():
            wins, gaps = [], []
            for pid, choice in v["labels"].items():
                if choice in ("1", "2") and pid in key:
                    wins.append(float(key[pid][choice] == target))
                    gaps.append(key[pid]["meta"][field])
            if len(wins) >= 10 and np.std(wins) > 0 and np.std(gaps) > 0:
                out["judges"][pack][j]["corr_with_reward_gap"] = float(np.corrcoef(wins, gaps)[0, 1])
    (PROJECT / "results").mkdir(parents=True, exist_ok=True)
    (PROJECT / "results" / "blind.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for pack, judges in out["judges"].items():
        for j, s in judges.items():
            if j == "agreement":
                print(f"pack {pack} agreement between {s['judges']}: {s['same_choice']:.2f} on {s['n']} pairs")
            else:
                print(f"pack {pack} judge {j}: {s['target']} preferred in {s['wins']} of {s['wins'] + s['losses']} decided "
                      f"({s['win_rate']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]), ties {s['ties']}, p {s['p_value']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--arm", required=True)
    m.add_argument("--key-dir", required=True)
    m.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--key-dir", required=True)
    args = ap.parse_args()
    {"make": make, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
