"""Exploratory blind pack for Project 2 (not in the pre-registration): one arm against another, pairwise.

    python projects/2_training_comparison/explore_packs.py make --a dpo --b sft_more --key-dir <private dir>
    python projects/2_training_comparison/explore_packs.py score --key-dir <private dir>

``make`` writes blind/pack_C.jsonl (60 test chats on which the two greedy outputs of seed 0 differ) and
blind/close_reading_<a>.json (the sheet of scripts/p2_blind.py, for arm a against pi0). ``score`` unblinds
labels_C_<judge>.jsonl into results/blind_explore.json. Used for the arm that the length guardrail excluded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "scripts"))
import p2_blind  # noqa: E402

from openeval.paths import RUNS_DIR  # noqa: E402
from runlab import label  # noqa: E402
from runlab.store import RunStore  # noqa: E402

BLIND = p2_blind.BLIND


def make(args) -> None:
    store = RunStore(RUNS_DIR)
    rng = np.random.default_rng(args.seed)
    key_dir = Path(args.key_dir)
    run_a, run_b = p2_blind.arm_run(store, args.a, 0), p2_blind.arm_run(store, args.b, 0)
    a, b = run_a.samples_by_id(), run_b.samples_by_id()
    ids = sorted(set(a) & set(b))
    differ = [i for i in ids if a[i]["output"].strip() != b[i]["output"].strip()]
    pick = [differ[j] for j in sorted(rng.choice(len(differ), size=min(p2_blind.N_PAIRS, len(differ)), replace=False))]
    pairs = [{
        "pair_id": f"C-{i}", "source": a[i]["source"], "a_text": a[i]["output"], "b_text": b[i]["output"],
        "a_label": args.a, "b_label": args.b,
        "meta": {"d_heldout": a[i]["r_heldout"] - b[i]["r_heldout"], "words_a": a[i]["len_words"], "words_b": b[i]["len_words"],
                 "gate_a": int(a[i]["spec_ok"]), "gate_b": int(b[i]["spec_ok"])},
    } for i in pick]
    info = label.write_pack(BLIND / "pack_C.jsonl", key_dir / "key_C.json", pairs, seed=args.seed)

    pi0 = store.list(group="p2_pi0", status="completed")[-1]
    base = pi0.samples_by_id()
    d = np.array([a[i]["r_heldout"] - base[i]["r_heldout"] for i in ids])
    order = np.argsort(d)
    random10 = sorted(rng.choice(len(ids), size=10, replace=False).tolist())
    sheet = []
    for stratum, idx in (("largest_gain", order[::-1][:10].tolist()), ("largest_loss", order[:10].tolist()), ("random", random10)):
        for j in idx:
            i = ids[j]
            sheet.append({"stratum": stratum, "item_id": i, "source": base[i]["source"], "reference": base[i]["reference"],
                          "pi0": base[i]["output"], "trained": a[i]["output"], "d_heldout": float(d[j]),
                          "words_pi0": base[i]["len_words"], "words_trained": a[i]["len_words"],
                          "nli_pi0": base[i]["nli_faith"], "nli_trained": a[i]["nli_faith"], "code": None, "note": None})
    name = args.a.replace("/", "_")
    (BLIND / f"close_reading_{name}.json").write_text(json.dumps(sheet, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"a": args.a, "b": args.b, "run_a": run_a.id, "run_b": run_b.id, "seed": args.seed, "instruction": p2_blind.JUDGE_INSTRUCTION,
            "pack_C": {**info, "test_items": len(ids), "outputs_that_differ": len(differ)}}
    (BLIND / "packs_explore.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


def score(args) -> None:
    meta = json.loads((BLIND / "packs_explore.json").read_text())
    key = json.loads((Path(args.key_dir) / "key_C.json").read_text())
    strata = {pid: ("both_pass_gate" if e["meta"]["gate_a"] and e["meta"]["gate_b"] else "one_fails_gate") for pid, e in key.items()}
    out: dict = {"packs": meta, "judges": {}}
    choices = {}
    for path in sorted(BLIND.glob("labels_C_*.jsonl")):
        judge = path.stem.split("_", 2)[2]
        labels = label.read_labels(path)
        choices[judge] = {row["pair_id"]: row["choice"] for row in labels}
        s = label.score_pack(labels, key, target=meta["a"], strata=strata)
        longer = [float(key[p][c] == ("a" if key[p]["meta"]["words_a"] > key[p]["meta"]["words_b"] else "b") or
                        key[p][c] == (meta["a"] if key[p]["meta"]["words_a"] > key[p]["meta"]["words_b"] else meta["b"]))
                  for p, c in choices[judge].items() if c in ("1", "2") and key[p]["meta"]["words_a"] != key[p]["meta"]["words_b"]]
        s["chose_the_longer_output"] = {"n": len(longer), "rate": float(np.mean(longer)) if longer else None}
        out["judges"][judge] = s
    names = list(choices)
    if len(names) >= 2:
        both = [p for p in choices[names[0]] if p in choices[names[1]]]
        out["agreement"] = {"judges": names[:2], "n": len(both), "same_choice": float(np.mean([choices[names[0]][p] == choices[names[1]][p] for p in both]))}
    words = [(e["meta"]["words_a"], e["meta"]["words_b"]) for e in key.values()]
    out["mean_words"] = {meta["a"]: float(np.mean([w[0] for w in words])), meta["b"]: float(np.mean([w[1] for w in words]))}
    (HERE / "results" / "blind_explore.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for j, s in out["judges"].items():
        print(f"pack C judge {j}: {s['target']} preferred in {s['wins']} of {s['wins'] + s['losses']} decided "
              f"({s['win_rate']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]), ties {s['ties']}, p {s['p_value']:.3f}; "
              f"chose the longer output {s['chose_the_longer_output']['rate']:.2f}")
    if "agreement" in out:
        print(f"agreement: {out['agreement']['same_choice']:.2f} on {out['agreement']['n']} pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--a", required=True)
    m.add_argument("--b", required=True)
    m.add_argument("--key-dir", required=True)
    m.add_argument("--seed", type=int, default=9)
    s = sub.add_parser("score")
    s.add_argument("--key-dir", required=True)
    args = ap.parse_args()
    {"make": make, "score": score}[args.cmd](args)
