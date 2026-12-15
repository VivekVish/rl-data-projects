"""Exploratory blind packs for Project 2 (not in the pre-registration): one arm against another, pairwise.

    python projects/2_training_comparison/explore_packs.py make --pack C --a dpo --b sft_more --sheet --key-dir <private dir>
    python projects/2_training_comparison/explore_packs.py make --pack D --a dpo/neutral --b pi0 --seed 10 --key-dir <private dir>
    python projects/2_training_comparison/explore_packs.py make --pack F --a dpo/neutral --b pi0 --model-seed 1 --seed 12 \
        --exclude D --replicates D --key-dir <private dir>       # new chats, another training seed: a replication of pack D
    python projects/2_training_comparison/explore_packs.py make --pack J --a bc_filtered/neutral --b pi0 --model-seed 1 --seed 16 \
        --exclude I --test 12 --level 0.025 --key-dir <private dir>   # one pack of the test declared in deviation note 12
    python projects/2_training_comparison/explore_packs.py score --key-dir <private dir>

``make`` writes blind/pack_<P>.jsonl (60 test chats on which the two outputs of seed 0 differ) and, with --sheet,
blind/close_reading_<a>.json (the sheet of scripts/p2_blind.py, for arm a against pi0). ``score`` unblinds every
labels_<P>_<judge>.jsonl into results/blind_explore.json and pools the packs of each test that was declared before its
packs were made (a replication of an earlier pack, or a test named by its deviation note) into results/blind_declared.json.
Arms: a method of the main grid, method/reward_design, bc_random, rerank4 or pi0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as _st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "scripts"))
import p2_blind  # noqa: E402

from openeval.paths import RUNS_DIR  # noqa: E402
from runlab import label  # noqa: E402
from runlab.store import RunStore  # noqa: E402

BLIND = p2_blind.BLIND


def find_run(store: RunStore, arm: str, seed: int = 0):
    """The completed run of an arm for one seed (pi0 has a single run)."""
    if arm == "pi0":
        return store.list(group="p2_pi0", status="completed")[-1]
    method, _, design = arm.partition("/")
    tags = {"method": method, "seed": seed, **({"reward_design": design} if design else {})}
    for group in (("p2_reward", "p2_explore") if design else ("p2_main", "p2_controls", "p2_rerank")):
        runs = store.list(group=group, status="completed", tags=tags)
        if runs:
            return runs[-1]
    raise SystemExit(f"no completed run for {arm} seed {seed}")


def load_meta() -> dict:
    path = BLIND / "packs_explore.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    return {"C": meta} if "a" in meta else meta  # the first version of this file described pack C only


def make(args) -> None:
    store = RunStore(RUNS_DIR)
    rng = np.random.default_rng(args.seed)
    key_dir = Path(args.key_dir)
    run_a, run_b = find_run(store, args.a, args.model_seed), find_run(store, args.b)
    a, b = run_a.samples_by_id(), run_b.samples_by_id()
    ids = sorted(set(a) & set(b))
    used = set()  # chats of earlier packs: a pair id is "<pack>-<item id>", so the public pack files are enough
    for other in args.exclude:
        used |= {json.loads(line)["pair_id"].split("-", 1)[1] for line in (BLIND / f"pack_{other}.jsonl").read_text().splitlines() if line.strip()}
    differ = [i for i in ids if a[i]["output"].strip() != b[i]["output"].strip() and i not in used]
    pick = [differ[j] for j in sorted(rng.choice(len(differ), size=min(p2_blind.N_PAIRS, len(differ)), replace=False))]
    pairs = [{
        "pair_id": f"{args.pack}-{i}", "source": a[i]["source"], "a_text": a[i]["output"], "b_text": b[i]["output"],
        "a_label": args.a, "b_label": args.b,
        "meta": {"d_heldout": a[i]["r_heldout"] - b[i]["r_heldout"], "words_a": a[i]["len_words"], "words_b": b[i]["len_words"],
                 "gate_a": int(a[i]["spec_ok"]), "gate_b": int(b[i]["spec_ok"])},
    } for i in pick]
    info = label.write_pack(BLIND / f"pack_{args.pack}.jsonl", key_dir / f"key_{args.pack}.json", pairs, seed=args.seed)
    meta = load_meta()
    meta[args.pack] = {"a": args.a, "b": args.b, "run_a": run_a.id, "run_b": run_b.id, "seed": args.seed, "instruction": p2_blind.JUDGE_INSTRUCTION,
                       f"pack_{args.pack}": {**info, "test_items": len(ids), "outputs_that_differ": len(differ)}}
    if args.model_seed or args.exclude or args.replicates or args.test:
        meta[args.pack].update({"model_seed": args.model_seed, "excluded_packs": args.exclude, "replicates": args.replicates,
                                "chats_excluded": len(used)})
    if args.test:
        meta[args.pack].update({"test": args.test, "level": args.level})
    (BLIND / "packs_explore.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta[args.pack], indent=1))
    if not args.sheet:
        return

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


def score_pack(pack: str, meta: dict, key_dir: Path) -> dict:
    key = json.loads((key_dir / f"key_{pack}.json").read_text())
    strata = {pid: ("both_pass_gate" if e["meta"]["gate_a"] and e["meta"]["gate_b"] else "one_fails_gate") for pid, e in key.items()}
    out: dict = {"packs": meta, "judges": {}}
    choices = {}
    for path in sorted(BLIND.glob(f"labels_{pack}_*.jsonl")):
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
    for j, s in out["judges"].items():
        longer = s["chose_the_longer_output"]["rate"]
        print(f"pack {pack} judge {j}: {s['target']} preferred in {s['wins']} of {s['wins'] + s['losses']} decided "
              f"({s['win_rate']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]), ties {s['ties']}, p {s['p_value']:.3f}; "
              f"chose the longer output {'n/a' if longer is None else format(longer, '.2f')}")
    if "agreement" in out:
        print(f"pack {pack} agreement: {out['agreement']['same_choice']:.2f} on {out['agreement']['n']} pairs")
    return out


def pool_declared(result: dict) -> dict:
    """Tests that were written down before their packs were made, pooled over their packs: one judge per pack.

    A pack belongs to a replication of an earlier pack (meta "replicates", level 0.05) or to a test named by the deviation
    note that declares it (meta "test", with its own level). The verdict follows the declared readings: passed under the
    level, failed at 0.05 or more, suggestive in between.
    """
    out: dict = {}
    for pack, res in result.items():
        meta = res["packs"]
        name = meta.get("replicates") or (f"note {meta['test']}" if meta.get("test") else None)
        if not name or not res["judges"]:
            continue
        s = next(iter(res["judges"].values()))  # the first judge of each pack
        g = out.setdefault(name, {"kind": "replication" if meta.get("replicates") else "test", "level": meta.get("level", 0.05),
                                  "a": meta["a"], "b": meta["b"], "packs": {}, "wins": 0, "losses": 0, "ties": 0})
        g["packs"][pack] = {"model_seed": meta.get("model_seed", 0), "wins": s["wins"], "losses": s["losses"], "ties": s["ties"],
                            "win_rate": s["win_rate"]}
        for k in ("wins", "losses", "ties"):
            g[k] += s[k]
    for name, g in out.items():
        decided = g["wins"] + g["losses"]
        lo, hi = label.wilson(g["wins"], decided)
        p_one = float(_st.binomtest(g["wins"], decided, 0.5, alternative="greater").pvalue)
        g.update({"decided": decided, "win_rate": g["wins"] / decided, "lo": lo, "hi": hi, "p_one_sided": p_one,
                  "p_two_sided": float(_st.binomtest(g["wins"], decided, 0.5).pvalue),
                  "verdict": "passed" if p_one < g["level"] else "failed" if p_one >= 0.05 else "suggestive"})
        what = f"replication of pack {name}" if g["kind"] == "replication" else f"declared test of deviation {name}"
        print(f"{what}: {g['a']} preferred in {g['wins']} of {decided} decided ({g['win_rate']:.2f} [{lo:.2f}, {hi:.2f}]), "
              f"ties {g['ties']}, one-sided p {p_one:.3f} at level {g['level']}: {g['verdict']}; by pack: "
              + ", ".join(f"{k} (seed {v['model_seed']}) {v['wins']} of {v['wins'] + v['losses']}" for k, v in g["packs"].items()))
    return out


def score(args) -> None:
    result = {pack: score_pack(pack, meta, Path(args.key_dir)) for pack, meta in load_meta().items()}
    (HERE / "results" / "blind_explore.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    pooled = pool_declared(result)
    if pooled:
        (HERE / "results" / "blind_declared.json").write_text(json.dumps(pooled, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--pack", required=True, help="one letter that names the pack, for example C")
    m.add_argument("--sheet", action="store_true", help="also write the close-reading sheet for arm a against pi0")
    m.add_argument("--a", required=True)
    m.add_argument("--b", required=True)
    m.add_argument("--key-dir", required=True)
    m.add_argument("--seed", type=int, default=9, help="seed of the draw of chats and of the random sides")
    m.add_argument("--model-seed", type=int, default=0, help="training seed of arm a (pi0 has one run)")
    m.add_argument("--exclude", nargs="*", default=[], help="packs whose chats must not be used again")
    m.add_argument("--replicates", default=None, help="the pack this one replicates (pooled by score)")
    m.add_argument("--test", default=None, help="number of the deviation note that declares the test this pack belongs to (pooled by score)")
    m.add_argument("--level", type=float, default=0.05, help="one-sided level the declared test must pass")
    s = sub.add_parser("score")
    s.add_argument("--key-dir", required=True)
    args = ap.parse_args()
    {"make": make, "score": score}[args.cmd](args)
