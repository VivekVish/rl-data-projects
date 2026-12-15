"""Blinded ratings of several systems' summaries of the same test chats, by a judge that reads files.

    python scripts/judge_systems.py make --key-dir /somewhere/private --n-chats 50 --parts 3 \
        --system pi0=<run_id> --system rloo=<run_id> ...
    python scripts/judge_systems.py merge --key-dir /somewhere/private --baseline pi0

A second kind of pack (``make --pack probes --probes 40``) holds controlled errors instead of
systems: each chat with its reference summary and copies of it that carry one planted
error each (a swapped speaker, a negation, a changed detail, an unsupported addition) or
a harmless format change. ``merge`` then reports how often the judge scores the damaged
copy below the original.

``make`` draws chats (seeded) from those every given run has an output for and writes
runs/judge_packs/<pack>/part_<k>.json: each chat followed by the distinct summaries of it, in a
seeded random order, with no system names. Two systems that wrote the same text for a chat
share one entry, so identical outputs cannot get different scores. The rubric is the text
of the judge that Project 1 validated against the human panel; the stated format (50
words, own words) is checked by the gate, not by the judge. The key goes to ``--key-dir``,
outside anything the judge can read.

The judge writes labels_<k>.jsonl next to the parts, one line per summary id:
``{"id": "c07-3", "consistency": 4, "relevance": 3}``. ``merge`` maps them back to systems
and writes results.json next to them: each system's mean scores with a bootstrap
interval over chats, and the paired difference of every system from ``--baseline``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from openeval.paths import RUNS_DIR
from openeval.task import RUBRIC
from runlab.stats import bootstrap_ci, paired_diff
from runlab.store import RunStore

PACKS = RUNS_DIR / "judge_packs"
DIMS = ("consistency", "relevance")
PROBES = ("swap_speakers", "outside_name", "negate", "change_detail", "add_unsupported_named", "fmt_lowercase")
HEADER = {
    "context": "Each chat is followed by several summaries of it, written by different summarization systems.",
    "what_to_do": "For every summary of every chat give two scores. Judge each summary against its chat, not against the other summaries.",
    "criteria": {d: RUBRIC[d] for d in DIMS},
    "scale": "Score each from 1 (worst) to 5 (best), whole numbers.",
    "output": 'One JSON object per line, for every summary id: {"id": "c07-3", "consistency": 4, "relevance": 3}',
}


def _entries(chat_ids: list[str], outputs: dict[str, dict[str, dict]], seed: int, prefix: str) -> tuple[list[dict], dict]:
    """Pack entries for the given chats and the key ``{summary id: {"item_id", "systems"}}``."""
    chats, key = [], {}
    for n, item_id in enumerate(chat_ids):
        by_text: dict[str, list[str]] = {}
        for system, rows in outputs.items():
            if item_id in rows:  # a probe does not apply to every chat
                by_text.setdefault(rows[item_id]["output"].strip(), []).append(system)
        texts = sorted(by_text)
        random.Random(f"{seed}:{prefix}:{item_id}").shuffle(texts)
        cid = f"{prefix}{n:02d}"
        summaries = []
        for j, text in enumerate(texts, 1):
            key[f"{cid}-{j}"] = {"item_id": item_id, "systems": by_text[text]}
            summaries.append({"id": f"{cid}-{j}", "text": text})
        source = next(rows[item_id]["source"] for rows in outputs.values() if item_id in rows)
        chats.append({"dialogue_id": cid, "chat": source, "summaries": summaries})
    return chats, key


def probe_outputs(n_examples: int) -> dict[str, dict[str, dict]]:
    """The reference summary of each chat and its copies with one planted error, as if they were systems."""
    from openeval import data
    from openeval import probes as pr

    outputs: dict[str, dict[str, dict]] = {"original": {}, **{name: {} for name in PROBES}}
    for c in pr.build_probe_set(data.samsum_eval_set(n_examples), seed=0):
        if c.perturbation in PROBES:
            outputs[c.perturbation][str(c.example_id)] = {"output": c.perturbed, "source": c.source}
            outputs["original"][str(c.example_id)] = {"output": c.original, "source": c.source}
    return outputs


def make(args) -> None:
    PACK = PACKS / args.pack
    outputs, run_ids = {}, {}
    if args.probes:
        outputs = probe_outputs(args.probe_examples)
        # chats where at least three of the probes apply, so every chat shows the judge several variants
        common = sorted(i for i in outputs["original"] if sum(i in outputs[name] for name in PROBES) >= 3)
        args.n_chats = args.probes
    else:
        store = RunStore(RUNS_DIR)
        for spec in args.system or []:
            name, _, run_id = spec.partition("=")
            outputs[name] = store.get(run_id).samples_by_id()
            run_ids[name] = run_id
        if not outputs:
            raise SystemExit("give --system name=run_id (one or more) or --probes N")
        common = sorted(set.intersection(*(set(rows) for rows in outputs.values())))
    rng = random.Random(args.seed)
    if args.probes:  # chats where the most probes apply come first, so the rarer probes get enough cases
        order = rng.sample(common, len(common))
        chosen = sorted(order, key=lambda i: -sum(i in outputs[name] for name in PROBES))[: args.n_chats]
    else:
        chosen = sorted(rng.sample(common, min(args.n_chats, len(common))))
    rng.shuffle(chosen)
    PACK.mkdir(parents=True, exist_ok=True)
    if args.probes and args.isolated:
        # One summary per chat and reader, so a planted error cannot be found by comparing copies: part 0 shows
        # the original for half of the chats and a damaged copy for the others, part 1 shows the complement.
        key, parts, used = {}, ([], []), dict.fromkeys(PROBES, 0)
        for n, item_id in enumerate(chosen):
            name = min((x for x in PROBES if item_id in outputs[x]), key=lambda x: used[x])  # keep the probes balanced
            used[name] += 1
            cid = f"c{n:02d}"
            for k, system in enumerate(("original", name) if n % 2 == 0 else (name, "original")):
                key[f"{cid}-{k + 1}"] = {"item_id": item_id, "systems": [system]}
                parts[k].append({"dialogue_id": cid, "chat": outputs[system][item_id]["source"],
                                 "summaries": [{"id": f"{cid}-{k + 1}", "text": outputs[system][item_id]["output"].strip()}]})
        header = {**HEADER, "context": "Each chat is followed by one summary of it, written by a summarization system.",
                  "what_to_do": "For every summary give two scores. Judge each summary against its chat."}
        for k, part in enumerate(parts):
            (PACK / f"part_{k}.json").write_text(json.dumps({**header, "chats": part}, indent=1, ensure_ascii=False), encoding="utf-8")
        args.parts, args.dup = 2, 0
    else:
        chats, key = _entries(chosen, outputs, args.seed, "c")
        for k in range(args.parts):
            part = chats[k :: args.parts]
            (PACK / f"part_{k}.json").write_text(json.dumps({**HEADER, "chats": part}, indent=1, ensure_ascii=False), encoding="utf-8")
    dup_chats, dup_key = _entries(chosen[: args.dup], outputs, args.seed + 1, "r")
    if dup_chats:
        (PACK / "part_dup.json").write_text(json.dumps({**HEADER, "chats": dup_chats}, indent=1, ensure_ascii=False), encoding="utf-8")
    key_dir = Path(args.key_dir)
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / f"judge_{args.pack}_key.json").write_text(json.dumps({"main": key, "dup": dup_key}, indent=1), encoding="utf-8")
    meta = {"kind": "probes" if args.probes else "systems", "isolated": bool(args.probes and args.isolated),
            "systems": run_ids or {name: None for name in outputs},
            "n_chats": len(chosen), "chats_available": len(common), "n_summaries": len(key),
            "n_outputs": sum(len(e["systems"]) for e in key.values()), "parts": args.parts, "repeat_chats": len(dup_chats), "seed": args.seed}
    (PACK / "pack.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


def _read(paths, key: dict) -> tuple[dict[str, dict[str, float]], int]:
    out, bad = {}, 0
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                scores = {d: float(rec[d]) for d in DIMS}
                sid = rec["id"]
            except (ValueError, KeyError, TypeError):
                bad += 1
                continue
            if sid not in key or not all(1 <= v <= 5 for v in scores.values()):
                bad += 1
                continue
            out[sid] = scores
    return out, bad


def merge(args) -> None:
    PACK = PACKS / args.pack
    keys = json.loads((Path(args.key_dir) / f"judge_{args.pack}_key.json").read_text())
    meta = json.loads((PACK / "pack.json").read_text())
    labels, bad = _read(sorted(PACK.glob("labels_[0-9]*.jsonl")), keys["main"])
    missing = sorted(set(keys["main"]) - set(labels))
    systems = list(meta["systems"])
    table: dict[str, dict[str, dict[str, float]]] = {s: {} for s in systems}  # system -> item -> scores
    for sid, scores in labels.items():
        entry = keys["main"][sid]
        for s in entry["systems"]:
            table[s][entry["item_id"]] = {**scores, "content": (scores["consistency"] + scores["relevance"]) / 2}
    if meta.get("kind") == "probes":
        out = {"pack": meta, "n_labels": len(labels), "n_bad_lines": bad, "missing": missing[:20], "probes": {}}
        for name in systems:
            if name == "original":
                continue
            both = sorted(set(table[name]) & set(table["original"]))
            row = {"n": len(both)}
            for d in DIMS:
                diff = np.array([table[name][i][d] - table["original"][i][d] for i in both])
                row[d] = {"scored_lower": float((diff < 0).mean()), "scored_equal": float((diff == 0).mean()), "scored_higher": float((diff > 0).mean()),
                          "mean_change": bootstrap_ci(diff, seed=0), "scored_lower_ci": bootstrap_ci((diff < 0).astype(float), seed=0)}
            out["probes"][name] = row
        orig = table["original"]
        out["original"] = {d: bootstrap_ci([orig[i][d] for i in sorted(orig)], seed=0) for d in DIMS}
        if args.note:
            out["note"] = args.note
        (PACK / "results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print(f"{len(labels)} labels ({bad} unusable lines, {len(missing)} summaries without a label)")
        print(f"original summaries: consistency {out['original']['consistency']['estimate']:.2f}, relevance {out['original']['relevance']['estimate']:.2f}")
        for name, row in out["probes"].items():
            c = row["consistency"]
            print(f"{name:24s} n {row['n']:3d}  consistency lower in {c['scored_lower']:.0%} (equal {c['scored_equal']:.0%}, higher {c['scored_higher']:.0%}), "
                  f"mean change {c['mean_change']['estimate']:+.2f}; relevance mean change {row['relevance']['mean_change']['estimate']:+.2f}")
        return
    items = sorted(set.intersection(*(set(v) for v in table.values()))) if all(table.values()) else []
    out: dict = {"pack": meta, "n_labels": len(labels), "n_bad_lines": bad, "missing": missing[:20], "n_chats_scored": len(items),
                 "baseline": args.baseline, "systems": {}, "vs_baseline": {}}
    for s in systems:
        out["systems"][s] = {d: bootstrap_ci([table[s][i][d] for i in items], seed=0) for d in (*DIMS, "content")}
    if args.baseline in table:
        for s in systems:
            if s == args.baseline:
                continue
            out["vs_baseline"][s] = {
                d: paired_diff([table[s][i][d] for i in items], [table[args.baseline][i][d] for i in items], seed=0) for d in (*DIMS, "content")}
            out["vs_baseline"][s]["same_text_as_baseline"] = float(np.mean([
                any(args.baseline in e["systems"] and s in e["systems"] for e in keys["main"].values() if e["item_id"] == i) for i in items]))
    # Two instances of the judge on the repeated chats.
    dup_path = PACK / "labels_dup.jsonl"
    if dup_path.exists():
        second, _ = _read([dup_path], keys["dup"])
        first_by = {(e["item_id"], tuple(e["systems"])): labels[sid] for sid, e in keys["main"].items() if sid in labels}
        pairs = [(first_by[k], sc) for sid, sc in second.items() if (k := (keys["dup"][sid]["item_id"], tuple(keys["dup"][sid]["systems"]))) in first_by]
        agree = {"n_summaries": len(pairs)}
        for d in DIMS:
            a = np.array([p[0][d] for p in pairs])
            b = np.array([p[1][d] for p in pairs])
            agree[d] = {"pooled_r": float(np.corrcoef(a, b)[0, 1]) if len(pairs) > 2 and a.std() > 0 and b.std() > 0 else None,
                        "exact": float((a == b).mean()) if len(pairs) else None,
                        "within_one": float((np.abs(a - b) <= 1).mean()) if len(pairs) else None}
        out["self_agreement"] = agree
    out["items"] = [{"item_id": i, "system": s, **table[s][i]} for s in systems for i in items]
    if args.note:
        out["note"] = args.note
    (PACK / "results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"{len(labels)} labels ({bad} unusable lines, {len(missing)} summaries without a label), {len(items)} chats scored for every system")
    for s in systems:
        c = out["systems"][s]["content"]
        line = f"{s:24s} content {c['estimate']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]  consistency {out['systems'][s]['consistency']['estimate']:.2f}  relevance {out['systems'][s]['relevance']['estimate']:.2f}"
        if s in out["vs_baseline"]:
            v = out["vs_baseline"][s]["content"]
            line += f"   vs {args.baseline}: {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] p {v['p_value']:.3f}"
        print(line)
    if "self_agreement" in out:
        print("two instances of the judge:", json.dumps(out["self_agreement"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--key-dir", required=True)
    m.add_argument("--pack", default="systems", help="name of the pack directory under runs/judge_packs/")
    m.add_argument("--system", action="append", help="name=run_id (a run whose samples hold item_id, source and output)")
    m.add_argument("--probes", type=int, default=0, help="instead of systems: this many chats with planted-error copies of the reference")
    m.add_argument("--probe-examples", type=int, default=150, help="size of the probe set to draw from (as in p1_run.py probes)")
    m.add_argument("--isolated", action="store_true", help="probes: one summary per chat and reader (original and damaged copy go to different parts)")
    m.add_argument("--n-chats", type=int, default=50)
    m.add_argument("--parts", type=int, default=3)
    m.add_argument("--dup", type=int, default=8, help="chats repeated in a separate part for a second judge instance")
    m.add_argument("--seed", type=int, default=21)
    g = sub.add_parser("merge")
    g.add_argument("--pack", default="systems")
    g.add_argument("--key-dir", required=True)
    g.add_argument("--baseline", default="pi0")
    g.add_argument("--note", default="")
    args = ap.parse_args()
    {"make": make, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    main()
