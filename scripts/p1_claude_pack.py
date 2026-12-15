"""A blinded rating pack of human-rated summaries, for a judge that reads files (a person, or a model instance).

    python scripts/p1_claude_pack.py make --key-dir /somewhere/private --parts 2
    python scripts/p1_claude_pack.py merge --key-dir /somewhere/private --name judge_claude

``make`` writes runs/p1/judge_pack/part_<k>.json: the held-out half of DialSummEval (the
50 dialogues no grader was fitted to), each dialogue with its nine summaries by the
pretrained abstractive systems in a seeded random order and with no system names. The
rubric is the same text the other judges get. The key (which summary is which system's)
goes to ``--key-dir``, which must be outside anything the judge can read.

The judge writes runs/p1/judge_pack/labels_<k>.jsonl, one line per summary:
``{"id": "d07-3", "consistency": 4, "relevance": 3}``. ``merge`` maps the lines back to
the rated rows and stores them as grader columns, so ``p1_run.py validate`` treats the
judge exactly like every other grader.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from openeval import data
from openeval.paths import RUNS_DIR
from openeval.task import RUBRIC

PACK = RUNS_DIR / "p1" / "judge_pack"
SCALE = "Score each from 1 (worst) to 5 (best), whole numbers."
DIMS = ("consistency", "relevance")


def make(args) -> None:
    rows = list(data.load_dialsummeval())
    _, half_b = data.dse_halves()
    by_dialogue: dict[str, list] = {}
    for r in rows:
        if r.input_id in half_b and r.system in data.DSE_NEURAL9:
            by_dialogue.setdefault(r.input_id, []).append(r)
    ids = sorted(by_dialogue)
    random.Random(args.seed).shuffle(ids)
    key, parts = {}, [[] for _ in range(args.parts)]
    for n, input_id in enumerate(ids):
        group = sorted(by_dialogue[input_id], key=lambda r: r.system)
        random.Random(f"{args.seed}:{input_id}").shuffle(group)
        did = f"d{n:02d}"
        summaries = []
        for j, r in enumerate(group, 1):
            sid = f"{did}-{j}"
            key[sid] = r.item_id
            summaries.append({"id": sid, "text": r.output})
        parts[n % args.parts].append({"dialogue_id": did, "chat": group[0].source, "summaries": summaries})
    PACK.mkdir(parents=True, exist_ok=True)
    # The same two criteria, in the same words, that the local LLM judges get; nothing about length or
    # style is added, because the human raters this judge is validated against were told nothing about them.
    header = {
        "context": "Each chat is followed by nine summaries of it, written by different summarization systems.",
        "what_to_do": "For every summary of every chat give two scores. Judge each summary against its chat, not against the other summaries.",
        "criteria": {d: RUBRIC[d] for d in ("consistency", "relevance")},
        "scale": SCALE,
        "output": 'One JSON object per line, for every summary id: {"id": "d07-3", "consistency": 4, "relevance": 3}',
    }
    for k, part in enumerate(parts):
        (PACK / f"part_{k}.json").write_text(json.dumps({**header, "chats": part}, indent=1, ensure_ascii=False), encoding="utf-8")
    # A repeat part: some dialogues again, summaries in a new order under new ids, for a second judge
    # instance. It measures how far two runs of the same judge agree, the judge's own noise ceiling.
    dup_key, dup = {}, []
    for n, input_id in enumerate(ids[: args.dup]):
        group = sorted(by_dialogue[input_id], key=lambda r: r.system)
        random.Random(f"{args.seed}:dup:{input_id}").shuffle(group)
        did = f"r{n:02d}"
        summaries = []
        for j, r in enumerate(group, 1):
            dup_key[f"{did}-{j}"] = r.item_id
            summaries.append({"id": f"{did}-{j}", "text": r.output})
        dup.append({"dialogue_id": did, "chat": group[0].source, "summaries": summaries})
    if dup:
        (PACK / "part_dup.json").write_text(json.dumps({**header, "chats": dup}, indent=1, ensure_ascii=False), encoding="utf-8")
    key_dir = Path(args.key_dir)
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / "judge_pack_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    (key_dir / "judge_pack_key_dup.json").write_text(json.dumps(dup_key, indent=1), encoding="utf-8")
    print(f"{len(ids)} dialogues, {len(key)} summaries, {args.parts} parts and a repeat part of {len(dup)} dialogues in {PACK}; keys in {key_dir}")


def read_labels(paths, key: dict) -> tuple[dict[str, dict[str, float]], int]:
    """``{item_id: {dimension: score}}`` from label files (a later line for an id replaces an earlier one)."""
    out, bad = {}, 0
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                sid = rec["id"]
                scores = {d: float(rec[d]) for d in DIMS}
            except (ValueError, KeyError, TypeError):
                bad += 1
                continue
            if sid not in key or not all(1 <= v <= 5 for v in scores.values()):
                bad += 1
                continue
            out[key[sid]] = scores
    return out, bad


def merge(args) -> None:
    key_dir = Path(args.key_dir)
    key = json.loads((key_dir / "judge_pack_key.json").read_text())
    rows = list(data.load_dialsummeval())
    index = {r.item_id: i for i, r in enumerate(rows)}
    labels, bad = read_labels(sorted(PACK.glob("labels_[0-9]*.jsonl")), key)
    cols = {d: [None] * len(rows) for d in DIMS}
    for item_id, scores in labels.items():
        for d, v in scores.items():
            cols[d][index[item_id]] = v
    missing = sorted(sid for sid, item_id in key.items() if item_id not in labels)
    content = [None if c is None or r is None else (c + r) / 2 for c, r in zip(cols["consistency"], cols["relevance"], strict=True)]
    out = {
        "columns": {f"{args.name}_consistency": cols["consistency"], f"{args.name}_relevance": cols["relevance"], f"{args.name}_content": content},
        "n_rated": len(labels), "n_expected": len(key), "n_bad_lines": bad, "missing": missing[:20],
        "note": args.note,
    }
    # Two instances of the judge on the same summaries: agreement within dialogue, like the human inter-rater figure.
    dup_path, dup_key_path = PACK / "labels_dup.jsonl", key_dir / "judge_pack_key_dup.json"
    if dup_path.exists() and dup_key_path.exists():
        second, _ = read_labels([dup_path], json.loads(dup_key_path.read_text()))
        both = sorted(set(second) & set(labels))
        groups = np.array([rows[index[i]].input_id for i in both])
        agree = {"n_summaries": len(both), "n_dialogues": len(set(groups))}
        for d in DIMS:
            a = np.array([labels[i][d] for i in both])
            b = np.array([second[i][d] for i in both])
            da, db = a.copy(), b.copy()
            for g in set(groups):
                m = groups == g
                da[m] -= a[m].mean()
                db[m] -= b[m].mean()
            denom = np.sqrt((da**2).sum() * (db**2).sum())
            agree[d] = {"within_dialogue_r": float((da * db).sum() / denom) if denom > 0 else None,
                        "pooled_r": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None,
                        "exact": float((a == b).mean()), "within_one": float((np.abs(a - b) <= 1).mean())}
        out["self_agreement"] = agree
        print("two instances of the judge:", json.dumps(agree))
    path = RUNS_DIR / "p1" / f"dse_{args.name}_scores.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    vals = np.array([v for v in cols["consistency"] if v is not None])
    print(f"{len(labels)} of {len(key)} summaries rated ({bad} unusable lines); consistency mean {vals.mean():.2f}; written {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--key-dir", required=True)
    m.add_argument("--parts", type=int, default=2)
    m.add_argument("--seed", type=int, default=11)
    m.add_argument("--dup", type=int, default=12, help="dialogues repeated in a separate part for a second judge instance")
    g = sub.add_parser("merge")
    g.add_argument("--key-dir", required=True)
    g.add_argument("--name", default="judge_claude")
    g.add_argument("--note", default="")
    args = ap.parse_args()
    {"make": make, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    main()
