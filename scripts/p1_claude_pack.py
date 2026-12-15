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
    key_dir = Path(args.key_dir)
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / "judge_pack_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(ids)} dialogues, {len(key)} summaries, {args.parts} parts in {PACK}; key in {key_dir}")


def merge(args) -> None:
    key = json.loads((Path(args.key_dir) / "judge_pack_key.json").read_text())
    rows = list(data.load_dialsummeval())
    index = {r.item_id: i for i, r in enumerate(rows)}
    cols = {d: [None] * len(rows) for d in ("consistency", "relevance")}
    seen, bad = set(), 0
    for path in sorted(PACK.glob("labels_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                sid = rec["id"]
                scores = {d: float(rec[d]) for d in cols}
            except (ValueError, KeyError, TypeError):
                bad += 1
                continue
            if sid not in key or not all(1 <= v <= 5 for v in scores.values()):
                bad += 1
                continue
            seen.add(sid)  # a later line for the same id replaces the earlier one
            for d, v in scores.items():
                cols[d][index[key[sid]]] = v
    missing = sorted(set(key) - seen)
    content = [None if c is None or r is None else (c + r) / 2 for c, r in zip(cols["consistency"], cols["relevance"], strict=True)]
    out = {
        "columns": {f"{args.name}_consistency": cols["consistency"], f"{args.name}_relevance": cols["relevance"], f"{args.name}_content": content},
        "n_rated": len(seen), "n_expected": len(key), "n_bad_lines": bad, "missing": missing[:20],
        "note": args.note,
    }
    path = RUNS_DIR / "p1" / f"dse_{args.name}_scores.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    vals = np.array([v for v in cols["consistency"] if v is not None])
    print(f"{len(seen)} of {len(key)} summaries rated ({bad} unusable lines); consistency mean {vals.mean():.2f}; written {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--key-dir", required=True)
    m.add_argument("--parts", type=int, default=2)
    m.add_argument("--seed", type=int, default=11)
    g = sub.add_parser("merge")
    g.add_argument("--key-dir", required=True)
    g.add_argument("--name", default="judge_claude")
    g.add_argument("--note", default="")
    args = ap.parse_args()
    {"make": make, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    main()
