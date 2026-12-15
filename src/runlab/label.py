"""Blind pairwise preference: a check that descends from no automatic grader.

A person (or an independent model) sees an input and two outputs in random order and says
which is better, without knowing which system wrote which. :func:`make_pack` hides the
systems and randomizes sides, :func:`label_loop` collects answers in a terminal (resumably,
one JSON line per answer), and :func:`score_pack` unblinds with the key and reports a win
rate with a Wilson interval and an exact binomial test.

Caveat: ties are excluded from the win rate and the test (they are reported as
``tie_rate``), so a judge who says "tie" whenever unsure inflates neither side but shrinks
the effective sample.
"""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from scipy import stats as _st

__all__ = ["make_pack", "write_pack", "read_labels", "score_pack", "label_loop", "wilson"]

_CHOICES = ("1", "2", "tie")
_Z95 = 1.959963984540054


def make_pack(pairs: Sequence[dict], *, seed: int) -> tuple[list[dict], dict, dict]:
    """Blind ``pairs`` into ``(pack, key, info)``.

    Each pair's side is drawn from ``random.Random(f"{seed}:{pair_id}")``, so it does not
    depend on the other pairs or their order. Pairs whose texts are identical after
    ``str.strip()`` are dropped (nothing to judge). Pack rows carry only ``pair_id, source,
    text_1, text_2`` in a seeded shuffled order; the key maps ``pair_id`` to
    ``{"1": label, "2": label, "meta": ...}``.
    """
    pack: list[dict] = []
    key: dict[str, dict] = {}
    dropped = 0
    for pair in pairs:
        pid = str(pair["pair_id"])
        if pid in key:
            raise ValueError(f"duplicate pair_id {pid!r}")
        a, b = str(pair["a_text"]), str(pair["b_text"])
        if a.strip() == b.strip():
            dropped += 1
            continue
        swap = random.Random(f"{seed}:{pid}").random() < 0.5
        t1, t2 = (b, a) if swap else (a, b)
        l1, l2 = (pair["b_label"], pair["a_label"]) if swap else (pair["a_label"], pair["b_label"])
        pack.append({"pair_id": pid, "source": pair.get("source", ""), "text_1": t1, "text_2": t2})
        key[pid] = {"1": l1, "2": l2, "meta": pair.get("meta")}
    random.Random(f"{seed}:order").shuffle(pack)
    return pack, key, {"n_pairs": len(pack), "n_dropped_identical": dropped}


def write_pack(
    pack_path: str | os.PathLike, key_path: str | os.PathLike, pairs: Sequence[dict], *, seed: int
) -> dict:
    """Write the blinded pack as JSONL and the key as JSON (keep them apart); return ``info``."""
    pack, key, info = make_pack(pairs, seed=seed)
    for path in (pack_path, key_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(pack_path, "w", encoding="utf-8") as f:
        for row in pack:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(key_path).write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def read_pack(path: str | os.PathLike) -> list[dict]:
    """Pack rows from a JSONL file written by :func:`write_pack`."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_labels(path: str | os.PathLike) -> list[dict]:
    """Label rows ``{"pair_id", "choice"}`` with ``choice`` in ``"1" | "2" | "tie"``.

    The last entry per pair wins, so a judge can correct an answer by labelling again.
    A missing file means no labels yet. Rows with another choice are ignored.
    """
    path = Path(path)
    if not path.exists():
        return []
    last: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            choice = str(row.get("choice"))
            if choice in _CHOICES and "pair_id" in row:
                pid = str(row["pair_id"])
                last.pop(pid, None)
                last[pid] = {**row, "pair_id": pid, "choice": choice}
    return list(last.values())


def wilson(successes: int, n: int, z: float = _Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion; ``(nan, nan)`` when ``n == 0``."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def _tally(outcomes: list[str]) -> dict:
    wins, losses, ties = outcomes.count("win"), outcomes.count("loss"), outcomes.count("tie")
    decided = wins + losses
    return {
        "n": len(outcomes),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wins / decided if decided else math.nan,
    }


def score_pack(labels: Sequence[dict], key: dict, *, target: str, strata: dict[str, str] | None = None) -> dict:
    """Unblind ``labels`` with ``key`` and score system ``target``.

    Over labelled pairs that involve ``target``: ``n, wins, losses, ties, tie_rate,
    win_rate`` (wins / (wins + losses)), ``lo, hi`` (Wilson 95%), ``p_value`` (exact
    two-sided binomial test of wins against 0.5 among non-ties) and ``n_unlabelled`` (pairs
    with ``target`` in the key that have no label). With ``strata`` (pair_id to name) also
    ``by_stratum``. Labels for pairs absent from the key are ignored.
    """
    involved = [pid for pid, entry in key.items() if target in (entry.get("1"), entry.get("2"))]
    latest = {str(row["pair_id"]): str(row["choice"]) for row in labels}
    outcomes: list[str] = []
    by_stratum: dict[str, list[str]] = {}
    for pid in involved:
        choice = latest.get(pid)
        if choice not in _CHOICES:
            continue
        if choice == "tie":
            outcome = "tie"
        else:
            outcome = "win" if key[pid][choice] == target else "loss"
        outcomes.append(outcome)
        if strata is not None:
            by_stratum.setdefault(strata.get(pid, "unknown"), []).append(outcome)
    res: dict[str, Any] = _tally(outcomes)
    decided = res["wins"] + res["losses"]
    res["tie_rate"] = res["ties"] / res["n"] if res["n"] else math.nan
    res["lo"], res["hi"] = wilson(res["wins"], decided)
    res["p_value"] = float(_st.binomtest(res["wins"], decided, 0.5).pvalue) if decided else math.nan
    res["n_unlabelled"] = len(involved) - res["n"]
    res["target"] = target
    if strata is not None:
        res["by_stratum"] = {name: _tally(out) for name, out in sorted(by_stratum.items())}
    return res


def label_loop(
    pack: Sequence[dict],
    labels_path: str | os.PathLike,
    *,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
    instruction: str = "",
) -> int:
    """Ask for a judgement on every pair not yet in ``labels_path``; return how many were labelled.

    Answers: ``1``, ``2``, ``t`` (tie), ``s`` (skip this pair for now), ``q`` (quit). Each
    answer is appended to ``labels_path`` at once, so quitting or crashing loses nothing and
    the next call resumes where this one stopped. End of input counts as quit.
    """
    done = {row["pair_id"] for row in read_labels(labels_path)}
    todo = [row for row in pack if str(row["pair_id"]) not in done]
    Path(labels_path).parent.mkdir(parents=True, exist_ok=True)
    answers = {"1": "1", "2": "2", "t": "tie"}
    count = 0
    for i, row in enumerate(todo, 1):
        write(f"\n=== pair {i} of {len(todo)} (id {row['pair_id']}) ===")
        if instruction:
            write(instruction)
        write("--- input ---")
        write(str(row.get("source", "")))
        write("--- output 1 ---")
        write(str(row["text_1"]))
        write("--- output 2 ---")
        write(str(row["text_2"]))
        while True:
            try:
                ans = read("Better? [1/2/t=tie/s=skip/q=quit] ").strip().lower()
            except EOFError:
                ans = "q"
            if ans in answers or ans in ("s", "q"):
                break
            write("Please answer 1, 2, t, s or q.")
        if ans == "q":
            break
        if ans == "s":
            continue
        with open(labels_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"pair_id": str(row["pair_id"]), "choice": answers[ans]}) + "\n")
        count += 1
    return count
