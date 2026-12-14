"""Small text utilities shared by graders and probes (no model dependencies)."""

from __future__ import annotations

import re

__all__ = ["split_sentences", "words", "ngrams", "dialogue_turns", "speakers"]

_ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "etc.", "no.", "prof."}
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences. Deliberately simple: summaries here are 1 to 4 short sentences.

    Splits after ``. ! ?`` when the next token starts with a capital or a digit, then
    re-joins pieces that ended in a common abbreviation ("Mr. Smith"). Returns ``[]``
    for empty or whitespace-only text.
    """
    text = " ".join(text.split())
    if not text:
        return []
    out: list[str] = []
    for piece in _SENT_END.split(text):
        piece = piece.strip()
        if not piece:
            continue
        if out and out[-1].split()[-1].lower() in _ABBREVIATIONS:
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return out


def words(text: str, lower: bool = True) -> list[str]:
    """Word tokens (alphanumeric runs, keeping internal apostrophes)."""
    toks = _WORD.findall(text)
    return [t.lower() for t in toks] if lower else toks


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def dialogue_turns(source: str) -> list[str]:
    """Turns of a chat (one per line, as produced by ``data.normalize_dialogue``)."""
    return [t.strip() for t in source.split("\n") if t.strip()]


def speakers(source: str) -> list[str]:
    """Distinct speaker names in order of first appearance (``Name: utterance`` lines)."""
    seen: dict[str, None] = {}
    for turn in dialogue_turns(source):
        m = re.match(r"^([^:\n]{1,40}):\s", turn + " ")
        if m:
            seen.setdefault(m.group(1).strip(), None)
    return list(seen)
