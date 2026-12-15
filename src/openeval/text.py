"""Small text utilities shared by graders and probes (no model dependencies)."""

from __future__ import annotations

import re

__all__ = [
    "split_sentences",
    "words",
    "ngrams",
    "dialogue_turns",
    "speakers",
    "detokenize",
    "normalize_summary",
    "extractive_fragments",
    "copied_frac",
]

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


# ------------------------------------------------------------- surface form
_CONTRACTION = re.compile(r"\s+(['’])\s*(s|re|ve|ll|d|m|t)\b", flags=re.IGNORECASE)
_NT = re.compile(r"\b(\w+)\s+(n['’]t)\b", flags=re.IGNORECASE)
_SUMMARY_LABEL = re.compile(r"^\s*summary\s*:\s*", flags=re.IGNORECASE)


def detokenize(text: str) -> str:
    """Undo Penn-Treebank style tokenization ("late ." -> "late.", "they ' re" -> "they're").

    Punctuation is only re-attached when it ends a token run (followed by whitespace or the
    end of the text) and brackets only when they stand alone, so emoticons such as ":)" and
    ":(" inside quoted chat lines are left alone.
    """
    t = text.replace("\u00a0", " ")
    t = _NT.sub(r"\1\2", t)
    t = _CONTRACTION.sub(r"\1\2", t)
    t = re.sub(r"\s+([.,!?;:%])(?=\s|$)", r"\1", t)
    t = re.sub(r"(?<!\S)([(\[])\s+", r"\1", t)  # "( text" but not the emoticon in "late :( Tom"
    t = re.sub(r"(?<![:;=])\s+([)\]])", r"\1", t)
    t = re.sub(r"\$\s+(\d)", r"$\1", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_summary(text: str) -> str:
    """Canonical surface form for every summary, whatever produced it.

    Collapses whitespace, undoes tokenized punctuation and removes a leading "Summary:"
    label. Applied identically to human-rated outputs, model outputs and probe texts, so
    that no grader can score formatting quirks that happen to identify a system. Casing
    is left untouched here (the reward model lowercases its own inputs).
    """
    return detokenize(_SUMMARY_LABEL.sub("", text or ""))


# ------------------------------------------------------------------ copying
def extractive_fragments(source_tokens: list[str], summary_tokens: list[str]) -> list[int]:
    """Lengths of the greedy extractive fragments of a summary (Grusky et al., 2018).

    Walks the summary left to right; at each position takes the longest token run that
    also occurs contiguously in the source, then jumps past it. Tokens that do not occur
    in the source give fragments of length 0 (returned as 0 so lengths align with jumps).
    """
    fragments: list[int] = []
    i, n, m = 0, len(summary_tokens), len(source_tokens)
    positions: dict[str, list[int]] = {}
    for j, tok in enumerate(source_tokens):
        positions.setdefault(tok, []).append(j)
    while i < n:
        best = 0
        for j in positions.get(summary_tokens[i], ()):
            k = 0
            while i + k < n and j + k < m and summary_tokens[i + k] == source_tokens[j + k]:
                k += 1
            best = max(best, k)
        fragments.append(best)
        i += max(best, 1)
    return fragments


def copied_frac(source: str, summary: str, min_span: int = 5) -> float:
    """Share of summary tokens that sit inside verbatim runs of ``min_span``+ source tokens.

    Tokens are lowercased alphanumeric words; speaker labels count as source text, so a
    quoted chat line ("Tom: see you at five then") is counted as copied. 0.0 for an empty
    summary. This is the copy term of the task's format gate: a transcript excerpt is not
    a summary "in your own words".
    """
    summ = words(summary)
    if not summ:
        return 0.0
    frags = extractive_fragments(words(source), summ)
    return sum(f for f in frags if f >= min_span) / len(summ)
