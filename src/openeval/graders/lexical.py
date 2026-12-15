"""Lexical and heuristic graders: ROUGE against a reference, and reference-free descriptors.

Neither grader loads a model. :class:`RougeGrader` is the conventional overlap baseline
that every learned grader is reported next to. :class:`HeuristicGrader` describes the
surface of an output (length, compression, copying, repetition, transcript formatting).

Why the descriptors exist: the DialSummEval raters rewarded transcript excerpts (LEAD-3,
LONGEST-3), so "is this a summary or a copy of the chat?" has to be measured separately
from quality. Most of these numbers are descriptive, not better or worse (``len_words``,
``compression``, ``copied5``, ``copy2``); only ``spec_text_ok`` is a pass/fail reading of
the task's format gate.

Neither grader normalizes text: callers pass summaries through
``openeval.text.normalize_summary`` first, as everywhere else in the project.
"""

from __future__ import annotations

import re

from ..task import spec_check, task_spec
from ..text import copied_frac, extractive_fragments, ngrams, speakers, split_sentences, words
from .base import Grader, Item

__all__ = [
    "RougeGrader",
    "HeuristicGrader",
    "ROUGE_METRICS",
    "HEURISTIC_METRICS",
    "copy_ngram_frac",
    "repeat_ngram_frac",
    "longest_copied_span",
    "has_speaker_labels",
    "heuristics",
]

ROUGE_METRICS = ("rouge_1", "rouge_2", "rouge_l")
_ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")  # same order as ROUGE_METRICS

HEURISTIC_METRICS = (
    "len_words",
    "n_sentences",
    "compression",
    "copied5",
    "longest_copied_span",
    "copy2",
    "repeat3",
    "has_speaker_labels",
    "spec_text_ok",
)

_COPIED_MIN_SPAN = 5  # the "5" in ``copied5``; equals task.COPY_MIN_SPAN (checked by the tests)


# ------------------------------------------------------------------ pure functions
def copy_ngram_frac(source: str, output: str, n: int = 2) -> float:
    """Share of output n-gram positions whose n-gram occurs anywhere in the source.

    Tokens are ``openeval.text.words`` (lowercased, punctuation dropped). The source is
    one flat token sequence, so speaker labels are source text and an n-gram may span a
    turn boundary. With ``n=2`` this is ``copy2``: a softer copy measure than
    ``copied5``, used as a drift guardrail. 0.0 when the output has fewer than ``n`` tokens.
    """
    grams = ngrams(words(output), n)
    if not grams:
        return 0.0
    source_grams = set(ngrams(words(source), n))
    return sum(g in source_grams for g in grams) / len(grams)


def repeat_ngram_frac(output: str, n: int = 3) -> float:
    """Share of output n-gram positions whose n-gram already occurred earlier in the output.

    With ``n=3`` this is ``repeat3``, a detector of degenerate repetition. A sentence of
    k distinct tokens said three times scores ``(2k - 2) / (3k - 2)``, so the value
    approaches but never reaches 1. 0.0 when the output has fewer than ``n`` tokens.
    """
    grams = ngrams(words(output), n)
    if not grams:
        return 0.0
    seen: set[tuple[str, ...]] = set()
    repeated = 0
    for gram in grams:
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return repeated / len(grams)


def longest_copied_span(source: str, output: str) -> int:
    """Length in tokens of the longest extractive fragment of the output (0 if none)."""
    return max(extractive_fragments(words(source), words(output)), default=0)


def has_speaker_labels(source: str, output: str) -> bool:
    """True if the output contains a transcript-style turn ("Tom: see you").

    A turn is a speaker name of the chat followed by a colon, at the start of the text
    or after whitespace, sentence punctuation or a quote. Matching is case sensitive,
    so "Tom said: ..." and "Atom: ..." do not count.
    """
    return any(
        re.search(rf"(^|[\s.!?\"']){re.escape(name)}\s*:", output) for name in speakers(source) if name
    )


def heuristics(source: str, output: str) -> dict[str, float]:
    """All :data:`HEURISTIC_METRICS` for one ``(source, output)`` pair, as floats.

    ``len_words`` and ``spec_text_ok`` are read from ``task.spec_check`` so they cannot
    drift from the gate. ``spec_text_ok`` judges the text only: whether a generated
    output was cut off at the token cap is a property of the generation, so pipelines
    combine it with the stored ``finished`` flag.
    """
    check = spec_check(source, output)
    n_words = check["len_words"]
    return {
        "len_words": float(n_words),
        "n_sentences": float(len(split_sentences(output))),
        "compression": n_words / max(1, len(source.split())),
        "copied5": float(copied_frac(source, output, _COPIED_MIN_SPAN)),
        "longest_copied_span": float(longest_copied_span(source, output)),
        "copy2": copy_ngram_frac(source, output, 2),
        "repeat3": repeat_ngram_frac(output, 3),
        "has_speaker_labels": float(has_speaker_labels(source, output)),
        "spec_text_ok": float(check["spec_ok"]),
    }


# ------------------------------------------------------------------------- graders
class RougeGrader(Grader):
    """ROUGE-1, ROUGE-2 and ROUGE-L F-measure against the reference, in [0, 1].

    Uses ``rouge_score`` with the Porter stemmer. Its tokenizer lowercases and keeps
    only ASCII letters and digits, so casing and punctuation never change a score. An
    output or a reference with no text scores 0.0 on all three metrics. Caveat: ROUGE-2
    is 0.0 for a one-word pair even when output and reference are identical (there are
    no bigrams).
    """

    requires_reference = True
    batch_size = 256

    def __init__(self, name: str = "rouge") -> None:
        self.name = name
        self._scorer = None

    def spec(self) -> dict:
        return {"version": 1, "stemmer": True}

    @property
    def metrics(self) -> list[str]:
        return list(ROUGE_METRICS)

    def _get_scorer(self):
        # Imported on first use: rouge_score pulls in nltk, which the heuristic grader does not need.
        if self._scorer is None:
            from rouge_score import rouge_scorer

            self._scorer = rouge_scorer.RougeScorer(list(_ROUGE_TYPES), use_stemmer=True)
        return self._scorer

    def score_batch(self, items: list[Item]) -> list[dict]:
        out = []
        for item in items:
            if not item.output.strip() or not item.reference.strip():
                out.append(dict.fromkeys(ROUGE_METRICS, 0.0))
                continue
            scores = self._get_scorer().score(item.reference, item.output)
            out.append(
                {m: float(scores[t].fmeasure) for m, t in zip(ROUGE_METRICS, _ROUGE_TYPES, strict=True)}
            )
        return out

    def close(self) -> None:
        self._scorer = None


class HeuristicGrader(Grader):
    """Reference-free, deterministic descriptors of an output (see :func:`heuristics`)."""

    requires_reference = False
    batch_size = 256

    def __init__(self, name: str = "heur") -> None:
        self.name = name

    def spec(self) -> dict:
        """Grader version plus the task definition (the gate thresholds decide ``spec_text_ok``).

        ``task_spec()`` has its own ``version`` key, which would overwrite the grader's
        if the two dicts were merged as they are. It is stored as ``task_version`` so
        that both version numbers reach the cache key.
        """
        task = task_spec()
        task_version = task.pop("version")
        return {"version": 1, "task_version": task_version, **task}

    @property
    def metrics(self) -> list[str]:
        return list(HEURISTIC_METRICS)

    def score_batch(self, items: list[Item]) -> list[dict]:
        return [heuristics(item.source, item.output) for item in items]
