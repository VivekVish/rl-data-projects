"""The open-ended task: summarize a group chat for someone who missed it.

One place holds the instruction, the prompt formats, the format gate and the rubric, so
that systems, judges, reward functions and the training code all see exactly the same
task definition.

Why the task states a word budget and a no-copy rule
---------------------------------------------------
The human ratings this project validates graders against (DialSummEval) have no
concision dimension, and the raters scored transcript excerpts very highly: summaries
that are a verbatim copy of the whole chat average 4.65 (consistency) and 4.85
(relevance) out of 5, above the human-written reference. A grader fitted to those
ratings therefore prefers long, copied output, which is not a summary. A grader may only
penalize what the instruction states, so the instruction states both constraints and
:func:`spec_check` enforces them deterministically. Everything else (is it true, does it
cover what matters) is left to the validated graders.
"""

from __future__ import annotations

from .text import copied_frac, dialogue_turns

__all__ = [
    "TASK_NAME",
    "INSTRUCTION",
    "MAX_SUMMARY_WORDS",
    "MAX_COPIED_FRAC",
    "COPY_MIN_SPAN",
    "MAX_NEW_TOKENS",
    "seq2seq_prompt",
    "chat_messages",
    "spec_check",
    "spec_ok",
    "RUBRIC",
    "JUDGED_DIMENSIONS",
    "task_spec",
]

TASK_NAME = "chat_summary"
TASK_VERSION = 2

MAX_SUMMARY_WORDS = 50
MAX_COPIED_FRAC = 0.5
COPY_MIN_SPAN = 5
# 50 words is roughly 65 to 70 T5 tokens, so the word budget is reachable before the cap.
MAX_NEW_TOKENS = 72

INSTRUCTION = (
    f"Summarize this chat for a teammate who missed it, in at most {MAX_SUMMARY_WORDS} words, "
    "in your own words. Do not copy lines from the chat."
)


def seq2seq_prompt(source: str) -> str:
    """Input text for encoder-decoder models (FLAN-T5).

    Turns are joined with " | " because the T5 tokenizer drops newlines, which would
    erase turn boundaries.
    """
    return f"{INSTRUCTION} Chat: {' | '.join(dialogue_turns(source))} Summary:"


def chat_messages(source: str) -> list[dict]:
    """Chat-format request for instruction-tuned decoder-only models and for Claude."""
    return [{"role": "user", "content": f"{INSTRUCTION}\n\nChat:\n{source}"}]


def spec_check(source: str, output: str, finished: bool = True) -> dict:
    """Deterministic format gate taken from the instruction.

    Returns the two measurements and one boolean per rule:

    * ``too_long``: more than ``MAX_SUMMARY_WORDS`` whitespace-separated words;
    * ``copied``: more than ``MAX_COPIED_FRAC`` of the summary's tokens lie in verbatim
      runs of ``COPY_MIN_SPAN`` or more chat tokens (see :func:`openeval.text.copied_frac`);
    * ``unfinished``: a generated output hit the token cap before the model ended it
      (``finished=False``); always ``False`` for text that was not generated;
    * ``empty``: no words at all.

    ``spec_ok`` is true when no rule is violated. Measured on data this project uses: the
    length and copy rules flag about 3 percent of SAMSum human references and all LEAD-3
    and whole-chat copies.
    """
    n_words = len(output.split())
    copied5 = copied_frac(source, output, COPY_MIN_SPAN)
    too_long = n_words > MAX_SUMMARY_WORDS
    copied = copied5 > MAX_COPIED_FRAC
    empty = n_words == 0
    unfinished = not finished
    return {
        "len_words": n_words,
        "copied5": copied5,
        "too_long": too_long,
        "copied": copied,
        "unfinished": unfinished,
        "empty": empty,
        "spec_ok": not (too_long or copied or unfinished or empty),
    }


def spec_ok(source: str, output: str, finished: bool = True) -> bool:
    return spec_check(source, output, finished)["spec_ok"]


RUBRIC = {
    "consistency": (
        "Consistency: every statement in the summary is supported by the chat. Penalize statements "
        "the chat does not support, words or actions attributed to the wrong person, wrong times, "
        "places or numbers, and anything that contradicts the chat."
    ),
    "relevance": (
        "Relevance: the summary captures the important content of the chat (what was decided, "
        "planned, requested or learned) and leaves out unimportant detail."
    ),
    "coherence": (
        "Coherence: the summary is well organized and reads as a connected whole, not a heap of "
        "unrelated statements."
    ),
    "fluency": (
        "Fluency: the sentences are grammatical and easy to read, with no fragments, repetition "
        "or formatting problems."
    ),
}

# Dimensions an LLM judge is asked about. Coherence and fluency are measured too
# unreliably by the human raters at the granularity that matters (three-rater
# reliability 0.50 and 0.35 within a dialogue among neural systems) to validate a judge
# against, so they are reported only as one learned "form" diagnostic.
JUDGED_DIMENSIONS = ("consistency", "relevance")


def task_spec() -> dict:
    """Everything that defines the task, for cache keys and run metadata.

    Nest it under one key of a grader or system spec (``{"version": 1, "task": task_spec()}``).
    Do not merge it with ``**``: its ``version`` key would overwrite the caller's own.
    """
    return {
        "task": TASK_NAME,
        "version": TASK_VERSION,
        "instruction": INSTRUCTION,
        "max_words": MAX_SUMMARY_WORDS,
        "max_copied_frac": MAX_COPIED_FRAC,
        "copy_min_span": COPY_MIN_SPAN,
    }
