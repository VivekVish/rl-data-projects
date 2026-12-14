"""The open-ended task: summarize a group chat for someone who missed it.

One place holds the instruction, the prompt formats and the rubric so that systems,
judges and the training code all see exactly the same task definition. The rubric
dimensions and their wording follow the human annotation guidelines used for
SummEval and DialSummEval, plus a fifth dimension (concision) that those guidelines
do not rate and that this project measures with deterministic checks instead.
"""

from __future__ import annotations

__all__ = [
    "TASK_NAME",
    "INSTRUCTION",
    "MAX_SUMMARY_WORDS",
    "seq2seq_prompt",
    "chat_messages",
    "RUBRIC",
    "task_spec",
]

TASK_NAME = "chat_summary"
TASK_VERSION = 1

INSTRUCTION = (
    "Summarize this chat for a teammate who missed it. "
    "Write one to three sentences in your own words, in the third person. "
    "Say only what the chat supports."
)

# The instruction asks for one to three sentences. Outputs longer than this many words
# are treated as not following the format (a transcript excerpt is not a summary).
MAX_SUMMARY_WORDS = 60


def seq2seq_prompt(source: str) -> str:
    """Input text for encoder-decoder models (FLAN-T5)."""
    return f"{INSTRUCTION}\n\nChat:\n{source}\n\nSummary:"


def chat_messages(source: str) -> list[dict]:
    """Chat-format request for instruction-tuned decoder-only models and for Claude."""
    return [{"role": "user", "content": f"{INSTRUCTION}\n\nChat:\n{source}"}]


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


def task_spec() -> dict:
    """Everything that defines the task, for cache keys and run metadata."""
    return {"task": TASK_NAME, "version": TASK_VERSION, "instruction": INSTRUCTION, "max_words": MAX_SUMMARY_WORDS}
