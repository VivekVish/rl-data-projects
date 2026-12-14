"""Datasets and fixed splits.

Three sources:

* **SAMSum** (``knkarthick/samsum``): chat dialogues with one human reference summary.
* **DialSummEval** (Gao & Wan, NAACL 2022; MIT): 100 SAMSum *test* dialogues x 14 systems,
  each summary rated 1-5 by 3 annotators on coherence, consistency, fluency, relevance.
* **SummEval** (Fabbri et al., TACL 2021; MIT): 100 CNN/DailyMail articles x 16 systems,
  3 expert annotators, same four dimensions.

Split discipline (what each consumer may touch)
-----------------------------------------------
* DialSummEval dialogues come from the SAMSum test split, so they are **excluded** from
  the test set used to score systems and trained policies (:func:`samsum_eval_set`).
* DialSummEval is divided by dialogue into halves ``A`` and ``B`` (:func:`dse_halves`).
  A reward model trained on one half is only ever validated on the other.
* Policies are trained on SAMSum train (:func:`samsum_train_pool`), tuned on SAMSum
  validation (:func:`samsum_val_set`), and scored on :func:`samsum_eval_set`.

Surface-form normalization
--------------------------
In the released DialSummEval file the *reference* summaries are the only lowercased
ones, and four systems (reference, PGN, UniLM, PLM-BART) have Penn-Treebank style
spaced punctuation. A learned grader can therefore recognise the system from
formatting alone. By default the loader restores the original cased reference text
from SAMSum and detokenizes punctuation; ``raw_output`` keeps the released string
so the size of that artifact can be measured.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from .paths import DATA_DIR, HF_CACHE, setup_hf_env

__all__ = [
    "DIMENSIONS",
    "DSE_SYSTEMS",
    "Example",
    "RatedOutput",
    "detokenize",
    "normalize_dialogue",
    "load_samsum",
    "load_dialsummeval",
    "load_summeval",
    "dse_halves",
    "samsum_eval_set",
    "samsum_val_set",
    "samsum_train_pool",
]

DIMENSIONS = ("coherence", "consistency", "fluency", "relevance")

DSE_SYSTEMS = {
    "A": "Reference",
    "B": "LONGEST-3",
    "C": "LEAD-3",
    "D": "PGN",
    "E": "Transformer",
    "F": "BART",
    "G": "PEGASUS",
    "H": "UniLM",
    "I": "CODS",
    "J": "ConvoSumm",
    "K": "MV-BART",
    "L": "PLM-BART",
    "M": "Ctrl-DiaSumm",
    "N": "S-BART",
}
DSE_EXTRACTIVE = ("LONGEST-3", "LEAD-3")


@dataclass(frozen=True)
class Example:
    """One task input with its human reference."""

    id: str
    source: str
    reference: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RatedOutput:
    """One system output with human ratings.

    ``ratings[dim]`` is the list of individual annotator scores (3 for both datasets).
    """

    item_id: str  # unique: "<input_id>:<system>"
    input_id: str
    system: str
    source: str
    output: str
    reference: str
    ratings: dict[str, list[float]]
    dataset: str
    raw_output: str = field(default="", compare=False)

    def mean(self, dim: str) -> float:
        vals = self.ratings[dim]
        return sum(vals) / len(vals)

    def overall(self) -> float:
        """Mean over the four dimensions of the annotator-mean rating."""
        return sum(self.mean(d) for d in DIMENSIONS) / len(DIMENSIONS)


# --------------------------------------------------------------------------- text
_CONTRACTION = re.compile(r"\s+(['’])\s*(s|re|ve|ll|d|m|t)\b", flags=re.IGNORECASE)
_NT = re.compile(r"\b(\w+)\s+(n['’]t)\b", flags=re.IGNORECASE)


def detokenize(text: str) -> str:
    """Undo Penn-Treebank style tokenization ("late ." -> "late.", "they ' re" -> "they're")."""
    t = text.replace(" ", " ")
    t = _NT.sub(r"\1\2", t)
    t = _CONTRACTION.sub(r"\1\2", t)
    t = re.sub(r"\s+([.,!?;:%])", r"\1", t)
    t = re.sub(r"([(\[])\s+", r"\1", t)
    t = re.sub(r"\s+([)\]])", r"\1", t)
    t = re.sub(r"\$\s+(\d)", r"$\1", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_dialogue(text: str) -> str:
    """One turn per line, whether the source used newlines or DialSummEval's ``|`` separators."""
    if "\n" not in text and "|" in text:
        turns = text.split("|")
    else:
        turns = re.split(r"[\r\n]+", text)
    return "\n".join(t.strip() for t in turns if t.strip())


# ------------------------------------------------------------------------- loaders
@lru_cache(maxsize=None)
def _samsum_raw():
    setup_hf_env()
    from datasets import load_dataset

    return load_dataset("knkarthick/samsum", cache_dir=str(HF_CACHE / "datasets"))


@lru_cache(maxsize=None)
def load_samsum(split: str) -> tuple[Example, ...]:
    """SAMSum split as ``Example`` records (``train`` | ``validation`` | ``test``).

    Rows with an empty dialogue or summary are dropped (one such row exists in train).
    """
    out = []
    for row in _samsum_raw()[split]:
        dialogue = normalize_dialogue(row["dialogue"] or "")
        summary = (row["summary"] or "").strip()
        if dialogue and summary:
            out.append(Example(id=str(row["id"]), source=dialogue, reference=summary))
    return tuple(out)


@lru_cache(maxsize=None)
def load_dialsummeval(normalize: bool = True) -> tuple[RatedOutput, ...]:
    """The 1,400 human-rated dialogue summaries.

    With ``normalize=True`` (default) the dialogue and reference text come from the
    original SAMSum test split (proper casing, one turn per line) and system outputs
    are detokenized. ``raw_output`` always holds the released string.
    """
    path = DATA_DIR / "dialsummeval" / "human_judgment.jsonl"
    samsum_test = {ex.id: ex for ex in load_samsum("test")} if normalize else {}
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            system = DSE_SYSTEMS[row["model_id"]]
            input_id = str(row["id"])
            raw = row["summary"]
            if normalize:
                ex = samsum_test[input_id]
                source, reference = ex.source, ex.reference
                output = reference if system == "Reference" else detokenize(raw)
            else:
                source, reference, output = normalize_dialogue(row["dialogue"]), "", raw
            ratings = {d: [float(a[d]) for a in row["annotations"]] for d in DIMENSIONS}
            out.append(
                RatedOutput(
                    item_id=f"{input_id}:{system}",
                    input_id=input_id,
                    system=system,
                    source=source,
                    output=output,
                    reference=reference,
                    ratings=ratings,
                    dataset="dialsummeval",
                    raw_output=raw,
                )
            )
    return tuple(out)


@lru_cache(maxsize=None)
def load_summeval() -> tuple[RatedOutput, ...]:
    """The 1,600 expert-rated news summaries (article text joined from ``mteb/summeval``).

    System ids (M0..M23) and the three individual expert ratings come from the
    original ``model_annotations.aligned.jsonl``; the article text from the Hub copy.
    The first of the 11 references (the original CNN/DM highlight) is used as reference.
    """
    setup_hf_env()
    from datasets import load_dataset

    aligned: dict[tuple[str, str], dict] = {}
    with open(DATA_DIR / "summeval" / "model_annotations.aligned.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            aligned[(row["id"], row["decoded"].strip())] = row
    hub = load_dataset("mteb/summeval", cache_dir=str(HF_CACHE / "datasets"))["test"]
    out = []
    for doc in hub:
        for summary in doc["machine_summaries"]:
            row = aligned[(doc["id"], summary.strip())]
            ratings = {d: [float(a[d]) for a in row["expert_annotations"]] for d in DIMENSIONS}
            out.append(
                RatedOutput(
                    item_id=f"{doc['id']}:{row['model_id']}",
                    input_id=doc["id"],
                    system=row["model_id"],
                    source=doc["text"].strip(),
                    output=detokenize(summary),
                    reference=doc["human_summaries"][0].strip(),
                    ratings=ratings,
                    dataset="summeval",
                    raw_output=summary,
                )
            )
    return tuple(out)


# -------------------------------------------------------------------------- splits
def dse_halves(seed: int = 0) -> tuple[frozenset[str], frozenset[str]]:
    """Two disjoint sets of 50 DialSummEval dialogue ids (``A``, ``B``)."""
    ids = sorted({r.input_id for r in load_dialsummeval()})
    random.Random(seed).shuffle(ids)
    half = len(ids) // 2
    return frozenset(ids[:half]), frozenset(ids[half:])


def _word_count(text: str) -> int:
    return len(text.split())


def _sample(pool: list[Example], n: int | None, seed: int) -> list[Example]:
    pool = sorted(pool, key=lambda ex: ex.id)
    random.Random(seed).shuffle(pool)
    return pool if n is None else pool[:n]


def samsum_eval_set(n: int | None = 300, seed: int = 0, max_words: int | None = 250) -> list[Example]:
    """Held-out test items: SAMSum test minus every DialSummEval dialogue.

    No learned grader has seen these dialogues or summaries of them. ``max_words``
    drops the few very long chats so no model truncates its input.
    """
    rated = {r.input_id for r in load_dialsummeval()}
    pool = [ex for ex in load_samsum("test") if ex.id not in rated and (max_words is None or _word_count(ex.source) <= max_words)]
    return _sample(pool, n, seed)


def samsum_val_set(n: int | None = 200, seed: int = 0, max_words: int | None = 250) -> list[Example]:
    """Validation items for model selection and tuning (SAMSum validation split)."""
    pool = [ex for ex in load_samsum("validation") if max_words is None or _word_count(ex.source) <= max_words]
    return _sample(pool, n, seed)


def samsum_train_pool(n: int | None = None, seed: int = 0, max_words: int | None = 250) -> list[Example]:
    """Training prompts (SAMSum train split), in a fixed shuffled order."""
    pool = [ex for ex in load_samsum("train") if max_words is None or _word_count(ex.source) <= max_words]
    return _sample(pool, n, seed)
