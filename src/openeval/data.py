"""Datasets and fixed splits.

Three sources:

* **SAMSum** (``knkarthick/samsum``): chat dialogues with one human reference summary.
* **DialSummEval** (Gao & Wan, NAACL 2022; MIT): 100 SAMSum *test* dialogues x 14 systems,
  each summary rated 1-5 by 3 annotators on coherence, consistency, fluency, relevance.
* **SummEval** (Fabbri et al., TACL 2021; MIT): 100 CNN/DailyMail articles x 16 systems,
  3 expert annotators, same four dimensions.

Two corrections applied at load time (both can be switched off to measure their effect)
-------------------------------------------------------------------------------------
1. **Exchanged rating columns.** In the released DialSummEval file the third annotator's
   ``consistency`` and ``relevance`` values are exchanged relative to the other two
   annotators. Evidence: LEAD-3 and LONGEST-3 summaries are verbatim extracts, so they
   cannot contradict the chat; annotator 2 rates their consistency 5 on 200 of 200,
   while annotator 3 has 5 on 199 of 200 under the key ``relevance`` and a mean of 3.4 to
   4.1 under ``consistency``. After removing dialogue and system means, annotator 3's
   "consistency" correlates 0.46 and 0.62 with the other annotators' relevance but only
   0.28 and 0.20 with their consistency. ``fix_labels=True`` (default) exchanges the two
   values for that annotator; ``raw_ratings`` keeps the released values. Whether the
   exchange happened in the release or in how that annotator read the form cannot be
   told from the file; either way the corrected columns measure the same construct
   across annotators and the released ones do not.
2. **Surface form identifies the system.** The released reference summaries are the only
   lowercased ones and four systems have Penn-Treebank style spaced punctuation, so a
   learned grader can recognise the (top-rated) reference from formatting alone.
   ``normalize=True`` (default) restores the original cased reference and dialogue from
   SAMSum and passes every output through :func:`openeval.text.normalize_summary`;
   ``raw_output`` keeps the released string.

Split discipline (what each consumer may touch)
-----------------------------------------------
All splits are fixed in ``data/splits/splits.json`` (rebuild with ``python -m openeval.data``;
a test checks the file against a fresh rebuild).

* DialSummEval dialogues come from the SAMSum test split, so they are excluded from the
  test set used to score systems and trained policies.
* 42 SAMSum test dialogues and 47 validation dialogues also occur verbatim in train (with
  a different reference). They are excluded from the test and validation pools and from
  policy training, and reused as a small set of dialogues with two independent human
  references (:func:`two_reference_set`).
* DialSummEval is divided by dialogue into halves ``A`` and ``B`` (:func:`dse_halves`),
  balanced on the mean human rating. A reward model trained on one half is only ever
  validated on the other. Ten dialogues of ``A`` form a pilot set (:func:`dse_pilot`):
  every free choice of a non-learned grader (prompt wording, aggregation) is made on the
  pilot, and its reported validity uses the remaining 90 dialogues.
* Policies start from SFT on :func:`samsum_train_pool`, which excludes the 512
  :func:`feedback_prompts` used for training on feedback, so those prompts (and their
  references) are new to the starting policy.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from functools import cache

from .paths import DATA_DIR, HF_CACHE, setup_hf_env
from .text import detokenize, normalize_summary

__all__ = [
    "DIMENSIONS",
    "TARGETS",
    "DSE_SYSTEMS",
    "DSE_EXTRACTIVE",
    "DSE_WEAK",
    "DSE_NEURAL9",
    "Example",
    "RatedOutput",
    "detokenize",
    "normalize_summary",
    "normalize_dialogue",
    "load_samsum",
    "load_dialsummeval",
    "load_summeval",
    "splits",
    "build_splits",
    "dse_halves",
    "dse_pilot",
    "samsum_eval_set",
    "samsum_val_set",
    "samsum_train_pool",
    "feedback_prompts",
    "two_reference_set",
]

DIMENSIONS = ("coherence", "consistency", "fluency", "relevance")

# Analysis targets. The four rated dimensions collapse to three constructs the ratings can
# support: consistency and relevance are distinct, while coherence and fluency behave as
# one "form" factor and are individually too noisy to validate against. "content" is the
# mean of consistency and relevance, the quantity a summary reader cares about most.
TARGETS = ("consistency", "relevance", "content", "form")
_COMPOSITES = {
    "content": ("consistency", "relevance"),
    "form": ("coherence", "fluency"),
    "overall4": DIMENSIONS,
}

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
# Two older systems trained from scratch. They are far worse than everything else and
# carry about half of the rating variance, which makes any grader look good.
DSE_WEAK = ("PGN", "Transformer")
# The nine pretrained abstractive systems: the closest population to what a fine-tuned
# policy produces, and the subset on which grader validity is confirmed.
DSE_NEURAL9 = ("BART", "PEGASUS", "UniLM", "CODS", "ConvoSumm", "MV-BART", "PLM-BART", "Ctrl-DiaSumm", "S-BART")
# Zero-based index of the annotator whose consistency and relevance columns are exchanged.
DSE_EXCHANGED_ANNOTATOR = 2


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

    ``ratings[dim]`` is the list of individual annotator scores (3 for both datasets),
    after the label correction; ``raw_ratings`` holds the values exactly as released.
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
    raw_ratings: dict[str, list[float]] | None = field(default=None, compare=False)

    def rater_scores(self, target: str) -> list[float]:
        """One score per annotator for a rated dimension or a composite target."""
        if target in _COMPOSITES:
            parts = [self.ratings[d] for d in _COMPOSITES[target]]
            return [sum(vals) / len(vals) for vals in zip(*parts, strict=True)]
        return list(self.ratings[target])

    def mean(self, target: str) -> float:
        """Annotator-mean score for a rated dimension or a composite target."""
        vals = self.rater_scores(target)
        return sum(vals) / len(vals)


# --------------------------------------------------------------------------- text
def normalize_dialogue(text: str) -> str:
    """One turn per line, whether the source used newlines or DialSummEval's ``|`` separators."""
    if "\n" not in text and "|" in text:
        turns = text.split("|")
    else:
        turns = re.split(r"[\r\n]+", text)
    return "\n".join(t.strip() for t in turns if t.strip())


# ------------------------------------------------------------------------- loaders
@cache
def _samsum_raw():
    setup_hf_env()
    from datasets import load_dataset

    return load_dataset("knkarthick/samsum", cache_dir=str(HF_CACHE / "datasets"))


@cache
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


@cache
def load_dialsummeval(normalize: bool = True, fix_labels: bool = True) -> tuple[RatedOutput, ...]:
    """The 1,400 human-rated dialogue summaries.

    With ``normalize=True`` (default) the dialogue and reference text come from the
    original SAMSum test split (proper casing, one turn per line) and system outputs go
    through ``normalize_summary``. ``raw_output`` always holds the released string.
    With ``fix_labels=True`` (default) the third annotator's consistency and relevance
    values are exchanged (see the module docstring); ``raw_ratings`` holds the released
    values.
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
                output = normalize_summary(reference if system == "Reference" else raw)
            else:
                source, reference, output = normalize_dialogue(row["dialogue"]), "", raw
            raw_ratings = {d: [float(a[d]) for a in row["annotations"]] for d in DIMENSIONS}
            ratings = {d: list(v) for d, v in raw_ratings.items()}
            if fix_labels:
                k = DSE_EXCHANGED_ANNOTATOR
                ratings["consistency"][k], ratings["relevance"][k] = (
                    raw_ratings["relevance"][k],
                    raw_ratings["consistency"][k],
                )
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
                    raw_ratings=raw_ratings,
                )
            )
    return tuple(out)


@cache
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
                    output=normalize_summary(summary),
                    reference=doc["human_summaries"][0].strip(),
                    ratings=ratings,
                    dataset="summeval",
                    raw_output=summary,
                )
            )
    return tuple(out)


# -------------------------------------------------------------------------- splits
SPLITS_PATH = DATA_DIR / "splits" / "splits.json"
SPLITS_VERSION = 1
MAX_WORDS = 250  # longer chats are left out of every fixed set so that no model truncates its input


def _word_count(text: str) -> int:
    return len(text.split())


def _stratified_sample(pool: list[Example], n: int, seed: int) -> list[Example]:
    """``n`` examples, a third from each tertile of dialogue length, in a fixed shuffled order."""
    ordered = sorted(pool, key=lambda ex: (_word_count(ex.source), ex.id))
    rng = random.Random(seed)
    k = len(ordered)
    tertiles = [ordered[: k // 3], ordered[k // 3 : 2 * k // 3], ordered[2 * k // 3 :]]
    picked: list[Example] = []
    for t, tertile in enumerate(tertiles):
        want = n // 3 + (1 if t < n % 3 else 0)
        picked.extend(rng.sample(tertile, want))
    rng.shuffle(picked)
    return picked


def build_splits(seed: int = 0) -> dict:
    """Recompute every fixed split from the raw data (deterministic)."""
    train, val, test = load_samsum("train"), load_samsum("validation"), load_samsum("test")
    rated = load_dialsummeval()
    rated_ids = {r.input_id for r in rated}
    train_sources: dict[str, list[Example]] = {}
    for ex in train:
        train_sources.setdefault(ex.source, []).append(ex)
    val_sources = {ex.source for ex in val}
    test_sources = {ex.source for ex in test}

    # DialSummEval halves, balanced on the mean human content rating: sort dialogues by it,
    # then send the two members of each adjacent pair to opposite halves by a seeded coin.
    by_dialogue: dict[str, list[float]] = {}
    for r in rated:
        by_dialogue.setdefault(r.input_id, []).append(r.mean("content"))
    ranked = sorted(by_dialogue, key=lambda d: (sum(by_dialogue[d]) / len(by_dialogue[d]), d))
    rng = random.Random(seed)
    half_a, half_b = [], []
    for i in range(0, len(ranked), 2):
        pair = ranked[i : i + 2]
        rng.shuffle(pair)
        half_a.append(pair[0])
        half_b.extend(pair[1:])
    pilot = sorted(random.Random(seed + 1).sample(sorted(half_a), 10))

    def clean(ex: Example, other_sources: tuple[set | dict, ...]) -> bool:
        return _word_count(ex.source) <= MAX_WORDS and not any(ex.source in o for o in other_sources)

    test_pool = [ex for ex in test if ex.id not in rated_ids and clean(ex, (train_sources, val_sources))]
    val_pool = [ex for ex in val if clean(ex, (train_sources, test_sources))]
    # Feedback prompts: train dialogues that occur exactly once in train and nowhere else.
    feedback_pool = [
        ex for ex in train if len(train_sources[ex.source]) == 1 and clean(ex, (val_sources, test_sources))
    ]
    # Dialogues with two independent human references: a test or validation dialogue that
    # also occurs in train. Rated dialogues are left out so the set stays unseen by graders.
    two_ref = []
    for ex in (*test, *val):
        if ex.source in train_sources and ex.id not in rated_ids:
            other = sorted(train_sources[ex.source], key=lambda e: e.id)[0]
            if other.reference.strip() != ex.reference.strip():
                two_ref.append([ex.id, other.id])
    return {
        "version": SPLITS_VERSION,
        "seed": seed,
        "dse_A": sorted(half_a),
        "dse_B": sorted(half_b),
        "dse_pilot": pilot,
        "test_pool": sorted(ex.id for ex in test_pool),
        "test_300": [ex.id for ex in _stratified_sample(test_pool, 300, seed)],
        "val_200": [ex.id for ex in _stratified_sample(val_pool, 200, seed)],
        "feedback_512": [ex.id for ex in _stratified_sample(feedback_pool, 512, seed)],
        "two_ref": sorted(two_ref),
    }


@cache
def splits() -> dict:
    """The committed split file (see the module docstring for what each list is for)."""
    with open(SPLITS_PATH, encoding="utf-8") as f:
        out = json.load(f)
    if out.get("version") != SPLITS_VERSION:
        raise RuntimeError(f"{SPLITS_PATH} has version {out.get('version')}, expected {SPLITS_VERSION}")
    return out


def _by_id(split: str) -> dict[str, Example]:
    return {ex.id: ex for ex in load_samsum(split)}


def dse_halves() -> tuple[frozenset[str], frozenset[str]]:
    """Two disjoint sets of 50 DialSummEval dialogue ids (``A``, ``B``)."""
    sp = splits()
    return frozenset(sp["dse_A"]), frozenset(sp["dse_B"])


def dse_pilot() -> frozenset[str]:
    """Ten dialogue ids from half ``A`` on which non-learned graders may be tuned."""
    return frozenset(splits()["dse_pilot"])


def samsum_eval_set(n: int | None = 300) -> list[Example]:
    """Held-out test items: the fixed 300 (default), or the whole clean pool with ``n=None``.

    The pool is SAMSum test minus every DialSummEval dialogue, minus dialogues that also
    occur in train or validation, minus chats over 250 words. No learned grader and no
    policy has seen these dialogues. The 300 are stratified by dialogue length.
    """
    test = _by_id("test")
    if n is None:
        return [test[i] for i in splits()["test_pool"]]
    ids = splits()["test_300"]
    if n > len(ids):
        raise ValueError(f"the fixed test set has {len(ids)} items; use n=None for the full pool")
    return [test[i] for i in ids[:n]]


def samsum_val_set(n: int = 200) -> list[Example]:
    """Validation items for model selection and tuning (never used to report results)."""
    val = _by_id("validation")
    ids = splits()["val_200"]
    if n > len(ids):
        raise ValueError(f"the fixed validation set has {len(ids)} items")
    return [val[i] for i in ids[:n]]


def feedback_prompts(n: int = 512) -> list[Example]:
    """The prompts every training-on-feedback method spends its budget on.

    They are held out of the starting policy's SFT data, so their human references are
    new information for the "more supervised data" control and their reward-model scores
    are new information for the feedback methods.
    """
    train = _by_id("train")
    ids = splits()["feedback_512"]
    if n > len(ids):
        raise ValueError(f"there are {len(ids)} feedback prompts")
    return [train[i] for i in ids[:n]]


def samsum_train_pool(n: int | None = None, seed: int = 0) -> list[Example]:
    """SFT data for the starting policy, in a fixed shuffled order.

    SAMSum train minus the feedback prompts and minus any dialogue that also occurs in
    validation or test (compared by text, because train contains repeated dialogues).
    """
    held_out = {ex.source for ex in feedback_prompts()}
    held_out |= {ex.source for ex in load_samsum("validation")} | {ex.source for ex in load_samsum("test")}
    pool = sorted((ex for ex in load_samsum("train") if ex.source not in held_out), key=lambda ex: ex.id)
    random.Random(seed).shuffle(pool)
    return pool if n is None else pool[:n]


def two_reference_set() -> list[tuple[Example, str]]:
    """Dialogues with two independent human summaries: ``(example, second_reference)``.

    Gives a human-versus-human ceiling for reference-based metrics, and a check that
    reference-free graders score two valid summaries of the same chat alike.
    """
    by_id = {**_by_id("test"), **_by_id("validation")}
    train = _by_id("train")
    return [(by_id[a], train[b].reference) for a, b in splits()["two_ref"]]


if __name__ == "__main__":
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    built = build_splits()
    with open(SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(built, f, indent=1, sort_keys=True)
        f.write("\n")
    print({k: (len(v) if isinstance(v, list) else v) for k, v in built.items()})
