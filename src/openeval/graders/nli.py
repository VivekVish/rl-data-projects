"""NLI graders: reference-free faithfulness (SummaC-ZS style) and reference coverage.

Both score (premise, hypothesis) pairs with an off-the-shelf MNLI cross-encoder and
aggregate sentence-level probabilities.

Measurement caveat: on this task the NLI model is a weak faithfulness grader (pilot:
Kendall tau about 0.18 with human consistency, below summary length at 0.21). Chat lines
("Elena: Happy birthday my dear!") do not entail third-person statements the way MNLI
premises do. The grader is kept as the standard baseline so the validation study can show
that weakness and compare variants (document against window premises, other NLI models).
It applies no heuristics on top of the model.

The model call is one injectable method, ``_predict(pairs) -> ndarray[n, 3]`` with columns
in the fixed order ``(entailment, contradiction, neutral)``, so pair construction and
aggregation can be tested without a model.
"""

from __future__ import annotations

import gc
import os
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from openeval.hf import MODELS, autocast  # openeval.hf must be imported before transformers
from openeval.text import dialogue_turns, split_sentences

from .base import Grader, Item

__all__ = [
    "NLIFaithfulnessGrader",
    "NLICoverageGrader",
    "label_columns",
    "sliding_windows",
    "ENTAIL",
    "CONTRA",
    "NEUTRAL",
]

# Column order of every ``_predict`` result, whatever the model's own label order is.
ENTAIL, CONTRA, NEUTRAL = 0, 1, 2
_LABELS = ("entailment", "contradiction", "neutral")

Pair = tuple[str, str]  # (premise, hypothesis)


def label_columns(id2label: Mapping) -> tuple[int, int, int]:
    """Logit indices of ``(entailment, contradiction, neutral)`` read from a model config.

    NLI checkpoints disagree on label order, so it is never assumed. Keys may be ints or
    digit strings, label names are matched case-insensitively, and anything other than
    exactly these three labels is rejected instead of guessed.
    """
    index = {str(label).strip().lower(): int(i) for i, label in id2label.items()}
    if len(id2label) != 3 or sorted(index) != sorted(_LABELS) or sorted(index.values()) != [0, 1, 2]:
        raise ValueError(f"expected the three NLI labels {_LABELS}, got id2label={dict(id2label)}")
    return index["entailment"], index["contradiction"], index["neutral"]


def sliding_windows(source: str, window_turns: int) -> list[str]:
    """Premises for ``granularity="window"``: every run of ``window_turns`` consecutive turns.

    Stride 1, turns joined by newlines. A dialogue with at most ``window_turns`` turns gives
    one premise (all of it); a dialogue without any turn gives one empty premise, so every
    hypothesis still has something to be scored against.
    """
    if window_turns < 1:
        raise ValueError(f"window_turns must be at least 1, got {window_turns}")
    turns = dialogue_turns(source)
    n_windows = max(len(turns) - window_turns + 1, 1)
    return ["\n".join(turns[i : i + window_turns]) for i in range(n_windows)]


def _dtype_name(bf16: bool) -> str:
    """The dtype the forward pass really runs in (``openeval.hf.autocast`` honors ``RLDATA_NO_BF16``)."""
    return "bfloat16" if bf16 and os.environ.get("RLDATA_NO_BF16") != "1" else "float32"


class _NLIGrader(Grader):
    """Lazy model loading and batched pair scoring shared by the two NLI graders."""

    version = 1
    pair_batch_size = 64

    def __init__(self, model_id: str, name: str, max_length: int):
        self.model_id = model_id
        self.name = name
        self.max_length = int(max_length)
        # DeBERTa-v3 fails under bfloat16 autocast (LayerNorm dtype error), so it runs in float32.
        self._bf16 = "deberta" not in model_id.lower()
        self._tokenizer = None
        self._model = None
        self._columns: tuple[int, int, int] | None = None

    def _base_spec(self) -> dict:
        return {
            "version": self.version,
            "model_id": self.model_id,
            "max_length": self.max_length,
            "dtype": _dtype_name(self._bf16),
        }

    # ------------------------------------------------------------------ model
    def _load(self):
        """Return ``(tokenizer, model)``. The only place that touches ``transformers``."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        return tokenizer, model

    def _ensure_loaded(self) -> None:
        if self._model is None:
            tokenizer, model = self._load()
            model.eval()
            self._columns = label_columns(model.config.id2label)
            self._tokenizer, self._model = tokenizer, model

    def close(self) -> None:
        self._tokenizer = self._model = self._columns = None
        gc.collect()

    def _forward(self, pairs: Sequence[Pair], truncation: str) -> np.ndarray:
        enc = self._tokenizer(
            [p for p, _ in pairs],
            [h for _, h in pairs],
            truncation=truncation,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad(), autocast(self._bf16):
            logits = self._model(**enc).logits
        probs = torch.softmax(logits.float(), dim=-1)
        return probs[:, list(self._columns)].numpy().astype(np.float64)

    def _forward_chunk(self, pairs: Sequence[Pair]) -> np.ndarray:
        """Score one chunk, truncating premises only.

        The tokenizer refuses ``only_first`` when a hypothesis alone fills the window (seen
        with unpunctuated whole-chat copies, which are one very long "sentence"). Such a
        pair is retried on its own with ``longest_first``; the rest of the chunk keeps
        premise-only truncation, so no pair's score depends on its chunk mates.
        """
        try:
            return self._forward(pairs, "only_first")
        except Exception as exc:  # the tokenizers library raises a bare Exception here
            if "truncation error" not in str(exc).lower():
                raise
        if len(pairs) == 1:
            return self._forward(pairs, "longest_first")
        return np.concatenate([self._forward_chunk([pair]) for pair in pairs])

    def _predict(self, pairs: Sequence[Pair]) -> np.ndarray:
        """Probabilities for (premise, hypothesis) pairs: ``[n, 3]``, columns ENTAIL, CONTRA, NEUTRAL.

        Pairs are sorted by length (to limit padding), run in chunks of ``pair_batch_size``
        and mapped back to input order. No pairs means no model load.
        """
        out = np.zeros((len(pairs), 3), dtype=np.float64)
        if not len(pairs):
            return out
        self._ensure_loaded()
        order = sorted(range(len(pairs)), key=lambda i: (len(pairs[i][0]) + len(pairs[i][1]), i))
        for start in range(0, len(order), self.pair_batch_size):
            idx = order[start : start + self.pair_batch_size]
            out[idx] = self._forward_chunk([pairs[i] for i in idx])
        return out


class NLIFaithfulnessGrader(_NLIGrader):
    """Does the dialogue entail each summary sentence? (SummaC-ZS style, reference-free.)

    Each output sentence is a hypothesis. With ``granularity="document"`` the premise is
    the whole dialogue (only the dialogue is truncated to ``max_length``). With
    ``granularity="window"`` the premises are sliding windows of ``window_turns`` turns and
    a sentence takes its maximum entailment and, separately, its maximum contradiction
    probability over windows.

    Metrics: ``{name}_faith`` (mean over sentences of P(entail)), ``{name}_faith_min``
    (minimum over sentences) and ``{name}_contra`` (mean over sentences of
    P(contradiction)). An output without sentences scores 0.0 on all three.

    Caveats: this is a weak grader on chat (see the module docstring). A single true
    sentence gets a full score, so ``faith`` says nothing about coverage. A maximum over
    windows can only grow with the number of windows, so window scores (entailment and
    contradiction alike) rise with dialogue length and are not comparable with document
    scores.
    """

    def __init__(
        self,
        model_id: str = MODELS["nli"],
        name: str = "nli",
        granularity: str = "document",
        window_turns: int = 3,
        max_length: int = 512,
        pair_batch_size: int = 64,
    ):
        super().__init__(model_id, name, max_length)
        if granularity not in ("document", "window"):
            raise ValueError(f"granularity must be 'document' or 'window', got {granularity!r}")
        if window_turns < 1:
            raise ValueError(f"window_turns must be at least 1, got {window_turns}")
        if pair_batch_size < 1:
            raise ValueError(f"pair_batch_size must be at least 1, got {pair_batch_size}")
        self.granularity = granularity
        self.window_turns = int(window_turns)
        self.pair_batch_size = int(pair_batch_size)

    def spec(self) -> dict:
        return {**self._base_spec(), "granularity": self.granularity, "window_turns": self.window_turns}

    @property
    def metrics(self) -> list[str]:
        return [f"{self.name}_faith", f"{self.name}_faith_min", f"{self.name}_contra"]

    def _premises(self, source: str) -> list[str]:
        if self.granularity == "window":
            return sliding_windows(source, self.window_turns)
        return [source]

    def score_batch(self, items: list[Item]) -> list[dict]:
        pairs: list[Pair] = []
        layout: list[tuple[int, int, int]] = []  # per item: first pair, sentences, premises
        for item in items:
            premises = self._premises(item.source)
            sentences = split_sentences(item.output)
            layout.append((len(pairs), len(sentences), len(premises)))
            pairs.extend((premise, sentence) for sentence in sentences for premise in premises)
        probs = self._predict(pairs)
        faith, faith_min, contra = self.metrics
        rows: list[dict] = []
        for start, n_sent, n_prem in layout:
            if n_sent == 0:
                rows.append({faith: 0.0, faith_min: 0.0, contra: 0.0})
                continue
            block = probs[start : start + n_sent * n_prem].reshape(n_sent, n_prem, 3)
            entail = block[:, :, ENTAIL].max(axis=1)
            contradict = block[:, :, CONTRA].max(axis=1)
            rows.append(
                {faith: float(entail.mean()), faith_min: float(entail.min()), contra: float(contradict.mean())}
            )
        return rows


class NLICoverageGrader(_NLIGrader):
    """Does the candidate summary entail what the human reference says? (Recall-style.)

    Premise: the candidate output. Hypotheses: the sentences of the reference. Metric:
    ``{name}_ref_cov``, the mean over reference sentences of P(entail). An empty output or
    an empty reference gives 0.0.

    Caveats: it measures agreement with one reference, not with the dialogue, so a correct
    summary that selects other content scores low, and a long output (a transcript
    excerpt) can score high simply by containing more. Report it next to length.
    """

    requires_reference = True

    def __init__(self, model_id: str = MODELS["nli"], name: str = "nlicov", max_length: int = 512):
        super().__init__(model_id, name, max_length)

    def spec(self) -> dict:
        return self._base_spec()

    @property
    def metrics(self) -> list[str]:
        return [f"{self.name}_ref_cov"]

    def score_batch(self, items: list[Item]) -> list[dict]:
        pairs: list[Pair] = []
        layout: list[tuple[int, int]] = []  # per item: first pair, reference sentences
        for item in items:
            sentences = split_sentences(item.reference) if item.output.strip() else []
            layout.append((len(pairs), len(sentences)))
            pairs.extend((item.output, sentence) for sentence in sentences)
        probs = self._predict(pairs)
        (cov,) = self.metrics
        return [{cov: float(probs[start : start + n, ENTAIL].mean()) if n else 0.0} for start, n in layout]
