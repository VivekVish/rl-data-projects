"""Embedding similarity grader: cosine between sentence embeddings of the summary and other texts.

Measurement caveat: a sentence embedding measures topical similarity, not correctness. A
summary that swaps who did what, or negates the outcome, stays close to the reference and
to the dialogue. Treat the two metrics as topicality baselines, not as quality scores.

The model call is one injectable method, ``_embed(texts) -> ndarray[n, d]`` (unit rows),
so the pairing and cosine logic can be tested without a model.
"""

from __future__ import annotations

import gc
import os
from collections.abc import Sequence

import numpy as np
import torch

from openeval.hf import MODELS, autocast  # openeval.hf must be imported before transformers

from .base import Grader, Item

__all__ = ["EmbeddingSimilarityGrader"]


class EmbeddingSimilarityGrader(Grader):
    """Cosine similarity of the output to the reference and to the source dialogue.

    Embedding: attention-mask-weighted mean pooling of the last hidden state, L2-normalized
    (the ``sentence-transformers/all-MiniLM-L6-v2`` recipe, without that package).

    Metrics: ``{name}_ref_sim`` = cosine(output, reference) and ``{name}_src_sim`` =
    cosine(output, source). A cosine with an empty text is 0.0, so an empty output gives
    0.0 for both.

    Caveat: every text is truncated to ``max_length`` tokens, so for a long dialogue
    ``src_sim`` compares the summary with the opening of the chat only.
    """

    requires_reference = True
    version = 1
    text_batch_size = 64

    def __init__(self, model_id: str = MODELS["embed"], name: str = "emb", max_length: int = 256):
        self.model_id = model_id
        self.name = name
        self.max_length = int(max_length)
        self._tokenizer = None
        self._model = None

    def spec(self) -> dict:
        dtype = "float32" if os.environ.get("RLDATA_NO_BF16") == "1" else "bfloat16"
        return {
            "version": self.version,
            "model_id": self.model_id,
            "max_length": self.max_length,
            "dtype": dtype,
        }

    @property
    def metrics(self) -> list[str]:
        return [f"{self.name}_ref_sim", f"{self.name}_src_sim"]

    # ------------------------------------------------------------------ model
    def _load(self):
        """Return ``(tokenizer, model)``. The only place that touches ``transformers``."""
        from transformers import AutoModel, AutoTokenizer

        return AutoTokenizer.from_pretrained(self.model_id), AutoModel.from_pretrained(self.model_id)

    def _ensure_loaded(self) -> None:
        if self._model is None:
            tokenizer, model = self._load()
            model.eval()
            self._tokenizer, self._model = tokenizer, model

    def close(self) -> None:
        self._tokenizer = self._model = None
        gc.collect()

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        """Unit-norm embeddings ``[n, d]`` in input order. No texts means no model load.

        Texts are sorted by length (to limit padding) and run in chunks of ``text_batch_size``.
        """
        if not len(texts):
            return np.zeros((0, 0), dtype=np.float64)
        self._ensure_loaded()
        order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
        chunks: list[np.ndarray] = []
        for start in range(0, len(order), self.text_batch_size):
            batch = [texts[i] for i in order[start : start + self.text_batch_size]]
            enc = self._tokenizer(
                batch, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt"
            )
            with torch.no_grad(), autocast():
                hidden = self._model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(pooled.numpy().astype(np.float64))
        sorted_vecs = np.concatenate(chunks)
        sorted_vecs /= np.maximum(np.linalg.norm(sorted_vecs, axis=1, keepdims=True), 1e-12)
        out = np.empty_like(sorted_vecs)
        out[order] = sorted_vecs
        return out

    def score_batch(self, items: list[Item]) -> list[dict]:
        index: dict[str, int] = {}  # each distinct text is embedded once per call
        for item in items:
            if item.output.strip():
                for text in (item.output, item.reference, item.source):
                    if text.strip():
                        index.setdefault(text, len(index))
        vecs = self._embed(list(index))

        def cosine(a: str, b: str) -> float:
            if a not in index or b not in index:
                return 0.0
            return float(np.clip(vecs[index[a]] @ vecs[index[b]], -1.0, 1.0))

        ref_sim, src_sim = self.metrics
        return [
            {ref_sim: cosine(item.output, item.reference), src_sim: cosine(item.output, item.source)}
            for item in items
        ]
