"""Hugging Face helpers with settings that are fast on a CPU with AVX-512 / AMX.

Measured on the 4-core development machine:

* bfloat16 autocast gives about 2x (FLAN-T5) to 3.5x (MiniLM cross-encoders) speed-up.
* It gives no speed-up for the decoder-only chat models (SmolLM2, Qwen2.5) and fails
  for DeBERTa-v3 (LayerNorm dtype error), so those run in float32.

Always call :func:`openeval.paths.setup_hf_env` (done on import here) before importing
``transformers`` so the repo-local model cache is used and no network call is made.
"""

from __future__ import annotations

import contextlib
import os

from .paths import setup_hf_env

setup_hf_env()

import torch  # noqa: E402

__all__ = ["autocast", "set_threads", "seed_everything", "MODELS"]

# Model ids used across the projects (all present in the local cache).
MODELS = {
    "policy_small": "google/flan-t5-small",
    "policy_base": "google/flan-t5-base",
    "nli": "cross-encoder/nli-MiniLM2-L6-H768",
    "nli_alt": "cross-encoder/nli-deberta-v3-xsmall",
    "rm_backbone": "cross-encoder/nli-MiniLM2-L6-H768",
    "rm_backbone_heldout": "cross-encoder/nli-distilroberta-base",
    "embed": "sentence-transformers/all-MiniLM-L6-v2",
    "judge_small": "Qwen/Qwen2.5-0.5B-Instruct",
    "judge_large": "Qwen/Qwen2.5-1.5B-Instruct",
    "chat_135m": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "chat_360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
}


def set_threads(n: int | None = None) -> int:
    """Set torch intra-op threads (``RLDATA_THREADS`` env var wins; default: all cores)."""
    n = int(os.environ.get("RLDATA_THREADS", n or os.cpu_count() or 1))
    torch.set_num_threads(n)
    return n


def seed_everything(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextlib.contextmanager
def autocast(enabled: bool = True):
    """bfloat16 autocast on CPU. Disable per model family, or globally with ``RLDATA_NO_BF16=1``."""
    if enabled and os.environ.get("RLDATA_NO_BF16") != "1":
        with torch.autocast("cpu", dtype=torch.bfloat16):
            yield
    else:
        yield
