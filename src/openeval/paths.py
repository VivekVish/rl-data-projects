"""Filesystem locations shared by the three projects."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("RLDATA_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = Path(os.environ.get("RUNLAB_DIR", REPO_ROOT / "runs"))
CACHE_DIR = RUNS_DIR / "_cache"
HF_CACHE = Path(os.environ.get("HF_HOME", REPO_ROOT / ".cache" / "hf"))


def setup_hf_env(offline: bool | None = None) -> None:
    """Point Hugging Face at the repo-local cache before ``transformers`` is imported.

    ``offline=None`` goes offline automatically when the local cache already has models,
    which avoids a network round trip per ``from_pretrained`` call.
    """
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if offline is None:
        offline = (HF_CACHE / "hub").exists() and os.environ.get("RLDATA_ONLINE") != "1"
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
