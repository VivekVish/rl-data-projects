"""Learned reward model: a small cross-encoder fine-tuned on human ratings.

This is the "learn the grader from human feedback" route (Stiennon et al., 2020): take
summaries that people rated, fit a model that predicts those ratings, then use it both
as an evaluation metric and as the reward that a policy is trained against.

Design choices, each tied to how the model is used downstream
------------------------------------------------------------
* **Input**: ``(chat, summary)`` as an NLI-style pair on top of an NLI cross-encoder, so
  the features that track "is the summary supported by the chat" are there from the
  start. When the pair is too long the chat is truncated, never the summary.
* **Three heads** for the three constructs the human ratings can support (see
  ``openeval.data.TARGETS``): consistency, relevance and form. The scalar used as reward
  and as headline metric is ``overall`` = mean of the consistency and relevance heads
  ("content"), in z units of the training ratings.
* **Loss**: every use of the reward is a comparison between summaries of the *same*
  chat (best of four samples, best versus worst, leave-one-out baselines, paired test
  differences). So the main term is a pairwise logistic loss on ``overall`` over
  same-chat pairs whose human scores differ by a margin. A Huber regression term on the
  heads keeps the outputs on the rating scale. A plain regression would spend half of
  its capacity on two very weak systems that carry half of the rating variance.
* **Batches are whole chats** (all rated summaries of two chats), which is what makes the
  pairwise term possible and also keeps padding small.
* **No early stopping**: with 50 training chats a dev split is too small to pick an epoch
  reliably, so the recipe is fixed and judged on the other half of the rated data.
* **Lowercased input**: in the released ratings, casing identified the human reference.
  Lowercasing both texts makes the model unable to use casing at all, so a policy cannot
  be paid for drifting toward it.

What this model cannot do: it has only ever seen outputs of 14 summarizers from 2019 to
2021, rated by three people who scored transcript excerpts highly. It inherits their
preferences. The task's format gate (``openeval.task.spec_check``) exists because of
that, and is applied outside this module.
"""

from __future__ import annotations

import json
import math
import random
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from runlab.cache import Cache, digest

from .. import hf
from ..data import RatedOutput
from ..hf import MODELS, autocast
from ..paths import RUNS_DIR
from .base import Grader, Item

__all__ = [
    "RMConfig",
    "RewardModel",
    "RewardModelGrader",
    "train_reward_model",
    "fit_or_load",
    "REGISTRY_PATH",
    "register",
    "load_registered",
]

RM_VERSION = 2
HEADS = ("consistency", "relevance", "form")
REGISTRY_PATH = RUNS_DIR / "reward_models.json"


@dataclass(frozen=True)
class RMConfig:
    backbone: str = MODELS["rm_backbone"]
    max_length: int = 512
    lowercase: bool = True
    epochs: int = 6
    dialogues_per_batch: int = 2
    lr: float = 3e-5
    head_lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 15
    grad_clip: float = 1.0
    pair_min_gap: float = 0.25  # in z units of the human content score
    huber_weight: float = 0.5
    bf16: bool = True
    seed: int = 0


def _prep(text: str, lowercase: bool) -> str:
    text = " ".join(text.split()) if "\n" not in text else "\n".join(" ".join(t.split()) for t in text.split("\n"))
    return text.lower() if lowercase else text


def _encode(tokenizer, sources: Sequence[str], outputs: Sequence[str], cfg_max_length: int, lowercase: bool):
    return tokenizer(
        [_prep(s, lowercase) for s in sources],
        [_prep(o, lowercase) or "." for o in outputs],
        truncation="only_first",
        max_length=cfg_max_length,
        padding=True,
        return_tensors="pt",
    )


class RewardModel:
    """A trained reward model on disk. ``score`` returns one array per head plus ``overall``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path / "rm_config.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.max_length = int(self.meta["config"]["max_length"])
        self.lowercase = bool(self.meta["config"]["lowercase"])
        self.bf16 = bool(self.meta["config"]["bf16"])
        self.digest = self.meta["digest"]
        self._model = None
        self._tok = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.path)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.path).eval()
        return self._model, self._tok

    def close(self) -> None:
        self._model = None
        self._tok = None

    def score(self, sources: Sequence[str], outputs: Sequence[str], batch_size: int = 64) -> dict[str, np.ndarray]:
        """Scores in z units of the training ratings: ``consistency``, ``relevance``, ``form``, ``overall``."""
        import torch

        model, tok = self._load()
        n = len(sources)
        if len(outputs) != n:
            raise ValueError("sources and outputs must have the same length")
        out = np.zeros((n, len(HEADS)), dtype=np.float64)
        order = sorted(range(n), key=lambda i: len(sources[i]) + len(outputs[i]))
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            enc = _encode(tok, [sources[i] for i in idx], [outputs[i] for i in idx], self.max_length, self.lowercase)
            with torch.no_grad(), autocast(self.bf16):
                logits = model(**enc).logits
            out[idx] = logits.float().numpy()
        res = {h: out[:, k] for k, h in enumerate(HEADS)}
        res["overall"] = (res["consistency"] + res["relevance"]) / 2
        return res


def _schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    return max(0.0, (total - step) / max(1, total - warmup))


def train_reward_model(
    rows: Sequence[RatedOutput],
    cfg: RMConfig,
    out_dir: str | Path,
    *,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    """Fine-tune ``cfg.backbone`` on rated summaries and save it to ``out_dir``.

    ``rows`` supply the text (``source``, ``output``) and the targets (``mean(head)``); pass
    rows loaded with ``normalize=False`` or ``fix_labels=False`` to measure what those two
    corrections are worth. Targets are z-scored with the statistics of ``rows``.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    hf.seed_everything(cfg.seed)
    rng = random.Random(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.backbone)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.backbone, num_labels=len(HEADS), ignore_mismatched_sizes=True, problem_type="regression"
    )
    model.train()

    y_raw = np.array([[r.mean(h) for h in HEADS] for r in rows], dtype=np.float64)
    mu, sd = y_raw.mean(axis=0), y_raw.std(axis=0)
    y = (y_raw - mu) / sd
    y_overall = (y[:, 0] + y[:, 1]) / 2
    by_dialogue: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_dialogue.setdefault(r.input_id, []).append(i)
    dialogues = sorted(by_dialogue)

    head_params = [p for n, p in model.named_parameters() if n.startswith("classifier.out_proj") or n.startswith("classifier.bias") or n == "classifier.weight"]
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    if not head_params:
        raise RuntimeError("could not find the output layer of the classifier")
    opt = torch.optim.AdamW(
        [{"params": body_params, "lr": cfg.lr}, {"params": head_params, "lr": cfg.head_lr}],
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = math.ceil(len(dialogues) / cfg.dialogues_per_batch)
    total = steps_per_epoch * cfg.epochs
    base_lrs = [g["lr"] for g in opt.param_groups]
    log: list[dict] = []
    step, t0 = 0, time.perf_counter()
    for epoch in range(cfg.epochs):
        order = dialogues[:]
        rng.shuffle(order)
        for b in range(0, len(order), cfg.dialogues_per_batch):
            batch = order[b : b + cfg.dialogues_per_batch]
            for g, base in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = base * _schedule(step, total, cfg.warmup_steps)
            opt.zero_grad(set_to_none=True)
            parts = {"loss": 0.0, "pair_loss": 0.0, "huber": 0.0, "n_pairs": 0}
            # One forward and backward pass per dialogue, gradients accumulated over the batch.
            # Pairs only exist within a dialogue, so nothing is lost, and peak memory is set by
            # one dialogue's summaries instead of the batch's (attention maps of 28 pairs of
            # 512 tokens kept for the backward pass need about 12 GB).
            for d in batch:
                idx = by_dialogue[d]
                enc = _encode(tok, [rows[i].source for i in idx], [rows[i].output for i in idx], cfg.max_length, cfg.lowercase)
                with autocast(cfg.bf16):
                    logits = model(**enc).logits
                pred = logits.float()
                target = torch.tensor(y[idx], dtype=torch.float32)
                huber = torch.nn.functional.huber_loss(pred, target, delta=1.0)
                # pairwise logistic loss on overall: pairs of this dialogue with a human gap of at least the margin
                s = (pred[:, 0] + pred[:, 1]) / 2
                t = torch.tensor(y_overall[idx], dtype=torch.float32)
                mask = (t[:, None] - t[None, :]) >= cfg.pair_min_gap
                pair = torch.nn.functional.softplus(-(s[:, None] - s[None, :]))[mask]
                pair_loss = pair.mean() if pair.numel() else pred.sum() * 0.0
                loss = (pair_loss + cfg.huber_weight * huber) / len(batch)
                loss.backward()
                parts["loss"] += float(loss.detach())
                parts["pair_loss"] += float(pair_loss.detach()) / len(batch)
                parts["huber"] += float(huber.detach()) / len(batch)
                parts["n_pairs"] += int(pair.numel())
                del enc, logits, pred, loss, pair, pair_loss, huber
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            rec = {"step": step, "epoch": epoch, **parts, "seconds": time.perf_counter() - t0}
            log.append(rec)
            if progress is not None:
                progress(rec)
            step += 1

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    meta = {
        "version": RM_VERSION,
        "config": asdict(cfg),
        "heads": list(HEADS),
        "target_mean": mu.tolist(),
        "target_std": sd.tolist(),
        "n_rows": len(rows),
        "n_dialogues": len(dialogues),
        "steps": step,
        "train_seconds": time.perf_counter() - t0,
        "final_loss": float(np.mean([r["loss"] for r in log[-10:]])),
        "digest": digest({"cfg": asdict(cfg), "data": _data_digest(rows), "version": RM_VERSION}),
    }
    with open(out_dir / "rm_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(out_dir / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f)
    return meta


def _data_digest(rows: Sequence[RatedOutput]) -> str:
    return digest([[r.item_id, r.source, r.output, [r.mean(h) for h in HEADS]] for r in rows])


def fit_or_load(
    rows: Sequence[RatedOutput],
    cfg: RMConfig,
    cache: Cache,
    *,
    progress: Callable[[dict], None] | None = None,
) -> RewardModel:
    """Train once per (config, training data) and reuse the checkpoint afterwards."""
    spec = {"cfg": asdict(cfg), "data": _data_digest(rows), "version": RM_VERSION}
    path = cache.path_for("rm", spec)
    if not (path / "rm_config.json").exists():
        tmp = path.with_name(path.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        train_reward_model(rows, cfg, tmp, progress=progress)
        if path.exists():
            shutil.rmtree(path)
        tmp.rename(path)
    return RewardModel(path)


class RewardModelGrader(Grader):
    """A trained reward model behind the common grader interface.

    Metrics: ``{name}_consistency``, ``{name}_relevance``, ``{name}_form``, ``{name}_overall``
    (z units of the ratings it was trained on; ``overall`` is the mean of the first two).
    """

    batch_size = 64

    def __init__(self, model: RewardModel | str | Path, name: str = "rm"):
        self.rm = model if isinstance(model, RewardModel) else RewardModel(model)
        self.name = name

    def spec(self) -> dict:
        return {"version": RM_VERSION, "checkpoint": self.rm.digest}

    @property
    def metrics(self) -> list[str]:
        return [f"{self.name}_{h}" for h in (*HEADS, "overall")]

    def score_batch(self, items: list[Item]) -> list[dict]:
        res = self.rm.score([it.source for it in items], [it.output for it in items], self.batch_size)
        return [{f"{self.name}_{h}": float(res[h][i]) for h in (*HEADS, "overall")} for i in range(len(items))]

    def close(self) -> None:
        self.rm.close()


def register(name: str, model: RewardModel, **info) -> None:
    """Record a trained reward model under a short name (``rm_A``, ``rm_B``) in ``runs/reward_models.json``."""
    registry = {}
    if REGISTRY_PATH.exists():
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    registry[name] = {"path": str(model.path), "digest": model.digest, **model.meta, **info}
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(registry, indent=1, sort_keys=True), encoding="utf-8")


def load_registered(name: str) -> RewardModel:
    """Load a reward model by its registered name. Fails loudly if it was never trained."""
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8")) if REGISTRY_PATH.exists() else {}
    if name not in registry:
        raise KeyError(f"reward model {name!r} is not registered; run scripts/p1_train_reward_models.py first")
    return RewardModel(registry[name]["path"])
