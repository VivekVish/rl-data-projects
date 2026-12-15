"""The starting policy ``pi0``: FLAN-T5 fine-tuned on human references for the task as specified.

Every method in the comparison starts from this checkpoint, so its recipe is fixed here
and not tuned against any reward:

* training pool: SAMSum train without the feedback prompts and without any chat that
  also occurs in validation or test (``openeval.data.samsum_train_pool``);
* references that break the task's stated format (over 50 words, mostly copied) are
  dropped, so supervised learning teaches the task as the instruction states it;
* references longer than the token cap are dropped rather than truncated: a truncated
  target has no EOS and would teach the policy not to stop;
* dropout stays on here (ordinary supervised fine-tuning) and is off in every later stage.

The validation loss curve is logged so that "more supervised steps would have helped
anyway" can be checked against the ``sft_more`` arm.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from openeval import hf
from openeval.data import Example, samsum_train_pool, samsum_val_set
from openeval.paths import RUNS_DIR
from openeval.task import spec_check

from .methods import _pad, ce_step, make_batches
from .policy import Policy, seq_logprob, target_mask

__all__ = ["SFTConfig", "PI0_DIR", "train_pi0", "load_pi0", "val_nll", "encode_references"]

PI0_DIR = RUNS_DIR / "models" / "pi0"


@dataclass(frozen=True)
class SFTConfig:
    model: str = hf.MODELS["policy_small"]
    steps: int = 600
    batch_size: int = 16
    lr: float = 3e-4
    warmup_steps: int = 25
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_every: int = 100
    n_val: int = 200
    seed: int = 0


def encode_references(policy: Policy, examples: Sequence[Example]) -> tuple[list[Example], list[list[int]]]:
    """Examples whose reference meets the task format and fits the token cap, with target ids (EOS included)."""
    keep, ids = [], []
    for ex in examples:
        if not spec_check(ex.source, ex.reference)["spec_ok"]:
            continue
        tok = policy.tok(ex.reference, add_special_tokens=True)["input_ids"]
        if len(tok) > policy.max_new_tokens:
            continue
        keep.append(ex)
        ids.append(tok)
    return keep, ids


@torch.no_grad()
def val_nll(policy: Policy, examples: Sequence[Example], target_ids: Sequence[Sequence[int]], batch_size: int = 32) -> float:
    """Mean negative log-likelihood per target token (dropout off)."""
    was_training = policy.model.training
    policy.model.eval()
    total, n_tok = 0.0, 0
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].source))
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        labels = _pad([target_ids[i] for i in idx], policy.pad_id)
        mask = target_mask(labels, policy.eos_id)
        enc = policy.encode_prompts([examples[i].source for i in idx])
        total -= float(seq_logprob(policy.logits(enc, labels), labels, mask, 1.0).sum())
        n_tok += int(mask.sum())
    policy.model.train(was_training)
    return total / n_tok


def train_pi0(cfg: SFTConfig = SFTConfig(), out_dir: Path = PI0_DIR, *, log=print) -> dict:
    """Fine-tune and save ``pi0``; returns the metadata that is also written next to the weights."""
    hf.seed_everything(cfg.seed)
    policy = Policy.from_pretrained(cfg.model)
    train, train_ids = encode_references(policy, samsum_train_pool())
    val, val_ids = encode_references(policy, samsum_val_set(cfg.n_val))
    n_pool = len(samsum_train_pool())
    log(f"pi0: {len(train)} of {n_pool} training references meet the task format; {len(val)} validation references")

    opt = torch.optim.AdamW(policy.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    batches = make_batches([len(e.source) for e in train], cfg.batch_size, cfg.steps, cfg.seed)
    curve = [{"step": 0, "val_nll": val_nll(policy, val, val_ids)}]
    log(f"pi0: step 0 val_nll {curve[0]['val_nll']:.4f}")
    policy.model.train()
    t0, losses = time.perf_counter(), []
    for step, idx in enumerate(batches):
        frac = (step + 1) / cfg.warmup_steps if step < cfg.warmup_steps else (cfg.steps - step) / (cfg.steps - cfg.warmup_steps)
        for g in opt.param_groups:
            g["lr"] = cfg.lr * frac
        labels = _pad([train_ids[i] for i in idx], policy.pad_id)
        loss, _ = ce_step(policy, [train[i].source for i in idx], labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.model.parameters(), cfg.grad_clip)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            point = {
                "step": step + 1,
                "train_nll": float(np.mean(losses[-cfg.eval_every :])),
                "val_nll": val_nll(policy, val, val_ids),
                "seconds": time.perf_counter() - t0,
            }
            curve.append(point)
            log(f"pi0: step {point['step']} train_nll {point['train_nll']:.4f} val_nll {point['val_nll']:.4f} {point['seconds']:.0f}s")
    policy.model.eval()
    policy.save(out_dir)
    meta = {
        "config": asdict(cfg),
        "n_train_pool": n_pool,
        "n_train_used": len(train),
        "n_val": len(val),
        "curve": curve,
        "train_seconds": time.perf_counter() - t0,
    }
    with open(Path(out_dir) / "pi0_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def load_pi0(path: Path = PI0_DIR) -> Policy:
    if not (Path(path) / "pi0_meta.json").exists():
        raise FileNotFoundError(f"no starting policy at {path}; run scripts/p2_train_pi0.py first")
    return Policy.from_pretrained(path)
