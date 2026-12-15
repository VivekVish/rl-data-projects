"""Four ways to train a policy on feedback, with matched budgets.

All start from the same SFT policy ``pi0`` and take the same number of optimizer steps on
the same number of sequences per step, with one optimizer. They differ in what feedback
they use and how:

``sft_more``      More supervised learning on human references for the feedback prompts.
                  The control: it spends 512 new human references instead of reward queries.
``bc_filtered``   Sample 4 summaries per prompt from ``pi0``, keep the one the reward model
                  likes best, and imitate it (best-of-N distillation, RAFT). Uses ranks only.
``dpo``           Direct preference optimization on (best, worst) of the same 4 samples.
                  Uses ranks only; anchored to ``pi0`` through the log-ratio.
``rloo``          On-policy REINFORCE with a leave-one-out baseline over 4 samples per
                  prompt and an exact token-level KL penalty toward ``pi0``. Uses reward
                  magnitudes and fresh samples from the current policy.

Controls that separate *what helped*:

``bc_random``     Imitate a random one of the 4 samples: self-distillation with no reward
                  information. If this "improves", the gain is not from the reward.
``rloo_offline``  The RLOO objective on the fixed ``pi0`` samples: same objective as
                  ``rloo`` without fresh on-policy samples.

Every feedback method spends the same 2,048 reward queries (512 prompts x 4 samples).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from openeval.data import Example

from .policy import Policy, seq_kl, seq_logprob, target_mask
from .reward import Reward

__all__ = [
    "METHODS",
    "TrainConfig",
    "OfflineData",
    "make_batches",
    "budget_chunks",
    "ce_step",
    "ce_backward",
    "dpo_step",
    "dpo_backward",
    "rloo_step",
    "rloo_backward",
    "select_pairs",
    "random_pairs",
    "MAX_COST",
]

METHODS = ("sft_more", "bc_filtered", "bc_random", "dpo", "dpo_random", "rloo", "rloo_offline")

# Memory budget of one backward pass, in prompts x tokens^2: encoder attention maps kept for
# the backward pass grow with it (32 prompts of 450 tokens need about 7 GB). A batch above
# the budget is processed in chunks with gradients accumulated, which gives the same
# gradient as the whole batch because every loss here is a sum over sequences (for RLOO: over
# prompts, since a sample's baseline uses only the other samples of its own prompt).
# The value keeps a training process near 3 GB so that three can share a 15 GB machine.
MAX_COST = 4 * 384 * 384


@dataclass(frozen=True)
class TrainConfig:
    method: str
    seed: int = 0
    steps: int = 64
    seqs_per_step: int = 32
    samples_per_prompt: int = 4
    lr: float = 5e-5
    warmup_steps: int = 6
    grad_clip: float = 1.0
    temperature: float = 0.7  # sampling temperature (pool and RLOO)
    dpo_beta: float = 0.5
    kl_coef: float = 1.0
    adv_clip: float = 2.5  # RLOO: clip leave-one-out advantages (in within-prompt SD units)
    min_gap: float = 0.5  # DPO / BC: keep prompts whose best-worst reward gap is at least this (same units)


def _pad(rows: Sequence[Sequence[int]], pad_id: int) -> torch.Tensor:
    width = max(len(r) for r in rows)
    out = torch.full((len(rows), width), pad_id, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r, dtype=torch.long)
    return out


def make_batches(lengths: Sequence[int], batch_size: int, steps: int, seed: int) -> list[list[int]]:
    """Length-bucketed batches of indices, enough for ``steps`` optimizer steps.

    Items are sorted by length and cut into consecutive batches (little padding); the
    order of the batches is shuffled anew for each pass over the data.
    """
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng = random.Random(seed)
    out: list[list[int]] = []
    while len(out) < steps:
        epoch = chunks[:]
        rng.shuffle(epoch)
        out.extend(epoch)
    return out[:steps]


def budget_chunks(lengths: Sequence[int], max_cost: int = MAX_COST) -> list[list[int]]:
    """Consecutive index chunks whose ``count * longest^2`` stays within ``max_cost`` (at least one item each)."""
    out: list[list[int]] = []
    start, n = 0, len(lengths)
    while start < n:
        end, longest = start + 1, lengths[start]
        while end < n and (end + 1 - start) * max(longest, lengths[end]) ** 2 <= max_cost:
            longest = max(longest, lengths[end])
            end += 1
        out.append(list(range(start, end)))
        start = end
    return out


def select_pairs(reward: np.ndarray, texts: Sequence[Sequence[str]], min_gap: float) -> list[tuple[int, int, int]]:
    """``(prompt, best, worst)`` for prompts whose best and worst samples differ enough.

    ``reward`` is ``[n_prompts, k]`` in within-prompt SD units. A prompt is dropped when
    its best and worst samples are the same string or closer than ``min_gap``: such a pair
    carries no reliable preference.
    """
    out = []
    for p in range(reward.shape[0]):
        best, worst = int(np.argmax(reward[p])), int(np.argmin(reward[p]))
        if texts[p][best] != texts[p][worst] and reward[p, best] - reward[p, worst] >= min_gap:
            out.append((p, best, worst))
    return out


def random_pairs(texts: Sequence[Sequence[str]], rng: np.random.Generator) -> list[tuple[int, int, int]]:
    """``(prompt, a, b)`` with two samples in random order: the control for ``select_pairs``.

    No reward is consulted, so "a is preferred to b" carries no information. A prompt is
    dropped only when the two samples drawn are the same string.
    """
    out = []
    for p, samples in enumerate(texts):
        a, b = (int(x) for x in rng.choice(len(samples), size=2, replace=False))
        if samples[a] != samples[b]:
            out.append((p, a, b))
    return out


@dataclass
class OfflineData:
    """Feedback prompts with the ``pi0`` pool and its rewards, shared by the offline methods."""

    prompts: list[Example]
    pool: list[dict]  # from posttrain.pool.build_pool
    reward: np.ndarray  # [n_prompts, k] gated proxy reward in within-prompt SD units

    def texts(self) -> list[list[str]]:
        return [[s["text"] for s in p["samples"]] for p in self.pool]


def ce_step(policy: Policy, sources: Sequence[str], labels: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Token-averaged cross-entropy on given targets (supervised learning and cloning)."""
    enc = policy.encode_prompts(sources)
    mask = target_mask(labels, policy.eos_id)
    lp = seq_logprob(policy.logits(enc, labels), labels, mask, 1.0)
    n_tok = mask.sum()
    loss = -lp.sum() / n_tok
    return loss, {"nll_per_token": float(loss.detach()), "tokens": int(n_tok)}


def ce_backward(policy: Policy, sources: Sequence[str], labels: torch.Tensor, max_cost: int = MAX_COST) -> tuple[float, dict]:
    """Token-averaged cross-entropy over the batch, backpropagated chunk by chunk.

    Gradients accumulate in ``.grad``; the caller zeroes them before and steps after. The
    result equals one backward pass of :func:`ce_step` on the whole batch when dropout is off.
    """
    mask = target_mask(labels, policy.eos_id)
    n_tok = int(mask.sum())
    chunks = budget_chunks(policy.prompt_lengths(sources), max_cost)
    total = 0.0
    for idx in chunks:
        m = mask[idx]
        width = int(m.sum(dim=1).max())
        lab, m = labels[idx][:, :width], m[:, :width]
        enc = policy.encode_prompts([sources[i] for i in idx])
        loss = -seq_logprob(policy.logits(enc, lab), lab, m, 1.0).sum() / n_tok
        loss.backward()
        total += float(loss.detach())
    return total, {"nll_per_token": total, "tokens": n_tok, "chunks": len(chunks)}


def dpo_backward(
    policy: Policy,
    sources: Sequence[str],
    winners: torch.Tensor,
    losers: torch.Tensor,
    logp0_w: torch.Tensor,
    logp0_l: torch.Tensor,
    beta: float,
    max_cost: int = MAX_COST,
) -> tuple[float, dict]:
    """:func:`dpo_step` on the whole batch, backpropagated chunk by chunk (gradients accumulate)."""
    n = len(sources)
    chunks = budget_chunks(policy.prompt_lengths(sources), max_cost)
    total, agg = 0.0, {}
    for idx in chunks:
        loss, stats = dpo_step(policy, [sources[i] for i in idx], winners[idx], losers[idx], logp0_w[idx], logp0_l[idx], beta)
        (loss * len(idx) / n).backward()
        total += float(loss.detach()) * len(idx) / n
        for key, value in stats.items():
            agg[key] = agg.get(key, 0.0) + value * len(idx) / n
    agg["chunks"] = len(chunks)
    return total, agg


def dpo_step(
    policy: Policy,
    sources: Sequence[str],
    winners: torch.Tensor,
    losers: torch.Tensor,
    logp0_w: torch.Tensor,
    logp0_l: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict]:
    """DPO loss ``-log sigmoid(beta * [(log pi(w) - log pi0(w)) - (log pi(l) - log pi0(l))])``.

    Sequence log-probabilities are summed over tokens including EOS at temperature 1.
    """
    enc = policy.encode_prompts(sources)
    width = max(winners.shape[1], losers.shape[1])
    pad = policy.pad_id
    w = torch.nn.functional.pad(winners, (0, width - winners.shape[1]), value=pad)
    lo = torch.nn.functional.pad(losers, (0, width - losers.shape[1]), value=pad)
    labels = torch.stack([w, lo], dim=1).reshape(-1, width)  # rows: w_1, l_1, w_2, l_2, ...
    mask = target_mask(labels, policy.eos_id)
    lp = seq_logprob(policy.logits(enc, labels, repeat=2), labels, mask, 1.0).reshape(-1, 2)
    margin = (lp[:, 0] - logp0_w) - (lp[:, 1] - logp0_l)
    loss = -torch.nn.functional.logsigmoid(beta * margin).mean()
    stats = {
        "margin": float(margin.detach().mean()),
        "pref_acc": float((margin.detach() > 0).float().mean()),
        # a falling winner log-ratio signals the known DPO failure of pushing both samples down
        "winner_logratio": float((lp[:, 0] - logp0_w).detach().mean()),
        "loser_logratio": float((lp[:, 1] - logp0_l).detach().mean()),
    }
    return loss, stats


def rloo_step(
    policy: Policy,
    anchor: Policy,
    sources: Sequence[str],
    labels: torch.Tensor,
    reward: np.ndarray,
    cfg: TrainConfig,
) -> tuple[torch.Tensor, dict]:
    """REINFORCE with a leave-one-out baseline and a KL anchor, on given samples.

    ``labels`` holds ``k`` consecutive samples per prompt and ``reward`` their rewards in
    within-prompt SD units, shape ``[n_prompts, k]``. The advantage of a sample is its
    reward minus the mean reward of the other ``k - 1`` samples for the same prompt
    (unbiased, no learned critic), clipped so that one garbled sample cannot dominate a
    step. Both the score function and the KL use the tempered distribution, because that
    is the distribution the samples were drawn from.

        loss = -mean(A * log pi_T(y)) + kl_coef * mean(sum_t KL(pi_T || pi0_T))
    """
    k = reward.shape[1]
    enc = policy.encode_prompts(sources)
    mask = target_mask(labels, policy.eos_id)
    r = torch.tensor(reward, dtype=torch.float32)
    baseline = (r.sum(dim=1, keepdim=True) - r) / (k - 1)
    adv = (r - baseline).clamp(-cfg.adv_clip, cfg.adv_clip).reshape(-1)
    logits = policy.logits(enc, labels, repeat=k)
    with torch.no_grad():
        logits0 = anchor.logits(enc, labels, repeat=k)
    lp = seq_logprob(logits, labels, mask, cfg.temperature)
    kl = seq_kl(logits, logits0, mask, cfg.temperature)
    pg = -(adv * lp).mean()
    loss = pg + cfg.kl_coef * kl.mean()
    stats = {
        "pg_loss": float(pg.detach()),
        "kl": float(kl.detach().mean()),
        "reward": float(r.mean()),
        "reward_sd_within": float(r.std(dim=1).mean()),
        "adv_abs": float(adv.abs().mean()),
        "clipped": float(((r - baseline).abs() > cfg.adv_clip).float().mean()),
        "tokens_per_seq": float(mask.sum(dim=1).float().mean()),
    }
    return loss, stats


def rloo_backward(
    policy: Policy,
    anchor: Policy,
    sources: Sequence[str],
    labels: torch.Tensor,
    reward: np.ndarray,
    cfg: TrainConfig,
    max_cost: int = MAX_COST,
) -> tuple[float, dict]:
    """:func:`rloo_step` on the whole batch, backpropagated in chunks of prompts (gradients accumulate).

    The advantage of a sample depends only on the rewards of its own prompt's samples, so
    the loss is a sum of independent per-prompt terms and chunking by prompt leaves the
    gradient unchanged.
    """
    k = reward.shape[1]
    n = len(sources)
    chunks = budget_chunks(policy.prompt_lengths(sources), max_cost)
    total, agg = 0.0, {}
    for idx in chunks:
        rows = [i * k + j for i in idx for j in range(k)]
        loss, stats = rloo_step(policy, anchor, [sources[i] for i in idx], labels[rows], reward[idx], cfg)
        (loss * len(idx) / n).backward()
        total += float(loss.detach()) * len(idx) / n
        for key, value in stats.items():
            agg[key] = agg.get(key, 0.0) + value * len(idx) / n
    agg["chunks"] = len(chunks)
    return total, agg


def sample_and_reward(
    policy: Policy, sources: Sequence[str], reward_fn: Reward, cfg: TrainConfig, seed: int
) -> tuple[torch.Tensor, np.ndarray, dict]:
    """Draw ``k`` samples per prompt from the current policy and score them (the on-policy data)."""
    k = cfg.samples_per_prompt
    gen = policy.generate(policy.encode_prompts(sources), num_samples=k, temperature=cfg.temperature, seed=seed)
    rep_sources = [s for s in sources for _ in range(k)]
    reward = reward_fn(rep_sources, gen.texts, gen.finished) / reward_fn.scale
    info = {"finished": float(np.mean(gen.finished)), "distinct": float(np.mean([len(set(gen.texts[i : i + k])) for i in range(0, len(gen.texts), k)])) / k}
    return gen.labels, reward.reshape(len(sources), k), info


def pool_labels(policy: Policy, data: OfflineData, prompt_idx: Sequence[int], sample_idx: Sequence[int]) -> torch.Tensor:
    """Stored token ids of chosen pool samples, padded."""
    return _pad([data.pool[p]["samples"][s]["ids"] for p, s in zip(prompt_idx, sample_idx, strict=True)], policy.pad_id)
