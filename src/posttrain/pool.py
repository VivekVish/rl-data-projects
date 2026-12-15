"""The offline feedback pool: samples from the starting policy, with everything needed to reuse them.

For each feedback prompt, ``k`` samples are drawn from ``pi0`` at the sampling
temperature. Offline methods (best-of-k cloning, DPO) train on this pool; it also gives
the reward scale, the gate floor and the "selection only" baseline (how much does picking
the best of n samples by the proxy reward move the held-out reward, with no training).
Token ids are stored, so methods train on exactly what was sampled rather than on a
re-tokenization of the normalized text.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from openeval.data import Example

from .policy import Policy, seq_logprob

__all__ = ["build_pool", "pool_matrix"]


@torch.no_grad()
def build_pool(
    pi0: Policy,
    prompts: Sequence[Example],
    *,
    seed: int,
    k: int = 4,
    temperature: float = 0.7,
    batch_prompts: int = 16,
) -> list[dict]:
    """``[{"id", "samples": [{"text", "ids", "finished", "logp0"} x k]}]`` in prompt order.

    ``logp0`` is the summed token log-probability under ``pi0`` at temperature 1 including
    EOS: the reference term of the DPO objective, computed through the same code path the
    trained policy is scored with.
    """
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i].source))
    out: list[dict | None] = [None] * len(prompts)
    for b, start in enumerate(range(0, len(order), batch_prompts)):
        idx = order[start : start + batch_prompts]
        enc = pi0.encode_prompts([prompts[i].source for i in idx])
        gen = pi0.generate(enc, num_samples=k, temperature=temperature, seed=seed * 1_000_003 + b)
        logp0 = seq_logprob(pi0.logits(enc, gen.labels, repeat=k), gen.labels, gen.mask, 1.0)
        for row, i in enumerate(idx):
            samples = []
            for j in range(k):
                r = row * k + j
                n = int(gen.mask[r].sum())
                samples.append(
                    {
                        "text": gen.texts[r],
                        "ids": gen.labels[r, :n].tolist(),
                        "finished": bool(gen.finished[r]),
                        "logp0": float(logp0[r]),
                    }
                )
            out[i] = {"id": prompts[i].id, "samples": samples}
    return out  # type: ignore[return-value]


def pool_matrix(pool: Sequence[dict], key: str):
    """``[n_prompts, k]`` numpy array of a per-sample field."""
    import numpy as np

    return np.array([[s[key] for s in p["samples"]] for p in pool], dtype=float)
