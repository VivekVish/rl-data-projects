"""Rewards: a learned reward model behind the task's format gate.

The gate is part of the reward on purpose. The human ratings that the reward models are
fitted to put transcript excerpts above human-written summaries, so an ungated reward
model has its optimum at long, copied output. The instruction given to the policy states
a word budget and a no-copy rule; an output that breaks them (or is cut off at the token
cap, or is empty) is not scored by the reward model at all and receives a fixed floor:
the 5th percentile of that reward model's scores on the starting policy's samples, set
before any training. The ungated reward is kept as a pre-registered ablation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from openeval.graders.reward_model import RewardModel
from openeval.task import spec_check

__all__ = ["Reward", "shape_reward", "within_prompt_sd"]


def within_prompt_sd(values: np.ndarray) -> float:
    """Pooled standard deviation within rows of a ``[n_prompts, k]`` matrix (the unit ``s0``).

    One unit is roughly the spread of quality among samples for the same prompt, so an
    ideal best-of-4 selection gains about 1.03 units.
    """
    v = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(v.var(axis=1, ddof=1))))


@dataclass
class Reward:
    """``overall`` score of a reward model, optionally length-neutral and gated by the task's format rules.

    ``len_coef`` makes the reward indifferent to length: the score is reduced by
    ``len_coef * (log(1 + words) - len_ref)``, where ``len_coef`` is the slope of this
    reward model's score on log length among samples of the starting policy for the same
    prompt. A policy trained on it cannot gain by saying more, only by saying better things
    per word. This is the reward-design arm of the comparison.
    """

    rm: RewardModel
    name: str
    floor: float = 0.0
    scale: float = 1.0
    gated: bool = True
    len_coef: float = 0.0
    len_ref: float = 0.0

    def raw(self, sources: Sequence[str], outputs: Sequence[str]) -> np.ndarray:
        return self.rm.score(sources, outputs)["overall"]

    def shape(self, raw: np.ndarray, sources: Sequence[str], outputs: Sequence[str], finished: Sequence[bool]) -> np.ndarray:
        """Apply the length adjustment and the gate to raw reward-model scores."""
        checks = [spec_check(s, o, f) for s, o, f in zip(sources, outputs, finished, strict=True)]
        return shape_reward(
            np.asarray(raw, dtype=float),
            np.array([c["len_words"] for c in checks], dtype=float),
            np.array([c["spec_ok"] for c in checks], dtype=bool),
            floor=self.floor,
            gated=self.gated,
            len_coef=self.len_coef,
            len_ref=self.len_ref,
        )

    def __call__(self, sources: Sequence[str], outputs: Sequence[str], finished: Sequence[bool]) -> np.ndarray:
        """Reward in raw reward-model units (divide by ``scale`` for within-prompt SD units)."""
        return self.shape(self.raw(sources, outputs), sources, outputs, finished)

    def spec(self) -> dict:
        return {
            "rm": self.rm.digest,
            "floor": self.floor,
            "scale": self.scale,
            "gated": self.gated,
            "len_coef": self.len_coef,
            "len_ref": self.len_ref,
        }


def shape_reward(
    raw: np.ndarray,
    len_words: np.ndarray,
    spec_ok: np.ndarray,
    *,
    floor: float,
    gated: bool = True,
    len_coef: float = 0.0,
    len_ref: float = 0.0,
) -> np.ndarray:
    """The one place where a raw score becomes a reward: length adjustment first, then the gate.

    Used both for fresh samples (through :class:`Reward`) and for the stored pool, so the
    offline and the on-policy methods are trained on the same function.
    """
    out = np.asarray(raw, dtype=float) - len_coef * (np.log1p(np.asarray(len_words, dtype=float)) - len_ref)
    return np.where(np.asarray(spec_ok, dtype=bool), out, floor) if gated else out
