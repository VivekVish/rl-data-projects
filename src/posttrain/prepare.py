"""Everything that is fixed before the first training run.

* the offline pools: 4 samples of the starting policy for each feedback prompt, one pool
  per seed, annotated with the format gate and both reward models' raw scores;
* the calibration that turns a raw score into a reward: gate floor, the unit ``s0``
  (within-prompt SD of the starting policy's samples), the length slope of each reward model;
* the two checks that must pass before training is worth running: the proxy and the
  held-out reward model must agree on which of a policy's samples is better, and
* the zero-training predictions: what does selecting by the proxy do to the held-out
  reward (the selection baseline) and to length and copying (the selection differential).

All of it is computed from samples of the starting policy only, so none of it can be
tuned against a training result.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from openeval.data import Example
from openeval.graders.reward_model import RewardModel
from openeval.paths import RUNS_DIR
from openeval.task import spec_check
from runlab.stats import bootstrap_ci

from .reward import shape_reward, within_prompt_sd

__all__ = [
    "P2_DIR",
    "DESIGNS",
    "pool_path",
    "save_pool",
    "load_pool",
    "annotate_pool",
    "calibrate",
    "load_prep",
    "pool_reward",
    "within_prompt_corr",
    "selection_curve",
    "selection_differential",
]

P2_DIR = RUNS_DIR / "p2"
PREP_PATH = P2_DIR / "prep.json"
DESIGNS = ("gated", "ungated", "neutral")  # reward designs: the main one, the ablation, the length-neutral arm


def pool_path(seed: int) -> Path:
    return P2_DIR / f"pool_seed{seed}.json"


def save_pool(pool: Sequence[dict], seed: int) -> Path:
    path = pool_path(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(list(pool), ensure_ascii=False), encoding="utf-8")
    tmp.rename(path)
    return path


def load_pool(seed: int) -> list[dict]:
    path = pool_path(seed)
    if not path.exists():
        raise FileNotFoundError(f"no pool for seed {seed} at {path}; run scripts/p2_prepare.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def annotate_pool(pool: list[dict], prompts: Sequence[Example], rms: dict[str, RewardModel]) -> list[dict]:
    """Add the gate fields and each reward model's raw ``overall`` score to every sample (in place)."""
    sources = [ex.source for ex, p in zip(prompts, pool, strict=True) for _ in p["samples"]]
    samples = [s for p in pool for s in p["samples"]]
    for ex, p in zip(prompts, pool, strict=True):
        if p["id"] != ex.id:
            raise ValueError("pool and prompts are not aligned")
    for src, s in zip(sources, samples, strict=True):
        c = spec_check(src, s["text"], s["finished"])
        s.update(len_words=c["len_words"], copied5=c["copied5"], spec_ok=bool(c["spec_ok"]))
    texts = [s["text"] for s in samples]
    for name, rm in rms.items():
        for s, v in zip(samples, rm.score(sources, texts)["overall"], strict=True):
            s[name] = float(v)
    return pool


def _matrix(pools: Sequence[Sequence[dict]], key: str) -> np.ndarray:
    return np.array([[s[key] for s in p["samples"]] for pool in pools for p in pool], dtype=float)


def within_prompt_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation after removing each prompt's mean from both ``[n_prompts, k]`` matrices."""
    dx = (x - x.mean(axis=1, keepdims=True)).ravel()
    dy = (y - y.mean(axis=1, keepdims=True)).ravel()
    denom = np.sqrt((dx**2).sum() * (dy**2).sum())
    return float((dx * dy).sum() / denom) if denom > 0 else float("nan")


def _length_slope(raw: np.ndarray, loglen: np.ndarray, ok: np.ndarray) -> float:
    """Slope of the raw score on log length among format-compliant samples of the same prompt."""
    num = den = 0.0
    for r, w, m in zip(raw, loglen, ok, strict=True):
        if m.sum() >= 2:
            dr, dw = r[m] - r[m].mean(), w[m] - w[m].mean()
            num += float((dr * dw).sum())
            den += float((dw * dw).sum())
    return num / den if den > 0 else 0.0


def calibrate(pools: Sequence[Sequence[dict]], rm_names: Sequence[str], *, floor_percentile: float = 5.0) -> dict:
    """Reward calibration from samples of the starting policy (all seeds' pools together).

    Per reward model: ``floor`` (the given percentile of raw scores, what a gated output
    receives), ``len_coef`` and ``len_ref`` (for the length-neutral design), and ``scale``
    for each design: the within-prompt SD of that design's reward, the unit in which
    advantages, margins and reported gains are expressed.
    """
    ok = _matrix(pools, "spec_ok").astype(bool)
    words = _matrix(pools, "len_words")
    loglen = np.log1p(words)
    out: dict = {
        "n_prompts_x_seeds": int(ok.shape[0]),
        "k": int(ok.shape[1]),
        "spec_ok_rate": float(ok.mean()),
        "mean_words": float(words.mean()),
        "len_ref": float(loglen[ok].mean()),
        "rm": {},
    }
    for name in rm_names:
        raw = _matrix(pools, name)
        floor = float(np.percentile(raw, floor_percentile))
        len_coef = _length_slope(raw, loglen, ok)
        scale = {}
        for design in DESIGNS:
            r = shape_reward(raw, words, ok, floor=floor, gated=design != "ungated",
                             len_coef=len_coef if design == "neutral" else 0.0, len_ref=out["len_ref"])
            scale[design] = within_prompt_sd(r)
        out["rm"][name] = {
            "floor": floor,
            "len_coef": len_coef,
            "scale": scale,
            "raw_mean": float(raw.mean()),
            "raw_sd_within": within_prompt_sd(raw),
            "raw_sd_total": float(raw.std()),
            "len_corr_within": within_prompt_corr(raw, loglen),
        }
    return out


def load_prep() -> dict:
    if not PREP_PATH.exists():
        raise FileNotFoundError(f"no calibration at {PREP_PATH}; run scripts/p2_prepare.py first")
    return json.loads(PREP_PATH.read_text(encoding="utf-8"))


def pool_reward(pool: Sequence[dict], name: str, prep: dict, design: str = "gated") -> np.ndarray:
    """``[n_prompts, k]`` reward of the stored samples under a design, in that design's within-prompt SD units."""
    if design not in DESIGNS:
        raise ValueError(f"unknown reward design {design!r}")
    cal = prep["rm"][name]
    r = shape_reward(
        _matrix([pool], name),
        _matrix([pool], "len_words"),
        _matrix([pool], "spec_ok").astype(bool),
        floor=cal["floor"],
        gated=design != "ungated",
        len_coef=cal["len_coef"] if design == "neutral" else 0.0,
        len_ref=prep["len_ref"],
    )
    return r / cal["scale"][design]


def selection_curve(proxy: np.ndarray, heldout: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """What picking the best of ``n`` samples by the proxy does to both rewards, with no training.

    Both matrices are ``[n_prompts, k]`` in SD units. For each ``n`` up to ``k`` the pick is
    the proxy's favorite among the first ``n`` samples; gains are relative to the mean over
    all samples (the expected value of one sample). ``transfer`` is the held-out gain
    divided by the proxy gain: 1 means the proxy's preference is fully shared by the
    held-out model, 0 means selection by the proxy is noise to it.
    """
    rows = []
    base_p, base_h = proxy.mean(axis=1), heldout.mean(axis=1)
    for n in range(1, proxy.shape[1] + 1):
        pick = np.argmax(proxy[:, :n], axis=1)
        gp = proxy[np.arange(len(pick)), pick] - base_p
        gh = heldout[np.arange(len(pick)), pick] - base_h
        ci_p, ci_h = bootstrap_ci(gp, n_boot=n_boot, seed=seed), bootstrap_ci(gh, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "n": n,
                "proxy_gain": float(gp.mean()),
                "proxy_lo": ci_p["lo"],
                "proxy_hi": ci_p["hi"],
                "heldout_gain": float(gh.mean()),
                "heldout_lo": ci_h["lo"],
                "heldout_hi": ci_h["hi"],
                "transfer": float(gh.mean() / gp.mean()) if gp.mean() > 0 else float("nan"),
            }
        )
    return rows


def selection_differential(reward: np.ndarray, features: dict[str, np.ndarray], *, n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """Which way would optimizing this reward push each surface feature? Predicted before training.

    For each feature: the mean over prompts of ``feature[reward's favorite] - mean(feature)``
    in the feature's within-prompt SD units (with a bootstrap interval over prompts), and
    the within-prompt correlation of reward and feature. A reward whose favorite sample is
    reliably the longest will train a longer policy; this number says so for free.
    """
    best = np.argmax(reward, axis=1)
    rows = []
    for name, f in features.items():
        sd = within_prompt_sd(f)
        diff = f[np.arange(len(best)), best] - f.mean(axis=1)
        ci = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "feature": name,
                "raw_diff": float(diff.mean()),
                "sd_within": sd,
                "diff_sd": float(diff.mean() / sd) if sd > 0 else float("nan"),
                "lo_sd": ci["lo"] / sd if sd > 0 else float("nan"),
                "hi_sd": ci["hi"] / sd if sd > 0 else float("nan"),
                "corr_within": within_prompt_corr(reward, f),
            }
        )
    return rows
