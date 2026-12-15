"""One evaluation routine for every policy in the comparison, including the starting policy.

Per test item it records the greedy output (what a user would get), one sample at the
training temperature (what the RL objective actually optimizes), and for both:

* the format gate (word count, copied share, finished) and whether the output passes it;
* both reward models, raw and as the reward they define (gated, in within-prompt SD
  units of the starting policy's samples): ``r_A`` and ``r_B``, with ``r_proxy`` and
  ``r_heldout`` naming which of them this run was trained against;
* guardrails that do not descend from the human ratings the reward models were fitted
  to: NLI faithfulness, ROUGE-L against the reference, repetition and copy rates;
* the distance moved from the starting policy: exact token-level KL along the sample.

Rows carry ``item_id`` so any two runs can be compared item by item.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from openeval.data import Example
from openeval.graders.base import Grader, Item, score_all
from openeval.task import spec_check

from .policy import Policy, seq_kl, seq_logprob
from .reward import Reward

__all__ = ["EvalContext", "evaluate", "summarize_rows", "describe_outputs"]


@dataclass
class EvalContext:
    anchor: Policy  # the frozen starting policy
    rewards: dict[str, Reward]  # reward model name -> its gated reward, with floor and scale
    proxy: str  # name of the reward model this run trains against
    graders: Sequence[Grader] = field(default_factory=tuple)  # guardrail graders (ROUGE, heuristics, NLI)
    temperature: float = 0.7
    batch_size: int = 32


def describe_outputs(
    ctx: EvalContext, sources: Sequence[str], outputs: Sequence[str], finished: Sequence[bool], prefix: str = ""
) -> list[dict]:
    """Format-gate fields and both rewards for a list of outputs."""
    rows = []
    for s, o, f in zip(sources, outputs, finished, strict=True):
        c = spec_check(s, o, f)
        rows.append(
            {
                f"{prefix}output": o,
                f"{prefix}finished": int(bool(f)),
                f"{prefix}len_words": c["len_words"],
                f"{prefix}copied5": c["copied5"],
                f"{prefix}spec_ok": int(c["spec_ok"]),
                f"{prefix}too_long": int(c["too_long"]),
                f"{prefix}copied": int(c["copied"]),
            }
        )
    for name, reward in ctx.rewards.items():
        scores = reward.rm.score(sources, outputs)
        ok = np.array([r[f"{prefix}spec_ok"] for r in rows], dtype=bool)
        gated = np.where(ok, scores["overall"], reward.floor) / reward.scale
        short = name.removeprefix("rm_")
        for i, row in enumerate(rows):
            row[f"{prefix}{name}"] = float(scores["overall"][i])
            for head in ("consistency", "relevance", "form"):
                row[f"{prefix}{name}_{head}"] = float(scores[head][i])
            row[f"{prefix}r_{short}"] = float(gated[i])
    proxy_short = ctx.proxy.removeprefix("rm_")
    for row in rows:
        for name in ctx.rewards:
            short = name.removeprefix("rm_")
            role = "r_proxy" if short == proxy_short else "r_heldout"
            row[f"{prefix}{role}"] = row[f"{prefix}r_{short}"]
    return rows


@torch.no_grad()
def evaluate(
    policy: Policy,
    ctx: EvalContext,
    examples: Sequence[Example],
    *,
    seed: int = 0,
    sample: bool = True,
    guardrails: bool = True,
) -> list[dict]:
    """Per-item rows for ``examples`` (greedy output, and one sample when ``sample``)."""
    was_training = policy.model.training
    policy.model.eval()
    n = len(examples)
    order = sorted(range(n), key=lambda i: len(examples[i].source))
    greedy: list[dict | None] = [None] * n
    sampled: list[dict | None] = [None] * n
    for b, start in enumerate(range(0, n, ctx.batch_size)):
        idx = order[start : start + ctx.batch_size]
        enc = policy.encode_prompts([examples[i].source for i in idx])
        g = policy.generate(enc)
        lp = seq_logprob(policy.logits(enc, g.labels), g.labels, g.mask, 1.0)
        lp0 = seq_logprob(ctx.anchor.logits(enc, g.labels), g.labels, g.mask, 1.0)
        for row, i in enumerate(idx):
            greedy[i] = {
                "text": g.texts[row],
                "finished": bool(g.finished[row]),
                "logp": float(lp[row]),
                "logp0": float(lp0[row]),
                "n_tokens": int(g.mask[row].sum()),
            }
        if sample:
            s = policy.generate(enc, num_samples=1, temperature=ctx.temperature, seed=seed * 100_003 + b)
            kl = seq_kl(policy.logits(enc, s.labels), ctx.anchor.logits(enc, s.labels), s.mask, ctx.temperature)
            for row, i in enumerate(idx):
                sampled[i] = {"text": s.texts[row], "finished": bool(s.finished[row]), "kl": float(kl[row])}

    sources = [e.source for e in examples]
    rows = [{"item_id": e.id, "source": e.source, "reference": e.reference} for e in examples]
    described = describe_outputs(ctx, sources, [g["text"] for g in greedy], [g["finished"] for g in greedy])
    for row, d, g in zip(rows, described, greedy, strict=True):
        row.update(d)
        row.update(logp=g["logp"], logp0=g["logp0"], n_tokens=g["n_tokens"], logratio=g["logp"] - g["logp0"])
    if guardrails and ctx.graders:
        items = [Item(source=e.source, output=row["output"], reference=e.reference, item_id=e.id) for e, row in zip(examples, rows, strict=True)]
        for row, scores in zip(rows, score_all(list(ctx.graders), items), strict=True):
            scores.pop("len_words", None)  # same measurement as the gate's, already stored
            row.update(scores)
    if sample:
        described = describe_outputs(ctx, sources, [s["text"] for s in sampled], [s["finished"] for s in sampled], prefix="s_")
        for row, d, s in zip(rows, described, sampled, strict=True):
            row.update(d)
            row["kl_pi0"] = s["kl"]
    policy.model.train(was_training)
    return rows


def summarize_rows(rows: Sequence[dict], prefix: str = "") -> dict:
    """Mean of every numeric field (the run summary); text fields are skipped."""
    out: dict[str, float] = {}
    if not rows:
        return out
    for key in rows[0]:
        vals = [r.get(key) for r in rows]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            arr = np.array(vals, dtype=float)
            if np.isfinite(arr).any():
                out[f"{prefix}{key}"] = float(np.nanmean(arr))
    out[f"{prefix}n"] = len(rows)
    return out
