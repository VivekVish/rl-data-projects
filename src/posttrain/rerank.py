"""Best-of-n reranking at inference: the way to spend reward-model judgments without training.

For each test chat the starting policy draws ``n`` samples at the training temperature and
the reward model the comparison trains against picks its favorite. No parameter changes.
It costs ``n`` generations and ``n`` reward queries per request for as long as the system
runs, which is why it is a control and not a candidate; a trained policy is worth its
training only if it is at least this good at one generation per request.

Rows have the same fields as ``posttrain.evaluate`` for the chosen output. The ``s_``
fields describe the first of the ``n`` samples (one draw with no selection), and the
``mean_`` fields the average over all ``n``: the two like-for-like baselines.
"""

from __future__ import annotations

import time

import numpy as np

from openeval import hf
from openeval.data import samsum_eval_set
from openeval.graders.base import Item, score_all

from .evaluate import describe_outputs, summarize_rows
from .pool import build_pool
from .prepare import load_prep
from .sft import load_pi0
from .train import build_context

__all__ = ["run"]


def run(config: dict, run) -> None:
    n = int(config.get("n", 4))
    seed = int(config["seed"])
    proxy = config.get("proxy", "rm_A")
    temperature = float(config.get("temperature", 0.7))
    hf.set_threads()
    hf.seed_everything(seed)
    prep = load_prep()
    pi0 = load_pi0()
    ctx = build_context(pi0.frozen_copy(), prep, proxy, temperature=temperature)
    test = samsum_eval_set(int(config.get("n_test", 300)))

    t0 = time.perf_counter()
    # offset keeps these draws distinct from the feedback pools, which use the bare seed
    pool = build_pool(pi0, test, seed=50_000 + seed, k=n, temperature=temperature)
    sources = [e.source for e in test for _ in range(n)]
    texts = [s["text"] for p in pool for s in p["samples"]]
    finished = [s["finished"] for p in pool for s in p["samples"]]
    described = describe_outputs(ctx, sources, texts, finished)
    reward = np.array([d["r_proxy"] for d in described], dtype=float).reshape(len(test), n)
    pick = np.argmax(reward, axis=1)  # ties go to the earlier sample

    rows = []
    for i, e in enumerate(test):
        cand = described[i * n : (i + 1) * n]
        row = {"item_id": e.id, "source": e.source, "reference": e.reference, **cand[int(pick[i])], "picked": int(pick[i])}
        row.update({f"s_{k}": v for k, v in cand[0].items()})
        for key in ("r_proxy", "r_heldout", "len_words", "spec_ok"):
            row[f"mean_{key}"] = float(np.mean([c[key] for c in cand]))
        rows.append(row)
    items = [Item(source=e.source, output=row["output"], reference=e.reference, item_id=e.id) for e, row in zip(test, rows, strict=True)]
    for row, scores in zip(rows, score_all(list(ctx.graders), items), strict=True):
        scores.pop("len_words", None)
        row.update(scores)
    run.log_samples(rows)
    run.summary(
        **summarize_rows(rows, "test_"),
        n=n,
        proxy=proxy,
        used_reward_queries_per_request=n,
        used_generations_per_request=n,
        eval_seconds=time.perf_counter() - t0,
    )
