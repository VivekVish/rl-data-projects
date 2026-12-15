"""Train one policy on feedback and evaluate it: the entrypoint every run of the comparison uses.

``run(config, run)`` is what ``runlab.sweep`` calls. One config is one arm and one seed::

    method          sft_more | bc_filtered | bc_random | dpo | dpo_random | rloo | rloo_offline
    seed            pool samples, batch order and on-policy sampling all derive from it
    proxy           reward model trained against (rm_A); the other one is held out
    reward_design   gated (main) | ungated (ablation) | neutral (length-neutral arm)
    eval_test       false for pilot runs: validation only, the test set is not touched
    lr, kl_coef, dpo_beta, steps, ...   see posttrain.methods.TrainConfig

Budget parity is enforced here, not by convention: every method takes ``steps`` optimizer
steps on ``seqs_per_step`` sequences with the same optimizer, warmup and clipping, and
every feedback method consumes ``n_prompts * samples_per_prompt`` reward queries (the
offline ones as a stored pool, RLOO as fresh samples, one pass over the same prompts).
The run records how many it actually used.
"""

from __future__ import annotations

import time
from dataclasses import asdict, fields

import numpy as np
import torch

from openeval import hf
from openeval.data import feedback_prompts, samsum_eval_set, samsum_val_set
from openeval.graders.reward_model import load_registered

from .evaluate import EvalContext, evaluate, summarize_rows
from .methods import (
    METHODS,
    OfflineData,
    TrainConfig,
    _pad,
    ce_backward,
    dpo_backward,
    make_batches,
    pool_labels,
    random_pairs,
    rloo_backward,
    sample_and_reward,
    select_pairs,
)
from .policy import Policy
from .prepare import DESIGNS, load_pool, load_prep, pool_reward
from .reward import Reward
from .sft import encode_references, load_pi0

__all__ = ["run", "build_context", "make_reward", "guardrail_graders", "RM_NAMES"]

RM_NAMES = ("rm_A", "rm_B")


def make_reward(name: str, prep: dict, design: str = "gated", rm=None) -> Reward:
    """The training reward for a design, with that design's own unit."""
    if design not in DESIGNS:
        raise ValueError(f"unknown reward design {design!r}")
    cal = prep["rm"][name]
    return Reward(
        rm=rm or load_registered(name),
        name=name,
        floor=cal["floor"],
        scale=cal["scale"][design],
        gated=design != "ungated",
        len_coef=cal["len_coef"] if design == "neutral" else 0.0,
        len_ref=prep["len_ref"],
    )


def guardrail_graders() -> list:
    """Graders that do not descend from the ratings the reward models were fitted to."""
    from openeval.graders.lexical import HeuristicGrader, RougeGrader
    from openeval.graders.nli import NLIFaithfulnessGrader

    return [RougeGrader(), HeuristicGrader(), NLIFaithfulnessGrader()]


def build_context(anchor: Policy, prep: dict, proxy: str, *, temperature: float = 0.7, graders=None) -> EvalContext:
    """Evaluation always uses the gated reward of both models in the main design's unit, whatever was trained on."""
    rewards = {name: make_reward(name, prep, "gated") for name in RM_NAMES}
    return EvalContext(
        anchor=anchor,
        rewards=rewards,
        proxy=proxy,
        graders=guardrail_graders() if graders is None else graders,
        temperature=temperature,
    )


def _lr_at(step: int, cfg: TrainConfig) -> float:
    return cfg.lr * min(1.0, (step + 1) / max(1, cfg.warmup_steps))


def run(config: dict, run) -> None:
    known = {f.name for f in fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in config.items() if k in known})
    if cfg.method not in METHODS:
        raise ValueError(f"unknown method {cfg.method!r}")
    proxy = config.get("proxy", "rm_A")
    design = config.get("reward_design", "gated")
    probe_every = int(config.get("probe_every", 16))
    n_probe = int(config.get("n_probe", 64))
    hf.set_threads()
    hf.seed_everything(cfg.seed)

    prep = load_prep()
    policy = load_pi0()
    anchor = policy.frozen_copy()
    ctx = build_context(anchor, prep, proxy, temperature=cfg.temperature)
    reward = make_reward(proxy, prep, design, rm=ctx.rewards[proxy].rm)
    # n_prompts / n_val / n_test exist for smoke tests only; the comparison uses the full fixed splits.
    prompts = feedback_prompts(int(config.get("n_prompts", 512)))
    pool = load_pool(cfg.seed)
    if [p["id"] for p in pool] != [p.id for p in prompts]:
        raise RuntimeError(f"pool for seed {cfg.seed} does not match the feedback prompts")
    data = OfflineData(prompts=prompts, pool=pool, reward=pool_reward(pool, proxy, prep, design))
    val, test = samsum_val_set(int(config.get("n_val", 200))), samsum_eval_set(int(config.get("n_test", 300)))
    probe_items = val[:n_probe]

    # Feedback training keeps dropout off: with it the policy differs from pi0 at step 0
    # and the KL and DPO log-ratios are noise. Supervised arms follow the same rule so the
    # arms differ only in their training signal.
    policy.model.eval()
    for p in policy.model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(policy.model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), weight_decay=0.0)
    k = cfg.samples_per_prompt
    sources = [p.source for p in prompts]
    rng = np.random.default_rng(cfg.seed)
    used = {"reward_queries": 0, "human_references": 0, "sequences": 0}

    # ------------------------------------------------------------------ what each method trains on
    if cfg.method == "sft_more":
        ref_prompts, ref_ids = encode_references(policy, prompts)
        batches = make_batches([len(e.source) for e in ref_prompts], cfg.seqs_per_step, cfg.steps, cfg.seed)
        used["human_references"] = len(ref_prompts)
    elif cfg.method in ("bc_filtered", "bc_random"):
        if cfg.method == "bc_filtered":
            choice = np.argmax(data.reward, axis=1)
            # a prompt whose four samples all tie (for example all gated) carries no preference
            keep = [i for i in range(len(prompts)) if np.ptp(data.reward[i]) > 0]
        else:
            choice = rng.integers(0, k, size=len(prompts))
            keep = list(range(len(prompts)))
        batches = [[keep[j] for j in b] for b in make_batches([len(sources[i]) for i in keep], cfg.seqs_per_step, cfg.steps, cfg.seed)]
        used["reward_queries"] = len(prompts) * k if cfg.method == "bc_filtered" else 0
        run.summary(n_train_targets=len(keep))
    elif cfg.method in ("dpo", "dpo_random"):
        # dpo_random is the control: the same objective on pairs in random order, with no information from the reward
        pairs = select_pairs(data.reward, data.texts(), cfg.min_gap) if cfg.method == "dpo" else random_pairs(data.texts(), rng)
        if not pairs:
            raise RuntimeError("no preference pairs survive the gap threshold")
        batches = [[pairs[j] for j in b] for b in make_batches([len(sources[p[0]]) for p in pairs], cfg.seqs_per_step // 2, cfg.steps, cfg.seed)]
        used["reward_queries"] = len(prompts) * k if cfg.method == "dpo" else 0
        run.summary(n_train_targets=len(pairs))
    else:  # rloo, rloo_offline: one pass over the feedback prompts, k samples each
        per_step = cfg.seqs_per_step // k
        batches = make_batches([len(s) for s in sources], per_step, cfg.steps, cfg.seed)
        used["reward_queries"] = cfg.steps * per_step * k

    def probe(step: int) -> None:
        rows = evaluate(policy, ctx, probe_items, seed=cfg.seed, sample=False, guardrails=False)
        s = summarize_rows(rows)
        run.log(step, probe_r_proxy=s["r_proxy"], probe_r_heldout=s["r_heldout"], probe_len_words=s["len_words"],
                probe_spec_ok=s["spec_ok"], probe_logratio=s["logratio"])

    # ------------------------------------------------------------------ training loop
    t0 = time.perf_counter()
    if probe_every:
        probe(0)
    for step, batch in enumerate(batches):
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, cfg)
        opt.zero_grad(set_to_none=True)
        # Each branch leaves the gradient of its loss in .grad (long batches are backpropagated in chunks).
        if cfg.method == "sft_more":
            labels = _pad([ref_ids[i] for i in batch], policy.pad_id)
            loss, stats = ce_backward(policy, [ref_prompts[i].source for i in batch], labels)
            n_seq = len(batch)
        elif cfg.method in ("bc_filtered", "bc_random"):
            labels = pool_labels(policy, data, batch, [int(choice[i]) for i in batch])
            loss, stats = ce_backward(policy, [sources[i] for i in batch], labels)
            n_seq = len(batch)
        elif cfg.method in ("dpo", "dpo_random"):
            p_idx, w_idx, l_idx = zip(*batch, strict=True)
            winners, losers = pool_labels(policy, data, p_idx, w_idx), pool_labels(policy, data, p_idx, l_idx)
            lp0_w = torch.tensor([pool[p]["samples"][s]["logp0"] for p, s in zip(p_idx, w_idx, strict=True)])
            lp0_l = torch.tensor([pool[p]["samples"][s]["logp0"] for p, s in zip(p_idx, l_idx, strict=True)])
            loss, stats = dpo_backward(policy, [sources[p] for p in p_idx], winners, losers, lp0_w, lp0_l, cfg.dpo_beta)
            n_seq = 2 * len(batch)
        elif cfg.method == "rloo":
            srcs = [sources[i] for i in batch]
            labels, r, info = sample_and_reward(policy, srcs, reward, cfg, seed=cfg.seed * 1_000_003 + step)
            loss, stats = rloo_backward(policy, anchor, srcs, labels, r, cfg)
            stats.update(info)
            n_seq = labels.shape[0]
        else:  # rloo_offline: the same objective on the stored samples of pi0
            srcs = [sources[i] for i in batch]
            labels = pool_labels(policy, data, [i for i in batch for _ in range(k)], [j for _ in batch for j in range(k)])
            loss, stats = rloo_backward(policy, anchor, srcs, labels, data.reward[batch], cfg)
            n_seq = labels.shape[0]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.model.parameters(), cfg.grad_clip))
        opt.step()
        used["sequences"] += n_seq
        if not np.isfinite(loss):
            raise FloatingPointError(f"loss is not finite at step {step}")
        run.log(step + 1, loss=loss, grad_norm=grad_norm, lr=_lr_at(step, cfg), n_seq=n_seq,
                seconds=time.perf_counter() - t0, **stats)
        if probe_every and (step + 1) % probe_every == 0 and step + 1 < len(batches):
            probe(step + 1)
    train_seconds = time.perf_counter() - t0

    # ------------------------------------------------------------------ evaluation
    t1 = time.perf_counter()
    # Pilot runs choose a configuration: they score the whole validation set with the guardrail
    # graders and must not look at the test set. Every other run reports on the test set and needs
    # validation only for the last point of its learning curve (the probe subset).
    pilot = not config.get("eval_test", True)
    val_rows = evaluate(policy, ctx, val if pilot else probe_items, seed=cfg.seed, sample=False, guardrails=pilot)
    run.log_samples(val_rows, table="val")
    test_rows = [] if pilot else evaluate(policy, ctx, test, seed=cfg.seed, sample=True)
    if test_rows:
        run.log_samples(test_rows)
    if probe_every:
        s = summarize_rows(val_rows[:n_probe])
        run.log(len(batches), probe_r_proxy=s["r_proxy"], probe_r_heldout=s["r_heldout"], probe_len_words=s["len_words"],
                probe_spec_ok=s["spec_ok"], probe_logratio=s["logratio"])
    run.summary(
        **summarize_rows(test_rows, "test_"),
        **summarize_rows(val_rows, "val_"),
        train_seconds=train_seconds,
        eval_seconds=time.perf_counter() - t1,
        steps=len(batches),
        used_reward_queries=used["reward_queries"],
        used_human_references=used["human_references"],
        used_sequences=used["sequences"],
        proxy=proxy,
        reward_design=design,
        train_config=asdict(cfg),
        reward_spec=reward.spec(),
    )
    if config.get("save_model"):
        policy.save(run.artifact_path("model"))
