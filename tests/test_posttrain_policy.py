"""Log-probability bookkeeping of the policy, on a tiny random T5 (fast, offline)."""

import numpy as np
import pytest
import torch

from openeval import hf
from posttrain.methods import (
    TrainConfig,
    budget_chunks,
    ce_backward,
    ce_step,
    dpo_backward,
    dpo_step,
    make_batches,
    random_pairs,
    rloo_backward,
    rloo_step,
    select_pairs,
)
from posttrain.policy import Policy, seq_kl, seq_logprob, target_mask

VOCAB = 64  # tiny vocabulary so that sampled sequences sometimes end with EOS (id 1)


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(hf.MODELS["policy_small"])


def tiny_policy(tok, seed=0, max_new_tokens=12):
    from transformers import T5Config, T5ForConditionalGeneration

    torch.manual_seed(seed)
    cfg = T5Config(
        vocab_size=VOCAB, d_model=32, d_kv=8, d_ff=64, num_layers=1, num_decoder_layers=1, num_heads=2,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1, dropout_rate=0.1,
    )
    return Policy(T5ForConditionalGeneration(cfg).eval(), tok, max_new_tokens=max_new_tokens, bf16=False)


def tiny_enc(n=6, length=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, VOCAB, (n, length), generator=g)
    mask = torch.ones_like(ids)
    ids[0, 6:] = 0  # one padded prompt
    mask[0, 6:] = 0
    return {"input_ids": ids, "attention_mask": mask}


def test_target_mask_includes_eos_and_excludes_everything_after():
    labels = torch.tensor([[5, 6, 1, 0, 0], [7, 8, 9, 10, 11], [1, 0, 0, 0, 0], [5, 0, 6, 1, 0]])
    mask = target_mask(labels, eos_id=1)
    assert mask.tolist() == [
        [True, True, True, False, False],  # EOS counts, pads after it do not
        [True, True, True, True, True],  # no EOS (hit the cap): all positions count
        [True, False, False, False, False],  # empty output: only the EOS decision counts
        [True, True, True, True, False],  # a pad id before EOS is an ordinary token
    ]


def test_generate_strips_start_token_and_flags_unfinished(tok):
    pol = tiny_policy(tok)
    enc = tiny_enc(n=8)
    raw = pol.model.generate(**enc, do_sample=True, top_k=0, temperature=1.0, max_new_tokens=12, num_return_sequences=4)
    assert (raw[:, 0] == 0).all()  # generate() puts the decoder start token first
    gen = pol.generate(enc, num_samples=4, temperature=1.0, seed=0)
    assert gen.labels.shape[0] == 32 and gen.labels.shape[1] <= 12
    assert any(gen.finished) and not all(gen.finished)  # the fixture is built to give both cases
    for row, fin, mask in zip(gen.labels, gen.finished, gen.mask, strict=True):
        n = int(mask.sum())
        assert (row[n:] == 0).all()
        assert (row[n - 1] == 1) == fin
        if not fin:
            assert n == gen.labels.shape[1] and (row != 1).all()
    with pytest.raises(ValueError):
        pol.generate(enc, num_samples=2)


def test_generation_is_seeded(tok):
    pol = tiny_policy(tok)
    enc = tiny_enc()
    a = pol.generate(enc, num_samples=3, temperature=0.7, seed=5).labels
    b = pol.generate(enc, num_samples=3, temperature=0.7, seed=5).labels
    c = pol.generate(enc, num_samples=3, temperature=0.7, seed=6).labels
    assert torch.equal(a, b) and not torch.equal(a, c)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_teacher_forced_logprob_matches_generation_scores(tok, temperature):
    pol = tiny_policy(tok)
    enc = tiny_enc(n=5)
    torch.manual_seed(3)
    out = pol.model.generate(
        **enc, do_sample=True, top_k=0, top_p=1.0, temperature=temperature, max_new_tokens=12,
        num_return_sequences=3, output_scores=True, return_dict_in_generate=True,
    )
    labels = out.sequences[:, 1:]
    mask = target_mask(labels, 1)
    step_logp = torch.stack([torch.log_softmax(s.float(), dim=-1) for s in out.scores], dim=1)  # scores are already / T
    from_generate = (step_logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * mask).sum(dim=1)
    labels = labels.masked_fill(~mask, 0)
    teacher_forced = seq_logprob(pol.logits(enc, labels, repeat=3), labels, mask, temperature)
    assert torch.allclose(from_generate, teacher_forced, atol=1e-3)
    # the wrong temperature must not match (guards against silently scoring at T=1)
    if temperature != 1.0:
        assert not torch.allclose(from_generate, seq_logprob(pol.logits(enc, labels, repeat=3), labels, mask, 1.0), atol=1e-2)


def test_repeat_equals_explicit_repetition(tok):
    pol = tiny_policy(tok)
    enc = tiny_enc(n=4)
    gen = pol.generate(enc, num_samples=3, temperature=1.0, seed=1)
    fast = pol.logits(enc, gen.labels, repeat=3)
    slow = pol.logits({k: v.repeat_interleave(3, dim=0) for k, v in enc.items()}, gen.labels)
    assert torch.allclose(fast, slow, atol=1e-5)
    with pytest.raises(ValueError):
        pol.logits(enc, gen.labels, repeat=2)


def test_kl_is_zero_against_own_copy_and_counts_the_eos_position(tok):
    pol = tiny_policy(tok)
    anchor = pol.frozen_copy()
    enc = tiny_enc()
    gen = pol.generate(enc, num_samples=2, temperature=0.7, seed=2)
    kl0 = seq_kl(pol.logits(enc, gen.labels, repeat=2), anchor.logits(enc, gen.labels, repeat=2), gen.mask, 0.7)
    assert float(kl0.detach().abs().max()) < 1e-6  # same weights, dropout off: no spurious KL at step 0
    assert all(not p.requires_grad for p in anchor.model.parameters())

    # hand-built case: distributions differ only at the EOS position, so the KL must be positive there
    labels = torch.tensor([[5, 1, 0]])
    mask = target_mask(labels, 1)
    p = torch.zeros(1, 3, VOCAB)
    q = torch.zeros(1, 3, VOCAB)
    p[0, 1, 1] = 3.0  # at position 1 (the EOS decision) p prefers EOS, q is uniform
    p[0, 2, 7] = 9.0  # position 2 is after EOS: must be ignored
    manual = (torch.softmax(p[0, 1], -1) * (torch.log_softmax(p[0, 1], -1) - torch.log_softmax(q[0, 1], -1))).sum()
    assert torch.allclose(seq_kl(p, q, mask), manual.reshape(1), atol=1e-6) and float(manual) > 0.1
    t = 0.5
    manual_t = (torch.softmax(p[0, 1] / t, -1) * (torch.log_softmax(p[0, 1] / t, -1) - torch.log_softmax(q[0, 1] / t, -1))).sum()
    assert torch.allclose(seq_kl(p, q, mask, t), manual_t.reshape(1), atol=1e-6)


def test_seq_logprob_includes_eos_and_ignores_padding():
    labels = torch.tensor([[5, 1, 0, 0]])
    mask = target_mask(labels, 1)
    logits = torch.zeros(1, 4, VOCAB)
    logits[0, 0, 5] = 2.0
    logits[0, 1, 1] = 1.0
    logits[0, 2, 0] = 50.0  # padding position: must not contribute
    expected = torch.log_softmax(logits[0, 0], -1)[5] + torch.log_softmax(logits[0, 1], -1)[1]
    assert torch.allclose(seq_logprob(logits, labels, mask), expected.reshape(1), atol=1e-6)


def test_dpo_log_ratio_is_zero_at_start_and_loss_is_log2(tok):
    pol = tiny_policy(tok)
    anchor = pol.frozen_copy()
    sources = ["A: hi\nB: hello there", "A: are you coming?\nB: yes, at five"]
    enc = pol.encode_prompts(sources)
    enc = {k: v.clamp(max=VOCAB - 1) for k, v in enc.items()}  # real tokenizer ids exceed the tiny vocabulary
    pol.encode_prompts = lambda s: enc  # noqa: ARG005 - fixed inputs for the tiny model
    anchor.encode_prompts = lambda s: enc  # noqa: ARG005
    gen = pol.generate(enc, num_samples=2, temperature=1.0, seed=0)
    w, lo = gen.labels[0::2], gen.labels[1::2]
    lp0 = anchor.logprob(enc, gen.labels, gen.mask, repeat=2).reshape(-1, 2)
    loss, stats = dpo_step(pol, sources, w, lo, lp0[:, 0], lp0[:, 1], beta=0.5)
    assert abs(stats["margin"]) < 1e-5 and abs(float(loss) - np.log(2)) < 1e-5
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in pol.model.parameters())


def test_rloo_step_increases_probability_of_the_rewarded_sample(tok):
    pol = tiny_policy(tok)
    anchor = pol.frozen_copy()
    sources = ["A: hi\nB: hello there", "A: are you coming?\nB: yes, at five"]
    enc = {k: v.clamp(max=VOCAB - 1) for k, v in pol.encode_prompts(sources).items()}
    pol.encode_prompts = lambda s: enc  # noqa: ARG005
    anchor.encode_prompts = lambda s: enc  # noqa: ARG005
    cfg = TrainConfig(method="rloo", temperature=0.7, kl_coef=0.0, samples_per_prompt=4)
    gen = pol.generate(enc, num_samples=4, temperature=0.7, seed=0)
    reward = np.zeros((2, 4))
    reward[:, 0] = 1.0  # only the first sample of each prompt is good
    before = seq_logprob(pol.logits(enc, gen.labels, repeat=4), gen.labels, gen.mask, 0.7).detach()
    opt = torch.optim.SGD(pol.model.parameters(), lr=0.05)
    loss, stats = rloo_step(pol, anchor, sources, gen.labels, reward, cfg)
    assert stats["kl"] < 1e-6 and stats["adv_abs"] > 0
    loss.backward()
    opt.step()
    after = seq_logprob(pol.logits(enc, gen.labels, repeat=4), gen.labels, gen.mask, 0.7).detach()
    delta = (after - before).reshape(2, 4)
    assert (delta[:, 0] > 0).all()  # rewarded samples became more likely
    assert (delta[:, 0] > delta[:, 1:].mean(dim=1)).all()
    # with a KL anchor the same data gives a strictly larger loss once the policy has moved
    cfg_kl = TrainConfig(method="rloo", temperature=0.7, kl_coef=1.0, samples_per_prompt=4)
    loss_kl, stats_kl = rloo_step(pol, anchor, sources, gen.labels, reward, cfg_kl)
    assert stats_kl["kl"] > 0 and float(loss_kl) > float(rloo_step(pol, anchor, sources, gen.labels, reward, cfg)[0])


def test_leave_one_out_advantages_sum_to_zero_and_are_clipped(tok):
    pol = tiny_policy(tok)
    anchor = pol.frozen_copy()
    sources = ["A: hi\nB: hello there"]
    enc = {k: v.clamp(max=VOCAB - 1) for k, v in pol.encode_prompts(sources).items()}
    pol.encode_prompts = lambda s: enc  # noqa: ARG005
    anchor.encode_prompts = lambda s: enc  # noqa: ARG005
    gen = pol.generate(enc, num_samples=4, temperature=0.7, seed=0)
    reward = np.array([[0.0, 0.0, 0.0, -30.0]])  # one garbled sample
    _, stats = rloo_step(pol, anchor, sources, gen.labels, reward, TrainConfig(method="rloo", adv_clip=2.5))
    assert stats["clipped"] == 1.0 and abs(stats["adv_abs"] - 2.5) < 1e-6


def test_ce_step_is_token_averaged_nll(tok):
    pol = tiny_policy(tok)
    sources = ["A: hi\nB: hello there", "A: are you coming?\nB: yes"]
    enc = {k: v.clamp(max=VOCAB - 1) for k, v in pol.encode_prompts(sources).items()}
    pol.encode_prompts = lambda s: enc  # noqa: ARG005
    labels = torch.tensor([[5, 6, 7, 1], [9, 1, 0, 0]])
    loss, stats = ce_step(pol, sources, labels)
    assert stats["tokens"] == 6
    lp = torch.log_softmax(pol.logits(enc, labels), -1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    assert abs(float(loss) + float((lp * target_mask(labels, 1)).sum() / 6)) < 1e-5


def test_batches_are_bucketed_seeded_and_cover_the_data():
    lengths = [5, 50, 6, 49, 7, 48, 8, 47]
    batches = make_batches(lengths, batch_size=4, steps=5, seed=0)
    assert len(batches) == 5 and all(len(b) == 4 for b in batches)
    assert {frozenset(b) for b in batches} == {frozenset({0, 2, 4, 6}), frozenset({1, 3, 5, 7})}  # short with short
    assert batches == make_batches(lengths, batch_size=4, steps=5, seed=0)
    assert sorted(i for b in batches[:2] for i in b) == list(range(8))  # one pass covers everything once


def test_random_pairs_use_no_reward_and_skip_identical_samples():
    texts = [["a", "b", "c", "d"]] * 200 + [["same"] * 4]
    pairs = random_pairs(texts, np.random.default_rng(0))
    assert len(pairs) == 200 and all(p < 200 and a != b for p, a, b in pairs)  # the prompt with four identical samples is dropped
    first_wins = np.mean([a < b for _, a, b in pairs])
    assert 0.35 < first_wins < 0.65  # the order is random: neither position is preferred
    assert pairs == random_pairs(texts, np.random.default_rng(0))


def test_select_pairs_drops_ties_and_small_gaps():
    reward = np.array([[0.0, 1.0, 0.2, 0.1], [0.0, 0.1, 0.2, 0.3], [0.0, 2.0, 0.0, 2.0]])
    texts = [["a", "b", "c", "d"], ["a", "b", "c", "d"], ["same", "x", "same", "x"]]
    assert select_pairs(reward, texts, min_gap=0.5) == [(0, 1, 0), (2, 1, 0)]
    texts[2] = ["z", "z", "z", "z"]
    assert select_pairs(reward, texts, min_gap=0.5) == [(0, 1, 0)]


def _clamped(pol):
    """Real tokenizer ids exceed the tiny vocabulary: clamp them, for any subset of sources."""
    orig = pol.encode_prompts
    pol.encode_prompts = lambda s: {k: v.clamp(max=VOCAB - 1) for k, v in orig(s).items()}
    return pol


def _grads(pol):
    return torch.cat([p.grad.reshape(-1) for p in pol.model.parameters() if p.grad is not None])


def test_budget_chunks_keep_count_times_longest_squared_within_budget():
    assert budget_chunks([10, 10, 10, 100], max_cost=300) == [[0, 1, 2], [3]]  # an item above the budget stands alone
    assert budget_chunks([10, 10, 10, 10], max_cost=10_000) == [[0, 1, 2, 3]]
    assert budget_chunks([20, 10, 10], max_cost=800) == [[0, 1], [2]]  # the longest item of a chunk sets its cost
    assert budget_chunks([], max_cost=5) == []


def test_chunked_cross_entropy_gives_the_same_gradient_as_one_batch(tok):
    sources = ["A: hi\nB: hello there", "A: are you coming?\nB: yes, at five, I think", "A: ok", "B: see you later then\nA: bye"]
    labels = torch.tensor([[5, 6, 7, 1], [9, 1, 0, 0], [3, 4, 1, 0], [8, 8, 8, 1]])
    pol = _clamped(tiny_policy(tok))
    loss, stats = ce_step(pol, sources, labels)
    loss.backward()
    whole = _grads(pol).clone()
    for cost, expect_chunks in ((1, 4), (10**9, 1)):
        pol.model.zero_grad(set_to_none=True)
        value, info = ce_backward(pol, sources, labels, max_cost=cost)
        assert info["chunks"] == expect_chunks and info["tokens"] == stats["tokens"]
        assert value == pytest.approx(float(loss), abs=1e-5)
        assert torch.allclose(_grads(pol), whole, atol=1e-5)


def test_chunked_dpo_gives_the_same_gradient_as_one_batch(tok):
    sources = ["A: hi\nB: hello there", "A: are you coming?\nB: yes, at five", "A: lunch?\nB: sure"]
    pol = _clamped(tiny_policy(tok))
    anchor = _clamped(pol.frozen_copy())
    gen = pol.generate(pol.encode_prompts(sources), num_samples=2, temperature=1.0, seed=1)
    w, lo = gen.labels[0::2], gen.labels[1::2]
    lp0 = anchor.logprob(anchor.encode_prompts(sources), gen.labels, gen.mask, repeat=2).reshape(-1, 2) + torch.tensor([[0.3, -0.2]])
    loss, stats = dpo_step(pol, sources, w, lo, lp0[:, 0], lp0[:, 1], beta=0.5)
    loss.backward()
    whole = _grads(pol).clone()
    pol.model.zero_grad(set_to_none=True)
    value, info = dpo_backward(pol, sources, w, lo, lp0[:, 0], lp0[:, 1], 0.5, max_cost=1)
    assert info["chunks"] == 3
    assert value == pytest.approx(float(loss), abs=1e-5) and info["margin"] == pytest.approx(stats["margin"], abs=1e-5)
    assert torch.allclose(_grads(pol), whole, atol=1e-5)


def test_chunked_rloo_gives_the_same_gradient_as_one_batch(tok):
    sources = ["A: hi\nB: hello there", "A: are you coming?\nB: yes, at five", "A: lunch?\nB: sure"]
    pol = _clamped(tiny_policy(tok))
    anchor = _clamped(tiny_policy(tok, seed=1))  # a different policy, so the KL term has a gradient
    cfg = TrainConfig(method="rloo", kl_coef=0.7, temperature=0.7)
    k = 4
    gen = pol.generate(pol.encode_prompts(sources), num_samples=k, temperature=0.7, seed=2)
    reward = np.random.default_rng(0).normal(size=(len(sources), k))
    loss, stats = rloo_step(pol, anchor, sources, gen.labels, reward, cfg)
    loss.backward()
    whole = _grads(pol).clone()
    pol.model.zero_grad(set_to_none=True)
    value, info = rloo_backward(pol, anchor, sources, gen.labels, reward, cfg, max_cost=1)
    assert info["chunks"] == 3
    assert value == pytest.approx(float(loss), abs=1e-5)
    for key in ("pg_loss", "kl", "adv_abs", "reward"):
        assert info[key] == pytest.approx(stats[key], abs=1e-5)
    assert torch.allclose(_grads(pol), whole, atol=1e-5)


@pytest.mark.slow
def test_bf16_forward_is_close_to_float32_on_the_real_model():
    torch.set_num_threads(1)
    fast = Policy.from_pretrained(hf.MODELS["policy_small"], bf16=True)
    exact = Policy(fast.model, fast.tok, bf16=False)
    sources = ["Tom: are you coming to the party tonight?\nAnna: no, I have to work late\nTom: that's a pity"]
    enc = fast.encode_prompts(sources)
    labels, mask = fast.encode_targets(["Anna cannot come to the party because she has to work late."])
    a, b = fast.logits(enc, labels), exact.logits(enc, labels)
    n = int(mask.sum())
    assert float((seq_logprob(a, labels, mask) - seq_logprob(b, labels, mask)).abs()) / n < 0.05
    assert float(seq_kl(a, b, mask)) / n < 1e-3  # noise floor of the KL estimate under autocast
    greedy = fast.generate(enc)
    assert greedy.finished == [True] and len(greedy.texts[0].split()) > 2
