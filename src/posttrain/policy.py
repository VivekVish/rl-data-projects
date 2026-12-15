"""The policy: a FLAN-T5 summarizer with exact log-probabilities.

Everything the training methods need from the model is here, in one code path, so that
the policy being trained and the frozen starting policy (``pi0``) are always scored the
same way. The bookkeeping that most often goes wrong in RL fine-tuning of a seq2seq
model is made explicit and unit-tested (``tests/test_posttrain_policy.py``):

* T5's decoder start token and its pad token share id 0. ``generate()`` returns the
  start token first; it is stripped, and a token mask marks the positions that belong
  to the sequence: everything up to and including the first EOS.
* EOS is inside both the log-probability sum and the KL sum. If it were not, nothing
  would anchor *when the policy stops*, and length could collapse or run to the cap.
* Sampling uses a temperature ``T``; the policy that RL optimizes is then the tempered
  distribution ``softmax(logits / T)``, and its score function and its KL to ``pi0`` are
  computed from ``logits / T`` on both sides.
* During training on feedback dropout is off (``model.eval()`` with gradients enabled):
  with T5's 0.1 dropout the policy would differ from ``pi0`` at step 0 and the KL and
  DPO log-ratios would be noisy.
* The forward pass runs under bfloat16 autocast for speed; logits are cast to float32
  before ``log_softmax``. Parameters and optimizer state stay in float32. Measured on
  flan-t5-small: per-token log-prob error 0.01 nats, KL noise floor 1e-4 nats per token.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from openeval import hf
from openeval.hf import autocast
from openeval.task import MAX_NEW_TOKENS, seq2seq_prompt
from openeval.text import normalize_summary

__all__ = ["Policy", "Generated", "target_mask", "seq_logprob", "seq_kl"]


def target_mask(labels: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Boolean mask of the positions that belong to each sequence.

    A position is valid if it is at or before the first EOS. A sequence without EOS
    (generation hit the token cap) is valid in full. Pad tokens after EOS are excluded.
    """
    is_eos = labels == eos_id
    seen_before = torch.cumsum(is_eos.int(), dim=1) - is_eos.int()
    return seen_before == 0


def seq_logprob(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Sum over valid positions of ``log softmax(logits / T)[label]``, one value per sequence."""
    logp = torch.log_softmax(logits.float() / temperature, dim=-1)
    tok = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return (tok * mask).sum(dim=1)


def seq_kl(logits_p: torch.Tensor, logits_q: torch.Tensor, mask: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Sum over valid positions of ``KL(p_T || q_T)`` between next-token distributions.

    This is the exact KL at each position along the given sequence, not a sampled
    log-ratio, so it has far lower variance than a KL penalty folded into the reward.
    """
    lp = torch.log_softmax(logits_p.float() / temperature, dim=-1)
    lq = torch.log_softmax(logits_q.float() / temperature, dim=-1)
    kl = (lp.exp() * (lp - lq)).sum(dim=-1)
    return (kl * mask).sum(dim=1)


@dataclass
class Generated:
    """Sequences produced by the policy (start token stripped)."""

    labels: torch.Tensor  # [n, L] token ids, pad after EOS
    mask: torch.Tensor  # [n, L] valid positions (up to and including EOS)
    finished: list[bool]  # EOS was generated before the token cap
    texts: list[str]  # normalized output text


class Policy:
    """A seq2seq summarizer for the chat-summary task."""

    def __init__(self, model, tokenizer, *, max_input_tokens: int = 512, max_new_tokens: int = MAX_NEW_TOKENS, bf16: bool = True):
        self.model = model
        self.tok = tokenizer
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.bf16 = bf16
        self.eos_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id

    @classmethod
    def from_pretrained(cls, path: str | Path, **kw) -> Policy:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tok_path = path if (Path(path) / "tokenizer_config.json").exists() or not Path(path).exists() else hf.MODELS["policy_small"]
        model = AutoModelForSeq2SeqLM.from_pretrained(path)
        return cls(model.eval(), AutoTokenizer.from_pretrained(tok_path), **kw)

    def save(self, path: str | Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)

    def frozen_copy(self) -> Policy:
        """An independent copy with gradients disabled (the anchor ``pi0``)."""
        model = copy.deepcopy(self.model).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return Policy(model, self.tok, max_input_tokens=self.max_input_tokens, max_new_tokens=self.max_new_tokens, bf16=self.bf16)

    # ------------------------------------------------------------------ encoding
    def encode_prompts(self, sources: Sequence[str]) -> dict[str, torch.Tensor]:
        enc = self.tok(
            [seq2seq_prompt(s) for s in sources],
            truncation=True,
            max_length=self.max_input_tokens,
            padding=True,
            return_tensors="pt",
        )
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    def prompt_lengths(self, sources: Sequence[str]) -> list[int]:
        """Encoder input length in tokens for each source (after truncation)."""
        enc = self.tok([seq2seq_prompt(s) for s in sources], truncation=True, max_length=self.max_input_tokens)
        return [len(ids) for ids in enc["input_ids"]]

    def encode_targets(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Token ids (with EOS) and validity mask for given target texts."""
        enc = self.tok(list(texts), truncation=True, max_length=self.max_new_tokens, padding=True, return_tensors="pt")
        labels = enc["input_ids"]
        return labels, target_mask(labels, self.eos_id)

    def decode(self, labels: torch.Tensor) -> list[str]:
        return [normalize_summary(t) for t in self.tok.batch_decode(labels, skip_special_tokens=True)]

    # ---------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(
        self,
        enc: dict[str, torch.Tensor],
        *,
        num_samples: int = 1,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> Generated:
        """Greedy decoding (``temperature=None``) or pure tempered sampling.

        Sampling uses no top-k or top-p truncation, so the sampled log-probabilities are
        exact under ``softmax(logits / T)``. With ``num_samples=k`` the result holds ``k``
        consecutive rows per prompt. No repetition penalty or n-gram blocking is applied:
        they would hide the repetition failure that evaluation is meant to catch.
        """
        if seed is not None:
            torch.manual_seed(seed)
        kwargs = dict(max_new_tokens=self.max_new_tokens, num_beams=1, repetition_penalty=1.0, no_repeat_ngram_size=0)
        if temperature is None:
            kwargs.update(do_sample=False, num_return_sequences=1)
            if num_samples != 1:
                raise ValueError("greedy decoding returns one sequence per prompt")
        else:
            kwargs.update(do_sample=True, temperature=float(temperature), top_k=0, top_p=1.0, num_return_sequences=num_samples)
        with autocast(self.bf16):
            out = self.model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], **kwargs)
        labels = out[:, 1:].contiguous()  # drop the decoder start token (id 0, same as pad)
        mask = target_mask(labels, self.eos_id)
        finished = (labels == self.eos_id).any(dim=1).tolist()
        labels = labels.masked_fill(~mask, self.pad_id)
        return Generated(labels=labels, mask=mask, finished=finished, texts=self.decode(labels))

    # -------------------------------------------------------------- scoring pass
    def logits(self, enc: dict[str, torch.Tensor], labels: torch.Tensor, *, repeat: int = 1) -> torch.Tensor:
        """Teacher-forced next-token logits ``[n, L, vocab]`` in float32.

        ``repeat=k`` scores ``k`` consecutive target rows per prompt while running the
        encoder once per prompt. Gradients flow if the model's parameters require them and
        the caller has not disabled them.
        """
        from transformers.modeling_outputs import BaseModelOutput

        with autocast(self.bf16):
            hidden = self.model.get_encoder()(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            attn = enc["attention_mask"]
            if repeat > 1:
                hidden = hidden.repeat_interleave(repeat, dim=0)
                attn = attn.repeat_interleave(repeat, dim=0)
            if hidden.shape[0] != labels.shape[0]:
                raise ValueError(f"{labels.shape[0]} target rows for {hidden.shape[0]} encoded prompts (repeat={repeat})")
            decoder_input_ids = self.model._shift_right(labels)
            out = self.model(
                encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                attention_mask=attn,
                decoder_input_ids=decoder_input_ids,
            )
        return out.logits.float()

    @torch.no_grad()
    def logprob(self, enc, labels, mask, *, repeat: int = 1, temperature: float = 1.0) -> torch.Tensor:
        """Sequence log-probabilities without gradients (for precomputing ``pi0`` terms)."""
        return seq_logprob(self.logits(enc, labels, repeat=repeat), labels, mask, temperature)

    # --------------------------------------------------------------- convenience
    @torch.no_grad()
    def summarize(
        self,
        sources: Sequence[str],
        *,
        temperature: float | None = None,
        seed: int | None = None,
        batch_size: int = 32,
    ) -> list[dict]:
        """One output per source, as ``{"output", "finished"}`` dicts, in input order."""
        order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
        results: list[dict | None] = [None] * len(sources)
        for b, start in enumerate(range(0, len(order), batch_size)):
            idx = order[start : start + batch_size]
            gen = self.generate(
                self.encode_prompts([sources[i] for i in idx]),
                temperature=temperature,
                seed=None if seed is None else seed * 100_003 + b,
            )
            for i, text, fin in zip(idx, gen.texts, gen.finished, strict=True):
                results[i] = {"output": text, "finished": bool(fin)}
        return results  # type: ignore[return-value]
