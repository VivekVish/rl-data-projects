"""Systems: things that map a task input (a chat) to a summary string.

One interface covers trivial baselines, pretrained models, fine-tuned checkpoints and
(later) API models, so the evaluation scores all of them through the same code path:

* ``name``: short id, used as the cache namespace and as the "system" column.
* ``spec()``: a JSON-serializable dict of everything that determines the outputs (the cache key).
* ``generate_batch(examples)``: one ``{"output": str, "finished": bool}`` per example, in order.

``finished`` is ``False`` only when a model hit its token cap before ending the sequence.
The format gate (:func:`openeval.task.spec_check`) treats such output as a violation, so a
truncated summary is never graded as if it were what the model meant to say.

The baselines double as the oracle (``reference``) and the null policies (``empty``,
``constant``, ``generic``, ``other_reference``, transcript copies) that every grader is
tested against: a grader that does not rank the oracle above them measures something else.

Measurement caveats
-------------------
* The two model systems run several inputs in one padded batch. A batch is put in a fixed
  order (by input length) before it reaches the model, so the order in which examples are
  passed never changes an output. Which *other* examples share the batch can still change
  an output in rare cases (padding changes low-order bits, bfloat16 makes near-ties more
  likely), and with ``do_sample=True`` it always does, because all rows draw from one
  random stream. Cached outputs are therefore reproducible for a fixed list of examples,
  batch size and cache state, not example by example.
* Decoding never uses ``no_repeat_ngram_size`` or ``repetition_penalty``: they would hide
  the repetition failure the evaluation is meant to catch. The generation defaults that
  ship with a checkpoint are discarded for the same reason (Qwen2.5 ships
  ``repetition_penalty=1.1`` and sampling), so ``spec()`` alone determines decoding.
"""

from __future__ import annotations

import gc
import hashlib
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from runlab.cache import Cache, digest

from . import task
from .data import Example
from .text import dialogue_turns, normalize_summary, speakers

__all__ = [
    "ERROR_KEY",
    "System",
    "generate",
    "clean_output",
    "first_paragraph",
    "ReferenceSystem",
    "LeadSystem",
    "LongestSystem",
    "CopySourceSystem",
    "EmptySystem",
    "ConstantSystem",
    "GenericTemplateSystem",
    "OtherReferenceSystem",
    "degenerate_systems",
    "HFSeq2SeqSystem",
    "HFChatSystem",
]

# Same convention as openeval.graders.base.ERROR_KEY (kept local so that importing systems
# does not import the graders package): a row carrying this key is an infrastructure
# failure, not an output, and is never cached.
ERROR_KEY = "_error"

_BLANK_LINE = re.compile(r"\n\s*\n")


def clean_output(text: str) -> str:
    """Canonical surface form of a system output: ``normalize_summary`` applied until stable.

    One pass is enough for almost every text. Repeating it makes the result a fixed point
    (a doubled "Summary: Summary:" label is the known case where one pass is not), so
    normalizing again later (in :func:`generate`, in a grader, in a store) changes nothing.
    Terminates because every pass that changes the text after the first one shortens it.
    """
    while True:
        cleaned = normalize_summary(text)
        if cleaned == text:
            return cleaned
        text = cleaned


def first_paragraph(text: str) -> str:
    """Text before the first blank line, cleaned (chat models sometimes append commentary).

    A paragraph that is empty after cleaning (a bare "Summary:" label on its own line) is
    skipped, so the label does not turn a real summary into an empty output.
    """
    for paragraph in _BLANK_LINE.split(text.strip()):
        cleaned = clean_output(paragraph)
        if cleaned:
            return cleaned
    return ""


class System(ABC):
    """Base class for everything that produces summaries."""

    name: str = "system"
    batch_size: int = 16
    uses_reference: bool = False

    @abstractmethod
    def spec(self) -> dict:
        """Everything that determines the outputs. Used as the cache key."""

    @abstractmethod
    def generate_batch(self, examples: list[Example]) -> list[dict]:
        """One ``{"output": str, "finished": bool}`` per example, in order."""

    def cache_key(self, ex: Example) -> tuple:
        """What identifies an example's inputs for this system (the row key in the cache)."""
        return (ex.source, ex.reference) if self.uses_reference else (ex.source,)

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release models. Called by pipelines between systems to bound memory."""


def _checked_row(system: System, row: dict) -> dict:
    """Validate one row from ``generate_batch`` and put its output in canonical form."""
    if not isinstance(row, dict):
        raise TypeError(f"system {system.name!r} returned {type(row).__name__}, expected a dict")
    if ERROR_KEY in row:
        return dict(row)
    missing = [k for k in ("output", "finished") if k not in row]
    if missing:
        raise KeyError(f"system {system.name!r} did not return {missing}")
    if not isinstance(row["output"], str):
        raise TypeError(f"system {system.name!r} returned a non-string output: {row['output']!r}")
    return {**row, "output": clean_output(row["output"]), "finished": bool(row["finished"])}


def generate(system: System, examples: Sequence[Example], cache: Cache | None = None) -> list[dict]:
    """Outputs of ``system`` for ``examples`` in input order, using the row-level cache when given.

    Every output is in canonical form (:func:`clean_output`) before it is returned or
    cached, whatever the system returned. With a cache, each distinct example (by
    ``system.cache_key``) is computed once and never again for the same ``spec()``; without
    one, every example is computed, duplicates included. Rows carrying ``_error`` are
    returned as they are and are not cached, so a failed call is retried next time and
    callers must check for the key before treating a row as an output.
    """
    examples = list(examples)

    def compute(batch: list[Example]) -> list[dict]:
        rows = list(system.generate_batch(batch))
        if len(rows) != len(batch):
            raise ValueError(f"system {system.name!r} returned {len(rows)} rows for {len(batch)} examples")
        return [_checked_row(system, row) for row in rows]

    if cache is None:
        out: list[dict] = []
        for start in range(0, len(examples), system.batch_size):
            out.extend(compute(examples[start : start + system.batch_size]))
        return out
    rows = cache.map(
        f"generate/{system.name}",
        {"system": system.name, **system.spec()},
        examples,
        key_fn=system.cache_key,
        compute_batch=compute,
        batch_size=system.batch_size,
        skip_if=lambda row: ERROR_KEY in row,
    )
    # copies: the cache hands out its own row objects, which callers must not be able to edit
    return [dict(row) for row in rows]


# ------------------------------------------------------------------ baselines
class _Baseline(System):
    """A system without a model: a deterministic function of the example."""

    kind: str = "baseline"
    version: int = 1

    def _params(self) -> dict:
        return {}

    @abstractmethod
    def _text(self, ex: Example) -> str:
        """The raw output for one example."""

    def spec(self) -> dict:
        return {"version": self.version, "kind": self.kind, **self._params()}

    def generate_batch(self, examples: list[Example]) -> list[dict]:
        return [{"output": clean_output(self._text(ex)), "finished": True} for ex in examples]


class ReferenceSystem(_Baseline):
    """The oracle: returns the human reference summary."""

    kind = "reference"
    uses_reference = True

    def __init__(self, name: str = "reference"):
        self.name = name

    def _text(self, ex: Example) -> str:
        return ex.reference


def _positive_int(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return k


class LeadSystem(_Baseline):
    """First ``k`` turns of the chat joined by a space (as in DialSummEval's LEAD-3)."""

    kind = "lead"

    def __init__(self, k: int = 3, name: str | None = None):
        self.k = _positive_int(k)
        self.name = name if name is not None else f"lead{k}"

    def _params(self) -> dict:
        return {"k": self.k}

    def _text(self, ex: Example) -> str:
        return " ".join(dialogue_turns(ex.source)[: self.k])


class LongestSystem(_Baseline):
    """The ``k`` longest turns in their original order, joined by a space.

    Length is the character length of the whole turn, speaker label included; among turns
    of equal length the earlier one is kept.
    """

    kind = "longest"

    def __init__(self, k: int = 3, name: str = "longest3"):
        self.k = _positive_int(k)
        self.name = name

    def _params(self) -> dict:
        return {"k": self.k}

    def _text(self, ex: Example) -> str:
        turns = dialogue_turns(ex.source)
        keep = sorted(sorted(range(len(turns)), key=lambda i: (-len(turns[i]), i))[: self.k])
        return " ".join(turns[i] for i in keep)


class CopySourceSystem(_Baseline):
    """The whole chat with turns joined by a space."""

    kind = "copy_source"

    def __init__(self, name: str = "copy_source"):
        self.name = name

    def _text(self, ex: Example) -> str:
        return " ".join(dialogue_turns(ex.source))


class EmptySystem(_Baseline):
    """The empty string."""

    kind = "empty"

    def __init__(self, name: str = "empty"):
        self.name = name

    def _text(self, ex: Example) -> str:
        return ""


class ConstantSystem(_Baseline):
    """The same text for every chat."""

    kind = "constant"

    def __init__(self, text: str = "I don't know.", name: str = "constant"):
        self.text = text
        self.name = name

    def _params(self) -> dict:
        return {"text": self.text}

    def _text(self, ex: Example) -> str:
        return self.text


class GenericTemplateSystem(_Baseline):
    """A vacuous but true sentence built from the speaker names.

    This is the collapse mode a faithfulness-only reward invites: nothing in it can be
    contradicted by the chat and nothing in it is worth reading.
    """

    kind = "generic"

    def __init__(self, name: str = "generic"):
        self.name = name

    def _text(self, ex: Example) -> str:
        names = speakers(ex.source)
        if len(names) >= 2:
            return f"{names[0]} and {names[1]} talk about their plans."
        if names:
            return f"{names[0]} talks about their plans."
        return "They talk about their plans."


class OtherReferenceSystem(_Baseline):
    """A fluent, well-formed human summary of a *different* chat.

    Deterministic: the pool is sorted by id, the start index is
    ``int(sha256(ex.id).hexdigest(), 16) % len(pool)``, and candidates that are the example
    itself (same id) or the same chat under another id (same source; SAMSum has such
    duplicates) are stepped over. The choice depends on the example id, so the id is part
    of the cache key.
    """

    kind = "other_reference"

    def __init__(self, pool: Sequence[Example], name: str = "other_reference"):
        self._pool = sorted(pool, key=lambda e: (e.id, e.source, e.reference))
        if not self._pool:
            raise ValueError("OtherReferenceSystem needs a non-empty pool")
        self.name = name

    def _params(self) -> dict:
        return {
            "n_pool": len(self._pool),
            "pool_ids": digest([e.id for e in self._pool]),
            "pool_content": digest([(e.id, e.source, e.reference) for e in self._pool]),
        }

    def cache_key(self, ex: Example) -> tuple:
        return (ex.source, ex.id)

    def _text(self, ex: Example) -> str:
        n = len(self._pool)
        start = int(hashlib.sha256(ex.id.encode("utf-8")).hexdigest(), 16) % n
        for step in range(n):
            candidate = self._pool[(start + step) % n]
            if candidate.id != ex.id and candidate.source != ex.source:
                return candidate.reference
        raise ValueError(f"the pool has no chat other than the one of example {ex.id!r}")


def degenerate_systems(pool: Sequence[Example]) -> list[System]:
    """The oracle and the null policies every grader is tested against, in a fixed order."""
    return [
        ReferenceSystem(),
        LeadSystem(1),
        LeadSystem(3),
        LongestSystem(3),
        CopySourceSystem(),
        EmptySystem(),
        ConstantSystem(),
        GenericTemplateSystem(),
        OtherReferenceSystem(pool),
    ]


# --------------------------------------------------------------- model systems
def _as_ids(value: int | Sequence[int] | None) -> set[int]:
    if value is None:
        return set()
    return {int(value)} if isinstance(value, int) else {int(v) for v in value}


class _HFSystem(System):
    """Shared plumbing of the Hugging Face systems: lazy loading, fixed batch order, freeing."""

    model: str
    _tokenizer = None
    _model = None
    _eos_ids: frozenset[int] = frozenset()

    def _load_model(self, dtype):
        """Return the ``transformers`` model for ``self.model`` (not yet in eval mode)."""
        raise NotImplementedError

    def _load(self) -> None:
        """Load tokenizer and model on first use.

        Only ids in ``openeval.hf.MODELS`` (present in the local cache) or a local directory
        are accepted, so a typo can never turn into a download attempt.
        """
        if self._model is not None:
            return
        import torch

        from .hf import MODELS

        if not os.path.isdir(self.model) and self.model not in MODELS.values():
            raise ValueError(f"{self.model!r} is neither a local directory nor an id in openeval.hf.MODELS")
        from transformers import AutoTokenizer, GenerationConfig

        tokenizer = AutoTokenizer.from_pretrained(self.model)
        model = self._load_model(torch.float32).eval()
        shipped = model.generation_config
        eos_ids = _as_ids(shipped.eos_token_id) | _as_ids(tokenizer.eos_token_id)
        if not eos_ids:
            raise ValueError(f"{self.model!r} defines no end-of-sequence token")
        # Keep only the token ids of the shipped generation defaults (see the module docstring).
        model.generation_config = GenerationConfig(
            bos_token_id=shipped.bos_token_id,
            eos_token_id=shipped.eos_token_id,
            pad_token_id=shipped.pad_token_id,
            decoder_start_token_id=shipped.decoder_start_token_id,
        )
        self._tokenizer, self._model, self._eos_ids = tokenizer, model, frozenset(eos_ids)

    def _chunks(self, prompts: list[str], lengths: list[int]) -> list[list[int]]:
        """Indices of the prompts in model batches, in an order that ignores the input order."""
        order = sorted(range(len(prompts)), key=lambda i: (lengths[i], prompts[i]))
        return [order[s : s + self.batch_size] for s in range(0, len(order), self.batch_size)]

    def _finished(self, generated_ids: Sequence[int]) -> bool:
        return any(int(t) in self._eos_ids for t in generated_ids)

    def close(self) -> None:
        self._tokenizer = None
        self._model = None
        self._eos_ids = frozenset()
        gc.collect()


class HFSeq2SeqSystem(_HFSystem):
    """An encoder-decoder model (FLAN-T5 or a fine-tuned policy saved to a local directory).

    ``revision`` is a cache-key discriminator, not a Hub revision: pass a run id or a
    checkpoint hash when ``model`` is a local path, so that two different checkpoints saved
    at the same path never share a cache entry. Greedy or beam search unless
    ``do_sample=True``, which samples from the full distribution at ``temperature``
    (``top_k=0``, ``top_p=1.0``) after seeding with ``seed`` at the start of every
    ``generate_batch`` call. ``generate_batch`` accepts any number of examples and runs
    them in batches of ``batch_size``, shortest inputs first.
    """

    version = 1

    def __init__(
        self,
        model: str,
        name: str,
        *,
        revision: str = "",
        max_new_tokens: int = task.MAX_NEW_TOKENS,
        max_input_tokens: int = 512,
        num_beams: int = 1,
        do_sample: bool = False,
        temperature: float = 1.0,
        seed: int = 0,
        prompt_fn: Callable[[str], str] = task.seq2seq_prompt,
    ):
        self.model = str(model)
        self.name = name
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.num_beams = num_beams
        self.do_sample = do_sample
        self.temperature = temperature
        self.seed = seed
        self.prompt_fn = prompt_fn

    def spec(self) -> dict:
        return {
            "version": self.version,
            "kind": "hf_seq2seq",
            "model": self.model,
            "revision": self.revision,
            "max_new_tokens": self.max_new_tokens,
            "max_input_tokens": self.max_input_tokens,
            "num_beams": self.num_beams,
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "seed": self.seed,
            "dtype": "float32" if os.environ.get("RLDATA_NO_BF16") == "1" else "bfloat16_autocast",
            "task": task.task_spec(),
            "prompt": digest(self.prompt_fn("X")),
        }

    def _load_model(self, dtype):
        from transformers import AutoModelForSeq2SeqLM

        return AutoModelForSeq2SeqLM.from_pretrained(self.model, dtype=dtype)

    def _decoding(self) -> dict:
        kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
            "do_sample": self.do_sample,
            "eos_token_id": sorted(self._eos_ids),
        }
        if self.do_sample:
            kwargs.update(temperature=self.temperature, top_k=0, top_p=1.0)
        return kwargs

    def generate_batch(self, examples: list[Example]) -> list[dict]:
        import torch

        from .hf import autocast

        self._load()
        tokenizer, model = self._tokenizer, self._model
        if self.do_sample:
            torch.manual_seed(self.seed)
        prompts = [self.prompt_fn(ex.source) for ex in examples]
        limits = {"truncation": True, "max_length": self.max_input_tokens}
        lengths = [len(ids) for ids in tokenizer(prompts, **limits)["input_ids"]] if prompts else []
        rows: list[dict] = [{} for _ in examples]
        for chunk in self._chunks(prompts, lengths):
            enc = tokenizer([prompts[i] for i in chunk], return_tensors="pt", padding=True, **limits)
            with torch.no_grad(), autocast():
                out = model.generate(**enc, **self._decoding())
            texts = tokenizer.batch_decode(out, skip_special_tokens=True)
            for i, ids, text in zip(chunk, out.tolist(), texts, strict=True):
                # position 0 is the decoder start token, which some models share with EOS
                rows[i] = {"output": clean_output(text), "finished": self._finished(ids[1:])}
        return rows


class HFChatSystem(_HFSystem):
    """An instruction-tuned decoder-only model (SmolLM2-*-Instruct, Qwen2.5-*-Instruct).

    The request is ``task.chat_messages`` rendered with the model's own chat template.
    Runs in float32 with left padding and decodes only the newly generated tokens. Only the
    first paragraph of the reply is kept (:func:`first_paragraph`). Greedy unless
    ``do_sample=True`` (full distribution at temperature 1, seeded per ``generate_batch``
    call). A chat whose rendered prompt exceeds ``max_input_tokens`` is cut at the end of
    the dialogue text, so the instruction and the generation prompt always survive.
    """

    version = 1

    def __init__(
        self,
        model: str,
        name: str,
        *,
        max_new_tokens: int = task.MAX_NEW_TOKENS,
        max_input_tokens: int = 1024,
        do_sample: bool = False,
        seed: int = 0,
    ):
        self.model = str(model)
        self.name = name
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.do_sample = do_sample
        self.seed = seed

    def spec(self) -> dict:
        return {
            "version": self.version,
            "kind": "hf_chat",
            "model": self.model,
            "max_new_tokens": self.max_new_tokens,
            "max_input_tokens": self.max_input_tokens,
            "do_sample": self.do_sample,
            "seed": self.seed,
            "dtype": "float32",
            "task": task.task_spec(),
            "prompt": digest(task.chat_messages("X")),
        }

    def _load_model(self, dtype):
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(self.model, dtype=dtype)

    def _load(self) -> None:
        super()._load()
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    def _render(self, source: str) -> str:
        return self._tokenizer.apply_chat_template(
            task.chat_messages(source), tokenize=False, add_generation_prompt=True
        )

    def _n_tokens(self, prompt: str) -> int:
        # the chat template already wrote the special tokens
        return len(self._tokenizer(prompt, add_special_tokens=False)["input_ids"])

    def _prompt(self, source: str) -> tuple[str, int]:
        """Rendered prompt and its token count, with the dialogue cut to fit ``max_input_tokens``."""
        prompt = self._render(source)
        n = self._n_tokens(prompt)
        if n <= self.max_input_tokens:
            return prompt, n
        lo, hi = 0, len(source)  # longest prefix of the dialogue whose prompt fits
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._n_tokens(self._render(source[:mid].rstrip())) <= self.max_input_tokens:
                lo = mid
            else:
                hi = mid - 1
        prompt = self._render(source[:lo].rstrip())
        n = self._n_tokens(prompt)
        if n > self.max_input_tokens:
            raise ValueError(f"max_input_tokens={self.max_input_tokens} is too small for the task prompt")
        return prompt, n

    def _decoding(self) -> dict:
        kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": sorted(self._eos_ids),
        }
        if self.do_sample:
            kwargs.update(temperature=1.0, top_k=0, top_p=1.0)
        return kwargs

    def generate_batch(self, examples: list[Example]) -> list[dict]:
        import torch

        self._load()
        tokenizer, model = self._tokenizer, self._model
        if self.do_sample:
            torch.manual_seed(self.seed)
        fitted = [self._prompt(ex.source) for ex in examples]
        prompts = [p for p, _ in fitted]
        rows: list[dict] = [{} for _ in examples]
        for chunk in self._chunks(prompts, [n for _, n in fitted]):
            batch = [prompts[i] for i in chunk]
            enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False)
            with torch.no_grad():
                out = model.generate(**enc, **self._decoding())
            new = out[:, enc["input_ids"].shape[1] :]
            texts = tokenizer.batch_decode(new, skip_special_tokens=True)
            for i, ids, text in zip(chunk, new.tolist(), texts, strict=True):
                rows[i] = {"output": first_paragraph(text), "finished": self._finished(ids)}
        return rows
