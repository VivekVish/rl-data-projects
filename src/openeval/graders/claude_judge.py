"""Claude as a rubric judge through the Anthropic API, with the same prompt as the local judge.

One API call per (item, dimension); a batch fans out over a thread pool. The answer comes
back through structured outputs as ``{"score": 1..5, "evidence": "..."}`` and is validated
again here. Anything that is not a clean score from the requested model (an SDK error, a
refusal, a truncated answer, an out-of-range score, a response served by another model)
turns the whole item into an ``_error`` row, which ``graders.base.score`` never caches.

Token usage is read from ``response.usage`` and stored per item, so judge cost is recorded
from the API rather than estimated.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from runlab.cache import digest

from ..task import JUDGED_DIMENSIONS, RUBRIC
from .base import ERROR_KEY, Grader, Item
from .llm_judge import _DUMMY_OUTPUT, _DUMMY_SOURCE, JUDGE_PROMPT_VERSION, JUDGE_SYSTEM, judge_prompt

__all__ = ["ClaudeJudge", "JudgeVerdict", "CLAUDE_ANSWER_FORMAT"]

# Appended to the shared prompt: the shared text asks for a digit, the structured output
# carries it as ``score`` next to a short evidence sentence (an explanation of the answer,
# not a request to reproduce internal reasoning).
CLAUDE_ANSWER_FORMAT = (
    "Return the digit as `score`, and as `evidence` one short sentence quoting or naming what in the "
    "summary drove the score."
)

# The answer is one short JSON object (about 40 tokens), but thinking is always on for
# claude-opus-5-5 and counts toward max_tokens even though its text is not returned. 4096
# leaves ample room for medium-effort thinking on a short rating task while staying far
# below the ~16K level where non-streaming requests risk SDK HTTP timeouts.
MAX_TOKENS = 4096


class JudgeVerdict(BaseModel):
    """Structured output schema. ``score`` is a plain int so range errors are ours to report."""

    score: int
    evidence: str


class _CallError(Exception):
    """A non-exception failure of one call (refusal, mismatch, bad score), as an error message."""


class ClaudeJudge(Grader):
    """Rubric judge on the Anthropic API.

    Metrics: ``{name}_{dim}`` (integer 1 to 5) for each dimension, plus
    ``{name}_input_tokens`` and ``{name}_output_tokens`` summed over the item's calls.

    Server-side refusal fallbacks are deliberately not enabled, although the documented
    beta shape (``client.beta.messages.parse(..., betas=["server-side-fallback-2026-07-01"],
    fallbacks="default")``) can be combined with structured outputs. A fallback-served
    response comes from another model (``response.model`` names it), and the served-model
    check below must reject it, because a score from a different judge measures something
    else. Enabling fallbacks would therefore turn a refusal error row into a mismatch error
    row while paying for the extra attempt, and sticky routing would keep sending the
    retried request to the fallback model for about an hour. The refusal row with its
    category is the more informative outcome.
    """

    requires_reference = False
    batch_size = 32

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        name: str = "judge_claude",
        dimensions: Sequence[str] = JUDGED_DIMENSIONS,
        effort: str = "medium",
        max_workers: int = 4,
        client=None,
    ) -> None:
        unknown = [d for d in dimensions if d not in RUBRIC]
        if unknown:
            raise KeyError(f"unknown rubric dimensions {unknown}")
        self.model = model
        self.name = name
        self.dimensions = tuple(dimensions)
        self.effort = effort
        self.max_workers = int(max_workers)
        self._client = client

    # ------------------------------------------------------------------ interface
    def spec(self) -> dict:
        rendered = {
            "system": JUDGE_SYSTEM,
            "user": self._user_prompt(self.dimensions[0], _DUMMY_SOURCE, _DUMMY_OUTPUT),
            "schema": JudgeVerdict.model_json_schema(),
            "max_tokens": MAX_TOKENS,
        }
        return {
            "version": 1,
            "model": self.model,
            "effort": self.effort,
            "dimensions": list(self.dimensions),
            "prompt_version": JUDGE_PROMPT_VERSION,
            "prompt_digest": digest(rendered),
        }

    @property
    def metrics(self) -> list[str]:
        return [f"{self.name}_{d}" for d in self.dimensions] + [
            f"{self.name}_input_tokens",
            f"{self.name}_output_tokens",
        ]

    def close(self) -> None:
        self._client = None

    # ------------------------------------------------------------------ calls
    def _get_client(self):
        if self._client is None:
            import anthropic

            # Zero-argument constructor: credentials come from the environment.
            self._client = anthropic.Anthropic()
        return self._client

    @staticmethod
    def _user_prompt(dimension: str, source: str, output: str) -> str:
        return judge_prompt(dimension, source, output) + "\n" + CLAUDE_ANSWER_FORMAT

    def _call(self, dimension: str, item: Item) -> tuple[int, int, int]:
        """One judgment: ``(score, input_tokens, output_tokens)``; raises on any failure."""
        # No temperature/top_p/top_k, thinking config or assistant prefill: all rejected or
        # unnecessary on this model (thinking is always on; depth is set by effort).
        response = self._get_client().messages.parse(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": self._user_prompt(dimension, item.source, item.output)}],
            output_config={"effort": self.effort},
            output_format=JudgeVerdict,
        )
        # stop_reason first: a refusal has empty or partial content.
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details is not None else None
            raise _CallError(f"Refusal: category={category}")
        if response.stop_reason != "end_turn":
            raise _CallError(f"UnexpectedStopReason: {response.stop_reason}")
        served = str(response.model)
        if not served.startswith(self.model):
            raise _CallError(f"ServedModelMismatch: requested {self.model}, served {served}")
        verdict = response.parsed_output
        score = getattr(verdict, "score", None)
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
            raise _CallError(f"InvalidScore: {score!r}")
        return score, int(response.usage.input_tokens), int(response.usage.output_tokens)

    def _judge_item(self, item: Item) -> dict:
        import anthropic
        import pydantic

        row: dict = {}
        tokens_in = tokens_out = 0
        for dim in self.dimensions:
            # Most specific first; every category becomes the same kind of error row, but the
            # class name in the message tells a reader which one it was. The SDK already
            # retried what retrying can fix, so there is no retry loop here.
            try:
                score, t_in, t_out = self._call(dim, item)
            except _CallError as e:
                return {ERROR_KEY: str(e)}
            except anthropic.RateLimitError as e:
                return {ERROR_KEY: f"{type(e).__name__}: {e.message}"}
            except anthropic.APIStatusError as e:
                return {ERROR_KEY: f"{type(e).__name__}: status {e.status_code}: {e.message}"}
            except anthropic.APIConnectionError as e:  # includes APITimeoutError
                return {ERROR_KEY: f"{type(e).__name__}: {e}"}
            except (anthropic.AnthropicError, pydantic.ValidationError) as e:
                return {ERROR_KEY: f"{type(e).__name__}: {e}"}
            row[f"{self.name}_{dim}"] = float(score)
            tokens_in += t_in
            tokens_out += t_out
        row[f"{self.name}_input_tokens"] = float(tokens_in)
        row[f"{self.name}_output_tokens"] = float(tokens_out)
        return row

    def score_batch(self, items: list[Item]) -> list[dict]:
        if not items:
            return []
        self._get_client()  # create the shared client once, before the threads start
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._judge_item, items))
