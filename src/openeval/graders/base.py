"""Grader interface and cached scoring.

A grader turns ``(source, output[, reference])`` into one or more named numbers.
Every grader is a small class with three members:

* ``name``: short identifier, also the cache namespace.
* ``spec()``: a JSON-serializable dict of everything that determines its scores
  (model id, prompt text, parameters, a version number). It is the cache key.
* ``score_batch(items)``: list of ``{metric_name: float}``, one dict per item, in order.

Metric names are globally unique and flat (``rouge_l``, ``rm_overall``,
``judge_qwen15_consistency``) so results from several graders merge into one row.

Infrastructure failures (an API error, a timeout) are reported by returning
``{"_error": "<class>: <message>"}`` for that item. :func:`score` does not cache such
rows, turns their metrics into ``nan`` and counts them, so a failed call is never
mistaken for a low score.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from runlab.cache import Cache

__all__ = ["Item", "Grader", "score", "score_all", "ERROR_KEY"]

ERROR_KEY = "_error"


@dataclass(frozen=True)
class Item:
    """One thing to grade."""

    source: str
    output: str
    reference: str = ""
    item_id: str = ""


class Grader(ABC):
    """Base class for all graders."""

    name: str = "grader"
    requires_reference: bool = False
    batch_size: int = 32

    @abstractmethod
    def spec(self) -> dict:
        """Everything that determines the scores. Used as the cache key."""

    @abstractmethod
    def score_batch(self, items: list[Item]) -> list[dict]:
        """Score items in order. Each dict maps metric name to float (or carries ``_error``)."""

    @property
    @abstractmethod
    def metrics(self) -> list[str]:
        """Names of the metrics this grader produces."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release models. Called by pipelines between graders to bound memory."""


def _key(grader: Grader, item: Item) -> tuple:
    if grader.requires_reference:
        return (item.source, item.output, item.reference)
    return (item.source, item.output)


def score(grader: Grader, items: Sequence[Item], cache: Cache | None = None) -> list[dict]:
    """Score ``items`` with one grader, using the row-level cache when given.

    Returns one dict per item containing every metric in ``grader.metrics``. Items
    whose grading failed have ``nan`` for each metric and keep the ``_error`` text.
    """
    items = list(items)
    if cache is None:
        raw: list[dict] = []
        for start in range(0, len(items), grader.batch_size):
            raw.extend(grader.score_batch(items[start : start + grader.batch_size]))
    else:
        raw = cache.map(
            f"grade/{grader.name}",
            {"grader": grader.name, **grader.spec()},
            items,
            key_fn=lambda it: _key(grader, it),
            compute_batch=grader.score_batch,
            batch_size=grader.batch_size,
            skip_if=lambda v: ERROR_KEY in v,
        )
    out = []
    for row in raw:
        if ERROR_KEY in row:
            clean = {m: math.nan for m in grader.metrics}
            clean[ERROR_KEY] = row[ERROR_KEY]
        else:
            missing = [m for m in grader.metrics if m not in row]
            if missing:
                raise KeyError(f"grader {grader.name!r} did not return metrics {missing}")
            clean = {m: float(row[m]) for m in grader.metrics}
        out.append(clean)
    return out


def score_all(graders: Sequence[Grader], items: Sequence[Item], cache: Cache | None = None) -> list[dict]:
    """Score with several graders and merge the columns into one dict per item.

    Errors from different graders are collected under ``_errors`` as ``{grader: message}``.
    """
    items = list(items)
    merged: list[dict] = [{} for _ in items]
    seen: set[str] = set()
    for grader in graders:
        clash = seen.intersection(grader.metrics)
        if clash:
            raise ValueError(f"metric names produced by two graders: {sorted(clash)}")
        seen.update(grader.metrics)
        for row, scores in zip(merged, score(grader, items, cache), strict=True):
            err = scores.pop(ERROR_KEY, None)
            row.update(scores)
            if err is not None:
                row.setdefault("_errors", {})[grader.name] = err
    return merged
