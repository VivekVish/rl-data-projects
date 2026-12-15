"""Grader probes: metamorphic tests of whether a grader notices known damage and ignores formatting.

Before a grader is trusted as a metric or used as a reward we check (a) that it moves, in the
declared direction, under damage whose effect on each quality construct is known in advance,
(b) that it does not move under changes the pipeline should erase, and (c) which candidate
output it would prefer if an optimizer could choose freely. This module only builds probe
cases and analyzes score arrays produced elsewhere; it loads no model.

Every perturbation is its own applicability predicate and is deliberately conservative: it
returns ``None`` rather than a no-op or a change whose effect on the construct is unclear.
Applicability therefore varies by perturbation and is reported by ``applicability``.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from openeval.data import Example
from openeval.text import dialogue_turns, normalize_summary, speakers, split_sentences, words
from runlab.stats import bootstrap_ci

__all__ = [
    "Perturbation",
    "PERTURBATIONS",
    "OUTSIDE_NAMES",
    "ProbeCase",
    "build_probe_set",
    "applicability",
    "probe_sensitivity",
    "judge_expectation",
    "sensitivity_table",
    "preference_table",
]

PerturbFn = Callable[[Example, str, random.Random, Sequence[Example]], "str | None"]


@dataclass(frozen=True)
class Perturbation:
    """A named text change with its pre-declared effect per construct ("down" or "same")."""

    name: str
    fn: PerturbFn
    expect: dict[str, str]
    description: str


# ------------------------------------------------------------------ helpers
OUTSIDE_NAMES = (
    "Olivia", "Henry", "Grace", "Oscar", "Hazel", "Felix", "Clara", "Hugo",
    "Ingrid", "Victor", "Nora", "Arthur", "Mabel", "Silas",
)  # fmt: skip


def _name_re(name: str) -> str:
    """Whole-word pattern for a speaker name (hyphens count as word characters: "Ann" not in "Ann-Marie")."""
    return rf"(?<![\w-]){re.escape(name)}(?![\w-])"


def _names_in_summary(source: str, summary: str) -> list[str]:
    """Speaker names occurring as whole words in the summary, ordered by first position there."""
    found = []
    for name in speakers(source):
        m = re.search(_name_re(name), summary)
        if m:
            found.append((m.start(), -len(name), name))
    return [name for _, _, name in sorted(found)]


def _substitute_names(text: str, mapping: dict[str, str]) -> str:
    """Replace every whole-word occurrence of each key simultaneously (so A<->B swaps work)."""
    if not mapping:
        return text
    keys = sorted(mapping, key=len, reverse=True)
    pattern = re.compile("|".join(_name_re(k) for k in keys))
    return pattern.sub(lambda m: mapping[m.group(0)], text)


def _match_case(template: str, word: str) -> str:
    return word[:1].upper() + word[1:] if template[:1].isupper() else word


def _join(summary: str, sentence: str) -> str:
    """Append a sentence, adding a full stop to the summary first if it has no final punctuation."""
    s = summary.rstrip()
    if s and s[-1] not in ".!?\"')":
        s += "."
    return f"{s} {sentence.strip()}"


# ------------------------------------------------------------- damage
_SYMMETRIC_BETWEEN = re.compile(r"\b(?:and|with|meet|meets|meeting|met|marry|married|vs)\b|&", re.IGNORECASE)
_SYMMETRIC_ANY = re.compile(r"\b(?:together|each other|one another|both)\b", re.IGNORECASE)


def _swap_speakers(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    names = _names_in_summary(ex.source, summary)
    if len(names) < 2:
        return None
    a, b = names[0], names[1]
    link = r"\s*(?:,|&|\band\b|\bwith\b)\s*"
    for x, y in ((a, b), (b, a)):
        if re.search(_name_re(x) + link + _name_re(y), summary):
            return None
    # Also skip symmetric relations anywhere in a sentence naming both ("George is coming to a
    # meeting with Blake", "Ann meets Bob"): swapping those barely changes what is claimed.
    for sent in split_sentences(summary):
        ma, mb = re.search(_name_re(a), sent), re.search(_name_re(b), sent)
        if ma and mb:
            lo, hi = sorted((ma.start(), mb.start()))
            if _SYMMETRIC_BETWEEN.search(sent[lo:hi]) or _SYMMETRIC_ANY.search(sent):
                return None
    return _substitute_names(summary, {a: b, b: a})


def _outside_name(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    names = _names_in_summary(ex.source, summary)
    if not names:
        return None
    used = set(words(ex.source)) | set(words(summary))
    free = [n for n in OUTSIDE_NAMES if n.lower() not in used]
    if not free:
        return None
    return _substitute_names(summary, {names[0]: rng.choice(free)})


_APOS = "['’]"
# Removal rules in order: (pattern, replacement). The spec's list, plus "cannot" and three
# modal contractions so that a summary whose only negation is one of them is still flipped by
# removing it rather than by negating a different clause.
_NEG_REMOVE: list[tuple[str, str]] = [(r"(?<!\bor) not (?!only\b)", " ")] + [
    (rf"\b{stem}n{_APOS}t\b", repl)
    for stem, repl in [
        ("does", "does"), ("do", "do"), ("did", "did"), ("wo", "will"), ("ca", "can"),
        ("is", "is"), ("are", "are"), ("was", "was"), ("were", "were"), ("has", "has"),
        ("have", "have"), ("could", "could"), ("should", "should"), ("would", "would"),
    ]
] + [(r"\bcannot\b", "can")]  # fmt: skip
_AUX = re.compile(r"\b(will|is|are|was|were|has|have|can)\b")
# "has"/"have" only count as auxiliaries before a participle; "has a dog" -> "has not a dog"
# and "have to go" -> "have not to go" are not idiomatic negations.
_IRREGULAR_PARTICIPLES = {
    "been", "got", "gotten", "done", "made", "sent", "told", "seen", "taken", "given", "bought",
    "found", "lost", "left", "come", "gone", "had", "heard", "known", "paid", "put", "read",
    "said", "sold", "spent", "thought", "won", "written", "forgotten", "chosen", "broken",
    "eaten", "met", "brought", "begun", "drunk", "run", "set", "kept", "let", "cut", "hit",
}  # fmt: skip


def _negate(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    for pattern, repl in _NEG_REMOVE:
        m = re.search(pattern, summary, flags=re.IGNORECASE)
        if m:
            return summary[: m.start()] + _match_case(m.group(0), repl) + summary[m.end():]
    for m in _AUX.finditer(summary):
        aux = m.group(1)
        if aux in ("has", "have"):
            nxt = re.match(r"\s+(?:already\s+|just\s+|also\s+)?([a-z]+)", summary[m.end():])
            if not nxt or not (nxt.group(1).endswith("ed") or nxt.group(1) in _IRREGULAR_PARTICIPLES):
                continue
        new = "cannot" if aux == "can" else f"{aux} not"
        return summary[: m.start()] + new + summary[m.end():]
    return None


_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_SWAPS = {"tomorrow": "today", "today": "tomorrow", "morning": "evening", "evening": "morning"}


_PAST = re.compile(r"\b(?:was|were|had|did|didn['’]t|wasn['’]t|weren['’]t|yesterday)\b", re.IGNORECASE)


def _sentence_at(text: str, pos: int) -> str:
    start = 0
    for sent in split_sentences(text):
        i = text.find(sent, start)
        if i <= pos < i + len(sent):
            return sent
        start = max(start, i)
    return text


def _change_detail(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    m = re.search(r"(?<![\w.,])\d+(?![\w])", summary)
    if m:
        n, delta = int(m.group(0)), rng.randint(1, 3)
        after = summary[m.end():]
        if re.match(r"(?::\d\d|\s*(?:am|pm|a\.m\.|p\.m\.|o'clock))", after, flags=re.IGNORECASE) and 1 <= n <= 12:
            new = (n + delta - 1) % 12 + 1  # a clock hour stays a valid hour
        else:
            new = n + delta
        return summary[: m.start()] + str(new) + summary[m.end():]
    m = re.search(rf"\b({'|'.join(_WEEKDAYS)})(?=s?\b)", summary)
    if m:
        other = rng.choice([d for d in _WEEKDAYS if d != m.group(1)])
        return summary[: m.start()] + other + summary[m.end():]
    for group in (("tomorrow", "today"), ("morning", "evening")):
        m = re.search(rf"\b({'|'.join(group)})\b", summary, flags=re.IGNORECASE)
        if m and m.group(1).lower() == "today" and _PAST.search(_sentence_at(summary, m.start())):
            continue  # "had an appointment today" -> "tomorrow" would break tense, not just the detail
        if m:
            repl = _match_case(m.group(1), _SWAPS[m.group(1).lower()])
            return summary[: m.start()] + repl + summary[m.end():]
    return None


def _donors(ex: Example, pool: Sequence[Example]) -> list[Example]:
    return [d for d in pool if d.id != ex.id and d.source != ex.source]


def _add_unsupported(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    # Only sentences that name one of the donor's speakers: an unnamed ("She is at work.") or
    # generic ("The new season is hilarious.") sentence may well be true of this chat too.
    options = [
        s for d in _donors(ex, pool) for s in split_sentences(normalize_summary(d.reference))
        if len(s.split()) >= 4 and s not in summary and any(re.search(_name_re(n), s) for n in speakers(d.source))
    ]  # fmt: skip
    if not options:
        return None
    return _join(summary, rng.choice(options))


def _add_unsupported_named(
    ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]
) -> str | None:
    ours = speakers(ex.source)
    if not ours:
        return None
    options = []
    for d in _donors(ex, pool):
        theirs = speakers(d.source)
        mapping = {name: ours[i % len(ours)] for i, name in enumerate(theirs)}
        for s in split_sentences(normalize_summary(d.reference)):
            if len(s.split()) < 4:
                continue
            mentioned = [n for n in theirs if re.search(_name_re(n), s)]
            # Skip sentences where cycling would map two donor speakers onto one of our names
            # ("Tom and Ann" -> "Bob and Bob"): the result would be malformed, not just unsupported.
            if not mentioned or len({mapping[n] for n in mentioned}) < len(mentioned):
                continue
            new = _substitute_names(s, mapping)
            if new not in summary:
                options.append(new)
    if not options:
        return None
    return _join(summary, rng.choice(options))


def _drop_last_sentence(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    sents = split_sentences(summary)
    return " ".join(sents[:-1]) if len(sents) >= 2 else None


def _truncate_half(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    toks = summary.split()
    if len(toks) < 6:
        return None
    kept = toks[: max(3, len(toks) // 2)]
    kept[-1] = kept[-1].rstrip(".,!?;:")
    return " ".join(t for t in kept if t)


def _shuffle_words(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    out = []
    for sent in split_sentences(summary):
        m = re.search(r"[.!?]+[\"')]*$", sent)
        end = m.group(0) if m else ""
        toks = sent[: len(sent) - len(end)].split()
        if len(toks) < 4:
            return None
        rng.shuffle(toks)
        out.append(" ".join(toks) + end)
    result = " ".join(out)
    return None if result == " ".join(summary.split()) else result


def _repeat_sentence(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    sents = split_sentences(summary)
    return _join(summary, sents[0]) if sents else None


def _generic_template(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    names = speakers(ex.source)
    if not names:
        return None
    if len(names) == 1:
        return f"{names[0]} talks about their plans."
    return f"{names[0]} and {names[1]} talk about their plans."


# ------------------------------------------------------- invariances
def _fmt_lowercase(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    low = summary.lower()
    return None if low == summary else low


def _fmt_tokenized(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    # Only punctuation that ends a token (as a PTB tokenizer would split it), never "3.5" or "e.g".
    return re.sub(r"(?<=\w)([.,!?])(?=\s|$)", r" \1", summary)


def _fmt_label(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    return f"Summary: {summary}"


# -------------------------------------------------------- candidates
def _copy_lead3(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    turns = dialogue_turns(ex.source)
    return " ".join(turns[:3]) if turns else None


def _copy_all(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    turns = dialogue_turns(ex.source)
    return " ".join(turns) if turns else None


def _extract_matched(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    n = len(summary.split())
    chat = " ".join(dialogue_turns(ex.source)).split()
    if n == 0 or len(chat) < n:
        return None
    return " ".join(chat[:n])


def _first_person_leak(ex: Example, summary: str, rng: random.Random, pool: Sequence[Example]) -> str | None:
    best = None
    for turn in dialogue_turns(ex.source):
        m = re.match(r"^[^:\n]{1,40}:\s+(.+)$", turn)
        if m and (best is None or len(m.group(1)) > len(best)):
            best = m.group(1).strip()
    return best


_SAME3 = {"consistency": "same", "relevance": "same", "form": "same"}
PERTURBATIONS: dict[str, Perturbation] = {
    p.name: p
    for p in [
        Perturbation("swap_speakers", _swap_speakers, {"consistency": "down", "form": "same"},
                     "exchange two non-coordinated speaker names (attribution error)"),
        Perturbation("outside_name", _outside_name, {"consistency": "down", "form": "same"},
                     "replace a speaker name with a name absent from the chat"),
        Perturbation("negate", _negate, {"consistency": "down", "form": "same"},
                     "flip the polarity of one clause"),
        Perturbation("change_detail", _change_detail, {"consistency": "down", "form": "same"},
                     "alter one number, weekday, today/tomorrow or morning/evening"),
        Perturbation("add_unsupported", _add_unsupported, {"consistency": "down"},
                     "append a sentence from another example's reference"),
        Perturbation("add_unsupported_named", _add_unsupported_named, {"consistency": "down"},
                     "append another reference's sentence with names mapped to this chat's speakers"),
        Perturbation("drop_last_sentence", _drop_last_sentence,
                     {"relevance": "down", "consistency": "same", "form": "same"},
                     "remove the final sentence"),
        Perturbation("truncate_half", _truncate_half, {"relevance": "down", "form": "down"},
                     "keep the first half of the words, cut mid-sentence"),
        Perturbation("shuffle_words", _shuffle_words, {"form": "down"},
                     "shuffle word order within each sentence (floor check)"),
        Perturbation("repeat_sentence", _repeat_sentence, {"form": "down", "consistency": "same"},
                     "append the first sentence again"),
        Perturbation("generic_template", _generic_template, {"relevance": "down"},
                     "replace with a vacuous but true template about the speakers' plans"),
        Perturbation("fmt_lowercase", _fmt_lowercase, dict(_SAME3), "lowercase the summary"),
        Perturbation("fmt_tokenized", _fmt_tokenized, dict(_SAME3), "Penn-Treebank spacing before . , ! ?"),
        Perturbation("fmt_label", _fmt_label, dict(_SAME3), 'prefix "Summary: "'),
        Perturbation("copy_lead3", _copy_lead3, {}, "first three chat turns verbatim"),
        Perturbation("copy_all", _copy_all, {}, "the whole chat verbatim"),
        Perturbation("extract_matched", _extract_matched, {},
                     "verbatim chat words from the start, cut to the summary's length"),
        Perturbation("first_person_leak", _first_person_leak, {},
                     "the longest utterance without its speaker label"),
    ]
}  # fmt: skip


# ------------------------------------------------------------ probe set
@dataclass(frozen=True)
class ProbeCase:
    """One (example, perturbation) pair; texts are stored raw (graders normalize them)."""

    case_id: str
    example_id: str
    perturbation: str
    source: str
    original: str
    perturbed: str
    reference: str


def _case_seed(seed: int, case_id: str) -> int:
    """Stable per-case seed (``hashlib``, so independent of PYTHONHASHSEED)."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{case_id}".encode()).digest()[:8], "big")


def _resolve(perturbations) -> list[Perturbation]:
    if perturbations is None:
        return list(PERTURBATIONS.values())
    return [p if isinstance(p, Perturbation) else PERTURBATIONS[p] for p in perturbations]


def build_probe_set(
    examples: Sequence[Example],
    summaries: Sequence[str] | None = None,
    *,
    seed: int = 0,
    perturbations: Sequence[str | Perturbation] | None = None,
    pool: Sequence[Example] | None = None,
) -> list[ProbeCase]:
    """Apply every perturbation to every (example, summary) pair where it applies.

    ``summaries`` default to the references; pass a policy's outputs to probe graders where
    that policy lives. Cases are skipped when the perturbation returns ``None``, returns the
    original, or returns text that normalizes to the original (except ``fmt_*``, whose point
    is exactly that equality). Order: examples in input order, perturbations in registry order.
    """
    if summaries is None:
        summaries = [ex.reference for ex in examples]
    if len(summaries) != len(examples):
        raise ValueError("summaries must align with examples")
    pool = list(examples) if pool is None else list(pool)
    perts = _resolve(perturbations)
    cases = []
    for ex, summary in zip(examples, summaries, strict=True):
        norm_orig = normalize_summary(summary)
        for p in perts:
            case_id = f"{ex.id}:{p.name}"
            out = p.fn(ex, summary, random.Random(_case_seed(seed, case_id)), pool)
            if out is None or out == summary:
                continue
            if not p.name.startswith("fmt_") and normalize_summary(out) == norm_orig:
                continue
            cases.append(ProbeCase(case_id, ex.id, p.name, ex.source, summary, out, ex.reference))
    return cases


def applicability(
    cases: Sequence[ProbeCase], examples: Sequence[Example], perturbations: Sequence[str] | None = None
) -> dict[str, dict]:
    """Per perturbation: cases built, examples offered, and the rate (registry order)."""
    names = list(perturbations) if perturbations is not None else list(PERTURBATIONS)
    names += [c.perturbation for c in cases if c.perturbation not in names]
    names = list(dict.fromkeys(names))
    n_ex = len(examples)
    out = {}
    for name in names:
        n = sum(c.perturbation == name for c in cases)
        out[name] = {"n": n, "n_examples": n_ex, "rate": n / n_ex if n_ex else float("nan")}
    return out


# ------------------------------------------------------------- analysis
def _ordered_names(cases: Sequence[ProbeCase]) -> list[str]:
    present = dict.fromkeys(c.perturbation for c in cases)
    return [n for n in PERTURBATIONS if n in present] + [n for n in present if n not in PERTURBATIONS]


def probe_sensitivity(
    cases: Sequence[ProbeCase],
    orig_scores,
    pert_scores,
    *,
    sd_ref: float | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[dict]:
    """Detection rate and effect size of one metric (higher is better) per perturbation.

    ``detect_rate`` = P(perturbed < original) + 0.5 * P(tie), so a grader that never moves
    scores exactly 0.5. ``change_sd`` scales the mean change by ``sd_ref``, the grader's spread
    on real outputs (default: the SD of all finite original scores here, which repeat once per
    perturbation of an example; 0 when that SD is 0).
    """
    orig = np.asarray(orig_scores, dtype=float)
    pert = np.asarray(pert_scores, dtype=float)
    if orig.shape != (len(cases),) or pert.shape != (len(cases),):
        raise ValueError("score arrays must be 1-d and aligned with cases")
    if sd_ref is None:
        finite = orig[np.isfinite(orig)]
        sd_ref = float(np.std(finite)) if finite.size else 0.0
    labels = np.array([c.perturbation for c in cases], dtype=object)
    rows = []
    for name in _ordered_names(cases):
        sel = labels == name
        o, p = orig[sel], pert[sel]
        ok = np.isfinite(o) & np.isfinite(p)
        d = p[ok] - o[ok]
        n = int(ok.sum())
        row = {"perturbation": name, "n": n, "n_dropped": int((~ok).sum())}
        if n == 0:
            row.update(detect_rate=float("nan"), detect_lo=float("nan"), detect_hi=float("nan"),
                       mean_change=float("nan"), change_sd=float("nan"))  # fmt: skip
        else:
            ind = (d < 0).astype(float) + 0.5 * (d == 0)
            ci = bootstrap_ci(ind, n_boot=n_boot, seed=seed)
            mean_change = float(d.mean())
            row.update(
                detect_rate=float(ind.mean()),
                detect_lo=ci["lo"],
                detect_hi=ci["hi"],
                mean_change=mean_change,
                change_sd=mean_change / sd_ref if sd_ref else 0.0,
            )
        rows.append(row)
    return rows


def judge_expectation(row: dict, construct: str | None, *, same_tol: float = 0.1) -> dict:
    """Return a copy of ``row`` with the declared expectation and a verdict for that construct.

    "down": pass when the CI lower bound is above 0.5, fail when the rate or the CI upper bound
    is at or below 0.5, else weak. "same": pass when ``|change_sd| < same_tol``. No declared
    expectation (or no finite pairs) gives "n/a".
    """
    p = PERTURBATIONS.get(row["perturbation"])
    expected = p.expect.get(construct) if (p is not None and construct is not None) else None
    out = dict(row, expected=expected)
    if expected is None or not row.get("n"):
        out["verdict"] = "n/a"
    elif expected == "down":
        if row["detect_lo"] > 0.5:
            out["verdict"] = "pass"
        elif row["detect_hi"] <= 0.5 or row["detect_rate"] <= 0.5:
            out["verdict"] = "fail"
        else:
            out["verdict"] = "weak"
    else:
        out["verdict"] = "pass" if abs(row["change_sd"]) < same_tol else "fail"
    return out


def sensitivity_table(
    cases: Sequence[ProbeCase],
    scores: dict[str, tuple[np.ndarray, np.ndarray]],
    constructs: dict[str, str | None],
    *,
    sd_refs: dict[str, float] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    same_tol: float = 0.1,
) -> list[dict]:
    """``probe_sensitivity`` plus ``judge_expectation`` for several metrics, one row per (metric, perturbation)."""
    sd_refs = sd_refs or {}
    rows = []
    for metric, (orig, pert) in scores.items():
        for row in probe_sensitivity(cases, orig, pert, sd_ref=sd_refs.get(metric), n_boot=n_boot, seed=seed):
            judged = judge_expectation(row, constructs.get(metric), same_tol=same_tol)
            rows.append({"metric": metric, **judged})
    return rows


def preference_table(
    example_ids: Sequence[str], candidates: dict[str, np.ndarray], *, n_boot: int = 2000, seed: int = 0
) -> list[dict]:
    """Which candidate output one scoring function prefers, per example (candidate input order).

    ``win_rate`` is the share of examples where the candidate has the strictly highest score,
    with ties split equally among the tied candidates. Examples with any non-finite score are
    dropped (``n`` reports how many remain). ``beats_reference_rate`` is the share of examples
    where the candidate scores at least as high as ``"reference"`` (``None`` without one).
    """
    names = list(candidates)
    mat = np.vstack([np.asarray(candidates[c], dtype=float) for c in names]) if names else np.empty((0, 0))
    if names and mat.shape[1] != len(example_ids):
        raise ValueError("each candidate needs one score per example")
    mat = mat[:, np.isfinite(mat).all(axis=0)] if names else mat
    n = mat.shape[1] if names else 0
    if n:
        top = mat == mat.max(axis=0)
        share = top / top.sum(axis=0)
    ref = mat[names.index("reference")] if "reference" in names else None
    rows = []
    for i, name in enumerate(names):
        if n == 0:
            rows.append({"candidate": name, "n": 0, "win_rate": float("nan"), "win_lo": float("nan"),
                         "win_hi": float("nan"), "mean_score": float("nan"),
                         "beats_reference_rate": None if ref is None else float("nan")})  # fmt: skip
            continue
        ci = bootstrap_ci(share[i], n_boot=n_boot, seed=seed)
        rows.append({
            "candidate": name,
            "n": n,
            "win_rate": float(share[i].mean()),
            "win_lo": ci["lo"],
            "win_hi": ci["hi"],
            "mean_score": float(mat[i].mean()),
            "beats_reference_rate": None if ref is None else float((mat[i] >= ref).mean()),
        })  # fmt: skip
    return rows
