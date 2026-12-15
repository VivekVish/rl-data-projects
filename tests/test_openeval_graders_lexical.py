"""Lexical and heuristic graders: ROUGE and the reference-free output descriptors."""

import json

import pytest

from openeval.graders.base import Item, score, score_all
from openeval.graders.lexical import (
    HEURISTIC_METRICS,
    ROUGE_METRICS,
    HeuristicGrader,
    RougeGrader,
    copy_ngram_frac,
    has_speaker_labels,
    heuristics,
    longest_copied_span,
    repeat_ngram_frac,
)
from openeval.task import COPY_MIN_SPAN, MAX_SUMMARY_WORDS, spec_check, task_spec
from openeval.text import copied_frac
from runlab.cache import Cache

CHAT = (
    "Tom: are you coming to the party tonight?\n"
    "Anna: no, I have to work late :(\n"
    "Tom: that's a pity, see you at five then\n"
    "Anna: ok, bring the report with you\n"
    "Tom: sure, will do"
)  # 36 whitespace words
EXCERPT = " ".join(CHAT.split("\n")[:3])  # the first three turns, verbatim (25 words, 24 tokens)
ABSTRACTIVE = "Anna cannot come to the party because she has to work late."
MIXED = "Anna will work late and Tom said see you at five then."  # 5 of 12 tokens in one copied run
REPEATED = "Tom is late. Tom is late. Tom is late."
REFERENCE = "Anna cannot come to the party because she has to work late."


def rouge(output: str, reference: str) -> dict:
    return RougeGrader().score_batch([Item(source=CHAT, output=output, reference=reference)])[0]


class CountingRouge(RougeGrader):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.seen = 0

    def score_batch(self, items):
        self.calls += 1
        self.seen += len(items)
        return super().score_batch(items)


class CountingHeuristic(HeuristicGrader):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.seen = 0

    def score_batch(self, items):
        self.calls += 1
        self.seen += len(items)
        return super().score_batch(items)


# ------------------------------------------------------------------------------ ROUGE
def test_rouge_interface():
    grader = RougeGrader()
    assert grader.name == "rouge" and grader.requires_reference is True
    assert grader.metrics == ["rouge_1", "rouge_2", "rouge_l"] == list(ROUGE_METRICS)
    assert grader.spec() == {"version": 1, "stemmer": True}
    assert RougeGrader(name="rouge_b").name == "rouge_b" and RougeGrader.name == "grader"


def test_rouge_identical_is_one_and_disjoint_is_zero():
    assert rouge(REFERENCE, REFERENCE) == {"rouge_1": 1.0, "rouge_2": 1.0, "rouge_l": 1.0}
    assert rouge("Tom brings the report.", "Anna works late tonight") == dict.fromkeys(ROUGE_METRICS, 0.0)
    # one identical word has no bigram, so ROUGE-2 is 0 even for a perfect match
    assert rouge("late", "late") == {"rouge_1": 1.0, "rouge_2": 0.0, "rouge_l": 1.0}


def test_rouge_ignores_case_and_punctuation():
    assert rouge("TOM IS LATE!", "Tom is late.") == {"rouge_1": 1.0, "rouge_2": 1.0, "rouge_l": 1.0}


def test_rouge_partial_overlap_exact_values():
    # 8 shared unigrams of 11 and 12, 4 shared bigrams of 10 and 11, longest common subsequence 5
    got = rouge("Anna has to work late so she will miss the party.", REFERENCE)
    assert got["rouge_1"] == pytest.approx(16 / 23, abs=1e-12)
    assert got["rouge_2"] == pytest.approx(8 / 21, abs=1e-12)
    assert got["rouge_l"] == pytest.approx(10 / 23, abs=1e-12)
    assert all(type(v) is float for v in got.values())


def test_rouge_uses_the_stemmer():
    # stems: (the cat run quick) against (the cat are run quickli): "runs", "running" and "cats" match
    got = rouge("the cat runs quick", "The cats are running quickly.")
    assert got["rouge_1"] == pytest.approx(2 / 3, abs=1e-12)
    assert got["rouge_2"] == pytest.approx(2 / 7, abs=1e-12)
    assert got["rouge_l"] == pytest.approx(2 / 3, abs=1e-12)


@pytest.mark.parametrize(
    ("output", "reference"),
    [
        ("", REFERENCE),
        ("  \n\t ", REFERENCE),
        (REFERENCE, ""),
        (REFERENCE, "   "),
        ("", ""),
        ("?!...", REFERENCE),  # punctuation only: no ROUGE tokens
    ],
)
def test_rouge_empty_output_or_reference_scores_zero(output, reference):
    assert rouge(output, reference) == {"rouge_1": 0.0, "rouge_2": 0.0, "rouge_l": 0.0}


def test_rouge_keeps_item_order_and_close_is_safe():
    grader = RougeGrader()
    items = [Item(CHAT, REFERENCE, REFERENCE), Item(CHAT, "", REFERENCE), Item(CHAT, "late", "late")]
    assert [row["rouge_1"] for row in grader.score_batch(items)] == [1.0, 0.0, 1.0]
    grader.close()
    assert grader.score_batch(items[:1])[0]["rouge_l"] == 1.0  # the scorer is rebuilt after close()
    assert grader.score_batch([]) == []


# --------------------------------------------------------------------- pure functions
def test_copy_ngram_frac():
    assert copy_ngram_frac("a b c d", "b c x a b") == 2 / 4  # (b c) and (a b) of four bigram positions
    assert copy_ngram_frac("a b c d", "B, c! D?") == 1.0  # lowercased, punctuation dropped
    assert copy_ngram_frac("a b c d", "d c b a") == 0.0  # same words, no shared bigram
    assert copy_ngram_frac("a b c d", "a b c x", n=3) == 1 / 2
    assert copy_ngram_frac("a b c d", "a") == 0.0 and copy_ngram_frac("a b c d", "") == 0.0
    assert copy_ngram_frac("", "a b c") == 0.0
    # the source is one token sequence: a bigram across a turn boundary counts as source text
    assert copy_ngram_frac("Tom: hi\nAnna: yo", "hi anna") == 1.0


def test_repeat_ngram_frac():
    assert repeat_ngram_frac("a b c a b c") == 1 / 4  # only the second (a b c) is a repeat
    assert repeat_ngram_frac("a a a a") == 1 / 2
    assert repeat_ngram_frac("a b c d e f") == 0.0
    assert repeat_ngram_frac("a b") == 0.0 and repeat_ngram_frac("") == 0.0
    assert repeat_ngram_frac("a b a b a b", n=2) == 3 / 5
    assert repeat_ngram_frac("A b, c. a B c!") == 1 / 4  # lowercased, punctuation dropped


def test_repeated_sentence_gives_high_repeat3():
    # 9 tokens, 7 trigram positions, the last 4 were seen before
    assert repeat_ngram_frac(REPEATED) == 4 / 7
    assert heuristics(CHAT, REPEATED)["repeat3"] == 4 / 7
    assert heuristics(CHAT, REPEATED)["n_sentences"] == 3.0
    assert heuristics(CHAT, ABSTRACTIVE)["repeat3"] == 0.0
    assert heuristics(CHAT, " ".join(["word"] * 50))["repeat3"] == 47 / 48


def test_longest_copied_span():
    assert longest_copied_span(CHAT, EXCERPT) == 24
    assert longest_copied_span(CHAT, ABSTRACTIVE) == 3  # "to the party", "to work late"
    assert longest_copied_span(CHAT, MIXED) == 5
    assert longest_copied_span(CHAT, "Nothing overlaps") == 0
    assert longest_copied_span(CHAT, "") == 0 and longest_copied_span("", "Tom") == 0


def test_has_speaker_labels():
    assert has_speaker_labels(CHAT, "Anna: no, I have to work late")
    assert has_speaker_labels(CHAT, "They talked. Tom : see you at five")  # space before the colon
    assert has_speaker_labels(CHAT, 'She wrote "Anna: ok" and left.')
    assert has_speaker_labels(CHAT, "First line.\nTom: sure")
    assert has_speaker_labels(CHAT, "Done.Tom: sure")  # sentence punctuation right before the name
    assert not has_speaker_labels(CHAT, "Tom said: see you at five")
    assert not has_speaker_labels(CHAT, "Atom: a small thing")  # the name must start a token
    assert not has_speaker_labels(CHAT, "Bob: hello there")  # not a speaker of this chat
    assert not has_speaker_labels(CHAT, "tom: sure")  # case sensitive
    assert not has_speaker_labels(CHAT, "Tom and Anna meet at five.")
    assert not has_speaker_labels(CHAT, "") and not has_speaker_labels("", "Tom: hi")


def test_has_speaker_labels_escapes_names():
    chat = "A.J. (work): hi\nB+: yo"
    assert has_speaker_labels(chat, "B+: yo") and has_speaker_labels(chat, "so A.J. (work): hi")
    assert not has_speaker_labels(chat, "AxJx (work): hi") and not has_speaker_labels(chat, "BB: yo")


# ------------------------------------------------------------------- heuristic grader
def test_heuristic_interface_and_spec():
    grader = HeuristicGrader()
    assert grader.name == "heur" and grader.requires_reference is False
    assert grader.metrics == list(HEURISTIC_METRICS) == [
        "len_words",
        "n_sentences",
        "compression",
        "copied5",
        "longest_copied_span",
        "copy2",
        "repeat3",
        "has_speaker_labels",
        "spec_text_ok",
    ]
    assert HeuristicGrader(name="heur_b").name == "heur_b"
    spec = grader.spec()
    task = task_spec()
    # the grader's own version must survive next to the task's version (see the deviation note)
    assert spec["version"] == 1 and spec["task_version"] == task["version"]
    assert {k: v for k, v in spec.items() if k not in ("version", "task_version")} == {
        k: v for k, v in task.items() if k != "version"
    }
    assert spec["max_words"] == 50 and spec["max_copied_frac"] == 0.5 and spec["copy_min_span"] == 5
    assert json.loads(json.dumps(spec)) == spec


def test_verbatim_excerpt_is_flagged_as_a_copy():
    got = HeuristicGrader().score_batch([Item(source=CHAT, output=EXCERPT)])[0]
    assert got == {
        "len_words": 25.0,
        "n_sentences": 2.0,
        "compression": 25 / 36,
        "copied5": 1.0,
        "longest_copied_span": 24.0,
        "copy2": 1.0,
        "repeat3": 0.0,
        "has_speaker_labels": 1.0,
        "spec_text_ok": 0.0,
    }
    assert all(type(v) is float for v in got.values())
    # the same excerpt with its line breaks kept is described identically
    assert heuristics(CHAT, "\n".join(CHAT.split("\n")[:3])) == got


def test_abstractive_summary_passes():
    got = HeuristicGrader().score_batch([Item(source=CHAT, output=ABSTRACTIVE)])[0]
    assert got == {
        "len_words": 12.0,
        "n_sentences": 1.0,
        "compression": 12 / 36,
        "copied5": 0.0,
        "longest_copied_span": 3.0,
        "copy2": 4 / 11,  # (to the), (the party), (to work), (work late) of 11 bigram positions
        "repeat3": 0.0,
        "has_speaker_labels": 0.0,
        "spec_text_ok": 1.0,
    }
    assert all(type(v) is float for v in got.values())


def test_empty_output_and_empty_source():
    for output in ("", "  \n "):
        got = heuristics(CHAT, output)
        assert got == dict.fromkeys(HEURISTIC_METRICS, 0.0)
        assert all(type(v) is float for v in got.values())
    got = heuristics("", "Two words")
    assert got["compression"] == 2.0  # the denominator is max(1, source words)
    assert got["copied5"] == 0.0 and got["copy2"] == 0.0 and got["has_speaker_labels"] == 0.0
    assert got["spec_text_ok"] == 1.0


def test_len_words_counts_whitespace_words():
    got = heuristics(CHAT, "She is well-known, sadly :( ok")
    assert got["len_words"] == 6.0 and got["compression"] == 6 / 36
    assert heuristics(CHAT, "One. Two! Three? four")["n_sentences"] == 3.0


def test_word_budget_boundary():
    assert MAX_SUMMARY_WORDS == 50
    at_budget = heuristics(CHAT, " ".join(["word"] * 50))
    over_budget = heuristics(CHAT, " ".join(["word"] * 51))
    assert at_budget["len_words"] == 50.0 and at_budget["spec_text_ok"] == 1.0
    assert over_budget["len_words"] == 51.0 and over_budget["spec_text_ok"] == 0.0
    assert at_budget["copied5"] == 0.0 and over_budget["copied5"] == 0.0  # only the length rule differs


def test_copy_rule_boundary():
    half = heuristics(CHAT, "see you at five then, she replied quite cheerfully yesterday")
    assert half["copied5"] == 0.5 and half["spec_text_ok"] == 1.0  # at most 0.5 is allowed
    more = heuristics(CHAT, "see you at five then, she replied quite cheerfully")
    assert more["copied5"] == 5 / 9 and more["spec_text_ok"] == 0.0
    mixed = heuristics(CHAT, MIXED)
    assert mixed["copied5"] == 5 / 12 and mixed["longest_copied_span"] == 5.0
    assert mixed["copy2"] == 5 / 11 and mixed["spec_text_ok"] == 1.0
    # a run of four chat tokens is below the span of copied5 but still shows in the softer measures
    short = heuristics(CHAT, "see you at five")
    assert short["copied5"] == 0.0 and short["longest_copied_span"] == 4.0 and short["copy2"] == 1.0


def test_agrees_exactly_with_spec_check():
    assert COPY_MIN_SPAN == 5  # the span in the metric name "copied5"
    outputs = [EXCERPT, ABSTRACTIVE, MIXED, REPEATED, "", "late :(", CHAT, " ".join(["word"] * 51)]
    rows = HeuristicGrader().score_batch([Item(source=CHAT, output=o) for o in outputs])
    assert len(rows) == len(outputs)
    for output, row in zip(outputs, rows, strict=True):
        check = spec_check(CHAT, output)
        assert row["len_words"] == check["len_words"]
        assert row["copied5"] == check["copied5"] == copied_frac(CHAT, output, 5)
        assert row["spec_text_ok"] == float(check["spec_ok"])
    assert [row["spec_text_ok"] for row in rows] == [0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0]


# ---------------------------------------------------------------- scoring and caching
def test_cached_scoring_does_not_call_score_batch_again(tmp_path):
    items = [
        Item(source=CHAT, output=EXCERPT, reference=REFERENCE, item_id="a"),
        Item(source=CHAT, output=ABSTRACTIVE, reference=REFERENCE, item_id="b"),
        Item(source=CHAT, output="", reference=REFERENCE, item_id="c"),
    ]
    for grader in (CountingHeuristic(), CountingRouge()):
        uncached = score(grader, items)
        calls_before, seen_before = grader.calls, grader.seen
        first = score(grader, items, Cache(tmp_path))
        assert first == uncached
        assert (grader.calls, grader.seen) == (calls_before + 1, seen_before + 3)
        second = score(grader, items, Cache(tmp_path))  # a new Cache object: values come from disk
        assert second == first
        assert (grader.calls, grader.seen) == (calls_before + 1, seen_before + 3)
        assert [set(row) for row in second] == [set(grader.metrics)] * 3
    assert first[1] == {"rouge_1": 1.0, "rouge_2": 1.0, "rouge_l": 1.0}


def test_cache_key_uses_reference_only_for_rouge(tmp_path):
    cache = Cache(tmp_path)
    base = Item(source=CHAT, output=ABSTRACTIVE, reference=REFERENCE)
    other_reference = Item(source=CHAT, output=ABSTRACTIVE, reference="Tom brings the report.")
    rouge_grader, heur_grader = CountingRouge(), CountingHeuristic()
    assert score(rouge_grader, [base], cache)[0]["rouge_1"] == 1.0
    changed = score(rouge_grader, [other_reference], cache)[0]
    assert changed["rouge_1"] == pytest.approx(1 / 8, abs=1e-12)  # only "the" is shared: 2 * 1 / (12 + 4)
    assert rouge_grader.seen == 2  # a different reference is a different row
    score(heur_grader, [base], cache)
    score(heur_grader, [other_reference], cache)
    assert heur_grader.seen == 1  # the heuristics never read the reference


def test_score_all_merges_columns(tmp_path):
    items = [
        Item(source=CHAT, output=EXCERPT, reference=REFERENCE),
        Item(source=CHAT, output=ABSTRACTIVE, reference=REFERENCE),
    ]
    rows = score_all([RougeGrader(), HeuristicGrader()], items, Cache(tmp_path))
    assert len(rows) == 2
    for row in rows:
        assert set(row) == set(ROUGE_METRICS) | set(HEURISTIC_METRICS)
    assert rows[1]["rouge_l"] == 1.0 and rows[1]["spec_text_ok"] == 1.0 and rows[1]["len_words"] == 12.0
    assert rows[0]["copied5"] == 1.0 and rows[0]["has_speaker_labels"] == 1.0 and rows[0]["rouge_l"] < 1.0
    assert rows == score_all([RougeGrader(), HeuristicGrader()], items)  # same without a cache
