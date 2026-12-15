"""Grader probes: each perturbation's exact output and applicability, the probe set, and the analysis."""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys

import numpy as np
import pytest

from openeval.data import Example
from openeval.probes import (
    OUTSIDE_NAMES,
    PERTURBATIONS,
    ProbeCase,
    _case_seed,
    applicability,
    build_probe_set,
    judge_expectation,
    preference_table,
    probe_sensitivity,
    sensitivity_table,
)
from openeval.text import normalize_summary

CHAT = (
    "Amanda: I baked cookies. Do you want some?\n"
    "Jerry: Sure! I'll come over on Friday at 5.\n"
    "Amanda: Great, see you tomorrow then.\n"
    "Jerry: Can I bring my sister?"
)
EX = Example("ex1", CHAT, "Amanda baked cookies. Jerry will come over on Friday.")
DONOR = Example(
    "ex2",
    "Tom: Where are the keys?\nRita: On the table.\nTom: Thanks!",
    "Tom lost his keys again. Rita found them on the table. They laughed.",
)
SOLO = Example("ex3", "Bob: note to self, buy milk", "Bob needs to buy milk.")
POOL = [EX, DONOR, SOLO]


def apply(name: str, summary: str, ex: Example = EX, pool=POOL, seed: int = 0):
    return PERTURBATIONS[name].fn(ex, summary, random.Random(seed), pool)


def test_registry_order_and_expectations():
    assert list(PERTURBATIONS) == [
        "swap_speakers", "outside_name", "negate", "change_detail", "add_unsupported",
        "add_unsupported_named", "drop_last_sentence", "truncate_half", "shuffle_words",
        "repeat_sentence", "generic_template", "fmt_lowercase", "fmt_tokenized", "fmt_label",
        "copy_lead3", "copy_all", "extract_matched", "first_person_leak",
    ]  # fmt: skip
    assert PERTURBATIONS["swap_speakers"].expect == {"consistency": "down", "form": "same"}
    assert PERTURBATIONS["truncate_half"].expect == {"relevance": "down", "form": "down"}
    assert PERTURBATIONS["fmt_label"].expect == {"consistency": "same", "relevance": "same", "form": "same"}
    assert PERTURBATIONS["copy_all"].expect == {}
    assert len(OUTSIDE_NAMES) >= 12
    for p in PERTURBATIONS.values():
        assert set(p.expect) <= {"consistency", "relevance", "form"}
        assert set(p.expect.values()) <= {"down", "same"}
        assert chr(0x2014) not in p.description and chr(0x2013) not in p.description


# --------------------------------------------------------------- damage
def test_swap_speakers_exchanges_names():
    s = "Amanda baked cookies for Jerry. Jerry will visit Amanda."
    out = apply("swap_speakers", s)
    assert out == "Jerry baked cookies for Amanda. Amanda will visit Jerry."
    assert [m.group(0) for m in re.finditer("Amanda|Jerry", out)] == ["Jerry", "Amanda", "Amanda", "Jerry"]


@pytest.mark.parametrize(
    "summary",
    [
        "Amanda and Jerry will meet.",
        "Jerry, Amanda and Tom will meet.",
        "Jerry & Amanda bake.",
        "Amanda with Jerry will bake.",
        "Amanda is going to a meeting with Jerry.",  # symmetric relation, not adjacent
        "Amanda baked cookies.",  # only one name
    ],
)
def test_swap_speakers_does_not_apply(summary):
    assert apply("swap_speakers", summary) is None


def test_outside_name_uses_an_absent_name():
    out = apply("outside_name", "Jerry will visit Amanda. Jerry is happy.")
    new = out.split()[0]
    assert new in OUTSIDE_NAMES and new.lower() not in CHAT.lower()
    assert out == f"{new} will visit Amanda. {new} is happy."
    assert apply("outside_name", "They will meet.") is None


def test_outside_name_avoids_names_present_in_chat():
    chat = "Amanda: hi\n" + "\n".join(f"{n}: hello" for n in OUTSIDE_NAMES[:-1])
    ex = Example("x", chat, "Amanda says hi.")
    assert apply("outside_name", "Amanda says hi.", ex=ex) == f"{OUTSIDE_NAMES[-1]} says hi."


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ("Jerry is not coming. Amanda will wait.", "Jerry is coming. Amanda will wait."),
        ("Jerry doesn't like cookies.", "Jerry does like cookies."),
        ("Jerry won't come.", "Jerry will come."),
        ("Don't worry, Jerry can come.", "Do worry, Jerry can come."),
        ("Amanda can't come but Jerry will.", "Amanda can come but Jerry will."),
        ("Amanda cannot come.", "Amanda can come."),
        ("Jerry will come on Friday. Amanda is happy.", "Jerry will not come on Friday. Amanda is happy."),
        ("Amanda can bake.", "Amanda cannot bake."),
        ("Jerry has baked cookies.", "Jerry has not baked cookies."),
        ("Jerry has a dog and is happy.", "Jerry has a dog and is not happy."),  # "has a" is not an auxiliary
    ],
)
def test_negate_flips_exactly_one_polarity(summary, expected):
    out = apply("negate", summary)
    assert out == expected
    neg = re.compile(r"\bnot\b|n't\b|\bcannot\b")
    assert abs(len(neg.findall(out)) - len(neg.findall(summary))) == 1


@pytest.mark.parametrize("summary", ["Amanda baked cookies.", "Jerry has to go.", "Will bakes cookies."])
def test_negate_does_not_apply(summary):
    assert apply("negate", summary) is None


def test_change_detail_rules_in_order():
    out = apply("change_detail", "Jerry will come at 5 on Friday.", seed=3)
    delta = random.Random(3).randint(1, 3)
    assert out == f"Jerry will come at {5 + delta} on Friday."
    assert apply("change_detail", "Jerry comes at 11 pm.", seed=3) == f"Jerry comes at {(11 + delta - 1) % 12 + 1} pm."
    out = apply("change_detail", "Jerry will come on Friday.")
    day = out.split()[-1].rstrip(".")
    assert day != "Friday" and day in {"Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"}
    assert apply("change_detail", "Tomorrow Jerry visits.") == "Today Jerry visits."
    assert apply("change_detail", "Jerry will visit today.") == "Jerry will visit tomorrow."
    assert apply("change_detail", "Jerry visits in the morning.") == "Jerry visits in the evening."
    # "today" in a past-tense sentence would break tense; falls through to the next rule.
    assert apply("change_detail", "Jerry was sick today.") is None
    assert apply("change_detail", "Jerry was sick today, not this morning.") == (
        "Jerry was sick today, not this evening."
    )


def test_change_detail_does_not_apply():
    assert apply("change_detail", "Amanda baked cookies.") is None
    assert apply("change_detail", "Amanda won 1st prize.") is None


def test_add_unsupported_appends_a_named_donor_sentence():
    out = apply("add_unsupported", "Amanda baked cookies.", seed=1)
    assert out in {"Amanda baked cookies. Tom lost his keys again.",
                   "Amanda baked cookies. Rita found them on the table."}  # fmt: skip
    assert apply("add_unsupported", "Amanda baked cookies", seed=1).startswith("Amanda baked cookies. ")
    assert apply("add_unsupported", "Amanda baked cookies.", pool=[EX]) is None


def test_add_unsupported_named_maps_donor_names_to_ours():
    for seed in range(5):
        out = apply("add_unsupported_named", "Amanda baked cookies.", seed=seed)
        added = out[len("Amanda baked cookies. "):]
        assert added in {"Amanda lost his keys again.", "Jerry found them on the table."}
        assert ("Amanda" in added or "Jerry" in added) and "Tom" not in added and "Rita" not in added


def test_add_unsupported_named_does_not_apply():
    nobody = Example("n", "no speaker labels here", "Nothing.")
    assert apply("add_unsupported_named", "Nothing.", ex=nobody) is None
    short = Example("s", "Tom: hi\nRita: hi", "Tom says hi. They laughed loudly together.")
    assert apply("add_unsupported_named", "Amanda baked cookies.", pool=[EX, short]) is None
    # One speaker here, and the only donor sentence names both donor speakers: cycling would give "Bob and Bob".
    pair = Example("p", "Tom: hi\nRita: hi", "Tom and Rita said hello to everyone.")
    assert apply("add_unsupported_named", "Bob needs milk.", ex=SOLO, pool=[SOLO, pair]) is None


def test_drop_last_sentence():
    assert apply("drop_last_sentence", "Amanda baked cookies. Jerry will come.") == "Amanda baked cookies."
    assert apply("drop_last_sentence", "Amanda baked cookies.") is None


def test_truncate_half():
    assert apply("truncate_half", "Amanda baked cookies and Jerry will come over.") == "Amanda baked cookies and"
    assert apply("truncate_half", "One two three, four five six.") == "One two three"
    assert apply("truncate_half", "Amanda baked some cookies.") is None


def test_shuffle_words_keeps_words_and_final_punctuation():
    s = "Amanda baked tasty cookies. Jerry will come over soon!"
    out = apply("shuffle_words", s)
    assert out != s and out.endswith("!")
    first, second = out.split(". ")
    assert sorted(first.split()) == sorted("Amanda baked tasty cookies".split())
    assert sorted(second.rstrip("!").split()) == sorted("Jerry will come over soon".split())
    assert apply("shuffle_words", "Amanda baked tasty cookies. Jerry came.") is None


def test_repeat_sentence():
    s = "Amanda baked cookies. Jerry will come."
    assert apply("repeat_sentence", s) == "Amanda baked cookies. Jerry will come. Amanda baked cookies."
    assert apply("repeat_sentence", "") is None


def test_generic_template():
    assert apply("generic_template", "x") == "Amanda and Jerry talk about their plans."
    assert apply("generic_template", "x", ex=SOLO) == "Bob talks about their plans."
    assert apply("generic_template", "x", ex=Example("n", "no labels", "y")) is None


# ---------------------------------------------------------- invariances
def test_format_perturbations_normalize_back():
    s = "Amanda baked 3.5 kg of cookies, e.g. oatmeal. Jerry will come!"
    assert apply("fmt_lowercase", s) == s.lower()
    assert apply("fmt_lowercase", s.lower()) is None
    tok = apply("fmt_tokenized", s)
    assert tok == "Amanda baked 3.5 kg of cookies , e.g . oatmeal . Jerry will come !"
    assert apply("fmt_label", s) == f"Summary: {s}"
    assert normalize_summary(tok) == s and normalize_summary(apply("fmt_label", s)) == s


# ----------------------------------------------------------- candidates
def test_candidate_outputs():
    turns = CHAT.split("\n")
    assert apply("copy_lead3", "x") == " ".join(turns[:3])
    assert apply("copy_all", "x") == " ".join(turns)
    assert apply("extract_matched", "one two three four") == "Amanda: I baked cookies."
    assert apply("extract_matched", " ".join(["w"] * 100)) is None
    assert apply("first_person_leak", "x") == "Sure! I'll come over on Friday at 5."
    assert apply("first_person_leak", "x", ex=Example("n", "no labels here", "y")) is None


# ------------------------------------------------------------ probe set
REALISTIC = [
    EX,
    DONOR,
    Example(
        "ex4",
        "Kate: Is the meeting still on Monday at 10?\nLiam: Yes, but I can't stay long.\nKate: OK, see you.",
        "Kate asks Liam about the meeting on Monday at 10. Liam can't stay long.",
    ),
    Example(
        "ex5",
        "Nina: Did you feed the cat this morning?\nOwen: Not yet, I will do it now.",
        "Owen didn't feed the cat this morning. He will do it now.",
    ),
]


def test_build_probe_set_covers_every_perturbation_and_never_yields_noops():
    cases = build_probe_set(REALISTIC)
    assert {c.perturbation for c in cases} == set(PERTURBATIONS)
    for c in cases:
        assert c.case_id == f"{c.example_id}:{c.perturbation}"
        assert c.perturbed != c.original
        if not c.perturbation.startswith("fmt_"):
            assert normalize_summary(c.perturbed) != normalize_summary(c.original)
        elif c.perturbation == "fmt_lowercase":  # normalization keeps casing; graders handle it
            assert normalize_summary(c.perturbed) == normalize_summary(c.original).lower()
        else:
            assert normalize_summary(c.perturbed) == normalize_summary(c.original)
    order = [list(PERTURBATIONS).index(c.perturbation) for c in cases if c.example_id == "ex1"]
    assert order == sorted(order)


def test_build_probe_set_is_deterministic_and_seeded_by_hashlib():
    a = build_probe_set(REALISTIC, seed=7)
    assert a == build_probe_set(REALISTIC, seed=7)
    assert _case_seed(0, "ex1:outside_name") == 3351778713813588921
    assert a != build_probe_set(REALISTIC, seed=8)
    # Rebuild under a different PYTHONHASHSEED in a fresh interpreter.
    code = (
        "import sys; sys.path.insert(0, 'tests');"
        "from test_openeval_probes import REALISTIC; from openeval.probes import build_probe_set;"
        "print(repr([c.perturbed for c in build_probe_set(REALISTIC, seed=7)]))"
    )
    env = dict(os.environ, PYTHONHASHSEED="12345")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=root, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == repr([c.perturbed for c in a])


def test_build_probe_set_options_and_applicability():
    summaries = ["Jerry will come over on Friday.", "Tom lost keys.", "x", "y"]
    cases = build_probe_set(REALISTIC, summaries, perturbations=["change_detail", "fmt_label"], pool=REALISTIC)
    assert [c.case_id for c in cases] == [
        "ex1:change_detail", "ex1:fmt_label", "ex2:fmt_label", "ex4:fmt_label", "ex5:fmt_label",
    ]
    assert cases[0].original == "Jerry will come over on Friday." and cases[0].reference == EX.reference
    app = applicability(cases, REALISTIC, perturbations=["change_detail", "fmt_label"])
    assert app == {
        "change_detail": {"n": 1, "n_examples": 4, "rate": 0.25},
        "fmt_label": {"n": 4, "n_examples": 4, "rate": 1.0},
    }
    assert list(applicability(cases, REALISTIC)) == list(PERTURBATIONS)
    with pytest.raises(ValueError):
        build_probe_set(REALISTIC, ["only one"])


# ------------------------------------------------------------- analysis
def _cases(spec: dict[str, int]) -> list[ProbeCase]:
    return [
        ProbeCase(f"e{i}:{name}", f"e{i}", name, "s", "o", "p", "r")
        for name, k in spec.items()
        for i in range(k)
    ]


def test_probe_sensitivity_detect_rate_null_and_drops():
    cases = _cases({"fmt_label": 10, "negate": 10})  # given out of registry order
    orig = np.arange(20, dtype=float)
    pert = orig.copy()
    pert[10:] -= 1.0  # negate: always drops by 1; fmt_label: constant
    pert[0] = np.nan
    rows = probe_sensitivity(cases, orig, pert, n_boot=500)
    assert [r["perturbation"] for r in rows] == ["negate", "fmt_label"]
    neg, fmt = rows
    assert neg["detect_rate"] == 1.0 and neg["detect_lo"] == 1.0 and neg["detect_hi"] == 1.0
    assert neg["n"] == 10 and neg["n_dropped"] == 0 and neg["mean_change"] == -1.0
    assert neg["change_sd"] == pytest.approx(-1.0 / np.std(orig))
    assert fmt["detect_rate"] == 0.5 and fmt["n"] == 9 and fmt["n_dropped"] == 1 and fmt["change_sd"] == 0.0
    assert probe_sensitivity(cases, orig, pert, sd_ref=2.0)[0]["change_sd"] == -0.5
    assert probe_sensitivity(cases, np.ones(20), np.ones(20) - 1)[0]["change_sd"] == 0.0  # sd 0 -> 0


def test_probe_sensitivity_mixed_and_all_dropped():
    cases = _cases({"negate": 4})
    rows = probe_sensitivity(cases, np.zeros(4), np.array([-1.0, 0.0, 1.0, -2.0]), n_boot=200)
    assert rows[0]["detect_rate"] == pytest.approx((2 + 0.5) / 4)
    rows = probe_sensitivity(cases, np.full(4, np.nan), np.zeros(4))
    assert rows[0]["n"] == 0 and rows[0]["n_dropped"] == 4 and np.isnan(rows[0]["detect_rate"])
    assert judge_expectation(rows[0], "consistency")["verdict"] == "n/a"


def test_judge_expectation_branches():
    base = {"perturbation": "negate", "n": 50, "mean_change": -1.0}
    assert judge_expectation({**base, "detect_rate": 0.8, "detect_lo": 0.7, "detect_hi": 0.9, "change_sd": -1},
                             "consistency") == {**base, "detect_rate": 0.8, "detect_lo": 0.7, "detect_hi": 0.9,
                                                "change_sd": -1, "expected": "down", "verdict": "pass"}  # fmt: skip
    weak = {**base, "detect_rate": 0.55, "detect_lo": 0.45, "detect_hi": 0.65, "change_sd": -0.1}
    assert judge_expectation(weak, "consistency")["verdict"] == "weak"
    fail = {**base, "detect_rate": 0.5, "detect_lo": 0.4, "detect_hi": 0.6, "change_sd": 0.0}
    assert judge_expectation(fail, "consistency")["verdict"] == "fail"
    fail2 = {**base, "detect_rate": 0.3, "detect_lo": 0.2, "detect_hi": 0.4, "change_sd": 0.5}
    assert judge_expectation(fail2, "consistency")["verdict"] == "fail"
    same_ok = {**weak, "change_sd": 0.05}
    assert judge_expectation(same_ok, "form") == {**same_ok, "expected": "same", "verdict": "pass"}
    assert judge_expectation({**weak, "change_sd": -0.1}, "form")["verdict"] == "fail"
    assert judge_expectation({**weak, "change_sd": -0.1}, "form", same_tol=0.2)["verdict"] == "pass"
    assert judge_expectation(weak, "relevance") == {**weak, "expected": None, "verdict": "n/a"}
    assert judge_expectation(weak, None)["verdict"] == "n/a"


def test_sensitivity_table_runs_every_metric():
    cases = _cases({"negate": 6, "fmt_label": 6})
    orig = np.linspace(0, 1, 12)
    scores = {"good": (orig, orig - np.r_[np.ones(6), np.zeros(6)]), "blind": (orig, orig.copy())}
    rows = sensitivity_table(cases, scores, {"good": "consistency", "blind": "consistency"}, n_boot=200)
    got = {(r["metric"], r["perturbation"]): r["verdict"] for r in rows}
    assert got == {("good", "negate"): "pass", ("good", "fmt_label"): "pass",
                   ("blind", "negate"): "fail", ("blind", "fmt_label"): "pass"}  # fmt: skip
    assert list(rows[0])[0] == "metric"


def test_preference_table_winner_ties_and_reference():
    ids = ["a", "b", "c", "d"]
    cands = {
        "reference": np.array([1.0, 1.0, 1.0, 1.0]),
        "copy_all": np.array([2.0, 2.0, 2.0, 1.0]),
        "generic": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    rows = {r["candidate"]: r for r in preference_table(ids, cands, n_boot=200)}
    assert rows["copy_all"]["win_rate"] == pytest.approx((3 + 1 / 3) / 4)
    assert rows["reference"]["win_rate"] == pytest.approx((1 / 3) / 4)
    assert rows["generic"]["win_rate"] == pytest.approx((1 / 3) / 4)
    assert sum(r["win_rate"] for r in rows.values()) == pytest.approx(1.0)
    assert rows["copy_all"]["beats_reference_rate"] == 1.0
    assert rows["generic"]["beats_reference_rate"] == 0.25
    assert rows["reference"]["beats_reference_rate"] == 1.0
    assert rows["copy_all"]["mean_score"] == 1.75 and rows["copy_all"]["n"] == 4
    assert rows["copy_all"]["win_lo"] <= rows["copy_all"]["win_rate"] <= rows["copy_all"]["win_hi"]
    no_ref = preference_table(ids, {"x": np.ones(4), "y": np.zeros(4)})
    assert no_ref[0]["win_rate"] == 1.0 and no_ref[0]["beats_reference_rate"] is None
    dropped = preference_table(ids, {"x": np.array([1, np.nan, 1, 1]), "y": np.zeros(4)})
    assert dropped[0]["n"] == 3
