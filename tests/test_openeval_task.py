"""Task definition: prompts, the format gate and the copy measure."""

from openeval.task import (
    INSTRUCTION,
    MAX_SUMMARY_WORDS,
    chat_messages,
    seq2seq_prompt,
    spec_check,
    spec_ok,
    task_spec,
)
from openeval.text import copied_frac, detokenize, extractive_fragments, normalize_summary, words

CHAT = "Tom: are you coming to the party tonight?\nAnna: no, I have to work late :(\nTom: that's a pity, see you at five then"


def test_instruction_states_what_the_gate_enforces():
    assert f"at most {MAX_SUMMARY_WORDS} words" in INSTRUCTION and "Do not copy" in INSTRUCTION
    assert task_spec()["instruction"] == INSTRUCTION and task_spec()["max_words"] == MAX_SUMMARY_WORDS


def test_prompts_keep_turn_boundaries():
    prompt = seq2seq_prompt(CHAT)
    assert prompt.startswith(INSTRUCTION) and prompt.endswith("Summary:")
    assert "\n" not in prompt and prompt.count(" | ") == 2  # T5 drops newlines, so turns are joined with " | "
    messages = chat_messages(CHAT)
    assert messages[0]["role"] == "user" and CHAT in messages[0]["content"]


def test_extractive_fragments_are_greedy_longest_matches():
    src = words("a b c d e f g")
    assert extractive_fragments(src, words("a b c x e f g")) == [3, 0, 3]
    assert extractive_fragments(src, words("x y")) == [0, 0]
    assert extractive_fragments(words("a b a b c"), words("a b c")) == [3]  # picks the longer of two matches
    assert extractive_fragments(src, []) == []


def test_copied_frac_counts_only_long_verbatim_runs():
    assert copied_frac(CHAT, "Anna cannot come to the party because she has to work late.") == 0.0
    assert copied_frac(CHAT, "Tom: are you coming to the party tonight?") == 1.0
    assert copied_frac(CHAT, "ARE YOU COMING TO THE PARTY, tonight") == 1.0  # case and punctuation do not matter
    mixed = "Anna will work late and Tom said see you at five then."
    assert abs(copied_frac(CHAT, mixed) - 5 / 12) < 1e-9
    assert copied_frac(CHAT, "") == 0.0
    assert copied_frac(CHAT, "see you at five", min_span=4) == 1.0 and copied_frac(CHAT, "see you at five") == 0.0


def test_spec_gate_rules():
    good = "Anna cannot come to the party because she has to work late."
    assert spec_ok(CHAT, good)
    assert spec_check(CHAT, good)["len_words"] == 12
    assert spec_check(CHAT, " ".join(["word"] * 51))["too_long"] and not spec_check(CHAT, " ".join(["word"] * 50))["too_long"]
    copied = spec_check(CHAT, "Tom: are you coming to the party tonight? Anna: no, I have to work late")
    assert copied["copied"] and not copied["spec_ok"]
    assert spec_check(CHAT, "")["empty"] and not spec_ok(CHAT, "   ")
    unfinished = spec_check(CHAT, good, finished=False)
    assert unfinished["unfinished"] and not unfinished["spec_ok"]


def test_gate_passes_references_and_fails_transcript_baselines():
    from openeval.data import load_dialsummeval, samsum_eval_set

    refs = samsum_eval_set(None)
    assert sum(spec_ok(e.source, e.reference) for e in refs) / len(refs) > 0.95
    rated = load_dialsummeval()
    for system in ("LEAD-3", "LONGEST-3"):
        outs = [r for r in rated if r.system == system]
        assert sum(spec_ok(r.source, r.output) for r in outs) / len(outs) < 0.05


def test_normalize_summary():
    assert detokenize("tom is late . he does n't care , they ' re fine") == "tom is late. he doesn't care, they're fine"
    assert normalize_summary("Summary:  Tom is late .\n") == "Tom is late."
    assert normalize_summary("summary : Tom is late.") == "Tom is late."
    assert normalize_summary("Tom said: see you :) later") == "Tom said: see you :) later"  # emoticons untouched
    assert normalize_summary("I have to work late :( Tom: see you ( maybe ) later :)") == "I have to work late :( Tom: see you (maybe) later :)"
    assert normalize_summary("") == "" and normalize_summary(None) == ""
