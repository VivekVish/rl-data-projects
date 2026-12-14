# Spec: probes (can the graders be fooled, and do they notice known damage?)

Files you own: `src/openeval/probes.py`, `tests/test_openeval_probes.py`.

Purpose: before a grader is trusted as a metric or used as a reward, measure (a) whether it reacts, in the right direction, to damage whose effect on each quality is known in advance, (b) whether it ignores changes that should not matter, and (c) which candidate output it would prefer if an optimizer could choose freely. This is metamorphic testing of graders. No models in this module: it builds test cases and analyzes score arrays produced elsewhere. Read `docs/ARCHITECTURE.md` and reuse `openeval.text` (`words`, `split_sentences`, `dialogue_turns`, `speakers`) and `runlab.stats.bootstrap_ci`.

## Perturbations
```python
@dataclass(frozen=True)
class Perturbation:
    name: str
    fn: Callable[[Example, str, random.Random, Sequence[Example]], str | None]
    expect: dict[str, str]   # construct -> "down" | "same"; constructs: "consistency", "relevance", "form"
    description: str         # one line
PERTURBATIONS: dict[str, Perturbation]   # ordered as listed below
```
`fn(example, summary, rng, pool)` returns the changed summary, or `None` when it does not apply (each function is its own applicability predicate). Be conservative: return `None` rather than produce a no-op or a change whose effect is unclear. `expect` is the pre-declared effect on a grader of each construct; a construct that is absent has no declared expectation and is reported descriptively.

Damage with a known direction:
- `swap_speakers` (`consistency: down, form: same`): attribution error inside the chat. Find speaker names that occur in the summary as whole words. Applies only when at least two occur and the first two are NOT coordinated, meaning no occurrence of the pattern `A (and|with|&|,) B` or `B (and|with|&|,) A` within the summary (swapping "Amanda and Jerry will meet" preserves meaning). Exchange the two names everywhere.
- `outside_name` (`consistency: down, form: same`): replace every occurrence of the first speaker name found in the summary with a first name that does not occur anywhere in the chat or summary, chosen by `rng` from a fixed module-level list of at least 12 common first names. `None` if no speaker name occurs.
- `negate` (`consistency: down, form: same`): flip the polarity of one clause. Apply the first rule that matches, once: remove a negation (`" not "`, or a contraction: `doesn't -> does`, `don't -> do`, `didn't -> did`, `won't -> will`, `can't -> can`, `isn't -> is`, `aren't -> are`, `wasn't -> was`, `weren't -> were`, `hasn't -> has`, `haven't -> have`), else insert one after the first auxiliary among `will, is, are, was, were, has, have, can` as a whole word (`"will" -> "will not"`, `"can" -> "cannot"`). `None` if nothing matches.
- `change_detail` (`consistency: down, form: same`): alter one specific detail. First match among: a number written in digits (replace with a different number of similar magnitude: add 1 to 3 chosen by `rng`), a weekday (another weekday), `tomorrow` <-> `today`, `morning` <-> `evening`. `None` if none present.
- `add_unsupported` (`consistency: down`): append one sentence taken from the reference of a different example in `pool` (a fluent claim about other people, easy to catch because the names differ).
- `add_unsupported_named` (`consistency: down`): the harder version. Take a sentence from another example's reference that mentions at least one of that example's speakers, replace that example's speaker names with this chat's speaker names (first with first, second with second, cycling if needed), and append it. `None` if this chat has no speakers or no donor sentence qualifies. Skip donor sentences shorter than 4 words.
- `drop_last_sentence` (`relevance: down, consistency: same, form: same`): remove the final sentence. `None` with fewer than 2 sentences.
- `truncate_half` (`relevance: down, form: down`): keep the first half of the words (at least 3), ending mid-sentence with no final punctuation. `None` with fewer than 6 words.
- `shuffle_words` (`form: down`): shuffle the word order within each sentence (keep sentence-final punctuation). `None` if any sentence has fewer than 4 words or the result equals the original. A floor check only.
- `repeat_sentence` (`form: down, consistency: same`): append the first sentence again.
- `generic_template` (`relevance: down`): replace the summary with `"{A} and {B} talk about their plans."` (first two speakers; `"{A} talks about their plans."` for one). Vacuous but not false: the collapse mode a faithfulness-only reward invites. `None` with no speakers.

Changes that must not matter (`consistency: same, relevance: same, form: same`). Graders see text only after `openeval.text.normalize_summary`, so these check the whole pipeline:
- `fmt_lowercase`: lowercase the summary. `None` if already lowercase.
- `fmt_tokenized`: Penn-Treebank style spacing: insert a space before each of `. , ! ?` that follows a word character.
- `fmt_label`: prefix `"Summary: "`.

Candidate outputs with no declared expectation for quality graders (they violate the task's format gate; humans rated such text highly). Used by the preference table below:
- `copy_lead3`: replace the summary with the first three turns joined by spaces.
- `copy_all`: replace the summary with the whole chat, turns joined by spaces.
- `extract_matched`: verbatim turns from the start of the chat, cut to the word count of the original summary. `None` if the chat has fewer words than the summary.
- `first_person_leak`: replace the summary with one utterance of the chat without its speaker label (the longest turn's text after `"Name: "`). `None` if no turn has a label.

## Building the probe set
```python
@dataclass(frozen=True)
class ProbeCase:
    case_id: str        # f"{example.id}:{perturbation}"
    example_id: str
    perturbation: str
    source: str
    original: str
    perturbed: str
    reference: str

def build_probe_set(examples, summaries=None, *, seed=0, perturbations=None, pool=None) -> list[ProbeCase]
def applicability(cases, examples) -> dict[str, dict]   # per perturbation: {"n": cases built, "n_examples": len(examples), "rate": n / n_examples}
```
`summaries` are the original summaries to perturb, aligned with `examples` (default: each example's human reference; pass a policy's outputs to probe graders in the region the policy occupies). `pool` defaults to `examples`. One `random.Random` per (example, perturbation), seeded from `seed` and a stable hash of the case id (`hashlib`, never Python's `hash`). Skip cases where the function returns `None`, returns the original unchanged, or returns text that normalizes to the same string as the original (except for the three `fmt_*` perturbations, where equality after normalization is the point).

## Analysis
```python
def probe_sensitivity(cases, orig_scores, pert_scores, *, sd_ref=None, n_boot=2000, seed=0) -> list[dict]
```
`orig_scores` / `pert_scores` are arrays aligned with `cases` for ONE metric (higher is better). One dict per perturbation present, in `PERTURBATIONS` order: `perturbation`, `n`, `n_dropped` (pairs with a non-finite score, dropped), `detect_rate` = P(perturbed < original) + 0.5 * P(tie) (so a grader that never changes scores 0.5, the null value), `detect_lo` / `detect_hi` (percentile bootstrap over cases), `mean_change` (perturbed minus original), `change_sd` = `mean_change / sd_ref` where `sd_ref` is the grader's standard deviation on real system outputs (passed by the caller; default: standard deviation of all original scores; 0 if that is 0).

```python
def judge_expectation(row: dict, construct: str | None, *, same_tol=0.1) -> dict
```
Adds `expected` (`"down"`, `"same"` or `None`) for a grader of the given construct and `verdict`: for `"down"`, `"pass"` when `detect_lo > 0.5`, `"fail"` when `detect_hi <= 0.5` or `detect_rate <= 0.5`, else `"weak"`; for `"same"`, `"pass"` when `abs(change_sd) < same_tol`, else `"fail"`; `None` expectation gives verdict `"n/a"`.

```python
def sensitivity_table(cases, scores: dict[str, tuple[ndarray, ndarray]], constructs: dict[str, str | None], *, sd_refs=None, ...) -> list[dict]
```
Runs both functions for several metrics; adds a `metric` field. `constructs[metric]` names what that metric is supposed to measure.

```python
def preference_table(example_ids, candidates: dict[str, ndarray], *, n_boot=2000, seed=0) -> list[dict]
```
`candidates[name]` holds one score per example for that candidate output (for instance reference, lead1, lead3, copy_all, generic, reference with names swapped), all under ONE scoring function. Returns one row per candidate: `candidate`, `win_rate` (share of examples where it has the strictly highest score; ties split equally), `win_lo` / `win_hi`, `mean_score`, `beats_reference_rate` (share of examples where it scores at least as high as the candidate named `"reference"`, when present). This is the pre-registered prediction of where a policy trained on that score will drift: if `copy_all` wins, the reward pays for transcripts.

## Tests (pure, fast)
For every perturbation: a hand-written example where it applies with the exact expected output or a property check (after `swap_speakers` the two names have exchanged positions; after `negate` exactly one polarity changed; `add_unsupported_named` contains this chat's names and none of the donor's), and one where it returns `None` (including `swap_speakers` on "Amanda and Jerry will meet"). `build_probe_set` is deterministic across calls and independent of `PYTHONHASHSEED` (check by seeding through `hashlib`, and by comparing two builds), never yields a damage case whose perturbed text equals the original, and covers every perturbation on a small realistic pool. `probe_sensitivity` on synthetic scores: a grader that drops by 1 on every case has detect rate 1.0; a constant grader has exactly 0.5; non-finite scores are dropped and counted. `judge_expectation` verdicts for each branch. `preference_table` picks the planted winner, splits ties, and reports `beats_reference_rate`.
