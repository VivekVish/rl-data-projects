# Design brief (v0, for review)

Goal: build the three "representative projects" from Anthropic's *Staff+ Research Engineer, RL Data*
job description as one coherent, runnable mini research program, with real transformer models,
real text data and real human-feedback data. Everything must actually run in this container and
every reported number must come from a result file.

The three representative projects in the JD:

1. Design an evaluation for an open-ended task
2. Compare several approaches to training a model, and recommend which to take forward
3. Build a tool that helps researchers run and understand experiments faster

The JD stresses: complex, open-ended, fuzzy work with no single right answer; judgment and careful
evaluation; RL, post-training, human feedback; analyzing results closely to understand what works
and why; deciding what to pursue; building tools and pipelines to test ideas quickly.

## Hard constraints (measured, not assumed)

- Hardware: 4 CPU cores (Xeon, AVX-512 + AMX), 15 GB RAM, no GPU. One container, ephemeral.
- No Anthropic API key in the environment. A Claude backend can be written and unit-tested against a
  fake client, but cannot be exercised live here.
- Python 3.13, torch 2.15 (CPU), transformers 5.27, datasets 5.2, peft, scikit-learn, scipy, pandas,
  matplotlib, jinja2, click, anthropic SDK 2.21 are installed in `.venv`.
- Network: PyPI and Hugging Face Hub work. GitHub raw works.
- Timings on this machine (bf16 autocast unless noted):
  - `google/flan-t5-small` (77M): forward+backward, batch 16, 192 in / 40 out tokens: 0.82 s.
    Sampling 16 x 40 tokens: 1.4 s.
  - `google/flan-t5-base` (248M): forward+backward batch 16: 2.6 s. Sampling 16 x 40: 2.3 s.
  - `HuggingFaceTB/SmolLM2-135M-Instruct`: forward+backward batch 16 (232 tokens): 3.8 s (no bf16
    gain). Sampling 16 x 40: 3.2 s. `SmolLM2-360M-Instruct`: about 2x slower per example.
  - `Qwen/Qwen2.5-0.5B-Instruct`: one forward pass of a 300-token judge prompt: about 0.25 s.
  - `cross-encoder/nli-MiniLM2-L6-H768` (NLI cross-encoder): 12.5 ms per 256-token pair (bf16),
    forward+backward batch 16 fp32: 2.3 s. `cross-encoder/nli-deberta-v3-xsmall`: 66 ms per pair.
- Compute budget for all experiments together: roughly 3 to 4 CPU-hours.

## Data (all verified to load here)

- **SAMSum** (`knkarthick/samsum`): 14,731 / 818 / 819 chat dialogues with one human reference
  summary each. Median dialogue about 75 words; reference about 20 words.
- **DialSummEval** (MIT license; copied to `data/dialsummeval/human_judgment.jsonl`): 100 SAMSum
  *test* dialogues x 14 systems (reference, LEAD-3, LONGEST-3, PGN, Transformer, BART, PEGASUS,
  UniLM, CODS, ConvoSumm, MV-BART, PLM-BART, Ctrl-DiaSumm, S-BART) = 1,400 summaries, each rated
  1 to 5 by 3 annotators on coherence, consistency, fluency, relevance.
  - Inter-annotator pairwise Pearson r: coherence 0.35 to 0.57, consistency 0.50 to 0.57,
    fluency 0.28 to 0.44, relevance 0.50 to 0.64.
  - Std of item means: coherence 0.65, consistency 1.03, fluency 0.51, relevance 0.93.
  - Notable: humans rate the extractive baselines highly. LEAD-3 means (coh 4.41, con 4.10,
    flu 4.26, rel 3.95) beat BART (4.34, 3.72, 4.47, 3.63) on consistency and relevance, and
    LONGEST-3 has the top relevance (4.43) of all systems including the reference (4.17).
    Reference: (4.41, 4.27, 4.41, 4.17).
- **SummEval** (`mteb/summeval`): 100 CNN/DailyMail articles x 16 systems = 1,600 summaries with
  expert mean ratings on the same four dimensions, plus 11 references per article.

## The through-line

Open-ended task: **"Summarize this group chat for a teammate who missed it."** Many acceptable
answers, quality is multi-dimensional, and the classic failure (confident misattribution of who
said or did what) is hard to catch with string overlap.

- **Project 1** designs the evaluation and, crucially, validates its graders against the 3,000
  human-rated summaries above before trusting them.
- **Project 2** uses that evaluation as the yardstick (and one validated grader as the reward) to
  compare ways of training on feedback, and ends in a decision memo.
- **Project 3** (`runlab`) is the tool both are run with: cached, resumable, sample-level,
  with paired statistics and a shareable report.

This mirrors the RLHF loop on the task where it was first demonstrated (Stiennon et al. 2020,
"Learning to summarize from human feedback"; Ahmadian et al. 2024, "Back to Basics: Revisiting
REINFORCE-Style Optimization for Learning from Human Feedback in LLMs"; Gao et al. 2022,
"Scaling Laws for Reward Model Overoptimization"), at a scale that fits on 4 CPU cores.

## Repository layout

```
src/runlab/      Project 3: cache, run store, sweeps, stats, compare/diff, checks, HTML report, CLI
src/openeval/    Project 1: data, task, systems, graders, meta-evaluation, probes, scorecard
src/posttrain/   Project 2: policy wrapper, reward, methods (sft, bc_filtered, dpo, rloo), analysis
projects/1_open_ended_eval/       design doc + results + figures + configs
projects/2_training_comparison/   pre-registration + decision memo + figures + configs
projects/3_experiment_tool/       tool guide built from the real runs
runs/            runlab registry (small JSON results are committed; checkpoints are not)
tests/           unit tests (tiny random models, no network)
```

## Project 1: evaluation for an open-ended task

### Construct
"How useful is this summary to someone who missed the conversation?" decomposed into:
faithfulness/consistency (incl. attribution), coverage/relevance, coherence and fluency, and a
dimension the classic four-way rubric lacks: concision or "summary-ness" (a transcript excerpt is
not a summary). The human data shows why that last one matters: raters reward LEAD-3 and LONGEST-3.

### Candidate graders (all behind one `Grader` interface: `score(items) -> list[dict]`)
- Reference-based baselines: ROUGE-1/2/L; sentence-embedding cosine to the reference (MiniLM).
- Reference-free:
  - `faith_nli`: SummaC-ZS style. Split summary into sentences, premise = dialogue chunks,
    score = mean over summary sentences of max over chunks of P(entail) (variant: minus
    P(contradict)). NLI cross-encoder (MiniLM2-L6-H768; deberta-v3-xsmall as a second opinion).
  - `llm_judge`: local instruct LLM (Qwen2.5-0.5B-Instruct) with a per-dimension rubric prompt;
    score = probability-weighted mean over the tokens "1".."5" at the answer position (G-Eval
    style, one forward pass per judgment, no generation). Same interface has a `ClaudeJudge`
    backend (Anthropic SDK, structured output) that activates when credentials are present.
  - `reward_model`: cross-encoder fine-tuned on DialSummEval human ratings (4 regression heads
    on z-scored dimension means; overall = mean of heads). Always evaluated out-of-fold
    (GroupKFold by dialogue).
  - Heuristic guardrails: length, compression ratio, copy rate (extractive fragment coverage and
    density), novel-bigram fraction, repetition.

### Meta-evaluation (grader validity against humans)
- In-domain on DialSummEval (1,400), out-of-domain on SummEval (1,600).
- Per human dimension: summary-level Kendall tau-b and Spearman; within-input correlation
  (computed per dialogue then averaged); system-level correlation; pairwise accuracy on pairs of
  summaries of the same input where the human means differ by at least 1 point.
- CIs by cluster bootstrap over inputs (dialogues/articles).
- Human ceiling: for each annotator i, corr(annotator i, mean of the other two) versus
  corr(grader, mean of the other two), averaged over i. Reported as "fraction of one extra human".

### Gameability and bias probes
- Metamorphic perturbations of reference summaries with known direction: swap speaker names
  (attribution), negate a clause, change a number/time, drop a sentence (coverage), append a
  sentence from another dialogue's reference (irrelevant/hallucinated), shuffle words (fluency),
  repeat a sentence (concision), pad with filler. Per grader: detection rate and effect size.
- Degenerate policies through the whole pipeline: oracle (reference), empty, "I don't know.",
  lead-1, lead-3, longest-3, full-dialogue copy, another dialogue's reference.
- Biases: partial dependence of each grader on length and copy rate after controlling for the
  human rating; judge self-preference (Qwen judge scoring Qwen outputs vs. the other graders).

### Scorecard and statistics
- Atomic metrics, no blended headline. One pre-declared primary metric chosen from the validation
  results, plus guardrails (faithfulness, concision/copy), plus diagnostics.
- Per-system mean with bootstrap CI; paired bootstrap differences; sign-flip permutation test;
  Holm correction across systems; noise floor / minimum detectable effect as a function of n.
- Test set: SAMSum test minus the 100 DialSummEval dialogues (719 remain), fixed subset of 300.
- Systems (known-groups validity): reference, lead-3, flan-t5-small, flan-t5-base,
  flan-t5-small+SFT, SmolLM2-135M-Instruct, SmolLM2-360M-Instruct, Qwen2.5-0.5B-Instruct.

## Project 2: compare approaches to training on feedback

- Policy: `flan-t5-small` for the main grid (cheap enough for 3 seeds x 4 methods);
  `flan-t5-base` to confirm the top candidates transfer up in scale if compute allows.
- pi0: flan-t5-small fine-tuned on SAMSum references (about 500 steps). All methods start at pi0.
- Reward: proxy reward model trained on DialSummEval half A (50 dialogues, MiniLM backbone).
  Held-out reward model trained on half B (other 50 dialogues, deberta-v3-xsmall backbone) is
  never used for training.
- Methods, equal feedback budget (512 prompts x 4 samples = 2,048 reward queries each):
  1. `sft_more`: continue cross-entropy on human references (controls for "just more training").
  2. `bc_filtered`: sample 4 per prompt from pi0, keep the best by reward, cross-entropy on it
     (best-of-N distillation, also called RAFT / expert iteration).
  3. `dpo`: (best, worst) pairs from the same samples, DPO loss against frozen pi0.
  4. `rloo`: on-policy REINFORCE with leave-one-out baseline (8 prompts x 4 samples per step,
     64 steps), token-level KL penalty to pi0.
- Small equal tuning budget per method on the validation split (2 configs each), then 3 seeds.
- Pre-registered decision rule: primary = held-out reward model on the test set (greedy decode);
  guardrails = NLI faithfulness non-inferior, ROUGE-L vs reference non-inferior, compression and
  copy rate within a band around pi0; must be positive in all 3 seeds; ties broken by cost.
- Analysis beyond the scoreboard: proxy vs held-out gain ("Goodhart gap"); behavior-shift
  decomposition (how much of the reward gain is explained by length and copying); gain vs
  KL-from-pi0; reward-query efficiency; seed variance; reading of the biggest wins and losses.
- Follow-up experiment chosen after seeing results: reward design ablation for the best
  algorithm (reward model only vs. reward model + concision constraint).

## Project 3: `runlab`, a tool to run and understand experiments faster

- `cache`: content-addressed, row-level memoization of expensive stages (generate, grade). Adding a
  system or a grader recomputes only the new cells; a crash resumes where it stopped.
- `store`: one directory per run (`run.json`, `metrics.jsonl`, `samples.jsonl`, artifacts), with
  config, git SHA, timing, status and failure tracebacks. No server.
- `sweep`: YAML grid + seeds -> deterministic run ids -> sequential subprocess executor, resumable.
- `stats`: bootstrap CIs, paired bootstrap, sign-flip permutation, cluster bootstrap for
  correlations, hierarchical bootstrap over seeds x items, Holm, minimum detectable effect.
- `compare` / `diff`: paired run-vs-run tables with CIs, and the samples that moved the most.
- `checks`: automatic flags (proxy up while held-out down, output collapse/duplication, length
  drift, NaN or exploding curves, grader error rates).
- `report`: one self-contained HTML file: scoreboard with CIs, curves, forest plot, flags, and a
  filterable sample browser.
- CLI: `runlab ls | show | compare | diff | report | sweep`.

## Open questions for reviewers

1. Is dialogue summarization the right open-ended task given the constraints, or is there a
   better choice that still has human judgment data and fits on 4 CPU cores?
2. The JD-holder asked for "text or video". Plan is text only, with a possible small video
   extension (e.g. the same harness scoring a small video-language transformer's captions on a
   few dozen clips). Worth it, or a distraction?
3. Is the proxy / held-out reward-model split (50 dialogues each) the right way to get an
   independent check, versus one RM on all 100 dialogues and only non-learned held-out graders?
4. Are the four methods and the equal-budget protocol a fair comparison? What will make it
   uninformative at this scale?
5. What should be cut to fit the compute budget, and what is missing that a reviewer at
   Anthropic would expect to see?
