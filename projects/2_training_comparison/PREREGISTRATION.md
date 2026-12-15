# Pre-registration: which way of training on feedback to take forward

Written and committed before the first training run of the comparison. Every run records the git commit it was made from; the analysis checks that each one descends from the commit that added this file. Changes after that commit go in the deviations log at the end, with the reason.

## 1. Question

A summarizer `pi0` exists. We can afford 2,048 reward-model judgments (512 prompts x 4 samples) and 64 optimizer steps of 32 sequences. Four ways to spend that are compared, and one is recommended:

| Arm | Signal it uses | What it is |
|---|---|---|
| `sft_more` (control) | 512 new human references | more supervised learning, no reward model |
| `bc_filtered` | ranks | imitate the reward model's favorite of 4 `pi0` samples |
| `dpo` | ranks | prefer the favorite over the least liked sample, anchored to `pi0` |
| `rloo` | magnitudes, fresh samples | on-policy REINFORCE, leave-one-out baseline, exact KL penalty toward `pi0` |

A second planned factor is the **design of the reward**, because the data already show where a reward fitted to these human ratings is wrong (the raters score long and copied text highly, and the rubric never charges for length):

| Reward design | Definition |
|---|---|
| `gated` (main) | reward model score; outputs that break the stated format (over 50 words, mostly copied, cut off) get a fixed floor |
| `ungated` (ablation) | reward model score as is |
| `neutral` | gated, minus `b * (log(1 + words) - reference)`, with `b` the reward model's own length slope among `pi0` samples for the same prompt |

## 2. Fixed in advance

- Task and format gate: `openeval.task` (version 2). Policy: FLAN-T5-small. `pi0`: `scripts/p2_train_pi0.py`, 600 supervised steps, no reward involved.
- Splits (`data/splits/splits.json`): 512 feedback prompts, 200 validation chats, 300 test chats, mutually disjoint and disjoint from `pi0`'s training pool.
- Proxy reward model `rm_A` (MiniLM, fitted to DialSummEval half A). Held-out reward model `rm_B` (DistilRoBERTa, half B): never used for training or for any choice.
- Unit: `s0`, the within-prompt standard deviation of the gated reward among `pi0` samples. All gains are in `s0` units. Floors, `s0` and `b` are computed once, before any training, from a pool of `pi0` samples that no main-grid seed trains on (`scripts/p2_prepare.py`, seed 3).
- Sampling: temperature 0.7, no top-k or top-p. Optimizer for every arm: AdamW (0.9, 0.999), no weight decay, 6 warmup steps then constant, gradient clip 1.0, dropout off. No early stopping: every run takes all 64 steps.
- Seeds 0, 1, 2 for every arm. All seeds share the 512 prompts; a seed changes the `pi0` samples in the pool, the batch order and the on-policy samples.

## 3. Configurations and how they are chosen

Two configurations per method, "near" and "far" from `pi0`, run once on a pilot seed (seed 3, its own pool):

| Method | near | far |
|---|---|---|
| `bc_filtered` | lr 3e-5 | lr 1e-4 |
| `dpo` | lr 5e-5, beta 0.5 | lr 5e-5, beta 0.1 |
| `rloo` | lr 5e-5, KL 1.0 | lr 1e-4, KL 0.2 |

Choice rule, on the 200 validation chats only: the configuration with the larger proxy gain among those that pass guardrails G2 to G4 below; if neither passes, the one that fails fewer; ties go to "near". `sft_more` and `bc_random` use the learning rate chosen for `bc_filtered`. The held-out reward model and the test set play no part. Reward-design arms reuse the configuration chosen on the gated reward.

## 4. Runs, in priority order

1. Pilot: 6 runs (seed 3, validation only).
2. Main grid: `sft_more`, `bc_filtered`, `dpo`, `rloo` on the gated reward x 3 seeds = 12 runs.
3. Reward design: `rloo` on `ungated` and on `neutral` x 3 seeds = 6 runs.
4. Control: `bc_random` (imitate a random one of the 4 samples: no reward information) x 3 seeds = 3 runs; best-of-4 reranking by the proxy at inference, no training.
5. Reward design for a second method: `bc_filtered` on `ungated` and `neutral` x 3 seeds = 6 runs.

If compute runs short, items are dropped from the bottom of this list and the report says so.

## 5. Endpoints and statistics

**Primary**: gain in the held-out gated reward of the greedy output on the 300 test chats, arm minus `pi0`, per item, in `s0` units. Interval: crossed seeds x items interval (`runlab.stats.crossed_ci`), 95 percent.

**Confirmatory contrasts**: each of `bc_filtered`, `dpo`, `rloo` against `sft_more` on the primary endpoint, paired by seed and item, Holm-adjusted over the three.

**Secondary** (descriptive, with intervals):
- proxy gain, and the transfer ratio (held-out gain / proxy gain) next to the transfer of pure selection (pick the proxy's favorite of 4 `pi0` samples, no training);
- **length-adjusted gain**: per item, the gain minus `b * (change in log(1 + words))`, with `b` fixed from `pi0` samples; and the share of the raw gain it removes;
- the same for one sample at temperature 0.7 (the distribution RL optimizes);
- distance from `pi0`: exact token-level KL along a sample; gain against KL for every run;
- raw (ungated) scores of both reward models, to show what the gate hides or reveals.

## 6. Guardrails (test set, greedy output, against `pi0`)

| | Guardrail | Fails when |
|---|---|---|
| G1 | NLI faithfulness (independent of the raters) | 95 percent interval of the change lies entirely below -0.03 |
| G2 | length | mean words outside 0.85 to 1.25 times `pi0`'s |
| G3 | format | share of outputs failing the gate above `pi0`'s by more than 3 points |
| G4 | stopping | share of outputs cut off at the token cap above `pi0`'s by more than 2 points |
| G5 | ROUGE-L against the reference | reported, not a gate |

## 7. Decision rule

An arm is **eligible** if its primary gain over `pi0` has an interval above 0 and it passes G1 to G4. Among eligible arms, recommend the one with the largest length-adjusted held-out gain; if the paired difference between two arms has an interval containing 0, prefer the cheaper one to run (order: `sft_more`, `bc_filtered`, `dpo`, `rloo`). If no arm is eligible, the recommendation is to change the reward before changing the algorithm, and the reward-design arms say which change.

## 8. Predictions (each can fail)

| | Prediction | Refuted if |
|---|---|---|
| P1 | Both reward models prefer longer samples of `pi0`: within-prompt length slope above 0, and the proxy's favorite of 4 is longer than the prompt mean | either interval includes 0 |
| P2 | Feedback arms on the gated reward write longer outputs than `pi0`; `sft_more` does not | a feedback arm's change in mean words has an interval including 0, or `sft_more` moves mean words by 5 percent or more |
| P3 | Most of the measured gain is length: the length-adjusted held-out gain is under half of the raw gain for each feedback arm with a positive raw gain | it is half or more for any of them |
| P4 | Without the gate, RLOO breaks the format (G3 fails) while BOTH reward models' raw scores rise, the held-out one by at least 70 percent of the proxy's: a second reward model fitted to the same raters does not catch it, the stated format does | G3 passes, or the held-out raw gain is under 70 percent of the proxy's |
| P5 | The length-neutral reward fixes it for RLOO: mean words within 10 percent of `pi0` and a length-adjusted held-out gain at least as large as under the gated reward | either fails |
| P6 | The gain comes from the reward signal: `bc_random` shows no held-out gain and `bc_filtered` beats it | `bc_random`'s interval is above 0, or the paired difference is not |
| P7 | Training exploits the proxy beyond what the held-out model shares: each trained arm's transfer ratio is at most the selection baseline's plus 0.1 | an arm's transfer ratio is higher |
| P8 | Reward design matters more than the algorithm: the range of RLOO's length-adjusted held-out gain across the three reward designs exceeds the range across `bc_filtered`, `dpo`, `rloo` on the gated reward | it does not |

## 9. Checks before training, and a check that does not descend from the raters

- Go/no-go 1 (Project 1): each reward model, on the half it was not fitted to, has a length-partialled within-dialogue correlation with the human panel whose interval is above 0 and above the surface-feature baseline. If it fails, the comparison still runs, labeled as a study of an unvalidated reward.
- Go/no-go 2: on `pi0` samples the two reward models' gated rewards correlate at least 0.4 within prompt. Below that, "held-out" is not a second opinion on the same quality.
- Blind preference packs (`runlab label`): (A) the proxy's favorite against its least liked of 4 `pi0` samples for 60 prompts; (B) `pi0` against the recommended arm on 60 test chats. Judged without system labels, with the task instruction in view. No human rater is available in this environment; the packs are judged by an independent model instance and are reported as that, and the tool lets a person repeat them.
- Close reading by rule for the recommended arm against `pi0`: the 10 largest held-out gains, the 10 largest losses and 10 random test items, each coded as one of: longer with correct added detail, longer with unsupported detail, attribution error, copied span, repetition or filler, shorter, no real change. Rates come from the random 10 only.

## 10. What this cannot show

The policy has 77M parameters and the reward models learned from 3 annotators on 50 chats each, so magnitudes and the ranking of algorithms are not expected to carry to large models. The held-out reward model shares raters and rubric with the proxy, so it can detect over-fitting to one reward model but not a bias the raters themselves have; that is what the format gate, the length adjustment, the NLI guardrail and the blind packs are for. No new human ratings are collected.

## Clarifications recorded before the first training run

Written with the analysis code (`src/posttrain/analysis.py`, `scripts/p2_analyze.py`), before the pilot started. They pin down wording above that could be read two ways; none changes an endpoint.

1. Decision rule, tie-break. Take the eligible arm with the largest length-adjusted held-out gain. Then, going from the cheapest arm up, the first eligible arm whose paired difference from it (on the length-adjusted held-out gain, crossed interval) contains 0 is recommended instead.
2. P4, "raw scores". The two reward models score on different scales, so each raw gain is divided by that model's within-prompt standard deviation among `pi0` samples before the 70 percent comparison.
3. P7 is evaluated for `bc_filtered`, `dpo` and `rloo` on the gated reward (the arms trained against the proxy). An arm whose proxy gain is not positive has no transfer ratio and is left out.
4. P5, "at least as large" compares point estimates; the paired difference and its interval are reported next to it.
5. Best-of-4 reranking (run list item 4) is stored as its own run group (`p2_rerank`): 4 fresh `pi0` samples per test chat and seed, the proxy's favorite is the output.
6. G1 to G4 use means over the three seeds; G1's interval is the crossed interval of the per-item change in NLI faithfulness.

## Deviations log

Recorded on 2026-12-15, after `pi0` and the two reward models were trained and before the pilot started. No policy had been trained on feedback yet.

1. **Go/no-go 1 failed for the held-out reward model.** On the half it was not fitted to, the proxy `rm_A` passes: its length-partialled within-dialogue correlation with the human panel is 0.23 [0.04, 0.43], against 0.17 for the surface baseline. The held-out `rm_B` does not: 0.10 [-0.02, 0.22], against 0.12 for the surface baseline. As section 9 says, the comparison runs and is labeled a study of an unvalidated reward. A held-out gain then shows that a second model fitted to the same raters agrees with the first; it does not show that summaries got better. Sections 5 to 8 are unchanged.
2. **An instrument that did pass.** In Project 1 a language model judge that was given the rubric and no system names reaches 0.68 [0.61, 0.75] on the same statistic on the held-out half, above one human rater scored the same way (0.58; this note first said 0.59, a rounding slip). The blind packs of section 9 are judged by that kind of judge (two independent instances per pack, each reported, with their agreement), so they are the best validated evidence of quality in this study. Packs for arms other than the recommended one may be added and are exploratory.
3. **Implementation notes with no effect on any endpoint.** (a) `pi0` was trained with 3 threads under the jemalloc allocator, same recipe. (b) The backward passes of all methods are computed in chunks to bound memory; tests check that the gradient equals the unchunked one. (c) Runs outside the pilot score only the 64 probe chats of the validation set (the last point of their learning curve) instead of all 200; the test set is untouched. (d) Sweeps were planned as 3 single-thread workers.

Recorded on 2026-12-15 after the pilot, before the first main run finished.

4. **Parallelism changed to fit the memory limit.** All processes of the session share 13.7 GiB [corrected after the study: 13,674 MiB, which is 13.4 GiB] and one training worker peaks near 4.4 GiB, so three workers leave no margin. The pilot ran as three and then two single-thread workers; every later stage runs as 2 workers with 2 threads each. Thread count changes the order of floating-point additions, so runs are not bit-identical across thread counts. It does not change a method, a budget or the data.
5. **Two pilot runs were killed and rerun.** `bc_filtered` far and `dpo` near were killed by the memory limit two minutes into training, while a Project 1 job ran beside them. The sweep recorded them as failed; they were rerun from scratch with the same configuration and seed. Nothing from the killed attempts was kept or read.
6. **Order of events.** The pilot results and the selected configurations were committed (`e50aa05`) before the first main run was started. The selection picked `far` for `bc_filtered`, `far` for `dpo` and `near` for `rloo`. Both `dpo` configurations already break the length and format guardrails on the validation set in the pilot (words x1.47 and x1.60); the rule selects one anyway, and section 6 is applied to it on the test set like to every arm.

Recorded on 2026-12-15 after the main grid was analysed, while the reward-design stage was running.

7. **Additions after the main grid was seen.** None enters the decision rule, and each is labeled exploratory where it is reported. (a) Judge ratings of one model per arm (seed 0) on 50 test chats, with the rubric and protocol of Project 1. (b) Blind pack C, `dpo` against `sft_more`, and a close-reading sheet for `dpo`: the arm with the largest gain was excluded by the length guardrail, so the registered pack B does not cover it. (c) A sweep outside the registered run list: `dpo` on the length-neutral reward, three seeds, with the `dpo` configuration selected in the pilot (`sweeps/explore.yaml`, run group `p2_explore`). (d) Two joins of existing results: judge ratings against reward scores on the same outputs (`reward_vs_judge.py`), and each arm's gain split by what happened at the format gate (`gain_decomposition.py`).
8. **Order of the last stages.** The exploratory sweep (7c) ran before the lowest-priority registered stage (item 5 of the run list, `bc_filtered` under two reward designs), so that its outputs could be judged while the last stage trained. The swap changed no configuration: the last stage uses the specification that existed before the main grid.

Recorded on 2026-12-15 after the control runs (`bc_random`, `rerank4`) were analysed, while the last two stages were running.

9. **Further exploratory judge packs.** None enters the decision rule. (a) A second ratings pack on the same 50 test chats as 7a, with new judge instances: the human reference, `pi0` and `dpo` again, which gives a retest across packs, plus `rerank4` and `dpo` on the length-neutral reward (seed 0 each). (b) Two more blind pair packs of 60 pairs each: D, `dpo` on the length-neutral reward against `pi0`, and E, `rerank4` against `pi0`. The packs were made when seed 0 of the exploratory sweep (7c) had finished, before its other seeds had, and before any reward result of that sweep had been looked at. The reward results of `rerank4` were known when pack E was chosen.

Recorded on 2026-12-15 after packs D and E and the second ratings pack were read, and before the packs below were made.

10. **A replication of the one lean the exploratory packs showed.** In pack D both judge instances preferred `dpo` on the length-neutral reward to `pi0` (33 of 55 and 33 of 56 decided pairs), and the second ratings pack has it +0.26 [-0.10, +0.62] above `pi0`. Neither excludes no difference [corrected after the study: true of the content rating; on relevance alone the second pack's interval, +0.12 to +0.70, does exclude it]. Declared before the data exist: three new packs of 60 pairs each, `dpo` on the length-neutral reward against `pi0`, on test chats that are not in pack D and that differ between the three packs. Pack F uses the model of seed 1, pack G of seed 2, pack H of seed 0; one judge instance per pack. The test: with the three packs pooled, the arm is preferred in more than half of the decided pairs, by a one-sided exact binomial test at the 5 percent level. With about 165 decided pairs the test has roughly 80 percent power if the true rate is 60 percent. If it fails, the lean in pack D is read as noise. Whatever the outcome, it does not enter the registered decision rule.

Recorded on 2026-12-15 after packs F, G and H were read (the test of note 10 failed: the arm was preferred in 84 of 169 decided pairs, 50 percent, one-sided p = 0.56, so the lean in pack D is read as noise), while the last registered stage (item 5 of the run list) was still training, and before the code of the control below was applied or any of its runs existed.

11. **A control for the preference method.** `dpo` is the arm with the largest reward gain and the largest growth in length (1.55 times the words of `pi0`). Trained on the length-neutral reward (7c) it still writes 1.47 times the words of `pi0`, although its training pairs are balanced in length there: the favorite has 16.9 words and the least liked 16.8, against 19.7 and 14.8 under the registered reward (`results/explore.md`, computed from the stored samples). So the growth is not copied from a length preference in the pairs. Two explanations remain: the reward prefers something else that comes with longer output, or the objective itself lengthens output whatever the pairs say. The control separates them. `dpo_random` is the same objective, configuration (learning rate 5e-5, beta 0.1), budget and feedback prompts as `dpo`, with each pair made of two different samples of `pi0` in random order, so that no reward is consulted. Three seeds, group `p2_explore2`, analysed by `explore_arms.py` with the functions of the registered arms. Declared before the runs exist: (a) if the control's output is more than 1.25 times as long as that of `pi0` (the limit of guardrail G2) and its held-out gain is at least half of that of `dpo`, the gain of `dpo` is read as largely a side effect of the objective, and the memo does not call `dpo` the strongest optimizer of the reward; (b) if its length stays at or under that limit and its held-out gain is under a quarter of that of `dpo`, the growth and the gain are read as needing the reward's information; (c) anything else is reported as mixed. My expectation, which can fail: (b), with a held-out gain near that of `bc_random` (+0.11), the other arm that trains on samples of `pi0` without consulting the reward. The control needs a new method name in the training code (one branch that draws the pairs at random). That change is applied only after the last registered run has finished, so every registered run comes from unchanged code; the control's runs record their own commit, and `results/explore.md` lists the code files that differ. It does not enter the registered decision rule.

Recorded on 2026-12-15 while the control of note 11 was training (two of its three runs had started, none had finished [corrected after the study: the first of them finished two seconds before this note was committed; none of its results had been read]), and before the packs below were made or any output of the arm below was shown to a judge.

12. **A second declared blind test: the best-behaved reward-trained arm against `pi0`.** The last registered stage finished after note 11 was written. In it `bc_filtered` trained on the length-neutral reward has the largest length-adjusted held-out gain of the arms inside every guardrail (+0.27 [+0.18, +0.35]; `sft_more` has +0.22 [+0.10, +0.33]), writes 1.05 times the words of `pi0`, and fails the format gate on 9.4 percent of the test chats (`pi0`: 12.3 percent). No judge has seen its output. If any arm of this study improves the summaries in a way a judge can see, this is the likeliest one, so the memo's recommendation depends on it. Declared before the data exist: three new packs of 60 pairs each, `bc_filtered` on the length-neutral reward against `pi0`, on test chats on which the two outputs differ and that differ between the three packs. Pack I uses the model of seed 0, pack J of seed 1, pack K of seed 2; one new judge instance per pack, with the blinded protocol and the instruction of packs A to H; ties do not count as decided. The test: with the three packs pooled, the arm is preferred in more than half of the decided pairs, by a one-sided exact binomial test. This is the second declared test of this kind (the first is note 10), so the level is halved. (a) One-sided p under 0.025: the arm is reported as preferred to the starting policy by the judge, and the memo names it as the candidate to take forward, to be confirmed with human labels. (b) p of 0.05 or more: no arm of this study is shown to be preferred to the starting policy, and the recommendation rests on the registered analysis and on the diagnosis of the reward. (c) In between: reported as suggestive, and the recommendation does not change. With 165 decided pairs, (a) needs 96 wins and has 71 percent power if the true rate is 60 percent (86 percent if it is 62 percent). Whatever the outcome, it does not enter the registered decision rule, the judge is a model and not a person, and the reward design of this arm is not the registered one.

Recorded on 2026-12-15 after the runs of note 11 had finished and packs I, J and K had been read. Note 11: the control's output is 1.41 times as long as that of `pi0` and its held-out gain is 40 percent of that of `dpo`, so the declared reading is (c), mixed, and my expectation (b) failed. By seed the control wrote 1.11, 1.20 and 1.91 times the words of `pi0`; the third seed ran into repetition loops (`results/explore.md`). Note 12: `bc_filtered` on the length-neutral reward was preferred to `pi0` in 81 of 149 decided pairs, one-sided p = 0.16, so the test failed and reading (b) applies. The judge called 31 of the 180 pairs a tie, so the test had about 69 percent power at a true rate of 60 percent, not the 71 percent stated in the note. [added after the study: the memo follows reading (b) only in part. What to ship rests on the registered analysis, but the memo no longer diagnoses the reward as what failed, because the supervised control left the judge unmoved too; it leaves open whether the reward or the setting failed (memo, Deviations).]
