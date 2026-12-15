# Project 2: which way of training on feedback to take forward

A decision memo. The question, the endpoints, the decision rule and eight predictions that could fail were committed before the first training run ([PREREGISTRATION.md](PREREGISTRATION.md)). Every number below is in a generated file under [results/](results/), and every run records the commit it was made from.

<!-- RECOMMENDATION -->

## The evidence in one figure

![Left: gain of each arm on the held-out reward model. Right: change in the blind judge's rating for the same arms.](figures/reward_vs_judge.png)

Left: what a reward model that no arm was trained on says about the four arms. Right: what a blind rubric judge says about the same models. The judge is the instrument Project 1 validated most strongly (it tracks the human panel at least as well as a single human rater does); the held-out reward model failed the same check. The dashed lines give each panel a scale: what picking the proxy's favorite of four samples buys without any training, and how far above the starting policy the judge puts the human-written reference summaries.

## 1. Setup

**Task.** "Summarize this chat for a teammate who missed it, in at most 50 words, in your own words. Do not copy lines from the chat." Chats are from SAMSum. There is no single right answer, and the stated format is checkable by rule (`openeval.task`).

**Starting policy `pi0`.** FLAN-T5-small (77M parameters) after 600 supervised steps. No reward is involved in making it.

**Budget, the same for every arm.** 512 feedback prompts; 2,048 reward-model judgments; 64 optimizer steps of 32 sequences; one optimizer recipe; no early stopping; three seeds.

| Arm | Signal | What it trains on |
|---|---|---|
| `sft_more` (control) | no reward model | 497 new human references (of 512: those that meet the stated format and fit the output length cap) |
| `bc_filtered` | ranks | the reward model's favorite of 4 `pi0` samples per prompt (508 to 510 targets) |
| `dpo` | ranks | favorite against least liked, with `pi0` as the reference policy (482 to 488 pairs) |
| `rloo` | magnitudes, fresh samples | 2,048 on-policy samples, leave-one-out baseline, exact KL penalty toward `pi0` |

Each feedback method had two configurations ("near" and "far" from `pi0`), tried once on a pilot seed and chosen by a rule that sees only the validation set and the proxy reward. The supervised control uses the learning rate chosen for `bc_filtered`.

**Rewards.** Two small reward models were fitted to human ratings of chat summaries (DialSummEval: 3 annotators, 14 systems, 100 chats). The proxy `rm_A` saw one half of the chats and is what the arms train against. `rm_B` has another backbone, saw the other half, and is used for measurement only. The training reward is "gated": an output that breaks the stated format is not scored and gets a fixed low value, the floor (the 5th percentile of the reward model's scores on `pi0` samples). The unit throughout is `s0`, the standard deviation of that reward among `pi0`'s own samples for one chat.

**Checks made before any training.**

| Instrument | Agreement with the human panel within a chat, length removed | Surface-feature baseline | Verdict |
|---|---|---|---|
| Proxy reward model `rm_A` | 0.23 [0.04, 0.43] | 0.17 | passes, barely |
| Held-out reward model `rm_B` | 0.10 [-0.02, 0.22] | 0.12 | **fails** |
| Blind rubric judge (Project 1) | 0.68 [0.61, 0.75] | | above one human rater (0.58) |

The plan said what happens if a reward model fails this check: the comparison runs, labeled as a study of an unvalidated reward, and a held-out gain is read as "a second model fitted to the same raters agrees", not as "the summaries got better". That label was written into the deviations log before the pilot. It turned out to be the most important sentence in the plan.

**Measurement.** 300 test chats, greedy output. Primary endpoint: gain in the held-out gated reward over `pi0`, per chat. Intervals treat seeds and chats as crossed (three seeds on the same 300 chats are not 900 observations). Four guardrails are measured against `pi0`: NLI faithfulness, length, format, stopping.

## 2. What the registered analysis says

| Arm | Held-out gain | Proxy gain | Length-adjusted held-out gain | Words (x `pi0`) | Format failures | NLI change | KL from `pi0` | Guardrails |
|---|---|---|---|---|---|---|---|---|
| `sft_more` | +0.34 [+0.20, +0.47] | +0.22 [+0.07, +0.37] | +0.22 [+0.10, +0.33] | 16.8 (x1.10) | 4.8% | -0.020 [-0.041, +0.002] | 4.01 | pass |
| `bc_filtered` | +0.44 [+0.30, +0.58] | +0.39 [+0.28, +0.50] | +0.20 [+0.07, +0.34] | 18.1 (x1.18) | 10.9% | +0.014 [-0.008, +0.037] | 4.20 | pass |
| `dpo` | +1.16 [+0.98, +1.33] | +1.02 [+0.87, +1.16] | +0.51 [+0.38, +0.63] | 23.7 (x1.55) | 12.4% | +0.050 [+0.028, +0.072] | 7.17 | **fails length** |
| `rloo` | +0.27 [+0.15, +0.39] | +0.25 [+0.17, +0.33] | +0.14 [+0.06, +0.23] | 16.7 (x1.10) | 11.9% | +0.023 [+0.011, +0.034] | 0.28 | pass |

`pi0` on the test set: 15.3 words, 12.3% format failures. Gains are in `s0` units with 95% intervals; the full table, the contrasts and the per-seed values are in [results/tables.md](results/tables.md).

![Held-out gain of each arm, as measured and after removing what longer output alone predicts](figures/arms.png)

- **Every arm raises both reward models.** Nothing is over-fitted to the proxy in the usual sense: the held-out reward model moves as much as the proxy or more (ratio 1.06 to 1.56).
- **`dpo` is the strongest optimizer by a wide margin**: +1.16 against +0.27 to +0.44 for the same 2,048 judgments, and +0.82 [+0.59, +1.05] over `sft_more` in the confirmatory contrast (p < 0.001 after correction). `bc_filtered` (+0.10 [-0.10, +0.30]) and `rloo` (-0.07 [-0.20, +0.06]) are not distinguishable from the supervised control.
- **`dpo` is not eligible.** It writes 55% more words than `pi0`; the limit set in advance is 25%. Its pilot run had already broken the length and format limits on the validation set, and the configuration rule picks one configuration regardless.
- **`rloo` barely leaves `pi0`** (KL 0.28 nats against 4 to 7 for the others) and still collects about 60% of what `bc_filtered` does. The exact KL penalty does what it is for; with the conservative setting the rule selected, it also caps the gain.
- **About half of every gain is what longer output alone predicts.** After subtracting the reward model's own length slope, measured on `pi0` samples before training, 44 to 65% of each gain remains.
- **Decision rule.** Eligible: `sft_more`, `bc_filtered`, `rloo`. Among them `sft_more` has the largest length-adjusted gain (+0.22), the other two are within noise of it (differences of -0.01 [-0.12, +0.09] and -0.07 [-0.21, +0.06]), and it is first in the cost order the rule uses to break ties. The rule's output: **`sft_more`**.

Learning curves, on 64 validation chats: the two reward models move together in every arm, and `dpo` gets its length in the first 16 steps.

![Change in proxy and held-out reward during training, and mean words, per arm](figures/curves.png)

## 3. Why I do not read these gains as better summaries

The registered analysis ends at the decision rule. This section is the evidence that does not come from a reward model. Packs A and B and the close reading were registered; the judge ratings, pack C and the joins in 3.3 and 3.5 were added after the main grid was seen and are exploratory. All of it is in [results/judge.md](results/judge.md) and [results/reward_vs_judge.md](results/reward_vs_judge.md).

### 3.1 The judge cannot tell any arm from the starting policy

The judge rated 50 test chats blind: all systems for a chat side by side, no names, the rubric of Project 1 (consistency and relevance, 1 to 5). One trained model per arm: seed 0, whose held-out gain is within 0.08 `s0` of its arm's mean in every arm.

| System | Content (mean of the two) | Change from `pi0` | Smallest change detectable (80% power) |
|---|---|---|---|
| human reference | 4.77 [4.62, 4.90] | +2.17 [+1.81, +2.51] | |
| `pi0` | 2.60 [2.27, 2.94] | | |
| `sft_more` | 2.50 [2.17, 2.84] | -0.10 [-0.52, +0.31] | 0.59 |
| `bc_filtered` | 2.61 [2.28, 2.95] | +0.01 [-0.35, +0.39] | 0.53 |
| `dpo` | 2.82 [2.55, 3.10] | +0.22 [-0.18, +0.61] | 0.56 |
| `rloo` | 2.79 [2.48, 3.11] | +0.19 [-0.07, +0.46] | 0.38 |

The judge is not blunt: it puts the human references 2.2 points above `pi0`, and two instances of it agree on repeated summaries (correlation 0.99 and 0.95 on the two dimensions). It could have detected a change of 0.4 to 0.6 points, about a quarter of the distance to the references. It found none. Averaging the four arms does not help them: on these 50 chats their mean held-out reward gain is +0.59 [+0.30, +0.90] `s0` and their mean change in the judge's rating is +0.08 [-0.20, +0.36]. The closest thing to a signal is `dpo` on relevance alone (+0.44 [+0.04, +0.82], one of eight uncorrected tests) with consistency unchanged (0.00 [-0.46, +0.46]): its longer summaries cover more of the chat and are no more correct.

### 3.2 Blind pairs

| Pack | Question | Judge 1 | Judge 2 |
|---|---|---|---|
| A (registered) | Among 4 samples of `pi0`, is the proxy's favorite better than the one it likes least? | 36 of 55 (65% [52, 77]) | 37 of 54 (69% [55, 79]) |
| B (registered) | Is the rule's choice, `sft_more`, better than `pi0`? | 21 of 47 (45% [31, 59]) | 24 of 50 (48% [35, 61]) |
| C (exploratory) | Is `dpo` better than `sft_more`? | 32 of 59 (54% [42, 66]) | 32 of 58 (55% [42, 67]) |

Sixty pairs per pack, two independent judge instances, ties excluded from the rates.

- Pack A says the proxy is not noise. Where both samples are valid, the judge sides with it in 32 of 44 and 33 of 43 pairs. So the reward model does carry a usable signal for choosing among samples of one policy.
- Pack A also says the format gate and the judge disagree. In the 11 pairs where the proxy's least liked sample was one the gate had floored, the judge preferred that sample 7 times. A summary that reuses five words of the chat can be the better summary.
- Packs B and C say that training on that signal did not produce summaries the judge prefers. A pair is a different protocol from the ratings in 3.1: two model outputs and no human reference in view. So the flat ratings are not an artifact of scoring weak summaries next to a strong one.

### 3.3 Where an arm gained reward is not where the judge saw a better summary

The 50 judged chats have both instruments on exactly the same outputs. If a reward gain meant a better summary, chats where an arm gained more reward than `pi0` should be chats where the judge rated it above `pi0`.

| | Correlation across chats between the gain in reward and the gain in the judge's rating |
|---|---|
| Held-out reward, four arms pooled (arm means removed) | -0.01 [-0.30, +0.30] |
| Proxy reward, four arms pooled | +0.02 [-0.25, +0.28] |
| Per arm, held-out reward | -0.07 to +0.08, every interval includes zero |

In the third of chats where each arm gained the most held-out reward (+1.5 to +2.9 `s0`), the judge's rating changed by -0.66 to +0.22, with every interval including zero. Fifty chats can only exclude a strong relation (above about 0.3), not a weak one.

The three judged chats where `dpo` gained the most reward, chosen by that rule and not by eye:

| Chat | System | Output | Format gate | Held-out reward | Judge (consistency / relevance) |
|---|---|---|---|---|---|
| A car crash that missed Mike's car | `pi0` | Ernest took his car into the garage today. | passes | -2.66 | 1 / 1 |
| | `dpo` | Mike park his car on the street and took it into garage today. Someone crashed into a red Honda looking like hiss. | passes | +1.69 | 2 / 3 |
| Plans to see Aquaman | `pi0` | Whitney will take Hailey to I-max cinemas. She will break the laws to make time for it. Shadrack and his girlfriend will accompany Hailey. | fails | -2.41 | 4 / 4 |
| | `dpo` | Whitney is planning on taking Aqua man to I-max cinemas because Aqua man is being released. Whitney will break the laws to make time for it before forgetting Shadrack and his girlfriend will accompany them. | passes | +1.62 | 1 / 2 |
| A meeting called from Peru | `pi0` | Mr. Benson is in Peru discussing a contract with a new client. He has to discuss a couple of matters. | fails | -2.41 | 5 / 4 |
| | `dpo` | Mr. Benson is in Peru discussing a contract with a new client. He is in Peru. Andy is here. Mark missed anything. | passes | +1.48 | 3 / 2 |

One real, small improvement and two summaries that got worse while gaining 4 `s0` each. In the second and third, `pi0`'s summary was a good one that reused a five-word span of the chat, and the trained model got out from under the copy rule by padding and rephrasing.

### 3.4 What the models learned instead

- **Length.** Both reward models prefer the longer of two samples for the same chat (prediction P1, held): the proxy's favorite of four is half a standard deviation longer than the average sample. Every feedback arm wrote longer outputs (`bc_filtered` +2.8 words, `dpo` +8.4, `rloo` +1.5).
- **More detail, supported or not.** The close reading by rule (30 chats per arm, coded by one model instance per sheet, not blind): among the 10 largest reward gains, 6 are "longer with unsupported detail" for `sft_more` and 6 for `dpo`, against 1 "longer with correct detail" each. On the random chats the starting policy's summary contains an unsupported statement in 13 of 20 and the trained one in 14 of 20. The base rate of errors did not move. (On the 6 chats that appear in both sheets, the two coders agree on all 6 about `pi0`.)
- **The NLI guardrail did not catch it, and I would not expect it to.** NLI faithfulness rose for `dpo` (+0.05) while the judge's consistency rating stayed flat and the close reading found errors in 7 of 10 random `dpo` outputs. Project 1 had measured this grader as weak (0.26 [0.06, 0.43] on the validity statistic where the judge reaches 0.68), nearly blind to the error this task makes easy (it lowers its score for 41% of summaries with two speakers exchanged), and partial to wording close to the chat, which `dpo` also produced more of (share of copied text +5.6 points).

### 3.5 The format gate is a cliff, and part of the gain is models crossing it

The gated reward drops an output to the floor when it breaks the format, so a single chat can move by 4 `s0` across that line. Splitting each arm's gain by what happened at the gate ([results/gain_decomposition.md](results/gain_decomposition.md)):

| Arm | Total gain | From outputs that now pass | From outputs that now fail | From outputs valid before and after |
|---|---|---|---|---|
| `sft_more` | +0.34 | +0.20 | -0.03 | +0.17 |
| `bc_filtered` | +0.44 | +0.13 | -0.07 | +0.38 |
| `dpo` | +1.16 | +0.19 | -0.12 | +1.08 |
| `rloo` | +0.27 | +0.06 | -0.04 | +0.25 |

Half of the gain of `sft_more` is real and needs no reward model to believe: it trained on references that meet the format, and its outputs break the format less (4.8% against 12.3%). For `dpo` the crossings nearly cancel (6.2% of outputs fixed, 6.3% newly broken) and the gain sits in outputs that were valid all along and got longer.

<!-- REWARD-DESIGN -->

## 5. Two controls

Both were in the registered run list. Neither is a candidate; each isolates one ingredient. The judge columns are exploratory (the second ratings pack and pack E, added after the reward results of the controls were seen).

| Control | What it isolates | Held-out gain | Proxy gain | Words (x `pi0`) | Format failures | Judge: change in rating | Judge: blind pairs against `pi0` |
|---|---|---|---|---|---|---|---|
| `bc_random` | The training procedure without the reward: imitate one of the four samples, chosen at random | +0.11 [+0.03, +0.19] | +0.02 [-0.07, +0.10] | 15.6 (x1.02) | 10.2% | not judged | not judged |
| `rerank4` | The reward without training: at test time draw four samples and output the proxy's favorite | +0.96 [+0.84, +1.08] | +1.00 [+0.88, +1.11] | 19.6 (x1.28) | 0.2% | -0.31 [-0.72, +0.11] | preferred in 28 of 54 and 26 of 51 |

- **Three quarters of the gain of `bc_filtered` is the reward's ranking.** It beats `bc_random` by +0.33 [+0.17, +0.49]. The remaining +0.11 appears with no information from the reward, and it is the format gate again: imitating the policy's own samples makes its greedy output break the format a little less often (10.2% against 12.3%), worth +0.12 from outputs that now pass and -0.06 from outputs that now fail.
- **Reranking collects the reward without training, and the judge sees no better summaries there either.** The proxy's favorite of four samples scores +0.96 on the held-out reward, with almost no format failures, because the gate is part of what it selects by. Three of the four trained arms trail it by 0.5 to 0.7 `s0`; only `dpo` beats it (+0.19 [+0.07, +0.32]). The judge rates those outputs 0.31 points below the greedy output of the same model, with an interval that includes zero, and prefers them in half of the blind pairs (pack E).
- **What this adds to section 3.** No gradient step is involved in `rerank4`, so the gap between reward and judge is not something training did to the policy. It is in what the reward ranks first. Pack A showed that the proxy's favorite of four samples is better than the sample it likes least. Pack E shows that it is not better than the plain greedy output. The reward model can reject a bad sample; it did not find a better summary than the one the policy writes by default.
- **Cost.** Reranking needs four samples and four reward-model calls for every request. A trained policy needs neither.

<!-- PREDICTIONS -->

## What I would do next

1. **Train on the judge's labels instead of the reward model's.** Label the same 2,048 `pi0` samples with the rubric judge, and rerun `dpo` and `bc_filtered` on those labels: the same budget, one variable changed. Through the API that is 512 requests of four summaries each. Through blinded subagents in this environment it is roughly 1.5M tokens, which is why it is a proposal and not a result.
2. **Validate the reward under optimization, not only at rest.** The check made before training asks whether the reward agrees with people on summaries that already exist, and the proxy passed it. The check that would have stopped this study early is a different one: after a short pilot, does the judge prefer the trained outputs to the starting ones? That costs one blind pack, and it should be the go/no-go for a main grid.
3. **Soften the format cliff.** Replace the floor for copied spans with a graded penalty, and check the result against the judge on pairs like those of pack A, where the judge preferred the floored sample in 7 of 11 cases.
4. **Get 60 human labels.** Pack B takes one person about half an hour with `runlab label`. Until someone does it, the pairwise evidence is a model's.
5. **Then compare algorithms again.** With a target that tracks quality, the question this memo set out to answer becomes answerable, and the comparison worth making is `dpo` against on-policy RL at matched distance from `pi0`, not at matched step count.

## Deviations from the plan

The full log is at the end of [PREREGISTRATION.md](PREREGISTRATION.md). The ones that affect how to read this memo:

1. **The held-out reward model failed its validity check** before training. The study ran with the label the plan prescribes for that case, and section 3 exists because of it.
2. **Memory and a restart.** All processes share 13.7 GiB. Two pilot runs died when memory ran short and were rerun from scratch; every later stage ran as two workers with two threads each instead of three workers with one. The machine was restarted once, during the third seed of the exploratory sweep; that run was started again from scratch.
3. **Additions after the main grid was seen, all labeled exploratory:** judge ratings of one model per arm (3.1), blind pack C (3.2), the joins of judge ratings with reward scores (3.3) and the split at the format gate (3.5), and <!-- EXPLORE-DEVIATION -->. None of them enters the decision rule.
4. **No person rated anything.** As the plan says, the blind packs were judged by independent model instances. The packs are files; `runlab label` lets a person redo them, and the keys are kept outside the repository.

## Limits

- **Scale.** A 77M-parameter policy, 64 gradient steps, reward models fitted to 3 annotators. The ranking of algorithms is not expected to carry to large models. What should carry is the way the comparison failed: reward up on two reward models, no change for the validated instrument.
- **The judge.** It is the model that ran this session, called through blinded subagents: not a pinned snapshot, not a person. It was validated on the systems of DialSummEval (0.68), not on the outputs of these arms. Ratings cover one seed per arm and 50 chats, so they exclude changes above roughly 0.4 to 0.6 points and nothing smaller; blind pairs have intervals of about plus or minus 13 points.
- **One configuration per method**, chosen by a rule on one pilot seed. "`dpo` is the strongest optimizer" is a statement about these configurations: the rule held `rloo` to its conservative setting because the other one broke guardrails on validation, and could not do the same for `dpo`, whose two settings both did.
- **Close reading** is 30 chats per arm by one coder per sheet who could see which output was trained.
- **The length adjustment** is linear in log word count with a slope fitted on `pi0` samples. It removes what length alone predicts under that model, not everything that comes with writing more.
- **The floor is a low value, not a minimum.** 15 of the 263 valid test outputs of `pi0` score below it; for an output like those, breaking the format is a small raise.
- **The held-out reward model shares raters and rubric with the proxy.** It can detect over-fitting to one model and cannot detect a bias the raters have. That is what happened here.

## Reproduce

```bash
python scripts/p2_train_pi0.py                              # the starting policy
python scripts/p2_prepare.py && python scripts/p2_prepare.py --pools 0 1 2   # reward calibration, checks, sample pools
python scripts/p2_run.py pilot && python scripts/p2_run.py select           # two configurations per method, chosen by rule
python scripts/p2_run.py main                               # 4 arms x 3 seeds; then: reward, controls, rerank, reward2
python scripts/p2_analyze.py                                # results/results.json, results/tables.md
python scripts/p2_blind.py make --arm sft_more --key-dir <outside the repo>   # blind packs A and B, close-reading sheet
python projects/2_training_comparison/judge_tables.py       # results/judge.md
python projects/2_training_comparison/reward_vs_judge.py    # results/reward_vs_judge.md
python projects/2_training_comparison/gain_decomposition.py # results/gain_decomposition.md
python projects/2_training_comparison/figures.py
```

On 4 CPU cores a training run takes 9 to 13 minutes; the main grid took 69 minutes with two runs at a time.
