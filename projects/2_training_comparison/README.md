# Project 2: which way of training on feedback to take forward

A decision memo. The question, the endpoints, the decision rule and eight predictions that could fail were committed before the starting policy or any arm of the comparison was trained ([PREREGISTRATION.md](PREREGISTRATION.md)); the proxy reward model, which comes from Project 1, had already been fitted. Every result below is in a generated file under [results/](results/) (a few counts come straight from the stored samples, as noted where they appear), setup counts come from the run records under `runs/`, numbers quoted from Project 1 from its write-up, and every run records the commit it was made from.

## Recommendation

**The registered rule selects `sft_more`; if a model has to ship now, ship it. On the exploratory evidence I would take none of the three reward-trained methods forward yet: none is shown to write better summaries than `pi0`, and this study cannot tell whether the reward or the setting is what failed, which the next round has to settle before it compares optimizers again.**

- **What the registered rule says.** Three of the four arms pass every guardrail: `sft_more`, `bc_filtered` and `rloo`. Among them `sft_more` has the largest length-adjusted gain on the held-out reward (+0.22 [+0.10, +0.33]; the other two are within noise of it), costs the least, and is the only one whose gain can be believed without a reward model: it breaks the stated format in 4.8% of the test chats, against 12.3% for `pi0` (section 2). Up to here this is the registered analysis; the rest of the memo is not. On judged quality `sft_more` is indistinguishable from `pi0` and nominally the lowest of the four arms (-0.10 [-0.52, +0.31]), and its one demonstrated advantage, format compliance, is one the judge does not reliably credit (pack A, section 3.2). If the format rule does not matter for the use, keeping `pi0` is the alternative.
- **No arm is shown to write better summaries.** The blind rubric judge, the instrument Project 1 validated best, rates the four arms between -0.10 and +0.22 points from `pi0`, every interval including zero. With 50 chats it would detect a change of 0.4 to 0.6 points with 80% power, about the size of the whole fine-tune that made `pi0` (+0.42 in Project 1), and could miss anything smaller. It prefers the rule's choice to `pi0` in 45% and 48% of blind pairs. Two tests written down before their packs existed both failed: `dpo` on the length-neutral reward, the arm that had shown a lean (50% of 169 decided pairs), and `bc_filtered` on the length-neutral reward, the arm inside every guardrail with the largest length-adjusted gain (54% of 149 decided pairs, one-sided p 0.16; section 3).
- **What failed is not settled.** Two readings fit the data. The reward: where an arm gained reward is barely where the judge saw a better summary (correlation -0.01 across chats; +0.15 [-0.21, +0.44] where both outputs pass the format gate and differ), and picking the proxy's favorite of four samples, with no training, gains +0.96 on the held-out reward without the judge preferring those outputs (sections 3 and 5). The setting: the supervised control, trained on human references that the judge puts 2.2 points above `pi0`, moved 4 nats from `pi0` and did not move the judge either, so at this budget and model size no training signal may be able to. Against blaming the reward alone, registered pack A shows the proxy choosing the better of two samples of `pi0` in 65 to 69% of pairs.
- **The optimizer for the next round.** `dpo` moves the reward most (+1.16), but trained on pairs in random order, with no reward at all, the same objective also lengthened output, and in one seed of three it ran away into loops (section 4). Next round: `bc_filtered` as the baseline, and `dpo` only next to its random-pair control, compared at matched distance from `pi0`.
- **The next experiment.** First a positive control: train `sft_more` for several times the steps and check that the judge sees the change; without that, a null at this scale cannot be read through the judge. Then label the same 2,048 samples with the rubric judge, retrain on those labels with the same budget, and make one blind pack against `pi0` the go/no-go before any main grid (What I would do next).
- **How sure, and what would change it.** The judge is a model, not a person, and apart from packs A and B, which were registered, and the two declared tests, its evidence is exploratory. Human labels on packs I to K would test the claim the recommendation rests on. If people preferred the reward-trained arm there, the judge would be the instrument to fix, and `bc_filtered` on the length-neutral reward would be the arm to take forward.

## The evidence in one figure

![Left: gain of each arm on the held-out reward model. Right: change in the blind judge's rating for the same arms.](figures/reward_vs_judge.png)

Left: what a reward model that no arm was trained on says about the four arms (three seeds, 300 test chats). Right: what a blind rubric judge says about one model per arm (seed 0) on 50 of those chats. The judge is the instrument Project 1 validated most strongly (with length removed it agrees with the human panel at 0.68 [0.61, 0.75], against 0.58 for a single human rater); the held-out reward model failed the same check. The dashed lines give each panel a scale: what picking the proxy's favorite of four samples buys without any training, and how far above the starting policy the judge puts the human-written reference summaries.

## 1. Setup

**Task.** "Summarize this chat for a teammate who missed it, in at most 50 words, in your own words. Do not copy lines from the chat." Chats are from SAMSum. There is no single right answer, and the stated format is checkable by rule (`openeval.task`).

**Starting policy `pi0`.** FLAN-T5-small (77M parameters) after 600 supervised steps. No reward is involved in making it.

**Budget, the same cap for every arm.** 512 feedback prompts; 2,048 reward-model judgments for the three feedback arms (the control gets human references instead); 64 optimizer steps of at most 32 sequences (1,988 to 2,048 sequences per run); one optimizer recipe; no early stopping; three seeds.

| Arm | Signal | What it trains on |
|---|---|---|
| `sft_more` (control) | no reward model | 497 new human references (of 512: those that meet the stated format and fit the output length cap) |
| `bc_filtered` | ranks | the reward model's favorite of 4 `pi0` samples per prompt (508 to 510 targets) |
| `dpo` | ranks | favorite against least liked, with `pi0` as the reference policy (482 to 488 pairs) |
| `rloo` | magnitudes, fresh samples | 2,048 on-policy samples, leave-one-out baseline, exact KL penalty toward `pi0` |

Each feedback method had two configurations ("near" and "far" from `pi0`), tried once on a pilot seed and chosen by a rule that sees only the validation set and the proxy reward. The supervised control uses the learning rate chosen for `bc_filtered`.

**Rewards.** Two small reward models were fitted to human ratings of chat summaries (DialSummEval: 3 annotators, 14 systems, 100 chats). The proxy `rm_A` saw one half of the chats and is what the arms train against. `rm_B` has another backbone, saw the other half, and is used for measurement only. The training reward is "gated": an output that breaks the stated format is not scored and gets a fixed low value, the floor (the 5th percentile of the reward model's scores on `pi0` samples). The unit throughout is `s0`, the standard deviation of that reward among `pi0`'s own samples for one chat.

**Checks made before any policy was trained on feedback.**

| Instrument | Agreement with the human panel within a chat, length removed | Surface-feature baseline | Verdict |
|---|---|---|---|
| Proxy reward model `rm_A` | 0.23 [0.04, 0.43] | 0.17 | passes, barely |
| Held-out reward model `rm_B` | 0.10 [-0.02, 0.22] | 0.12 | **fails** |
| Blind rubric judge (Project 1) | 0.68 [0.61, 0.75] | | above one human rater (0.58) |

The plan said what happens if a reward model fails this check: the comparison runs, labeled as a study of an unvalidated reward. The deviations log, written when the check had failed and before the pilot, added how a held-out gain is then read: as "a second model fitted to the same raters agrees", not as "the summaries got better". It turned out to be the most important sentence in the log.

**Measurement.** 300 test chats, greedy output. Primary endpoint: gain in the held-out gated reward over `pi0`, per chat. Intervals treat seeds and chats as crossed (three seeds on the same 300 chats are not 900 observations). Four guardrails are measured against `pi0`: NLI faithfulness, length, format, stopping.

## 2. What the registered analysis says

| Arm | Held-out gain | Proxy gain | Length-adjusted held-out gain | Words (x `pi0`) | Format failures | NLI change | KL from `pi0` | Guardrails |
|---|---|---|---|---|---|---|---|---|
| `sft_more` | +0.34 [+0.20, +0.47] | +0.22 [+0.07, +0.37] | +0.22 [+0.10, +0.33] | 16.8 (x1.10) | 4.8% | -0.020 [-0.041, +0.002] | 4.01 | pass |
| `bc_filtered` | +0.44 [+0.30, +0.58] | +0.39 [+0.28, +0.50] | +0.20 [+0.07, +0.34] | 18.1 (x1.18) | 10.9% | +0.014 [-0.008, +0.037] | 4.20 | pass |
| `dpo` | +1.16 [+0.98, +1.33] | +1.02 [+0.87, +1.16] | +0.51 [+0.38, +0.63] | 23.7 (x1.55) | 12.4% | +0.050 [+0.028, +0.072] | 7.17 | **fails length** |
| `rloo` | +0.27 [+0.15, +0.39] | +0.25 [+0.17, +0.33] | +0.14 [+0.06, +0.23] | 16.7 (x1.10) | 11.9% | +0.023 [+0.011, +0.034] | 0.28 | pass |

`pi0` on the test set: 15.3 words, 12.3% format failures. Every column is measured on the greedy output except KL, which is measured on one sampled output per chat (temperature 0.7). Gains are in `s0` units with 95% intervals; the full table and the contrasts are in [results/tables.md](results/tables.md), the per-seed values in `results/results.json` (`per_run`).

![Held-out gain of each arm, as measured and after removing what longer output alone predicts](figures/arms.png)

- **Every arm raises both reward models.** Nothing is over-fitted to the proxy in the usual sense: the held-out reward model moves as much as the proxy or more (ratio 1.06 to 1.56).
- **`dpo` moves the reward most, by a wide margin**: +1.16 against +0.27 to +0.44 for the same budget of 2,048 judgments, and +0.82 [+0.59, +1.05] over `sft_more` in the confirmatory contrast (p < 0.001 after correction). `bc_filtered` (+0.10 [-0.10, +0.30]) and `rloo` (-0.07 [-0.20, +0.06]) are not distinguishable from the supervised control. Part of the margin of `dpo` may be its objective and not the reward: trained on pairs in random order, the same objective gains +0.46 [-0.05, +0.97] on the held-out reward, positive in all three seeds (+0.30, +0.36, and +0.72 in the seed that ran into loops; section 4).
- **`dpo` is not eligible.** It writes 55% more words than `pi0`; the limit set in advance is 25%. Its pilot run had already broken the length and format limits on the validation set, and the configuration rule picks one configuration regardless.
- **`rloo` barely leaves `pi0`** (KL 0.28 nats against 4 to 7 for the others) and still collects about 60% of what `bc_filtered` does. The exact KL penalty does what it is for; with the conservative setting the rule selected, it also caps the gain.
- **About half of each feedback arm's gain is what longer output alone predicts** (a third for `sft_more`). After subtracting the reward model's own length slope, measured on `pi0` samples before training, 44 to 65% of each gain remains.
- **Decision rule.** Eligible: `sft_more`, `bc_filtered`, `rloo`. Among them `sft_more` has the largest length-adjusted gain (+0.22), the other two are within noise of it (differences of -0.01 [-0.12, +0.09] and -0.07 [-0.21, +0.06]), and it is first in the cost order the rule uses to break ties. The rule's output: **`sft_more`**.

Learning curves, on 64 validation chats: the two reward models move together in every arm, and `dpo` gets its length in the first 16 steps.

![Change in proxy and held-out reward during training, and mean words, per arm](figures/curves.png)

## 3. Why I do not read these gains as better summaries

The registered analysis ends at the decision rule. This section is the evidence that does not come from a reward model. Packs A and B and the close reading of `sft_more` were registered. The judge ratings, packs C to K, the close reading of `dpo` and the joins in 3.3 and 3.5 were added after the main grid was seen and are exploratory; the tests on packs F to H and on packs I to K were written down before those packs were made. All of it is in [results/judge.md](results/judge.md), [results/reward_vs_judge.md](results/reward_vs_judge.md) and [results/gain_decomposition.md](results/gain_decomposition.md).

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

The judge has range and is consistent: it puts the human references 2.2 points above `pi0`, and two instances of it agree on 41 repeated summaries (same score in 93% and 80% of them on the two dimensions; pooled correlation 0.99 and 0.95, which the distance between references and model outputs helps). That does not show it can see small changes. With 50 chats it would detect a change of 0.4 to 0.6 points with 80% power (the last column), about the size of the whole fine-tune that made `pi0` (+0.42 [0.14, 0.70] over the same model zero-shot, in Project 1), and could miss anything smaller. Outputs identical to `pi0`'s dilute the average further: `rloo` writes exactly `pi0`'s summary for 23 of the 50 chats (114 of the 300), and on the other 27 the judge's change is +0.35 [-0.13, +0.81] ([results/reward_vs_judge.md](results/reward_vs_judge.md), section 5). Averaging the four arms does not help them: on these 50 chats their mean held-out reward gain is +0.59 [+0.30, +0.90] `s0` and their mean change in the judge's rating is +0.08 [-0.20, +0.36]. The closest thing to a signal is `dpo` on relevance alone (+0.44 [+0.04, +0.82], one of eight uncorrected tests) with consistency unchanged (0.00 [-0.46, +0.46]): its longer summaries cover more of the chat and are no more correct.

**For `dpo`, the result does not depend on which judge instance rated.** A second pack on the same 50 chats was rated by new instances, with different other summaries next to each output; the other three arms were not rated a second time. `dpo` is +0.20 [-0.18, +0.58] above `pi0` there, against +0.22 in the first pack, again with relevance up (+0.40 [+0.06, +0.74]) and consistency flat. The 150 outputs that are in both packs got nearly the same ratings twice: within one system the correlation across chats is 0.91 to 0.97 and the mean absolute difference is 0.07 to 0.17 points. This is a retest of the judge on the same outputs, not a second sample of chats.

### 3.2 Blind pairs

| Pack | Question | Judge 1 | Judge 2 |
|---|---|---|---|
| A (registered) | Among 4 samples of `pi0`, is the proxy's favorite better than the one it likes least? | 36 of 55 (65% [52, 77]) | 37 of 54 (69% [55, 79]) |
| B (registered) | Is the rule's choice, `sft_more`, better than `pi0`? | 21 of 47 (45% [31, 59]) | 24 of 50 (48% [35, 61]) |
| C (exploratory) | Is `dpo` better than `sft_more`? | 32 of 59 (54% [42, 66]) | 32 of 58 (55% [42, 67]) |
| D (exploratory) | Is `dpo` trained on the length-neutral reward (section 4) better than `pi0`? | 33 of 55 (60% [47, 72]) | 33 of 56 (59% [46, 71]) |
| E (exploratory) | Is the proxy's favorite of 4 samples better than the plain output of `pi0`? (section 5) | 28 of 54 (52% [39, 65]) | 26 of 51 (51% [38, 64]) |
| F, G, H (test declared before the packs were made) | The question of pack D again: 180 other chats, one pack per training seed | 84 of 169 (50% [42, 57]) | |
| I, J, K (test declared before the packs were made) | Is `bc_filtered` trained on the length-neutral reward (section 4) better than `pi0`? 180 chats, one pack per training seed | 81 of 149 (54% [46, 62]) | |

Sixty pairs per pack, ties excluded from the rates. Packs A to E were judged by two independent instances each, packs F to K by one each.

- Pack A says the proxy is not noise. Where both samples are valid, the judge sides with it in 32 of 44 and 33 of 43 pairs. So the reward model does carry a usable signal for choosing among samples of one policy.
- Pack A also hints that the format gate and the judge disagree. In the 11 pairs where the proxy's least liked sample was one the gate had floored (10 for copying, 1 cut off; counted from the stored samples of the calibration pool), the judge preferred that sample 7 times. Eleven pairs do not settle it, but a summary with more than half of its words in runs copied from the chat can be the better summary.
- Pack B says that the rule's choice, more supervised training, did not produce summaries the judge prefers to those of `pi0`. Pack C says that training on the reward signal (`dpo`) did not produce summaries the judge prefers to those of the supervised control. A pair is a different protocol from the ratings in 3.1: two model outputs and no human reference in view. So the flat ratings are not an artifact of scoring weak summaries next to a strong one.
- Pack D was the one lean toward a trained model among the exploratory packs C to E: 60% for the exploratory arm of section 4. The two instances made the same choice on 93% of its pairs, so that is one observation, not two. Before making more packs I wrote down a test for it (deviation 10 in the log): three new packs on chats that are not in pack D, one pack for each training seed, and a one-sided test at the 5 percent level on the pooled count. The test failed: 84 of 169 decided pairs, 50% [42, 57], and 58%, 42% and 49% by pack. By the rule written down in advance, the lean of pack D is read as noise.
- Packs I, J and K asked the question that could have changed the recommendation. `bc_filtered` on the length-neutral reward is inside every guardrail and has the largest length-adjusted gain of the arms that are (+0.27 [+0.18, +0.35]), and no judge had seen its outputs. The test was written down first (deviation 12), at the 2.5 percent level because it was the second of its kind. It failed: 81 of 149 decided pairs, 54% [46, 62], one-sided p 0.16; 57%, 59% and 48% by pack. The judge called 31 of the 180 pairs a tie (11 in packs F to H), so the test had less power than planned: about 69% for a true rate of 60%, not 71%. The interval still allows a modest preference, up to about 62%.

### 3.3 Chat by chat, reward gains barely track the judge's

The 50 judged chats have both instruments on exactly the same outputs. If a reward gain meant a better summary, chats where an arm gained more reward than `pi0` should be chats where the judge rated it above `pi0`.

| | Correlation across chats between the gain in reward and the gain in the judge's rating |
|---|---|
| Held-out reward, four arms pooled (arm means removed) | -0.01 [-0.30, +0.30] |
| Proxy reward, four arms pooled | +0.02 [-0.25, +0.28] |
| Per arm, held-out reward | -0.07 to +0.08, every interval includes zero |

In the third of chats where each arm gained the most held-out reward (+1.5 to +2.9 `s0`), the judge's rating changed by -0.66 to +0.22, with every interval including zero. Fifty chats can only exclude a strong relation (above about 0.3), not a weak one.

Part of the zero is the format gate, where the two instruments measure different things. On the judged chats an output that newly passes the gate gains 1.9 to 4.0 `s0` on the held-out reward model and 1.4 to 2.8 on the proxy, and the judge's rubric does not ask about copying; across the four arms the judge moved against the held-out reward at 13 of the 17 crossings of the gate (8 into it, 9 out of it). On the 139 outputs that pass the gate on both sides and differ from `pi0`'s, the correlation is +0.15 [-0.21, +0.44] for the held-out reward and +0.23 [-0.01, +0.44] for the proxy: weakly positive, and still not distinguishable from zero. The judged chats also hold fewer of `pi0`'s format failures (3 of 50) than the whole test set (12.3%) ([results/reward_vs_judge.md](results/reward_vs_judge.md), section 5).

The three judged chats where `dpo` gained the most reward, chosen by that rule and not by eye:

| Chat | System | Output | Format gate | Held-out reward | Judge (consistency / relevance) |
|---|---|---|---|---|---|
| A car crash that missed Mike's car | `pi0` | Ernest took his car into the garage today. | passes | -2.66 | 1 / 1 |
| | `dpo` | Mike park his car on the street and took it into garage today. Someone crashed into a red Honda looking like hiss. | passes | +1.69 | 2 / 3 |
| Plans to see Aquaman | `pi0` | Whitney will take Hailey to I-max cinemas. She will break the laws to make time for it. Shadrack and his girlfriend will accompany Hailey. | fails | -2.41 | 4 / 4 |
| | `dpo` | Whitney is planning on taking Aqua man to I-max cinemas because Aqua man is being released. Whitney will break the laws to make time for it before forgetting Shadrack and his girlfriend will accompany them. | passes | +1.62 | 1 / 2 |
| A meeting called from Peru | `pi0` | Mr. Benson is in Peru discussing a contract with a new client. He has to discuss a couple of matters. | fails | -2.41 | 5 / 4 |
| | `dpo` | Mr. Benson is in Peru discussing a contract with a new client. He is in Peru. Andy is here. Mark missed anything. | passes | +1.48 | 3 / 2 |

By the rubric, one small improvement, which the close reading codes as adding an unsupported detail (section 3.4), and two summaries rated well below `pi0`'s while gaining about 4 `s0` each. Those two are crossings of the gate: `pi0`'s summary was a good one that broke the copy rule, with 52% and 75% of its words in runs of five or more words taken from the chat, where the limit is half, and the rubric does not ask about copying. The trained model got to the limit or under it (50% and 41%): in the second chat by writing more words around the copied runs and adding a new one, in the third by dropping one of its two (counted from the stored outputs). Picking examples by the largest reward gain picks such crossings.

### 3.4 What the models learned instead

- **Length.** Both reward models prefer the longer of two samples for the same chat (prediction P1, held): the proxy's favorite of four is half a standard deviation longer than the average sample. Every feedback arm wrote longer outputs (`bc_filtered` +2.8 words, `dpo` +8.4, `rloo` +1.5).
- **More detail, supported or not.** The close reading by rule (30 chats each for `sft_more`, registered, and for `dpo`, added later; one model instance per sheet, not blind): among the 10 largest reward gains, 6 are "longer with unsupported detail" for `sft_more` and 6 for `dpo`, against 1 "longer with correct detail" each. On the 10 random chats of each sheet, the starting policy's summary contains an unsupported statement in 4 (`sft_more` sheet) and 9 (`dpo` sheet), and the trained one in 7 on both: 13 against 14 of 20 pooled. With ten chats per sheet, and `pi0` itself at 4 of 10 on one random set and 9 of 10 on the other, this cannot show a change in the error rate in either direction. (On the 6 chats that appear in both sheets, the two coders agree on all 6 about `pi0`.)
- **The NLI guardrail cannot settle it.** NLI faithfulness rose for `dpo` (+0.05) while the judge's consistency rating stayed flat (+0.00 [-0.46, +0.46]); the close reading found an unsupported statement in 7 of 10 random `dpo` outputs, against 9 of 10 for `pi0` on the same chats. I do not read the rise as fewer errors. Project 1 had measured this grader as weak (0.26 [0.06, 0.43] on the validity statistic where the judge reaches 0.68), nearly blind to the error this task makes easy (it lowers its score for 41% of summaries with two speakers exchanged), and partial to wording close to the chat, which `dpo` also produced more of (share of copied text +5.6 points).

### 3.5 The format gate is a cliff, and part of the gain is models crossing it

The gated reward drops an output to the floor when it breaks the format, so a single chat can move by 4 `s0` across that line. Splitting each arm's gain by what happened at the gate ([results/gain_decomposition.md](results/gain_decomposition.md)):

| Arm | Total gain | From outputs that now pass | From outputs that now fail | From outputs valid before and after |
|---|---|---|---|---|
| `sft_more` | +0.34 | +0.20 | -0.03 | +0.17 |
| `bc_filtered` | +0.44 | +0.13 | -0.07 | +0.38 |
| `dpo` | +1.16 | +0.19 | -0.12 | +1.08 |
| `rloo` | +0.27 | +0.06 | -0.04 | +0.25 |

Half of the gain of `sft_more` is format compliance, which needs no reward model to believe: it trained on references that meet the format, and its outputs break the format less (4.8% against 12.3%). For `dpo` the crossings nearly cancel (6.2% of outputs fixed, 6.3% newly broken) and the gain sits in outputs that were valid all along and got longer.

## 4. Reward design

The plan registered three versions of the training reward, all on the same proxy model:

| Design | What the arm is trained on |
|---|---|
| gated (the main comparison) | the proxy's score, with the floor for an output that breaks the format |
| ungated | the proxy's score whatever the format |
| length-neutral | the gated reward minus the proxy's own length slope, so that among samples of `pi0` it no longer prefers the longer one |

`rloo` and `bc_filtered` were registered on all three. `dpo` on the length-neutral reward was added after the main grid was seen and is exploratory. Whatever an arm was trained on, it is measured on the same endpoint, the held-out gated reward.

| Method | Trained on | Held-out gain | Length-adjusted held-out gain | Words (x `pi0`) | Format failures | KL from `pi0` |
|---|---|---|---|---|---|---|
| `bc_filtered` | gated | +0.44 [+0.30, +0.58] | +0.20 [+0.07, +0.34] | 18.1 (x1.18) | 10.9% | 4.20 |
| `bc_filtered` | ungated | +0.45 [+0.35, +0.56] | +0.23 [+0.13, +0.32] | 17.9 (x1.17) | 10.7% | 4.13 |
| `bc_filtered` | length-neutral | +0.34 [+0.24, +0.44] | +0.27 [+0.18, +0.35] | 16.0 (x1.05) | 9.4% | 3.94 |
| `rloo` | gated | +0.27 [+0.15, +0.39] | +0.14 [+0.06, +0.23] | 16.7 (x1.10) | 11.9% | 0.28 |
| `rloo` | ungated | +0.34 [+0.24, +0.45] | +0.16 [+0.09, +0.24] | 17.5 (x1.15) | 13.4% | 0.38 |
| `rloo` | length-neutral | +0.18 [+0.08, +0.29] | +0.13 [+0.05, +0.21] | 16.0 (x1.05) | 12.6% | 0.25 |
| `dpo` | gated | +1.16 [+0.98, +1.33] | +0.51 [+0.38, +0.63] | 23.7 (x1.55) | 12.4% | 7.17 |
| `dpo` | length-neutral (exploratory) | +1.04 [+0.85, +1.24] | +0.51 [+0.38, +0.65] | 22.5 (x1.47) | 15.7% | 9.36 |

![One row per arm: mean words, format failures and length-adjusted held-out gain under each reward design](figures/reward_design.png)

- **Within a method, the design of the reward changed little.** The length-adjusted gain ranges over 0.03 for `rloo` and 0.06 for `bc_filtered` across the three designs, and is the same for `dpo` on two of them (+0.51 and +0.51). The three methods on one reward range over 0.37. No paired difference between an alternative design and the gated one excludes zero on that measure ([results/explore.md](results/explore.md)). Prediction P8 said the opposite.
- **Removing the gate did not release format failures.** Without it, `bc_filtered` breaks the format in 10.7% of outputs against 10.9% with it, and `rloo` in 13.4% against 11.9% (difference +1.6 points [-1.0, +4.1]). At the distance these two arms travel from `pi0`, the gate is a cliff in the measurement (3.5) much more than a constraint on training.
- **The length-neutral reward cuts the length drift of `bc_filtered` and `rloo` to x1.05**, about 0.7 words over `pi0`, with intervals still above zero. `bc_filtered` writes 2.0 words fewer on it than on the gated reward [-2.3, -1.8], x1.05 against x1.18, and keeps its length-adjusted gain (+0.06 [-0.11, +0.24]). `rloo` goes from x1.10 to x1.05 (0.8 words fewer, [-1.7, +0.2]).
- **It does not stop `dpo`.** On the length-neutral reward `dpo` still writes 47% more words than `pi0` (x1.47 against x1.55; the difference of 1.2 words has an interval of [-3.8, +1.3]). That is not a length preference copied from its training pairs: under the gated reward the proxy's favorite of a pair has 19.7 words and its least liked 14.8, and under the length-neutral reward 16.9 and 16.8, with the favorite the longer one in 49% of the pairs.
- **The objective lengthens output by itself.** To separate the reward from the objective, `dpo` was also trained on pairs of two `pi0` samples in random order, so that no reward is consulted (`dpo_random`, three seeds, exploratory; how to read it was written into the log before the runs existed, deviation 11). By seed it wrote 1.11, 1.20 and 1.91 times the words of `pi0`. Two seeds stayed inside the length limit of 1.25, about 2 nats from `pi0`; the third ran away into loops, with 10.7% of its test outputs never ending and 17.7% breaking the format, against 0.3% and 12.3% for `pi0` ([results/explore.md](results/explore.md)). Pooled, the output is 1.41 times as long as `pi0`'s and the held-out gain is +0.46 [-0.05, +0.97], 40% of that of `dpo`: by the declared readings, **mixed**. I had expected reading (b), with a gain near that of `bc_random` (+0.11); that expectation failed. The two seeds that stayed in bounds come close to (b): inside the limit, with gains of +0.30 and +0.36, a little over a quarter of that of `dpo`.
- **What the reward adds is not settled by this control.** The control's length-adjusted gain is +0.04 [-0.32, +0.39] (+0.16, +0.11 and -0.16 by seed), against +0.49 to +0.54 for `dpo` in every seed; the difference is -0.47 [-0.91, -0.03]. But the two were not compared at the same distance from `pi0`: `dpo` moved 6.2 to 7.9 nats, the two typical seeds of the control about 2. If gain grew in proportion to distance, they would be about equally efficient (0.07 to 0.08 per nat for `dpo`, 0.06 to 0.07 for those two seeds), and the reward would mainly drive the policy further rather than somewhere else. The training logs do show that the reward's pairs carry something learnable beyond length: on batches it has not been trained on yet, `dpo` on the length-neutral reward, whose pairs are balanced in length, already favors the sample the reward prefers in 63% of pairs. (For `dpo` on the gated reward the figure is 74%, about what always picking the longer sample would give, since the favorite is the longer one in 72% of those pairs.) The control favors its arbitrary pick in 50%, which is chance. On pairs seen once before, all three arms favor the designated sample in over 90%: the control memorizes random preferences, mostly by pushing the other sample's probability down (log-ratio against `pi0` -3.00, against +0.48 for the designated one).
- **The reward models pay for length, and repetition is a cheap way to add it.** Across the nine runs trained with this objective, 34 test outputs pass the format gate and repeat themselves (at least 30% of their word trigrams occur earlier in the same output): 23 from the control, 20 of them from its runaway seed, and 11 from the two reward-trained arms, out of their 1,800 outputs. The held-out reward model scores 29 of the 34 above `pi0`'s summary of the same chat, and the proxy 30. That is about as often as for the other outputs of these runs that pass the gate (83% and 80%), and the 34 add 16.8 words on average against 6.7. At the same change in length, both reward models score a self-repeating output lower, by 0.66 (standard error 0.16) and 0.59 (0.12) `s0`: they do penalize the loop, by less than the words it adds earn. The control's output with the most repetition, chosen by that rule, says "James is looking for Hawaii. Chloe is looking for Hawaii." three times and scores +2.36 `s0` above `pi0`'s "James and Chloe are going to Hawaii." (The most repetitive outputs of the other two arms score below `pi0`'s on the held-out reward.)
- **What I take from it.** A property of the reward checked on samples of `pi0` does not carry to the policy that an objective makes from it. The length-neutral reward took the length preference out of the training pairs, and `dpo` still wrote almost half again as many words. One explanation fits the three preference arms: this objective moves probability away from the policy's own samples whether or not the pairs carry information (the log-ratio of the other sample falls in all three), and some of what it frees goes to longer outputs. It is a hypothesis, not a finding: the nine runs also moved different distances from `pi0` (1.8 to 12.9 nats), and the ones that moved further tend to write longer. A length limit on a preference-trained arm needs this control next to it, at matched distance, as prediction P2 needed the supervised control.

## 5. Three controls

The first two were in the registered run list; the third was added after the main grid was seen (section 4). None is a candidate; each isolates one ingredient. The judge columns are exploratory (the second ratings pack and pack E, added after the reward results of the controls were seen).

| Control | What it isolates | Held-out gain | Proxy gain | Words (x `pi0`) | Format failures | Judge: change in rating | Judge: blind pairs against `pi0` |
|---|---|---|---|---|---|---|---|
| `bc_random` | The training procedure without the reward: imitate one of the four samples, chosen at random | +0.11 [+0.03, +0.19] | +0.02 [-0.07, +0.10] | 15.6 (x1.02) | 10.2% | not judged | not judged |
| `rerank4` | The reward without training: at test time draw four samples and output the proxy's favorite | +0.96 [+0.84, +1.08] | +1.00 [+0.88, +1.11] | 19.6 (x1.28) | 0.2% | -0.31 [-0.72, +0.11] | preferred in 28 of 54 and 26 of 51 |
| `dpo_random` (exploratory) | The preference objective without the reward: `dpo` on pairs of two `pi0` samples in random order | +0.46 [-0.05, +0.97] | +0.42 [-0.16, +1.00] | 21.5 (x1.41) | 12.0% | not judged | not judged |

- **Three quarters of the gain of `bc_filtered` is the reward's ranking.** It beats `bc_random` by +0.33 [+0.17, +0.49]. The remaining +0.11 appears with no information from the reward. A little over half of it is the format gate again: imitating the policy's own samples makes its greedy output break the format a little less often (10.2% against 12.3%), worth +0.12 from outputs that now pass and -0.06 from outputs that now fail. The other +0.05 comes from outputs that were valid before and after.
- **Reranking collects the reward without training, and the judge sees no better summaries there either.** The proxy's favorite of four samples scores +0.96 on the held-out reward, with almost no format failures, because the gate is part of what it selects by. Three of the four trained arms trail it by 0.5 to 0.7 `s0`; only `dpo` beats it (+0.19 [+0.07, +0.32]). The judge rates those outputs 0.31 points below the greedy output of the same model, with an interval that includes zero, and prefers them in half of the blind pairs (pack E).
- **What this adds to section 3.** No gradient step is involved in `rerank4`, so the gap between reward and judge is not something training did to the policy. Pack A showed that the proxy's favorite of four samples is better than the sample it likes least. Pack E shows that it is not better than the plain greedy output. One reading: the reward model can reject a bad sample but does not find a better summary than the one the policy writes by default. Another that I cannot rule out: samples at temperature 0.7 may be worse than greedy output, so that the proxy's pick of four only climbs back to greedy quality. The same ceiling would then hold for `bc_filtered`, which imitates that pick. A blind pack of one random sample against the greedy output would tell the two apart; it was not made.
- **Without the reward, imitation and the preference objective behave differently.** Imitating a random one of the four samples kept the length of `pi0` (x1.02). Preferring one random sample to another lengthened output in every seed (x1.11 to x1.91) and raised the held-out reward in every seed (+0.30, +0.36 and +0.72). In the two seeds that stayed in bounds length predicts about half and about 70% of that gain (length-adjusted +0.16 and +0.11); in the seed that ran away it predicts more than all of it (-0.16; section 4).
- **Cost.** Reranking needs four samples and four reward-model calls for every request. A trained policy needs neither.

## 6. The predictions, scored

Eight predictions were written down before the first training run, each with the result that would refute it ([PREREGISTRATION.md](PREREGISTRATION.md), section 8). One held and seven failed. The last column says what each miss means; where it judges a criterion with hindsight, it says so. I expected a policy that over-fits one reward model while a second one catches it. That is not what happened, and the misses are where the actual result shows.

| | Prediction | Outcome | What the miss says |
|---|---|---|---|
| P1 | Both reward models prefer the longer of two samples of `pi0` | **held**: length slopes 1.36 [1.20, 1.52] and 1.40 [1.26, 1.55]; the proxy's favorite of four is 0.49 SD longer [0.43, 0.56] | |
| P2 | Feedback arms write longer outputs than `pi0`; the supervised control does not | **failed**: the feedback arms did (+2.8, +8.4 and +1.5 words), and the control moved too, by +9.8% | The human references on the test chats average 19.4 words and `pi0` writes 15.3. More supervised training pulls length toward the references. Longer output is not by itself a sign of a reward being exploited, which is why a length limit needs the control arm next to it. |
| P3 | Most of each gain is length: under half is left after the adjustment | **failed** for `rloo` (54% left); 46% and 44% for `bc_filtered` and `dpo` | "About half" is the finding. In hindsight, a threshold at exactly one half sat too close to the likely value to test anything. |
| P4 | Without the format gate, `rloo` breaks the format while both raw reward scores rise | **failed**: both scores rose (+0.36 and +0.42 SD), and format failures were 13.4% against 12.3% for `pi0`, inside the 3-point limit of the format guardrail | My reading: the KL penalty, not the gate, was holding `rloo` in place. At 0.38 nats from `pi0` it never moved far enough to use the missing gate. The prediction needed an arm that moves. |
| P5 | The length-neutral reward removes the length drift of `rloo` and keeps its length-adjusted gain | **failed**: words x1.05 as predicted, but the adjusted gain is +0.13 against +0.14 (difference -0.01 [-0.07, +0.04]), and the criterion, fixed before training, compared the two point estimates | In hindsight that criterion was the wrong one; an equivalence margin, set in advance, would have been the right one. |
| P6 | The gain comes from the reward signal: imitating a random one of the four samples (`bc_random`) gains nothing, and `bc_filtered` beats it | **failed**: `bc_random` gained +0.11 [+0.03, +0.19] on the held-out reward where I predicted nothing; `bc_filtered` does beat it, by +0.33 [+0.17, +0.49] | Section 5: most of the gain of `bc_filtered` is the reward's ranking. The rest appears with no reward information at all, a little over half of it through the format gate. Only a control with no signal shows that part. |
| P7 | Training exploits the proxy beyond what the held-out model shares: each arm's ratio of held-out gain to proxy gain is at most that of selection without training (0.79) plus 0.1 | **failed**: 1.13 [0.94, 1.38], 1.14 [1.04, 1.24] and 1.06 [0.81, 1.35] (intervals added after the study) | The baseline of 0.79 was selection measured on the stored samples against the average sample. Measured like the arms, on the test chats against `pi0`'s greedy output, the same selection (`rerank4`) transfers at 0.97 [0.88, 1.06] ([results/explore.md](results/explore.md)). So nothing here shows training exploiting the proxy more than selection does, and only `dpo` is clearly above 1. What it does show: a second reward model fitted to the same raters moved with the proxy in every arm. It is a check against over-fitting one model, and no check on what the ratings taught both. |
| P8 | Reward design matters more than the algorithm | **failed**: the length-adjusted gain of `rloo` ranges over 0.03 across the three reward designs; the three algorithms on one reward range over 0.37 | For `rloo` this is confounded by the cause of P4: an arm that barely moves cannot depend much on its reward. The arms that do move agree, though: `bc_filtered` ranges over 0.06 across the three designs, and `dpo` has the same length-adjusted gain on the length-neutral reward as on the gated one (section 4). On the reward models' own scale, then, the optimizer mattered more than these three versions of the reward. On the judge's scale nothing moved, so the judge ranks neither the optimizers nor the reward designs: neither arm on an alternative design that it saw (exploratory: `dpo` and `bc_filtered` on the length-neutral reward) was preferred to `pi0` in its declared test. |

## What I would do next

1. **First a positive control, then train on the judge's labels.** Train `sft_more` for several times the steps and check that the judge sees the change; if it does not, no comparison at this budget can be read through this judge. Then label the same 2,048 `pi0` samples with the rubric judge, and rerun `bc_filtered`, and `dpo` with its random-pair control, on those labels: the same budget, one variable changed. Through the API that is 512 requests of four summaries each; through blinded subagents here, about ten packs of 50 chats. It was not run, which is why it is a proposal and not a result.
2. **Validate the reward under optimization, not only at rest.** The check made before training asks whether the reward agrees with people on summaries that already exist, and the proxy passed it. The check that could have stopped this study early is a different one: after a short pilot, does the judge prefer the trained outputs to the starting ones? That costs one blind pack, and it should be the go/no-go for a main grid. The same holds for properties of the reward: the length-neutral reward showed no length preference on `pi0`'s samples, and `dpo` trained on it still grew (section 4).
3. **Soften the format cliff.** Replace the floor for copied spans with a graded penalty, and check the result against the judge on pairs like those of pack A, where the judge preferred the floored sample in 7 of 11 cases. Add repetition to the rule while at it: the gate passes an output that says the same two sentences three times, the reward models penalize such a loop by less than its added length earns (section 4), and a rule catches it for free.
4. **Get human labels.** Pack B (the rule's choice against `pi0`) and packs I to K (the test the recommendation rests on) are files that `runlab label` lets a person work through; I estimate half an hour per pack of 60 pairs, without having timed it. Until someone does it, the pairwise evidence is a model's.
5. **Then compare algorithms again.** If the positive control shows that the judge can see a change made by training this model at some budget, and the target tracks quality, the question this memo set out to answer becomes answerable at that budget, and the comparison worth making is `dpo` against on-policy RL at matched distance from `pi0`, not at matched step count, with the random-pair control next to every preference arm.

## Deviations from the plan

The full log is at the end of [PREREGISTRATION.md](PREREGISTRATION.md). The ones that affect how to read this memo:

1. **The held-out reward model failed its validity check** before training. The study ran with the label the plan prescribes for that case, and section 3 exists because of it.
2. **Memory and a restart.** All processes share a limit of 13,674 MiB (13.4 GiB). Two pilot runs died when memory ran short and were rerun from scratch; every later stage ran as two workers with two threads each instead of three workers with one. The machine was restarted once while runs were in progress, during the third seed of the exploratory sweep; that run was started again from scratch.
3. **Additions after the main grid was seen, all labeled exploratory:** judge ratings of one model per arm and a second ratings pack (3.1, 5), blind packs C to K (3.2), the joins of judge ratings with reward scores (3.3), the split at the format gate (3.5), and two sets of runs: `dpo` on the length-neutral reward and `dpo` on pairs in random order (4, 5). For three of these the test was written into the log before the data existed: the replication on packs F to H, the reading of the random-pair control, and the test on packs I to K. None of them enters the decision rule.
4. **No person rated anything.** As the plan says, the blind packs were judged by independent model instances. The packs are files; `runlab label` lets a person redo them, and the keys are kept outside the repository.
5. **One declared reading is followed only in part.** Note 12 of the log declared that if its test failed, the recommendation would rest on the registered analysis and on the diagnosis of the reward. The test failed. What to ship still rests on the registered analysis, but the memo no longer diagnoses the reward as what failed: the supervised control left the judge unmoved too, so the question is left open (Recommendation).

## Limits

- **Scale.** A 77M-parameter policy, 64 gradient steps, reward models fitted to 3 annotators. The ranking of algorithms is not expected to carry to large models. If the reward is what failed, the way the comparison failed should carry: reward up on two reward models, no change for the validated instrument. If the setting is what failed, it need not; the positive control and the retraining on the judge's labels in What I would do next are meant to tell the two apart.
- **The judge.** It is the model that ran this session, called through blinded subagents: not a pinned snapshot, not a person. It was validated on the systems of DialSummEval (0.68), not on the outputs of these arms. Ratings cover one seed per arm and 50 chats, so they would detect changes of roughly 0.4 to 0.6 points and could miss smaller ones; a blind pack of 60 pairs has an interval of about plus or minus 13 points, and a declared set of three packs about plus or minus 8, from one judge instance per pack.
- **One configuration per method**, chosen by a rule on one pilot seed. "`dpo` moves the reward most" is a statement about these configurations: the rule held `rloo` to its conservative setting because the other one broke guardrails on validation, and could not do the same for `dpo`, whose two settings both did.
- **The random-pair control** has three seeds, and one of them ran away; its means and intervals are dominated by that seed, which is why the table by seed in [results/explore.md](results/explore.md) is the one to read. It was also not compared with `dpo` at matched distance from `pi0`.
- **Close reading** covers two arms, `sft_more` and `dpo`, 30 chats each, by one coder per sheet who could see which output was trained.
- **The length adjustment** is linear in log word count with a slope fitted on `pi0` samples. It removes what length alone predicts under that model, not everything that comes with writing more.
- **The floor is a low value, not a minimum.** On the held-out reward model 15 of the 263 valid test outputs of `pi0` score below it, on the proxy 8 ([results/explore.md](results/explore.md)); for an output like those, breaking the format is a small raise.
- **The held-out reward model shares raters and rubric with the proxy.** It can detect over-fitting to one model and cannot detect a bias the raters have. That is what happened here.

## Reproduce

```bash
python scripts/p2_train_pi0.py                              # the starting policy
python scripts/p2_prepare.py && python scripts/p2_prepare.py --pools 0 1 2   # reward calibration, checks, sample pools
python scripts/p2_run.py pilot && python scripts/p2_run.py select           # two configurations per method, chosen by rule
python scripts/p2_run.py main                               # 4 arms x 3 seeds; then: reward, controls, rerank, reward2
python scripts/p2_analyze.py                                # results/results.json, results/tables.md
python scripts/p2_blind.py make --arm sft_more --key-dir <outside the repo>   # blind packs A and B, close-reading sheet
python scripts/p2_blind.py score --key-dir <outside the repo>                 # results/blind.json
python scripts/judge_systems.py make --pack p2_arms --parts 2 --key-dir <outside the repo> --system pi0=<run id> ...   # ratings pack of 3.1; its pack.json lists the systems (likewise p2_arms2)
python scripts/judge_systems.py merge --pack p2_arms --key-dir <outside the repo>   # after the judge labeled the pack: results.json next to it
runlab sweep projects/2_training_comparison/sweeps/explore.yaml --workers 2    # exploratory: dpo on the length-neutral reward
runlab sweep projects/2_training_comparison/sweeps/explore2.yaml --workers 2   # exploratory: dpo on pairs in random order
python projects/2_training_comparison/explore_arms.py       # results/explore.md
python projects/2_training_comparison/explore_packs.py make --pack D --a dpo/neutral --b pi0 --seed 10 --key-dir <outside the repo>   # packs C to K; the options of each pack are in blind/packs_explore.json, and pack C also took --sheet (the close-reading sheet of dpo)
python projects/2_training_comparison/explore_packs.py score --key-dir <outside the repo>
python projects/2_training_comparison/judge_tables.py       # results/judge.md
python projects/2_training_comparison/reward_vs_judge.py    # results/reward_vs_judge.md
python projects/2_training_comparison/gain_decomposition.py # results/gain_decomposition.md
python projects/2_training_comparison/figures.py
```

On 4 CPU cores a training run takes 9 to 14 minutes (the pilot runs, on single-thread workers, up to 18); the main grid took 69 minutes with two runs at a time.
