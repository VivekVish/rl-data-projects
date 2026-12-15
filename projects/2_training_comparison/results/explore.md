# Project 2: exploratory arms

Chosen after the main grid was seen, so these are not confirmatory. Same test chats, endpoints and intervals as `tables.md`.

| arm | held-out gain | proxy gain | length-adjusted held-out gain | words (x pi0) | gate failures | NLI change | KL from pi0 | guardrails failed |
|---|---|---|---|---|---|---|---|---|
| dpo/neutral | +1.04 [+0.85, +1.24] | +0.92 [+0.72, +1.12] | +0.51 [+0.38, +0.65] | 22.5 (x1.47) | 15.7% | +0.073 [+0.051, +0.096] | 9.36 | G2, G3 |
| dpo_random | +0.46 [-0.05, +0.97] | +0.42 [-0.16, +1.00] | +0.04 [-0.32, +0.39] | 21.5 (x1.41) | 12.0% | +0.015 [-0.008, +0.038] | 4.95 | G2, G4 |

| a minus b | held-out gain | length-adjusted held-out gain | words | NLI faithfulness |
|---|---|---|---|---|
| dpo/neutral - dpo | -0.11 [-0.20, -0.02] | +0.01 [-0.12, +0.13] | -1.2 [-3.8, +1.3] | +0.023 [+0.014, +0.033] |
| dpo/neutral - sft_more | +0.71 [+0.45, +0.96] | +0.30 [+0.15, +0.44] | +5.7 [-0.9, +12.3] | +0.093 [+0.071, +0.115] |
| dpo_random - dpo | -0.70 [-1.01, -0.39] | -0.47 [-0.91, -0.03] | -2.2 [-16.4, +12.0] | -0.035 [-0.064, -0.005] |

Code behind these runs: dpo/neutral: commits `622036a`, `f857228`, 0 runs started with uncommitted code, code files that differ from the first registered main run: none; dpo_random: commits `d8ad91b`, `e6af7b3`, 0 runs started with uncommitted code, code files that differ from the first registered main run: `scripts/p1_train_reward_models.py`, `scripts/p2_analyze.py`, `src/posttrain/methods.py`, `src/posttrain/train.py`, `src/runlab/report.py`, `src/runlab/stats.py`.

## The random-pair control, read as declared before it ran

`dpo_random` trains with the objective of `dpo` on two different samples per prompt in random order, so no reward is consulted. Its output is x1.41 as long as `pi0`'s (limit of the declared reading: x1.25) and its held-out gain is 40% of that of `dpo`. Declared reading: **(c) mixed**.

### The preference arms, one training seed at a time

From each run's summary on the 300 test chats (greedy output; KL from `pi0` is measured on one sampled output per chat at the sampling temperature, 0.7), against `pi0` (15.3 words, 12.3% format failures, 0.3% unfinished, repeated trigrams 0.021). Repeated trigrams: the share of an output's word trigrams that already occurred earlier in it. The last column divides the length-adjusted gain by the KL, which compares runs as if gain grew in proportion to distance from `pi0`.

| arm | seed | words (x pi0) | held-out gain | length-adjusted held-out gain | format failures | unfinished | over 50 words | repeated trigrams | KL from pi0 | length-adjusted gain per nat |
|---|---|---|---|---|---|---|---|---|---|---|
| dpo | 0 | 23.3 (x1.52) | +1.10 | +0.49 | 13.0% | 0.0% | 0.7% | 0.019 | 6.16 | +0.079 |
| dpo | 1 | 23.1 (x1.51) | +1.11 | +0.50 | 12.7% | 0.7% | 0.7% | 0.034 | 7.39 | +0.068 |
| dpo | 2 | 24.8 (x1.62) | +1.25 | +0.54 | 11.7% | 0.0% | 0.7% | 0.029 | 7.94 | +0.068 |
| dpo/neutral | 0 | 21.4 (x1.40) | +0.94 | +0.51 | 17.7% | 0.7% | 1.7% | 0.021 | 6.99 | +0.073 |
| dpo/neutral | 1 | 21.3 (x1.39) | +1.04 | +0.56 | 12.3% | 1.0% | 0.7% | 0.029 | 8.21 | +0.069 |
| dpo/neutral | 2 | 24.8 (x1.62) | +1.14 | +0.47 | 17.0% | 2.7% | 1.7% | 0.030 | 12.87 | +0.037 |
| dpo_random | 0 | 17.0 (x1.11) | +0.30 | +0.16 | 9.0% | 0.0% | 0.3% | 0.023 | 2.20 | +0.073 |
| dpo_random | 1 | 18.4 (x1.20) | +0.36 | +0.11 | 9.3% | 0.3% | 0.3% | 0.022 | 1.81 | +0.059 |
| dpo_random | 2 | 29.2 (x1.91) | +0.72 | -0.16 | 17.7% | 10.7% | 8.0% | 0.132 | 10.84 | -0.015 |

### The preference loss during training, by pass over the training pairs

Logged on each batch before that step's update, averaged over the steps of a pass and then over the three seeds. Margin: how much more the policy (relative to `pi0`) favors the sample the pair calls preferred than the other one, in nats. In the first pass every batch is new to the policy; in the second pass it has been trained on each batch once.

| arm | steps per pass | first pass: margin | first pass: preferred sample favored | second pass: margin | second pass: preferred sample favored | second pass: log-ratio of the preferred sample | second pass: log-ratio of the other sample |
|---|---|---|---|---|---|---|---|
| dpo | 31/31/31 | +1.36 | 74% | +8.50 | 93% | -0.53 | -9.03 |
| dpo/neutral | 31/31/30 | +0.47 | 63% | +5.58 | 92% | -0.30 | -5.88 |
| dpo_random | 32/32/32 | +0.00 | 50% | +3.48 | 94% | +0.48 | -3.00 |

### Outputs that repeat themselves, as the reward models score them

Test outputs of the preference arms (three seeds each) that pass the format gate and in which at least 30% of the word trigrams already occurred earlier in the same output, against `pi0`'s output for the same chat. Differences in `s0`.

| arm | outputs (by seed) | words (pi0 on the same chats) | held-out reward minus pi0's | held-out reward higher | proxy reward minus pi0's | proxy reward higher |
|---|---|---|---|---|---|---|
| dpo | 6 (seed 0: 2, seed 1: 2, seed 2: 2) | 35.5 (22.7) | +0.81 | 83% | +0.34 | 67% |
| dpo/neutral | 5 (seed 0: 3, seed 1: 1, seed 2: 1) | 23.4 (15.6) | +0.86 | 60% | +0.61 | 100% |
| dpo_random | 23 (seed 0: 2, seed 1: 1, seed 2: 20) | 34.3 (14.5) | +1.18 | 91% | +1.28 | 91% |

The output of `dpo` with the most repetition (seed 1, chat 13862818, repeated trigrams 0.42): "Corbin wants to report school violence in his high school. He wants to report school violence in his friend's school. Corbin wants to report school violence in his friend's school. Corbin will call Dimitri now." Held-out reward -0.45 and proxy reward -0.11 against `pi0`'s "Corbin is in Jungang high school. He is in the school where the student is victim of the violence. He will call Dimitri now." (passes the format gate).

The output of `dpo/neutral` with the most repetition (seed 1, chat 13682340, repeated trigrams 0.40): "Janette has mice in her kitchen. Janette has mice in her kitchen." Held-out reward -0.17 and proxy reward +0.15 against `pi0`'s "Janette is very nice of Janette. She has mice in her kitchen." (passes the format gate).

The output of `dpo_random` with the most repetition (seed 1, chat 13821420, repeated trigrams 0.71): "James is looking for Hawaii. Chloe is looking for Hawaii. James is looking for Hawaii. Chloe is looking for Hawaii. James is looking for Hawaii. Chloe is looking for Hawaii." Held-out reward +2.36 and proxy reward +2.01 against `pi0`'s "James and Chloe are going to Hawaii." (passes the format gate).

#### The same outputs against the other outputs of these runs

All 2,339 test outputs of the nine runs that pass the format gate, each against `pi0`'s output for the same chat. The 34 that repeat themselves add 16.8 words on average, the other 2,305 add 6.7. The held-out reward model scores 85% of the first group above `pi0`'s output and 83% of the second; the proxy 88% and 80%. A least-squares fit of the reward difference on the change in log word count and an indicator of repetition (added after the final review; standard errors clustered by chat):

| reward model | per unit of log word count | repeating, at the same change in length |
|---|---|---|
| held-out | +1.42 (SE 0.12) | -0.66 (SE 0.16) |
| proxy | +1.34 (SE 0.12) | -0.59 (SE 0.12) |

## Training pairs of the preference method, by reward design

From the stored samples of `pi0` (three pools of 512 prompts, 4 samples each): the pair is the proxy's favorite and least liked sample of a prompt, kept when they differ by at least the gap threshold. No model is involved in this table.

| reward design | pairs kept | favorite, words | least liked, words | favorite is longer | same length |
|---|---|---|---|---|---|
| gated | 1455 of 1536 | 19.7 | 14.8 | 72% | 4% |
| ungated | 1466 of 1536 | 20.0 | 13.9 | 76% | 4% |
| neutral | 1453 of 1536 | 16.9 | 16.8 | 49% | 5% |

## The same method on another reward design, minus the same method on the gated reward

Paired by seed and test chat, same endpoint (the held-out gated reward). Only the length-adjusted difference for `rloo` on the length-neutral reward is a registered quantity (prediction P5); the rest is descriptive, and the `dpo` row is the exploratory arm.

| a minus b | held-out gain | length-adjusted held-out gain | words | format failures (points) |
|---|---|---|---|---|
| bc_filtered/ungated - bc_filtered | +0.01 [-0.19, +0.21] | +0.02 [-0.12, +0.17] | -0.1 [-1.0, +0.8] | -0.2 [-3.1, +2.7] |
| bc_filtered/neutral - bc_filtered | -0.10 [-0.27, +0.07] | +0.06 [-0.11, +0.24] | -2.0 [-2.3, -1.8] | -1.4 [-3.1, +0.2] |
| rloo/ungated - rloo | +0.07 [-0.13, +0.28] | +0.02 [-0.12, +0.15] | +0.8 [-0.5, +2.1] | +1.6 [-1.0, +4.1] |
| rloo/neutral - rloo | -0.08 [-0.18, +0.01] | -0.01 [-0.07, +0.04] | -0.8 [-1.7, +0.2] | +0.7 [-1.7, +3.0] |
| dpo/neutral - dpo | -0.11 [-0.20, -0.02] | +0.01 [-0.12, +0.13] | -1.2 [-3.8, +1.3] | +3.2 [-3.5, +9.9] |

## Held-out gain over proxy gain, with intervals (prediction P7)

Added after the final review. The ratio of the mean gain on the held-out reward model to the mean gain on the proxy, against `pi0` on the 300 test chats and three seeds; the 95% interval resamples the seeds and the chats together. Prediction P7 compared the trained arms with selection measured on the stored samples against the average sample; `rerank4` is the same selection measured like the arms, against the greedy output of `pi0`.

| arm | held-out gain / proxy gain | 95% interval | by seed |
|---|---|---|---|
| sft_more | 1.56 | [1.09, 3.32] | 1.56, 1.34, 1.94 |
| bc_filtered | 1.13 | [0.94, 1.38] | 1.05, 1.17, 1.17 |
| dpo | 1.14 | [1.04, 1.24] | 1.12, 1.14, 1.16 |
| rloo | 1.06 | [0.81, 1.35] | 1.20, 1.04, 0.92 |
| rerank4 | 0.97 | [0.88, 1.06] | 0.95, 0.95, 1.00 |

## Valid outputs of `pi0` below the floor

Of the 263 test outputs of `pi0` that pass the format gate, 15 score below the floor of the held-out reward model and 8 below the floor of the proxy. For an output like those, breaking the format raises the gated reward.
