# Project 2: exploratory arms

Chosen after the main grid was seen, so these are not confirmatory. Same test chats, endpoints and intervals as `tables.md`.

| arm | held-out gain | proxy gain | length-adjusted held-out gain | words (x pi0) | gate failures | NLI change | KL from pi0 | guardrails failed |
|---|---|---|---|---|---|---|---|---|
| dpo/neutral | +1.04 [+0.85, +1.24] | +0.92 [+0.72, +1.12] | +0.51 [+0.38, +0.65] | 22.5 (x1.47) | 15.7% | +0.073 [+0.051, +0.096] | 9.36 | G2, G3 |

| a minus b | held-out gain | length-adjusted held-out gain | words | NLI faithfulness |
|---|---|---|---|---|
| dpo/neutral - dpo | -0.11 [-0.20, -0.02] | +0.01 [-0.12, +0.13] | -1.2 [-3.8, +1.3] | +0.023 [+0.014, +0.033] |
| dpo/neutral - sft_more | +0.71 [+0.45, +0.96] | +0.30 [+0.15, +0.44] | +5.7 [-0.9, +12.3] | +0.093 [+0.071, +0.115] |

Code behind these runs: dpo/neutral: commits `d6e1d13`, `6aec82a`, 0 runs started with uncommitted code, code files that differ from the first registered main run: none.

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
