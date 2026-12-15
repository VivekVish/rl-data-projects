# Project 2: exploratory arms

Chosen after the main grid was seen, so these are not confirmatory. Same test chats, endpoints and intervals as `tables.md`.

| arm | held-out gain | proxy gain | length-adjusted held-out gain | words (x pi0) | gate failures | NLI change | KL from pi0 | guardrails failed |
|---|---|---|---|---|---|---|---|---|
| dpo/neutral | +1.04 [+0.85, +1.24] | +0.92 [+0.72, +1.12] | +0.51 [+0.38, +0.65] | 22.5 (x1.47) | 15.7% | +0.073 [+0.051, +0.096] | 9.36 | G2, G3 |

| a minus b | held-out gain | length-adjusted held-out gain | words | NLI faithfulness |
|---|---|---|---|---|
| dpo/neutral - dpo | -0.11 [-0.20, -0.02] | +0.01 [-0.12, +0.13] | -1.2 [-3.8, +1.3] | +0.023 [+0.014, +0.033] |
| dpo/neutral - sft_more | +0.71 [+0.45, +0.96] | +0.30 [+0.15, +0.44] | +5.7 [-0.9, +12.3] | +0.093 [+0.071, +0.115] |

Code behind these runs: dpo/neutral: commits `622036a`, `f857228`, 0 runs started with uncommitted code, code files that differ from the first registered main run: none.

## Training pairs of the preference method, by reward design

From the stored samples of `pi0` (three pools of 512 prompts, 4 samples each): the pair is the proxy's favorite and least liked sample of a prompt, kept when they differ by at least the gap threshold. No model is involved in this table.

| reward design | pairs kept | favorite, words | least liked, words | favorite is longer | same length |
|---|---|---|---|---|---|
| gated | 1455 of 1536 | 19.7 | 14.8 | 72% | 4% |
| ungated | 1466 of 1536 | 20.0 | 13.9 | 76% | 4% |
| neutral | 1453 of 1536 | 16.9 | 16.8 | 49% | 5% |
