# Project 2: exploratory arms

Chosen after the main grid was seen, so these are not confirmatory. Same test chats, endpoints and intervals as `tables.md`.

| arm | held-out gain | proxy gain | length-adjusted held-out gain | words (x pi0) | gate failures | NLI change | KL from pi0 | guardrails failed |
|---|---|---|---|---|---|---|---|---|
| dpo/neutral | +1.04 [+0.85, +1.24] | +0.92 [+0.72, +1.12] | +0.51 [+0.38, +0.65] | 22.5 (x1.47) | 15.7% | +0.073 [+0.051, +0.096] | 9.36 | G2, G3 |

| a minus b | held-out gain | length-adjusted held-out gain | words | NLI faithfulness |
|---|---|---|---|---|
| dpo/neutral - dpo | -0.11 [-0.20, -0.02] | +0.01 [-0.12, +0.13] | -1.2 [-3.8, +1.3] | +0.023 [+0.014, +0.033] |
| dpo/neutral - sft_more | +0.71 [+0.45, +0.96] | +0.30 [+0.15, +0.44] | +5.7 [-0.9, +12.3] | +0.093 [+0.071, +0.115] |
