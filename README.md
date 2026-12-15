# RL data: three representative projects on one open-ended task

The role description for a research engineer on RL data names three representative projects:

1. design an evaluation for an open-ended task,
2. compare several approaches to training a model, and recommend which to take forward,
3. build a tool that helps researchers run and understand experiments faster.

This repository builds all three, end to end, as one small research program instead of three demos, because that is how they depend on each other in practice. The evaluation decides what "better" means and which automatic graders can be trusted. The training comparison optimizes a reward learned from human ratings and needs that evaluation to find out what actually improved. The tool ran both, and is the reason the results could be redone after crashes and read row by row.

**The task.** "Summarize this chat for a teammate who missed it, in at most 50 words, in your own words." The chats are from SAMSum; the human feedback is the DialSummEval study, in which 3 annotators rated 1,400 summaries of 100 of those chats. It is a task with no single right answer, human ratings with real flaws, and outputs short enough that every claim can be checked by reading. Every model is a transformer: FLAN-T5 policies, cross-encoder reward models, an NLI grader, a Claude judge.

**The scale.** 4 CPU cores, no GPU, and a memory limit of 13,674 MiB (13.4 GiB) shared by all processes. The policy has 77M parameters and a training run is 64 gradient steps. The questions, the statistics and the failure modes are the ones that matter at full scale. The absolute quality of these models is not, and nothing here claims it.

| | Project | The question | What came out | Read |
|---|---|---|---|---|
| 1 | Evaluation for an open-ended task | Which graders measure the quality of a summary, and not its length or which system wrote it? | Of the graders tested, only a model judge given the written rubric is clearly better than trivial baselines when checked against people (worth about 1.3 human raters). On the same 50 held-out chats, ROUGE-L, NLI and a reward model fitted to the ratings are worth 0.11, 0.06 and 0.22 of one rater; counting surface features is worth 0.20. The human labels themselves reward length and copying. | [design doc](projects/1_open_ended_eval/README.md) |
| 2 | Compare training approaches | With 2,048 scored samples from a learned reward, which post-training method should go forward? | All four methods raised the reward, on the proxy and on a second reward model that none of them trained on. A blind judge saw no better summaries from any of them, and picking the reward model's favorite of four samples, with no training, gains more reward than three of the four methods. The rule fixed in advance selects more supervised fine-tuning. The recommendation: take none of the reward-trained methods forward yet, and first find out whether the reward or the setting (this training budget and model size) is what failed. | [decision memo](projects/2_training_comparison/README.md), [pre-registration](projects/2_training_comparison/PREREGISTRATION.md) |
| 3 | A tool to run and understand experiments | What made this slow, and what removes it? | `runlab`: a row-level cache (a 30 minute scoring pass reruns in 3.4 s), resumable sweeps (two workers that died when memory ran out were recorded as failed and rerun alone), paired statistics with the right unit, automatic checks, row-level diffs, blind labeling packs, a one-file report. | [guide](projects/3_experiment_tool/README.md) |

## Three results

### 1. Under a fair test the cheap graders barely beat counting surface features, and the labels have a bias

Agreement with a panel of human raters is usually reported across everything rated. In that view a lookup table that only knows which system wrote a summary scores 0.70. The test used here compares summaries of the same chat written by similar systems, and removes what word count explains. Under it, one human rater scores 0.58, the model judge 0.68, and the cheap graders 0.23 to 0.30, next to 0.17 for a baseline that only counts surface features.

![Scorecard](projects/1_open_ended_eval/figures/scorecard.png)

Six systems under four graders. The dashed line is a human-written summary. Only the judge puts the human summary clearly above all four small models; by ROUGE-L the best model is level with a second person, and the reward model fitted to human ratings scores a 33-word model output level with the human summary. The same reward model, taken as is, scores the whole chat pasted above the human summary in 99 percent of chats: the raters rewarded length and copying, and it learned that.

### 2. Four training methods raised the reward, and a blind judge saw no better summaries

![Left: gain of each arm on the held-out reward model. Right: change in the blind judge's rating for the same arms.](projects/2_training_comparison/figures/reward_vs_judge.png)

Three ways of training on the same budget of 2,048 reward-model judgments and a supervised control, three seeds each, analysed by a plan that was committed before any of them was trained. Left: every arm gains on a reward model it was not trained on, `dpo` by more than one standard deviation of the starting policy's own samples. Right: the judge that Project 1 validated against people, rating one model per arm on 50 of the test chats, cannot tell any arm from the starting policy, while it puts human-written summaries 2.2 points higher. The dashed line on the left is a control with no training at all: output the reward model's favorite of four samples. It collects +0.96, more than three of the four trained arms, and the judge prefers it in half of the blind pairs.

Seven of the eight predictions I registered failed. The one that taught most was the belief that a second reward model, fitted to the same raters on other chats, would catch a policy that games the first. It moved with the proxy in every arm: both learned from the same raters, their taste for longer output included. The judge, which does not descend from those ratings, saw no better summaries from any arm; at this budget it saw none from training on human references either, so whether the reward or the setting is what failed is still open. Two blind tests that I wrote down before their packs existed, one for the arm that had shown a lean and one for the best-behaved reward-trained arm, both failed. A control trained on random preferences showed that the preference objective lengthens output with no reward at all. In one seed it fell into loops. Where a loop passed the format gate, both reward models still scored it above the starting policy's summary almost every time (the held-out model in 19 of 20, the proxy in 18), because they pay for length.

### 3. The tool is why the first two could be trusted

![The top of a generated report: flags first, then arms with intervals](projects/3_experiment_tool/figures/report.png)

Three moments where `runlab` changed the outcome, not only the speed:

- **A crash cost minutes.** Two of three training workers died as the machine ran out of memory. The sweep recorded both as failed, and starting it again with `--retry-failed` reran those two and nothing else. Later the whole machine was restarted in the middle of a run; the same flag found the orphaned run and started it again.
- **A table of means would have hidden the mechanism.** `runlab diff --movers` joins two runs on the chat and prints the rows that moved most, with their text. The ten largest differences between two of the models all had an output at the format floor on one side, which is where the reading in result 2 started.
- **The intervals are for the design that was run.** Three seeds scored on the same 300 chats are crossed, not 900 observations. In a simulation of that design the tool's interval covers 93 to 98% of the time; a bootstrap over chats falls to 30% when seeds differ, and a t-interval over seed means to 84% when chats differ.

## How the three fit together

```text
human ratings (DialSummEval) ----+-----------------------------+
                                 |                             |
                     Project 1: validate graders      fit reward models rm_A (proxy)
                     against people, with length      and rm_B (held out) on halves
                     removed and trivial baselines    of the rated chats
                                 |                             |
            format gate, guardrails, judge  ----->  Project 2: sample from the starting policy,
            (the scorecard)                         score with rm_A, train four ways on the same
                                 |                  budget, judge by rm_B, guardrails, blind packs
                                 +-----------------------------+
                                                |
                         Project 3 (runlab): cache, run store, sweeps, statistics,
                         checks, diffs, report, blind labeling: used by both
```

More detail on packages, scripts and data flow: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Decisions, including what was cut

- **One task for all three projects.** The graders measured in Project 1 are the guardrail and the judge of Project 2; a bias found in the labels in Project 1 is a pre-registered prediction about training in Project 2. Three unrelated demos would have shown none of that.
- **A reward learned from human ratings, not ROUGE.** The interesting failures of post-training come from the reward. A small reward model fitted to real ratings has real flaws to find.
- **The comparison was pre-registered.** Budget, endpoints, guardrails, the decision rule and eight predictions that could fail were committed before the starting policy or any arm of the comparison was trained (the proxy reward model of Project 1 already existed), and deviations are logged.
- **Seeds and controls before model size.** A run takes about 12 minutes on this machine. That bought three seeds per arm, a no-feedback control, two random-feedback controls and three reward designs. A larger policy with one seed per arm would have been a worse experiment.
- **Text, not video.** The evaluation questions are the same for a video summary; the compute for video models was not available.
- **The judge is the session's model, blinded.** No API key exists in this environment, so the judge is Claude through subagents that each read one unlabeled pack file, with the key kept outside the repository. An API backend with the same rubric is implemented and unit-tested, not run. Local open-weight judges are implemented and were not run.
- **No new human labels.** The blind packs are ordinary files that a person can label with `runlab label`; until someone does, the pairwise evidence is a model's.
- **Cut for time:** validation of the graders on a second domain (news summaries), and the larger FLAN-T5 base as a policy.

## Reproduce

```bash
pip install -e ".[ml,dev]"
pytest -m "not slow"                                   # 356 tests in total (347 fast, 9 slow); the slow ones load real models
# The core pipeline follows. The judge packs, the exploratory sweeps and the analysis scripts are in each project's Reproduce section.

# Project 1 (its probes and scorecard need the starting policy of Project 2, so that is trained in between)
python scripts/p1_train_reward_models.py               # rm_A, rm_B on halves of the rated chats
python scripts/p1_run.py score && python scripts/p1_run.py validate && python scripts/p1_run.py raters
python scripts/p2_train_pi0.py && python scripts/p2_prepare.py   # the starting policy pi0 and the calibration of the gated reward
python scripts/p1_run.py probes && python scripts/p1_run.py scorecard --checkpoint pi0=runs/models/pi0@pi0
python projects/1_open_ended_eval/tables.py && python projects/1_open_ended_eval/figures.py

# Project 2
python scripts/p2_prepare.py --pools 0 1 2             # four samples of pi0 for each of 512 feedback prompts, per seed
python scripts/p2_run.py pilot && python scripts/p2_run.py select
for stage in main reward controls rerank reward2; do python scripts/p2_run.py $stage --workers 2 --threads 2; done
python scripts/p2_analyze.py && python projects/2_training_comparison/figures.py

# Project 3
runlab ls --group p2_main
runlab report --group p2_main --by method --baseline sft_more --metrics r_heldout,r_proxy,len_words --out report.html
```

SAMSum and the models are downloaded from the Hugging Face Hub on first use; the DialSummEval and SummEval ratings and the fixed splits are committed under `data/`. The stored results under `runs/` are committed, so tables and figures can be regenerated without training anything. The datasets keep their own licenses, listed in [DATA_LICENSES.md](DATA_LICENSES.md); SAMSum, whose chats the stored results quote, is for non-commercial use only.

## Repository map

```text
src/openeval/     the task, data loaders, graders (lexical, NLI, embedding, reward model, judges), validation, planted errors
src/posttrain/    the policy, sampling, reward designs, four training methods, evaluation, analysis
src/runlab/       cache, run store, sweeps, statistics, comparisons, checks, report, labeling
scripts/          the pipeline stages of Projects 1 and 2
data/             DialSummEval ratings (with their license), SummEval annotations, the fixed splits
DATA_LICENSES.md  where each third-party dataset comes from and its license
projects/         one folder per project: write-up, result tables, figures
runs/             stored runs and results (small JSON files; model checkpoints stay local)
tests/            356 tests
docs/             architecture
```
