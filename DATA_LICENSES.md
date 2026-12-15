# Third-party data and their licenses

The datasets below were made by others and keep their own licenses. Files in this repository that contain their text are listed under each.

## SAMSum

Bogdan Gliwa, Iwona Mochol, Maciej Biesek and Aleksander Wawer, "SAMSum Corpus: A Human-annotated Dialogue Dataset for Abstractive Summarization" (2019, arXiv:1911.12237). Prepared by Samsung R&D Institute Poland and distributed for research under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/): attribution required, non-commercial use only, and no distribution of modified versions.

The dataset itself is downloaded from the Hugging Face Hub (`knkarthick/samsum`) and is not stored under `data/`. Its chats and reference summaries are quoted, with the words unchanged (at most line breaks and surrounding spaces normalized, one turn per line), in:

- the run records under `runs/` (the fields `source` and `reference` of each stored sample)
- the judge packs under `runs/judge_packs/` and the blind packs under `projects/2_training_comparison/blind/`
- examples in the write-ups and result tables
- the DialSummEval ratings file below, which contains the 100 chats that were rated

Those quotes remain under CC BY-NC-ND 4.0.

## DialSummEval

Mingqi Gao and Xiaojun Wan, "DialSummEval: Revisiting Summarization Evaluation for Dialogues" (NAACL 2022). The human ratings in `data/dialsummeval/human_judgment.jsonl` are under the MIT license in [data/dialsummeval/LICENSE](data/dialsummeval/LICENSE). The SAMSum chats in that file stay under SAMSum's license.

## SummEval

Alexander R. Fabbri, Wojciech Kryściński, Bryan McCann, Caiming Xiong, Richard Socher and Dragomir Radev, "SummEval: Re-evaluating Summarization Evaluation" (TACL 2021). `data/summeval/model_annotations.aligned.jsonl` is the annotation file linked from the SummEval repository (github.com/Yale-LILY/SummEval), which is under the MIT license (Copyright (c) 2021 the authors above) and states no separate terms for this file. It contains summaries of CNN/DailyMail news articles: outputs of summarization models, which the SummEval authors obtained from the models' original authors, and reference summaries. The SummEval authors ask that the papers of those models be cited when their outputs are used.

## Models

The pretrained models used here are downloaded from the Hugging Face Hub on first use, each under its own license. No model weights are stored in this repository.
