# Name That LLM: attributing paragraphs to 18 language models (Kaggle attempt)

This repository is our attempt at the Kaggle competition "Name That LLM" (https://www.kaggle.com/competitions/name-that-llm), run 29 Nov to 3 Dec 2026. The task is to name which of 18 LLMs wrote a given short paragraph (2,699 labelled training passages, 150 prompts, 150 per class). We did two things: (1) built our own feature stacks (typography and style features, per-label SmolLM2 LoRA likelihoods, 20 frozen Hugging Face probe classifiers) and measured them with 5-fold prompt-grouped CV, topping out at 0.493 balanced accuracy; (2) forked a public 0.73-family leaderboard notebook, which scored **0.721 on the public leaderboard** (submission 59100323), then tried to improve it and did not get a higher score that we can show. Our final leaderboard score is not shown in any file we have, and the goal of 0.79 was not reached.

## Demo

<!-- inline-videos -->
**Demo** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/5b37904d-cac8-414d-9c99-df41bfd54b18


Video (28 s): [media/demo.mp4](media/demo.mp4). It is rendered by `scripts/make_demo.py` from the numbers in `results/cv_vs_lb.csv`, `results/A_scores.txt` and `docs/TREE_RESULTS.md`. It shows the pipeline, our own CV scores, per-label recall, and the leaderboard numbers.

## Results

Metric: balanced accuracy. "Own CV" is 5-fold StratifiedGroupKFold grouped by prompt on the 2,699 official rows. Chance is 0.056. Own CV numbers and leaderboard numbers are not comparable: the leaderboard stack uses other participants' adapters trained on large pools, ours do not.

| System | Evaluation | Score | Source |
|---|---|---|---|
| Chance (18 classes) | - | 0.056 | [1] |
| Word TF-IDF | own CV | 0.293 | [1] |
| Char 1-5gram SVC | own CV | 0.308 | [1] |
| Char SVC + style-marker LightGBM | own CV | 0.369 | [1] |
| + 20 HF probe classifiers (LR) | own CV | 0.386 | [2] |
| SmolLM2-135M per-label LoRA NLL + LR (1 epoch, 5,700 passages per label) | own CV | 0.458 | [3] |
| LightGBM on SLM + style + probe features | own CV | **0.493** | [4] |
| "Overfit" SLM variant, epoch 3 / epoch 8 (1,500 per label x 8 epochs) | own CV | 0.373 / 0.318 | [4] |
| Fork of a public 0.73-family notebook (submission 59100323) | public LB | **0.721** | [5] |
| v4: slimmed stack + exact-LM stage + Kimi stage | public LB | 0.671 | [6] |
| v2, v5, v7, base-v8 (reruns or variants of the same stack) | public LB | not shown | [5][7] |
| Goal | public LB | 0.79 (not reached) | [8] |

Note on 0.730: an earlier inventory listed our baseline as 0.730. The logs show 0.730 is the score label of the public notebook we forked; our own run of the fork scored 0.721 [5][6].

CV versus leaderboard, what the files support:

- Our own feature stacks (0.29-0.49 CV) are far below the leaderboard stack (0.72). We never ran our own features on the leaderboard, so there is no paired own-CV vs own-LB number: not measured.
- Third-party numbers recorded in our plan [8] (not ours, unverified): one participant's own blend scored 0.559 on the leaderboard versus 0.6865 nested CV; pool-trained CV reads 0.03 to 0.045 above leaderboard (forum thread 750390); noise on the public leaderboard is about 0.003 to 0.013 per change, and the same code resubmitted moves 0.001 to 0.003.
- The 0.721 fork and its 0.730-labelled original differ by 0.009, which [6] attributes to notebook version and run-to-run noise (the pipeline is deadline-driven).

Per-label recall (SLM + LR, [3]): best gpt-6-astra 0.82, gemini-3.1-pro-preview 0.81, claude-opus-5 0.80; worst glm-5.3 0.12, claude-fable-5 0.16, gpt-5.6-sol 0.17.

Footnotes (paths inside this repo):
[1] docs/EDA_insights.md (written from the EDA run in `eda/`)
[2] docs/PROBES_insights.md
[3] results/A_scores.txt, results/train_log.json
[4] docs/TREE_RESULTS.md, results/analyze_e3.txt, results/analyze_e8.txt
[5] docs/V2_LOG.md (first line), docs/REBASE_DECISION.md
[6] docs/REBASE_DECISION.md
[7] docs/V7_CHECK.md (v7 submission reference 59282458 was made; its score is not in the files)
[8] docs/PLAN_next_model.md

## What worked and what failed

Worked:
- Typography is a cheap lab-level signal (em dashes per 100 words: GLM 1.48, Anthropic 1.18, OpenAI 0.31, Google 0.00; curly apostrophes: OpenAI 0.91, Anthropic 0.00). Lab-level (6-way) accuracy from surface features is about 0.74 [1].
- Per-label LoRA likelihoods from a 135M model beat every surface feature set (0.458 vs 0.369) and lift lab accuracy to 0.79 [3]. More data per label beat deliberate overfitting [4].
- Exact-hash de-duplication of the 921k pooled rows (aggregator datasets re-publish the same text) down to 308k unique rows, with no overlap with train [1].

Failed or did not pay off:
- Siblings stay near coin flips with our features: GLM pair 0.19, GPT-5.6 trio 0.30 [3]. GLM-5.3, GLM-5.3-flash and claude-fable-5 have recall 0.12 to 0.16 [3].
- Frozen HF classifiers as features: best single probe 0.110, all probes together +0.017 over the style stack [2].
- Trees and cascades on SLM features: best LightGBM 0.493 vs 0.458 flat LR; shallow trees 0.30 to 0.41 [4].
- Deliberate overfitting of the per-label adapters: 0.373 at epoch 3 and 0.318 at epoch 8 [4].
- v4 (dropped twin and gauss heads, added exact-LM and Kimi stages) scored 0.671, 0.05 below the fork [6][docs/V7_CHECK.md].
- v2 errored in 32 s and again at about 2 min because a dataset of GLM weights we depended on had been emptied; repointed to other mirrors afterwards [docs/V2_LOG.md]. Dependence on about 27 third-party datasets was the main operational risk.
- The adapter archive from the first full SLM run was truncated (5 of 18 adapters recoverable), so the second-best variant was used [docs/V4_LOG.md].
- Local scoreboard on Colab: A100, L4 and G4 had no capacity, T4 cannot run the native 8B stage or the 396 GB GLM stage, so the full-stack cache was never completed [docs/PLAN_next_model.md covers the intended design].
- Distilled-student likelihood proxies (kaggle/distill_cell.py) and the exact-LM scorer (kaggle/exact_lm_scorer.py) were written and reviewed but never produced a leaderboard score we can show.

## How it works

```mermaid
flowchart LR
  A[train.csv 2,699 passages] --> B[style + typography features]
  A --> C[SmolLM2-135M, one LoRA per label: per-token NLL vs base]
  A --> D[20 frozen HF classifier probes]
  B --> E[LR / LightGBM, 5-fold grouped by prompt]
  C --> E
  D --> E
  F[public 0.73-family notebook fork] --> G[Kaggle leaderboard 0.721]
```

- `ntl/style_feats.py`: about 35 typography and style features (em/en dash, curly vs straight quotes, contractions, punctuation, length).
- `slm/prep.py`, `slm/train.py`: clean an open pool (single paragraph, 40 to 250 words, no markdown, de-duplicated, near-train prompts removed), then train one LoRA (r=64, all linear layers) per label on SmolLM2-135M and score every training passage with each adapter and the base model. `slm/analyze.py`, `slm/tree_B.py`, `slm/tree_cascade.py` evaluate the features.
- `probes/`: run 20 HF classifiers and test them as features.
- `eda/`: classical baselines and the EDA report behind docs/EDA_insights.md.
- `kaggle/`: the exact-LM scorer and distilled-proxy cell written for the notebook (not validated), plus the pool de-duplication scripts.
- `docs/`: plan, logs and reviews, with one file per submission attempt.

## How to run

Commands below marked "verified" were run from a clean shell (`env -i`) with the pinned versions in `requirements.txt` on macOS. The smoke test and demo need no competition data.

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt   # not run here; the verified runs used an existing environment with these exact versions

python scripts/smoke_test.py      # verified: synthetic data -> style features -> grouped CV -> slm/analyze.py. Prints "SMOKE TEST OK"
python scripts/make_demo.py       # verified: re-renders media/demo.mp4 and media/demo.gif (needs ffmpeg on PATH)
```

Smoke test output on the synthetic data: style features 0.425 balanced accuracy, `slm/analyze.py` 0.661. These numbers describe fake data and carry no meaning for the real task.

Steps that need the competition data (not run in this repo, no data is included):

```bash
pip install kaggle           # then accept the competition rules on kaggle.com
kaggle competitions download -c name-that-llm        # not run here
unzip name-that-llm.zip -d work/data                 # gives train.csv, test.csv
export NTL_DIR=$PWD/work                             # scripts read data from $NTL_DIR/data/train.csv
python eda/eda.py A B && python eda/report.py        # classical baselines + EDA (needs the extra pools for part B)
python probes/run_probes.py && python probes/analyze.py
```

`slm/prep.py` needs an open pool (a public Kaggle dataset, not included); `slm/train.py` is written for a Kaggle T4 notebook with a private dataset holding `pool.parquet` and `train_eval.csv`; it was run there (about 170 s per label). The leaderboard score came from a Kaggle notebook with no code in this repository: see the limits below.

## Checkpoints

No weights are published. The per-label SLM adapters live in private Kaggle outputs and are not in this repository.

## Data and licences

Competition data is not included (Kaggle rules); download it yourself with the command above. Extra training pools used by the SLM and EDA runs are public Kaggle datasets by other participants and are not redistributed; names appear in `ntl/common.py`. See [NOTICE.md](NOTICE.md) for models, libraries and the licence status of each (several are marked unverified).

## Limitations

- No final leaderboard score is shown in our files; the best shown is 0.721. Leaderboard noise is larger than most of our single changes.
- Our own-CV models were never submitted, so CV-to-leaderboard transfer for them is not measured.
- The 0.721 submission was a fork of a public notebook (other participants' adapters and likelihood features). That notebook is not part of this repo; the contribution here is the analysis, our feature experiments, and the attempted extensions.
- Own-CV is on the 2,699 training rows. Our SLM adapters were trained on pool rows with train-identical texts removed, but prompt-level leakage between pool and train was only checked by exact and nearest-neighbour similarity.
- `eda/`, `slm/`, `probes/` scripts read data from `$NTL_DIR`; only the smoke test and demo were re-run for this release.

## Citation and credits

- Competition: "Name That LLM", Kaggle, 2026. https://www.kaggle.com/competitions/name-that-llm
- SmolLM2: Allal et al., "SmolLM2: When Smol Goes Big", 2025 (HuggingFaceTB/SmolLM2-135M).
- LoRA: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", 2021. PEFT library, Hugging Face.
- The leaderboard baseline built on public notebooks and datasets from other Kaggle participants; see their pages on Kaggle for credit and licences.
