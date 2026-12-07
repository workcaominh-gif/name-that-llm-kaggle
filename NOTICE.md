# Third-party material

This repository contains only our own code and notes. It contains no competition data, no model
weights, and no code copied from other participants' Kaggle notebooks.

| Item | How it is used | Licence |
|---|---|---|
| "Name That LLM" competition data (train.csv, test.csv) | Input only. Not redistributed. Download with your own Kaggle account after accepting the competition rules. | Competition rules at https://www.kaggle.com/competitions/name-that-llm (not re-checked here: unverified) |
| HuggingFaceTB/SmolLM2-135M | Base model for the per-label LoRA adapters (`slm/train.py`) | Apache-2.0 (from memory, not re-checked here: unverified) |
| PEFT (Hugging Face) | LoRA adapters | Apache-2.0 (unverified) |
| Transformers, PyTorch | Model loading, training | Apache-2.0 / BSD-3-Clause (unverified) |
| scikit-learn, LightGBM, NumPy, pandas, SciPy, matplotlib | Features, CV, plots | BSD-3-Clause / MIT / PSF-based (unverified) |
| 20 Hugging Face classifiers listed in `probes/run_probes.py` (go_emotions, CoLA, formality, sentiment, etc.) | Frozen feature extractors | Each model has its own licence on its Hugging Face page; not checked here. Check before reuse. |
| Public Kaggle notebooks and datasets (adapters, likelihood features, extra generation pools) by other participants | The 0.721 leaderboard score was obtained by running a fork of a public notebook that loads about 27 of their datasets. None of it is included here. | Per each author's Kaggle page; not included, so not redistributed |
| Qwen3, Llama-3.1, Qwen2.5, Gemma and Qwen3.5 base/student models referenced in `kaggle/` and the logs | Referenced by name only. `kaggle/exact_lm_scorer.py` and `distill_cell.py` were written to score text with them but were never validated on a GPU run that produced a score. | Each model's own licence; not checked here |
