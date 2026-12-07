# V6 LOG
2026-12-02 start. v5 NOT built/pushed yet when v6 work began (nb/v5 has only build_v5.py; submissions list shows only v4 PENDING) -> v6 notebook NOT built; build_v6.py is ready and refuses until nb/v5/name-that-llm-v5.ipynb exists.
- Task 1: kernel <kaggle-user>/ntl-slm-full pushed (v1): 2 workers (one per T4), 18 labels x 5700 passages, 1 epoch, same config as A; outputs adapters/, features.npz, train_log.json. Download -> slm/A2 + analyze.py by v6_pipeline.sh.
- Task 2: backend DistillScorer + pair_features added in nb/v6/exact_lm_scorer.py (raw-text scoring, student vs base LLR, NF4). Kernels <kaggle-user>/ntl-distill-feats (gemma_opus: yuxinlu1/gemma-4-12B-it-Claude-4.6-4.8-Opus-GGUF fp16/ vs google/gemma-4-12B-it), -b (qwen9_gemini: Jackrong/Qwen3.5-9B-Gemini-3.1-Pro-Reasoning-Distill vs Qwen/Qwen3.5-9B), -c (qwen27_fable: TeichAI/Qwen3.8-27B-Fable-Distill, student-only, no base: two 27B NF4 do not fit in 20 GB output). Each saves NF4 student(+base) dirs, feats_<tag>.parquet, report_<tag>.json (prompt-grouped within-family CV), wheels/.
  First run of ntl-distill-feats failed (tokenizer in GGUF repo) -> fixed (tokenizer from base repo), re-pushed as v2. GPU cap 2 sessions: -b and -c queue behind (pipeline loop pushes them).
- Dropped proxies: gpt-oss-20b (MXFP4, bf16 dequant ~41 GB, T4 has no mxfp4 kernels; GGUF needs llama.cpp), Ornith-1.5-9B Sol distill (student only as GGUF; no HF safetensors for student), Gemini/Opus-5/others (no usable student).
- Notebook cell nb/v6/distill_cell.py: subprocess runner (own deadline), cheapest-first, CV gating (>= chance+0.03), within-family fusion W=0.15 (DISTILL_W), rows limited to family mass>=0.3 and top-2-in-family when short on time, restores previous labels on any failure.
- REVIEW_v5 patches: build_v6.py applies v5_patches.py if v5 notebook lacks them; adapters go INSIDE datasets (ntl-slm-adapters new version with adapters/ + features_e1.npz; ntl-distill-a/-q27), no kernel_sources.
2026-12-02 18:18:56 ntl-slm-full KernelWorkerStatus.RUNNING
2026-12-02 18:19:01 ntl-distill-feats KernelWorkerStatus.RUNNING
2026-12-02 18:24:15 ntl-slm-full KernelWorkerStatus.RUNNING
2026-12-02 18:24:20 ntl-distill-feats KernelWorkerStatus.RUNNING
2026-12-02 18:29:35 ntl-slm-full KernelWorkerStatus.RUNNING
2026-12-02 18:29:40 ntl-distill-feats KernelWorkerStatus.RUNNING
2026-12-02 18:34:56 ntl-slm-full KernelWorkerStatus.RUNNING
2026-12-02 18:35:02 ntl-distill-feats KernelWorkerStatus.RUNNING
2026-12-02 18:48:11 ntl-slm-full KernelWorkerStatus.COMPLETE -> downloaded to slm/A2
2026-12-02 18:48:11 A2 analyze: 
