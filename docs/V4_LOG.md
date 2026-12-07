# V4 LOG
2026-12-02 15:15 start. Research -> research/ladder_0808.md. Build: nb/v4/build_v4.py (v3 + slim stack twin/gauss off, GLM deadline 8.85->8.60, Kimi bin = kuongan/ntl-bin-kimi copied+chmod, GPU cleanup + labels fallback in stage 1.5, GLM-stage keep-previous-labels fallback).
15:22 push with all datasets -> 400 Bad Request; push with v2 dataset set only -> v1 pushed (WRONG data set, commit-only, useless). Bisect: sets without ttsuyaogawa passed validation (hit max 2 GPU sessions).
15:35 400 cause = >30 dataset_sources. Dropped 4 comp-stack-only pools (ntl-extra-api-passages, ntl-generations, ntl-proxy-generations, ntl-free-proxy-generations; comp stack is off, COMP_SEC=0) -> 30 sources. v4 v2 (accidental, 30 sources incl. ttsuyaogawa-a only) was pushed during bisect.
2026-12-02 15:45:00 push attempt 1: The following are not valid tags and could not be added to the kernel: ['text']
Kernel version 3 successfully pushed.  Please check progress at https://www.kaggle.com/code/<kaggle-user>/name-that-llm-v4
2026-12-02 15:46:01 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 15:51:03 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 15:56:05 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:01:08 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:06:10 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:11:13 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:16:14 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:21:16 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:26:19 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:31:21 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:36:24 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:41:26 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 16:46:28 status: <kaggle-user>/name-that-llm-v4 has status "KernelWorkerStatus.QUEUED"
2026-12-02 17:00 SLM task: adaptersA.zip is TRUNCATED (5/18 adapters recoverable, Colab VM gone) -> decision: use Benchmark B (kernel <kaggle-user>/ntl-slm-overfit) adapters at the better of epoch 3/8. Prepared: slm/dataset_ntl-slm-adapters (SmolLM2-135M base+tokenizer, slm_infer.py, train_eval.csv), nb/v4/build_v4b.py (SLM cell before the exact stage, Kimi stage off, 6 Kimi datasets dropped: teddybrown414/kimi-k3-likelihood-name-that-llm, kuongan/ntl-bin-kimi, ttsuyaogawa/kimi-k3-udiq1s-ntl-segs-a..d; adds <kaggle-user>/ntl-slm-adapters + kernel source <kaggle-user>/ntl-slm-overfit). Waiting for B.
2026-12-02 18:45 v5 build (nb/v5/build_v5.py 3 + nb/v3_exactlm/v5_patches.py P1-P5): v4 WITH Kimi + SLM stage (epoch 3 of Benchmark B: LR-CV bal acc 0.366 vs e8 0.317). Dropped dataset source: nuridudak/ntl-svc-prefit-pool-v4n (only referenced in the mount-alias table; svc_w=0; prefit comes from the olmo2 assets). Added <kaggle-user>/ntl-slm-adapters (private; base/, adapters/ (18 e3 adapters), features_e3.npz, train_eval.csv, slm_infer.py), no kernel_sources. Not done: review C8 (exact HF scorer in subprocess) - larger change, skipped. Kernel id <kaggle-user>/name-that-llm-v5.
