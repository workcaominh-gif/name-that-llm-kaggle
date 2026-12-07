# V2 LOG (all kernels private, GPU, no internet; base = <kaggle-user>/name-that-llm-base-0730, scored 0.721 public, sub 59100323)
Notebook edits are made on a copy of base0730 (ipynb JSON re-dumped; only the listed strings changed).

- v2a  kernel <kaggle-user>/name-that-llm-v2a. Change: Stage-3 `balance_nonglm_sinkhorn(refined_lp, labels, w=0.25, rho=0.50)` -> `w=0.0` (exact identity, removes the second balancing pass; Stage-1 Sinkhorn 0.30/0.35 kept). Why: evidence says soft Sinkhorn is +0.011 for a single LoRA but -0.002 in a blend (CHANGES #2), hard balancing -0.017; this pass assumes a uniform 16-class prior (50%), a private-mix risk, and balances twice. No fitted parameter.
- v2b  kernel <kaggle-user>/name-that-llm-v2b. Change: typography masks `_masked[...] = 0.0` -> `*= 0.1` (spaced-dash, curly-quote, em-dash->not-Gemini), fixed log-odds -2.3 instead of a hard veto. Why: CHANGES #8, threads 761507/760950: fresh Gemini 3.7/3.8 generations use em dashes much more than official ones; veto only safe if test generation matches train (1 exception in 1,052). Risk reducer; 0.1 is a conservative fixed penalty, not fitted.
- v2c  kernel <kaggle-user>/name-that-llm-v2c. Change: Stage-1 `--gsq_share 0.0325` -> `0.0` (skip the Qwen3.8-27B GSQ reader, up to 1.5 h). Why: CHANGES #19, share sweep flat 0.726-0.728; the clock fix (RUN_LIMIT_S 7h, GLM deadline 8.85h, cover cap 0.40) is already tight/saturated (cover >30-40% was <=0 on LB, threads 761507), so instead the saved reader time goes to the GLM stage, which runs to an absolute 8.85 h deadline.

## Timeline
2026-11-30 12:08:20 push v2a v1 ok (kernel <kaggle-user>/name-that-llm-v2a); v2b/v2c push refused: max 2 batch GPU sessions (scoreboard-run + v2a); background loop retries
2026-11-30 12:08:21 loop start (v2a already pushed v1)
2026-11-30 (plan change) It was decided to build ONE combined notebook. Separate v2b/v2c were NEVER pushed; v2a v1 was pushed (kernel run only) and NEVER submitted; loop killed. Only submission on account remains 59100323 (base).
## v2 combined (nb/v2, kernel <kaggle-user>/name-that-llm-v2)
1. Stage-3 non-GLM Sinkhorn w 0.25 -> 0.10 (softer; Stage-1 0.30/0.35 unchanged).
2. Typography hard vetoes (spaced dash, curly quotes, em-dash->not-Gemini) -> soft x0.1 on forbidden classes.
3. `--gsq_share 0.0325 -> 0.0`: Qwen3.8-27B reader skipped (up to 1.5h freed for GLM stage, which runs to absolute 8.85h deadline).
4. Test self-training at end of Stage-3 (before parquet write): PL conf>=0.90 (else top 25%), char_wb 2-5 TF-IDF fit on test texts, LR(C=2,balanced) on train+PL(w0.5), within-lab re-split P^0.75*Q^0.25 for margin<0.20 rows; guarded by try/except + 570s alarm; changes applied only to rows whose pipeline output equals the pre-step argmax, not GLM-protected, no typography violation.
2026-11-30 12:17:08 v2 pushed (version 1): Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/<kaggle-user>/name-that-llm-v2
2026-11-30 12:46:09 v2 run ended: <kaggle-user>/name-that-llm-v2 has status "KernelWorkerStatus.ERROR"
2026-11-30 12:46:46 v2 v1 ERRORED at cell 28 in 32 s: assertion on missing/size-mismatch /kaggle/input/glm53-iq3xxs-segs-a-mirror/glm53_iq3xxs-seg00-of-19-L0-6.gguf (dataset mount, not our edits). Re-pushing (attempt 2).
2026-11-30 12:46:50 v2 v2 pushed; polling
2026-11-30 12:48:56 v2 v2 run ended: <kaggle-user>/name-that-llm-v2 has status "KernelWorkerStatus.ERROR"
2026-11-30 12:50:12 v2 v2 also ERRORED (~2 min): same assertion. Root cause: dataset jamesliebel/glm53-iq3xxs-segs-a-mirror now contains only README.md (modified 2026-11-30 00:22), GLM weights gone, so the base GLM stage cannot run on Kaggle now. Nothing submitted for v2. Stopped (2 attempts used).
2026-11-30 12:53:35 GLM mirror found: chiakiichimura/ntl-glm53-segs-a/-b/-flash-segs (identical file names+sizes to asserts, 25/25 match; xerneas copies also identical). Repointed notebook + metadata. v2 version 3 pushed; polling
