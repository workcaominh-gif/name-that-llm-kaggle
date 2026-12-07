# REBASE DECISION (3 Dec 2026)

## Decision
Partial rebase: move our base from the stale fork (ozertuu v98, copied 29 Nov) to the CURRENT ozertuu notebook (v106, last run 2 Dec 18:37), unchanged except for our own title/id, as kernel `<kaggle-user>/name-that-llm-base-v8`. Do NOT rebase onto a different author: every public notebook >=0.728 (lightningv08 V22/V26, areebbb, kozykappa, ozertuu, goodpjw2008 ablations, flexonafft) is the same code base (PB115 + GLM-5.3/Flash IQ3_XXS likelihood + L24 LoRA readers + Qwen3.8-27B GSQ3 reader at 3.25%, ATLAS 8B only). Differences are in the post-GLM decision layer. Nothing public reaches the top team's ATLAS-27B / Nanbeige / Kimi INT3 stages (grep of all pulled code: no runner).

## Cause of the 0.730 -> 0.721 gap (evidence)
1. Version: our base0730 is notebook v98 ("Residual Sibling Gating + Non-GLM Sinkhorn + PB115 Hybrid"). The original now shows v106: twin 0.35 -> 0.65 on all five L24 readers, Native Q8 run first with 6.95 h deadline, GSQ slack, Q27-gated GPT update, straight-apostrophe typography mask, no Non-GLM Sinkhorn stage. A 0.730 label on the page belongs to the author's own run of a version, not necessarily v98.
2. Only dataset change in our fork: GLM slugs jinghengwu/* -> jamesliebel/*-mirror (identical file names/sizes; forum 763819 measured 0.718->0.717 and 0.717->0.717 after such swaps = noise). Mirror wipe (30 Nov) is NOT the cause of the 0.721: our base ran 29 Nov while the mirror still had files; it only broke later reruns.
3. Run-to-run noise: public SE of one score ~0.011 (thread 762099); the pipeline is deadline-driven (GLM queue coverage depends on T4 speed), so exact forks differ by +-0.005 or more. 11 of 17 clean forks cluster 0.717/0.718.
4. Not dataset "latest vs pinned" (jinghengwu datasets last updated 1 Nov, unchanged) and not accelerator (same T4x2 image digest).

## Expected score of base-v8
0.725-0.731 (honest band; noise +-0.005). It is a re-roll of the 0.730-family with the current author version. Not a guaranteed >=0.730.

## Next 3 single-change steps (public inputs only), mapped to the top-team timeline
1. GLM likelihood strength (top team 0.725 -> 0.741/0.747, "real GLM stage" + 0.757 "tuned GLM prompt"): keep jinghengwu segs, widen queue coverage cap 0.40 with the budget-aware queue of flexonafft v59 (replay 809->840 rows; tbn12321 mirror2 as fallback slugs). One change: queue ordering only.
2. Second likelihood scorer stage on the same GPUs (top team 0.768 -> 0.787 "second ATLAS stage"): replace the flat Qwen3.8-27B GSQ3 reader (3.25%, flat 0.726-0.728 across shares) with an exact-LM stage of a public 27B (our v4 Qwen3.8-27B exact-LM runs, but v4 dropped twin/gauss and scored 0.671, so add it to the FULL v106 stack, not slim). One change.
3. Decision-layer: add the second typography/quote mask pass (quote_masks.py: sultent/kchuang forks, train-audited zero cells) after the stage; replay +0.0005 to +0.0015, risk-reducer. Kimi INT3 / Nanbeige / ATLAS-27B: not reproducible from public inputs today (model andy2709/kimi-k3-int3-t4 exists, no runner).

## State
See nb/base_v8/poll.log for run and submission state. Gemini deep research: research/gemini_rebase_dec3.md (if finished).
