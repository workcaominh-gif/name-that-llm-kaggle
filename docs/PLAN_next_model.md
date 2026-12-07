# Name That LLM - plan for our NEXT model (written 2026-11-29)

Evidence: per-notebook notes in research/notes/top_notebooks.md; forum digest research/notes/discussion_forums.md; Gemini/Astra answers in research/notes/. Gains below are ESTIMATES unless a notebook is cited.

## 0. Honest framing
- The 0.73 public stack (ozertuu / mathleteutd ramp / lightningv08) trains nothing at submission time: it loads ~27 datasets of other people's adapters and likelihood features. In alexchilton's 149-submission log, 44 of 48 steps up were verbatim copies (+0.196); own changes added +0.010 in total, and our-own-retrain attempts lost (own blend 0.559 LB vs 0.6865 nested CV; q8v5 retrained on 247k pool rows 0.640 vs public 0.651).
- alexchilton: the gap to rank 20 is ~0.04, ten times the largest single knob; it needs a new signal, not tuning. Realistic target for us on free compute: 0.735-0.75. 0.79-0.82 probably needs private paid generations (Nic, thread 749447) - not available to us.

## 1. Where the error is (stack-level OOF, estopadilla 0.717; BA 0.717 = 5.1 recall-units of loss over 18 classes)
Per-class recall: fable 0.49, gemini-3.7 0.52, sol 0.60, kimi-k3 0.61, gemini-3.8 0.64, terra 0.65, luna 0.65, opus-4.8 0.69, glm-5.3 0.73, flash 0.79; these ten hold 3.63 of the 5.1 units (71%). Gain of fixing a block = recall gained / 18.

| Block | Loss now (BA pts) | What a realistic fix is worth |
|---|---|---|
| Gemini 3.7<->3.8 (90 swaps/300; 98-99% of their errors are in-lab) | 0.047 for the two | halve swaps: +0.017 |
| GPT-5.6 luna/sol/terra (83-88% in-lab) | 0.061 | fix 25%: +0.015 |
| fable vs GLM-5.3/Flash (38 of 150 fable go to GLMs) | fable 0.028 | return half: +0.007-0.014 |
| kimi-k3 (cross-lab errors) | 0.022 | ceiling +0.023 with exact K3 likelihood, infeasible (17 s/text) |
| opus-4.8 vs fable/sonnet-5 | 0.017 | +0.004-0.008 |
| short passages: 20.6% of train rows <60 words (own count); bal-acc 0.27 vs 0.46 for >160 words (thread 750664) | - | +0.05 acc on them = +0.010 |
Own check on train.csv (2,699 rows, 150 prompts, 150/class): Gemini siblings have ~0% em dash and 19-31% curly apostrophes, GLM/fable 79-83% em dash and 0% curly; surface cues separate labs, not siblings (asteriospanoras: AUC near 0.5 for GLM pair, GPT trio, 3.7 vs 3.8).

## 2. Recipe we train ourselves
Principle (forum 753177, 751871): members win by DIFFERENT data mix and backbone, not higher OOF. Our member must be trained on a mix the public members did not see; otherwise it is a clone.
- **Data:** train.csv (2,699) + Open Pool v14 (crtproduction, 224k) cleaned with: single paragraph, 30-300 words, no markdown/line breaks; drop `flag_train_prompt_regen`, dumps/refusals/truncated (753779: +0.026 bal-acc on a small model); drop the 284 known mislabels (752766); keep kimi rows with reasoning=high first; keep gemini-3.7 rows (dropping hurt -0.017, 751370); drop a pool row if its label never shows that mark in train (nishantdahal rule); cover all 18 labels (751871: 13/18 coverage cost -6 recall on the others); class-balanced loss. Do NOT feed pool rows to the GLM likelihood member (estopadilla 3.6: 0 to -0.006).
- **Backbone/heads (copy lucasboesen train-lora24-s7 exactly, then change the mix):** Qwen3-8B-Base cut to 24 layers, LoRA r16/a32 on all linear layers, mean-pool layers 2,4,6,8,12,16,20,24 each with LayerNorm, plain + same-prompt-centred heads, triplets of same-prompt answers, lr 1e-4/1e-3, two-stage (1 epoch cleaned pool, class-weighted; 2 epochs train at 5e-5/5e-4). Second backbone for diversity: Qwen3-4B-Base L24 (cheap) or Llama-3.1-8B-Base; Qwen3-14B only if split over 2 T4 (L27 fp16 ~20 GB).
- **Lab-gated sibling heads:** evidence is negative on LB (pool specialists + typography penalty -0.011; gengsr recipe -0.0015 train; prvsiyan gates 0.000). Keep only the stack's existing sibling odds (+0.55) and residual; our new work goes into a NEW likelihood signal, not another specialist.
- **Likelihood features:** GLM-5.3 vs Flash (PB115, 115 features: 54 + 61 token-pair) is already public (lumibee/ntl-prefixb-full-115, 650 KB each); keep 160 tokens, user-turn prefix, cover <=0.40 (saturates at 25-30%). New probes (unverified, no public evidence): (a) paired surprisal under an open Gemma-3 model on Gemini rows for 3.7 vs 3.8; (b) gpt-oss-20B (4-bit) surprisal for the GPT-5.6 trio; (c) Qwen3-4B/8B per-token surprisal quantiles (Binoculars-style, Qwen3.8-27B shares tokenizer with qwen3.8-max). Gemini summary claims +0.025-0.035 for GLM+Binoculars; the GLM part is already in the stack, the proxy part is unproven.
- **Typography/char-ngram:** the stack already has stylegram TF-IDF, Bayesian typography, spectral heads; only add a Gemini/GPT "mark opportunity" feature set if probe (a)/(b) are flat.
- **Stacker/calibration:** fit on OOF logits only: temperature, then logit adjustment log q - tau*log pi_eff (tau ~1; pool is skewed, official is balanced), per-length-bucket (<60, 60-160, >160 words) temperature. No per-class biases tuned on public LB (private class mix may differ). Keep soft Sinkhorn (+0.011 for one LoRA, -0.002 in blend); never hard Hungarian (-0.017 twice).

## 3. Validation protocol
- StratifiedGroupKFold by prompt_id; use host-compatible folds (RandomState(0).shuffle(prompts), fold = i % 5) so public fold adapters (q8v5_f0-4, q14v5_f0-4, ll8v5_f0-4) give true OOF logits. Lockbox: 30 of 150 prompts never used for training, blending or tuning; read once per milestone. Report OOF BA, lab accuracy, within-lab accuracy, per-length-bucket recall, per-class recall; whole-prompt bootstrap CI for paired differences.
- Test-like OOF: cut each prompt to 2-3 answers before scoring any centred/prompt-dependent component (753177: full-prompt OOF over-rewards centred heads).
- Expect pool-trained CV to read 0.03-0.045 above LB (750390). Noise: paired sd = sqrt(f/n_public), n_public ~1,200 -> 0.003 (f=1%) to 0.013 (f=20%); same code resubmitted 0.001-0.003 now. Adoption rule (estopadilla): train delta >= +0.008 with CI above 0, or pre-registered; and LB gain only counts above 0.005. Four of four train-positive ideas lost on LB (goodpjw2008), so use zero-weight/shadow ablations and at most 1 probe submission per day (limit 5/day).

## 4. Compute (free only)
- Kaggle free GPU ~30 h/week (T4x2 or P100), session <=12 h; competition rerun 9 h. Colab free T4 as overflow for short probes (disconnects; no 14B).
- Estimates (derived from nishantdahal: 8B-L24 two-stage ~30 min on one RTX 5090; T4 fp16 is ~4-5x slower): Qwen3-8B-L24 stage 1 on ~35k cleaned pool rows ~2-2.5 h on one T4; stage 2 per fold ~0.25 h; 5 folds + final ~1.5 h; total ~4 GPU-h per backbone (~2.5 h wall with 2 T4s). Qwen3-4B ~half. Two backbones ~6-8 GPU-h = ~25% of one week's quota. Probes (a)-(c): ~1 T4-h each on 800 rows x 18 classes subset.
- Final 9 h inference (from ozertuu constants: RUN_LIMIT 7.0 h reader stage, GLM stage deadline 8.85 h): setup/model copy 0.4; five public LoRA readers + DeBERTa ~2.0 (est.); native Qwen3-Embedding 5-fold 1.2 (est.); comp_stack 0.5; Qwen3.8-27B GSQ 1.5 (share 3.25%, flat 0.726-0.728 across 3.25-4% -> CUT to fund new members); our new members 0.5-1.0; GLM stage 1.8 (fixed load 638 s + 1326 s, then 0.0117/0.0195 s per token-row); slack >=1.0.

## 5. Milestones (parallel lanes: A = M1, B = M2/M3, C = M4/M5/M6; D = M7 after B)
| M | Step | Expected public-LB gain | Go / no-go |
|---|---|---|---|
| M1 | Re-base on public 0.730 stack verbatim (mathleteutd GLM Queue Ramp alpha .50 or ozertuu v98); fix paths only | +0.02-0.03 over the 0.70x fork (copy chain: 0.702 -> 0.730 in 8 copies) | LB >= 0.725; else stop and debug (fallbacks score ~0.70) |
| M2 | Build OOF harness: run public fold adapters on train with our folds, fit temperature/logit-adjust/length-bucket stacker on a local CPU | +0.002-0.006 (calibration + short rows) | OOF BA +0.008 with CI>0 on lockbox AND LB not below M1 -0.002 |
| M3 | Cleaned pool v2 + two-stage Qwen3-8B-L24 member (own mix), shadow-weight 0.0 first | +0.003-0.008 (diversity; own retrain lost -0.011 before, so unproven) | member alone OOF >= 0.58 (two-stage public 0.578-0.582); blend +0.005 on test-like OOF; LB >= M2 |
| M4 | Probe Gemini 3.7 vs 3.8 with Gemma paired surprisal (CPU stats + T4) | +0.005-0.015 if AUC beats TF-IDF AUC by 0.05 | pair AUC gain >= 0.05 on grouped CV, else drop |
| M5 | Probe GPT-5.6 trio with gpt-oss-20B (4-bit) surprisal | +0.005-0.012 | same rule; drop if 4-bit load > 20 min or < 1.5 s/text |
| M6 | Probe Qwen3 proxy surprisal quantiles for all sibling pairs (Binoculars-style) | +0.003-0.008 | adds to stack OOF with CI>0 |
| M7 | Merge winners, cut GSQ, re-time on 4,000 rows, final 2 picks (one safe = M1+M2, one aggressive) | cumulative target 0.735-0.75 | runtime <= 8.2 h on a 4,000-row dry run; submit twice to check +/-0.003 |
Order: M1 (today, other agent), M2 (cheapest, CPU), then M3/M4 in parallel; M5/M6 only if M4 shows a signal.

## 6. Risks
- **Private LB class-mix shift:** hidden test has unequal counts per model and unseen prompts (750768). Keep logit adjustment single-shot from official OOF; no public-LB-tuned class biases; check calibration on lockbox.
- **Public-LB overfit:** 1,200 rows, noise 0.003-0.013; +0.001-0.003 steps are inside it. Pre-register changes; 2 final picks differ in risk.
- **Runtime overrun:** GLM coverage depends on machine speed (0.682-0.694 for identical code before the planner). Keep V1_DEADLINE 8.85 h, hard deadlines for each new member, fallbacks that keep the stack's answer.
- **Pool label noise / style mismatch:** 1 in 4 pool rows junk, fidelity kimi 46%, opus-4.8 54%; pool in GLM member hurts; adding raw pool dropped TF-IDF CV 0.326 -> 0.279 (749447). Clean, class-balance, and compare pool-trained candidates only with each other.
- **Rules:** external data must be public/at no cost (2.6); no hand labelling of test (3.4.b); winners must reproduce training code - our training lives on Kaggle/Colab notebooks we can publish. No paid APIs; free-tier API generation (e.g. Gemini AI Studio) is NOT planned: 3.7 requests route to 3.8 (751871).
- **Dependency:** the stack relies on ~27 third-party datasets; if one is deleted the rerun fails. Mirror critical small assets (features, heads) to our own private dataset.
