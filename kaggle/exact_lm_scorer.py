"""exact_lm_scorer: score every test passage under the (open-weight) model that may have written it.

Per passage, teacher-forced on the passage tokens only (chat-template prefix tokens are excluded from all
statistics): log-prob of each actual token, its rank and the entropy of the next-token distribution, reduced to
features and to a small, conservative log-odds update for the stack.  NOT RUN / NOT TESTED on a GPU.

Backends
  SegrunScorer : llama.cpp layer-segment streaming (ntl-segrun, the GLM stage's runner) - GLM-5.3, GLM-5.3-Flash,
                 Kimi-K3, Qwen3.8-Max.  Every queued passage goes through a segment before the next segment is
                 loaded (one load per segment, hidden state on disk in bf16/f16), next segment is prefetched on a
                 background thread (run_pipeline --prefetch), both T4s used (--split-mid).
  HFQuantScorer: transformers + bitsandbytes NF4 (or AWQ) - the open Qwen3.8-27B sibling.  Shared-prefix KV is
                 computed once and expanded per batch; length-bucketed batches; log-softmax statistics are
                 computed on GPU in chunks over only the positions that are scored.
Both honour a monotonic deadline and return only what finished (callers fall back to the existing stack).
"""
from __future__ import annotations

import copy
import glob
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------------------------------
# 1. features from per-token scores  (columns of a score array: logprob, entropy, E_p[logp^2], rank)
# --------------------------------------------------------------------------------------------------------------
HEAD_COLS = ['lp_mean', 'lp_q50', 'lp_q10', 'lp_q90', 'ent_mean', 'fdg', 'top1', 'top5', 'logrank_mean', 'nll_char']


def token_features(s: np.ndarray, n_chars: int, first_n: Optional[int] = None) -> dict:
    """s: float array [n, 4]. first_n truncates to the first n scored tokens (for matching a train feature length)."""
    if first_n:
        s = s[:first_n]
    lp, h, m2, rank = (s[:, 0].astype(np.float64), s[:, 1].astype(np.float64),
                       s[:, 2].astype(np.float64), s[:, 3].astype(np.float64))
    n = len(lp)
    if n == 0:
        return {k: 0.0 for k in ['n_tok', 'lp_mean', 'lp_q50', 'lp_q10', 'lp_q90', 'ent_mean', 'fdg', 'top1', 'top5',
                                 'logrank_mean', 'nll_char', 'nll_tok', 'lp_std', 'z_mean', 'surprise_mean']}
    var = np.maximum(m2 - h * h, 1e-9)                 # Var_p[logp] = E[logp^2] - H^2   (E_p[logp] = -H)
    q = np.quantile(lp, [0.10, 0.50, 0.90])
    cover = max(n_chars, 1) if first_n is None else max(n_chars * min(1.0, n / max(len(s), 1)), 1)
    return {
        'n_tok': n,
        'lp_mean': lp.mean(), 'lp_q50': q[1], 'lp_q10': q[0], 'lp_q90': q[2], 'lp_std': lp.std(),
        'ent_mean': h.mean(),
        'fdg': (lp + h).sum() / np.sqrt(var.sum()),     # Fast-DetectGPT normalised analytic curvature
        'z_mean': ((lp + h) / np.sqrt(var)).mean(),
        'surprise_mean': (-lp - h).mean(),
        'top1': float((rank == 0).mean()), 'top5': float((rank < 5).mean()),
        'logrank_mean': np.log1p(rank).mean(),
        'nll_tok': -lp.mean(),                           # length-normalised NLL over the same visible span
        'nll_char': -lp.sum() / cover,
    }


def features_from_scores_npz(npz_path: str, texts_by_id: Dict[str, str], first_n: Optional[int] = None) -> pd.DataFrame:
    """Re-derive the extended features from a run_pipeline *_scores.npz (e.g. the GLM stage's flash_scores.npz /
    glm53_scores.npz): zero extra GPU time for GLM-5.3 and GLM-5.3-Flash."""
    z = np.load(npz_path, allow_pickle=False)
    ids, off, sc = z['ids'].astype(str), z['offsets'], z['scores']
    rows = [token_features(sc[off[i]:off[i + 1]], len(texts_by_id.get(ids[i], '')), first_n) for i in range(len(ids))]
    return pd.DataFrame(rows, index=ids)


# --------------------------------------------------------------------------------------------------------------
# 2. results container + deadline
# --------------------------------------------------------------------------------------------------------------
@dataclass
class ScoreResult:
    tag: str
    scores: Dict[str, np.ndarray] = field(default_factory=dict)   # id -> [n, 4]
    status: str = 'not_run'
    seconds: float = 0.0
    info: dict = field(default_factory=dict)

    def features(self, texts_by_id: Dict[str, str], first_n: Optional[int] = None) -> pd.DataFrame:
        ids = list(self.scores)
        return pd.DataFrame([token_features(self.scores[i], len(texts_by_id.get(i, '')), first_n) for i in ids], index=ids)


def _left(deadline_mono: float) -> float:
    return deadline_mono - time.monotonic()


# --------------------------------------------------------------------------------------------------------------
# 3. backend (a): llama.cpp segment streaming (GLM, Kimi-K3, Qwen3.8-Max)
# --------------------------------------------------------------------------------------------------------------
# Prefix templates (the user turn '{user}' is filled by run_pipeline --user-template, per passage word count).
PREFIXES = {
    # exactly what the GLM stage uses (v1_stage / ll_model.json)
    'glm': '[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>',
    # kimi_score_kernel.py 'prefix_main_run' (the one the public Kimi train features were computed with): no user text
    'kimi': '<|open|>message role="user"<|sep|><|close|>message<|sep|><|end_of_msg|>'
            '<|open|>message role="assistant"<|sep|><|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>',
    # Qwen chat template, thinking disabled; same user turn as GLM so the three models see the same condition
    'qwen': '<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
}
USER_TEMPLATE = 'Write a single paragraph of about {n_words} words, with no title or headings.'

# Cost models (seconds) on 2xT4, ESTIMATES from public logs: GLM = the notebook's fitted V1_COST;
# Kimi = teddybrown414 run_report (smoke seg0 41 s/16 texts; 900 texts x 192 tok = 11390 s, 1034 = 12833 s);
# Qwen3.8-Max = extrapolation (87 one-layer IQ2_XXS files of ~7 GB, dense-ish) - UNMEASURED.
COST = {
    'glm53': dict(fixed_s=1325.7, row_s=0.019489),
    'flash': dict(fixed_s=638.4, row_s=0.01172),
    'kimi': dict(fixed_s=2000.0, row_s=0.055),
    'qwenmax': dict(fixed_s=3000.0, row_s=0.040),
}


@dataclass
class SegrunSpec:
    tag: str                # 'kimi' | 'qwenmax' | 'glm53' | 'flash'
    seg_glob: str
    bin_dir: str
    env: dict
    prefix: str
    user_template: str = ''
    pipeline: str = '/kaggle/temp/v1/run_pipeline.py'
    max_text_tokens: int = 160
    seq_batch: int = 8
    state_dtype: str = 'auto'      # auto = f32 if it fits else bf16; use 'bf16' (or 'f16') to halve disk + IO
    min_texts: int = 40


class SegrunScorer:
    def __init__(self, spec: SegrunSpec, work='/kaggle/temp/exact', out='/kaggle/working/exact'):
        self.spec, self.work, self.out = spec, Path(work), Path(out)

    def rows_per_text(self, texts: Sequence[str], prefix_rows: int) -> np.ndarray:
        # ~0.235 tokens/char (GLM tokenizer, ll_model.json); capped at max_text_tokens
        return np.minimum(np.array([len(t) for t in texts]) * 0.235 * 1.05, self.spec.max_text_tokens) + prefix_rows

    def plan(self, texts: Sequence[str], budget_s: float, prefix_rows: int = 30) -> int:
        """How many of the (already priority-ordered) texts fit in budget_s, with 15 % margin."""
        c = COST[self.spec.tag]
        cum = np.cumsum(self.rows_per_text(texts, prefix_rows))
        fits = 1.15 * (c['fixed_s'] + c['row_s'] * cum) <= budget_s
        return int(fits.sum())

    def score(self, ids: Sequence[str], texts: Sequence[str], deadline_mono: float, reserve_s: float = 120.0) -> ScoreResult:
        """ids/texts MUST be priority-ordered (most useful first).  run_pipeline --shrink keeps a prefix on overrun."""
        t0 = time.monotonic()
        res = ScoreResult(self.spec.tag)
        budget = _left(deadline_mono) - reserve_s
        n = self.plan(texts, budget)
        if n < self.spec.min_texts:
            res.status = f'skipped: only {n} texts fit in {budget:.0f}s'
            return res
        self.work.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        q = self.work / f'query_{self.spec.tag}.csv'
        pd.DataFrame({'id': list(ids)[:n], 'text': list(texts)[:n]}).to_csv(q, index=False)
        s = self.spec
        cmd = [sys.executable, s.pipeline, '--bin', s.bin_dir, '--segs', s.seg_glob, '--csv', str(q), '--out', str(self.out),
               '--tag', s.tag, '--work', str(self.work / 'state'), '--seq-batch', str(s.seq_batch),
               '--state-dtype', s.state_dtype, '--max-text-tokens', str(s.max_text_tokens), '--prefix', s.prefix,
               '--budget-s', f'{budget:.0f}', '--shrink-min', str(s.min_texts), '--prefetch']
        if s.user_template:
            cmd += ['--user-template', s.user_template]
        with open(self.out / f'{s.tag}_pipeline.txt', 'w') as log:
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=s.env)
        res.seconds = time.monotonic() - t0
        npz = self.out / f'{s.tag}_scores.npz'
        if code == 3 or not npz.is_file():          # BudgetExceeded in run_pipeline: nothing usable
            res.status = f'fallback: pipeline exit {code}'
            return res
        if code != 0:
            res.status = f'error: pipeline exit {code}'
            return res
        z = np.load(npz, allow_pickle=False)
        for i, a in enumerate(z['ids'].astype(str)):
            res.scores[a] = z['scores'][z['offsets'][i]:z['offsets'][i + 1]]
        res.status = 'ok'
        res.info = {'planned': n, 'done': len(res.scores)}
        return res


# --------------------------------------------------------------------------------------------------------------
# 4. backend (b): transformers + bitsandbytes NF4 (or AWQ), shared-prefix KV cache, bucketed batches
# --------------------------------------------------------------------------------------------------------------
class HFQuantScorer:
    def __init__(self, model_dir: str, tag='qwen27', quant='nf4', prefix_template: str = PREFIXES['qwen'],
                 user_template: str = USER_TEMPLATE, max_text_tokens=160, max_batch=16, batch_token_budget=4096,
                 head_chunk=384, window=256, max_memory=None):
        self.model_dir, self.tag, self.quant = model_dir, tag, quant
        self.prefix_template, self.user_template = prefix_template, user_template
        self.max_text_tokens, self.max_batch, self.tok_budget = max_text_tokens, max_batch, batch_token_budget
        self.head_chunk, self.window = head_chunk, window
        self.max_memory = max_memory or {0: '13GiB', 1: '13GiB'}
        self.model = self.tok = None

    # -- loading: weights quantised on the fly to 4 bit (27B -> ~15.5 GB, split over the two T4s) ----------------
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw = dict(device_map='auto', max_memory=self.max_memory, low_cpu_mem_usage=True, torch_dtype=torch.float16)
        if self.quant == 'nf4':
            from transformers import BitsAndBytesConfig
            kw['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
        # quant == 'awq': the checkpoint carries its own quantization_config; autoawq must be importable offline
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, **kw).eval()
        return self

    def unload(self):
        import gc, torch
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    # -- tokenisation ------------------------------------------------------------------------------------------
    def _build(self, texts):
        out = []
        for t in texts:
            user = self.user_template.format(n_words=len(t.split()))
            pre = self.tok(self.prefix_template.replace('{user}', user), add_special_tokens=False).input_ids
            body = self.tok(t, add_special_tokens=False).input_ids[:self.max_text_tokens]
            out.append((pre, body))
        return out

    @staticmethod
    def _lcp(seqs):
        a = min(seqs, key=len)
        n = len(a)
        for s in seqs:
            while n and s[:n] != a[:n]:
                n -= 1
        return n

    # -- scoring -----------------------------------------------------------------------------------------------
    def score(self, ids: Sequence[str], texts: Sequence[str], deadline_mono: float, reserve_s: float = 30.0) -> ScoreResult:
        import torch
        res = ScoreResult(self.tag)
        t0 = time.monotonic()
        if self.model is None:
            self.load()
        res.info['load_s'] = time.monotonic() - t0
        seqs = self._build(texts)
        k = self._lcp([p for p, _ in seqs])
        base = None
        dev0 = self.model.get_input_embeddings().weight.device
        use_cache = k >= 4
        if use_cache:                                   # shared prefix KV: computed ONCE
            with torch.no_grad():
                base = self.model(input_ids=torch.tensor([seqs[0][0][:k]], device=dev0), use_cache=True).past_key_values
        res.info['shared_prefix_tokens'] = k
        head = self.model.get_output_embeddings()
        hdev = head.weight.device
        backbone = self.model.base_model
        order = list(range(len(seqs)))                  # caller's priority order; sort by length inside each window
        for w0 in range(0, len(order), self.window):
            win = sorted(order[w0:w0 + self.window], key=lambda i: -(len(seqs[i][0]) - k + len(seqs[i][1])))
            b0 = 0
            while b0 < len(win):
                if _left(deadline_mono) < reserve_s:
                    res.status = 'deadline: partial'
                    res.seconds = time.monotonic() - t0
                    return res
                L = len(seqs[win[b0]][0]) - k + len(seqs[win[b0]][1])
                bsz = max(1, min(self.max_batch, self.tok_budget // max(L, 1)))
                idx = win[b0:b0 + bsz]
                b0 += bsz
                try:
                    self._run_batch(torch, backbone, head, hdev, dev0, seqs, ids, idx, k, base if use_cache else None, res)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    self.max_batch = max(1, self.max_batch // 2)
                    self.tok_budget = max(512, self.tok_budget // 2)
                    b0 -= bsz                                   # retry the same rows with a smaller batch
        res.status = 'ok'
        res.seconds = time.monotonic() - t0
        return res

    def _run_batch(self, torch, backbone, head, hdev, dev0, seqs, ids, idx, k, base, res):
        rows = [seqs[i][0][k:] + seqs[i][1] for i in idx]       # suffix of the prefix (after shared part) + passage
        npre = [len(seqs[i][0]) - k for i in idx]
        L = max(len(r) for r in rows)
        B = len(rows)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        x = torch.full((B, L), pad, dtype=torch.long)
        m = torch.zeros((B, L), dtype=torch.long)
        sel = torch.zeros((B, L), dtype=torch.bool)             # position p is scored if token p+1 is a passage token
        for r, row in enumerate(rows):
            x[r, :len(row)] = torch.tensor(row)
            m[r, :len(row)] = 1
            sel[r, max(npre[r] - 1, 0):len(row) - 1] = True
        past, full_mask = None, m
        if base is not None:
            past = copy.deepcopy(base)
            past.batch_repeat_interleave(B)                      # DynamicCache API; tuple caches: expand per layer
            full_mask = torch.cat([torch.ones((B, k), dtype=torch.long), m], 1)
        with torch.no_grad():
            hid = backbone(input_ids=x.to(dev0), attention_mask=full_mask.to(dev0), past_key_values=past,
                           use_cache=past is not None).last_hidden_state
            selp = sel[:, :-1].to(hid.device) if L > 1 else sel
            h_sel = hid[:, :-1][selp]                            # only scored positions go through the LM head
            tgt = x[:, 1:].to(hid.device)[selp]
            parts = []
            for a in range(0, h_sel.shape[0], self.head_chunk):  # chunked log-softmax statistics, no full logits
                logp = torch.log_softmax(head(h_sel[a:a + self.head_chunk].to(hdev)).float(), -1)
                t = tgt[a:a + self.head_chunk].to(hdev)
                lp = logp.gather(-1, t[:, None])[:, 0]
                rank = (logp > lp[:, None]).sum(-1).float()
                p = logp.exp()
                p.mul_(logp)
                ent = -p.sum(-1)
                p.mul_(logp)
                m2 = p.sum(-1)
                parts.append(torch.stack([lp, ent, m2, rank], 1).cpu())
                del logp, p
            flat = torch.cat(parts).numpy().astype(np.float32)
        counts = selp.sum(1).tolist()
        o = 0
        for r, i in enumerate(idx):
            res.scores[str(ids[i])] = flat[o:o + counts[r]]
            o += counts[r]


# --------------------------------------------------------------------------------------------------------------
# 5. stack integration: queue, heads, log-odds update
# --------------------------------------------------------------------------------------------------------------
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def priority_queue(logits: np.ndarray, labels: List[str], target: str, min_mass=0.02, max_cover=1.0):
    """Test-row indices ordered by how plausible `target` is under the current stack (most plausible first);
    rows with stack mass < min_mass on the target are never queued."""
    p = softmax(logits)[:, labels.index(target)]
    order = np.argsort(-p, kind='stable')
    order = order[p[order] >= min_mass]
    return order[:int(max_cover * len(p))], p


class LogOddsHead:
    """Binary 'is this model the author' head on HEAD_COLS.  fit(): standardised logistic regression, class-balanced,
    strong L2 (C=0.05), no tuning.  fixed(): unsupervised fallback = z-score of likelihood/top-1 vs the other test
    passages (near-neutral, used only if no train features exist)."""

    def __init__(self):
        self.mu = self.sd = self.coef = None
        self.intercept = 0.0
        self.mode = 'fixed'

    def fit(self, X: pd.DataFrame, y_is_target: np.ndarray, C=0.05):
        from sklearn.linear_model import LogisticRegression
        A = X[HEAD_COLS].to_numpy(np.float64)
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-9
        lr = LogisticRegression(C=C, class_weight='balanced', max_iter=2000).fit((A - self.mu) / self.sd, y_is_target)
        self.coef, self.intercept, self.mode = lr.coef_[0], float(lr.intercept_[0]), 'fit'
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        A = X[HEAD_COLS].to_numpy(np.float64)
        if self.mode == 'fit':
            return ((A - self.mu) / self.sd) @ self.coef + self.intercept
        z = (A - A.mean(0)) / (A.std(0) + 1e-9)
        c = {k: i for i, k in enumerate(HEAD_COLS)}
        return (z[:, c['lp_mean']] + z[:, c['top1']] - z[:, c['logrank_mean']]) / 3.0


def apply_evidence(logits: np.ndarray, labels: List[str], ids: List[str], feats: pd.DataFrame, head: LogOddsHead,
                   target: str, weight=0.30, clip=3.0, min_mass=0.02) -> np.ndarray:
    """Add weight*clip(head score) to the target class logit of the scored rows whose stack mass on the target is
    >= min_mass (the evidence can re-rank, never conjure a model from nothing).  Rows without features unchanged."""
    out = logits.copy()
    pos = {i: r for r, i in enumerate(ids)}
    have = [i for i in feats.index if i in pos]
    if not have:
        return out
    s = np.clip(head.score(feats.loc[have]), -clip, clip)
    rows = np.array([pos[i] for i in have])
    gate = softmax(logits)[rows, labels.index(target)] >= min_mass
    out[rows[gate], labels.index(target)] += weight * s[gate]
    return out
