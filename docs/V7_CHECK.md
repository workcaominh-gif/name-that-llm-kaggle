# V7 check (v7 = v2 version 3, 0.721, + change A only)
v2 pulled with `kaggle kernels pull -m` (nb/v2_pulled) is byte-identical (cell text) to local nb/v2.

## B: GLM queue ramp 0.50 -> 0.60 — ALREADY PRESENT in v2 (no change made)
- Notebook cell 34: `'--hybrid-alpha', '0.50', '--max-cover', '0.40'` (PB115 3-way GLM log-odds share = 0.50 base).
- Cell 31 (`v1_stage.py`): `ramp = np.clip((fraction - 0.30) / 0.10, 0.0, 1.0)`; `delta += 0.10 * ramp[:, None] * evidence_delta` where evidence_delta = w3*marginal - w18*ll, i.e. effective share 0.50 on the first 30% of the GLM queue, linearly to 0.60 at 30-40%. Comment in code: "0.50 -> 0.60 across 30-40% tail". This is mathleteutd's V8 ramp (cover 0.40).
- GSQ reader: v2 already runs `--gsq_share 0.0` (cell 23; V2_LOG change 3), i.e. NOT the ~3.25% in the report. Left as is (task says exactly two changes; v2 = 0.721).
- v4 and v5 notebooks: same alpha 0.50, same ramp line, gsq 0.0 -> B is not implicated in their 0.05 drop.

## A: copy weights to local disk — only partly present in v2
- Existing: cell 3 `shutil.copytree(BL, '/tmp/llama-3.1/8b')` (Llama-3.1-8B) and DeBERTa -> /kaggle/working. NativeQ8/qwen_groups stage the Qwen3-Embedding-8B base with os.symlink to /kaggle/input (read in place). Qwen3-8B, Qwen3-14B, Qwen2.5-14B loaded via from_pretrained directly from /kaggle/input (infer.py l24_predict). No disk-free check, no mount-alias copy (MOUNT_ALIASES is path resolution only).
- v4/v5: identical copy logic to v2 (only BL + DEB), so A not implicated either.
- v7 adds `local_copy()` (cell 3): copies B8 (Qwen3-8B, loaded twice, dp), B14 (Qwen3-14B, loaded in two specs) and NATIVE_BASE (Qwen3-Embedding-8B, native_q8 + group-embed) to /tmp/local_models/*, only if free disk >= size + 30 GB; verifies file sizes; on any failure removes partial copy and reads in place. Skipped in FAST_COMMIT. Copies deleted at end of Stage-1 (cell 24) to leave disk for GLM state. B25_14 (one load) and LoRA heads (small) not copied. Same bytes, only the path changes, so predictions unchanged.

## Diff vs v2 (nb/v7 vs nb/v2_pulled)
```
--- cell 3
@@ -71,0 +72,23 @@
+# v7 change A: copy read-many-times base models from /kaggle/input to local disk before from_pretrained (forum 763826)
+LOCAL_COPIES = []
+def local_copy(src, dst, reserve_gb=30):
+    """Copy model dir src -> dst; return dst, or src (read in place) if disk is short or the copy fails/mismatches."""
+    try:
+        files = [f for f in os.listdir(src) if os.path.isfile(os.path.join(src, f))]
+        need = sum(os.path.getsize(os.path.join(src, f)) for f in files)
+        os.makedirs(os.path.dirname(dst), exist_ok=True)
+        free = shutil.disk_usage(os.path.dirname(dst)).free
+        if free < need + reserve_gb * (1 << 30):
+            print(f'local_copy: skip {src} (need {need/1e9:.1f} GB, free {free/1e9:.1f} GB)', flush=True)
+            return src
+        t0 = time.time()
+        shutil.copytree(src, dst, dirs_exist_ok=True)
+        assert all(os.path.getsize(os.path.join(dst, f)) == os.path.getsize(os.path.join(src, f)) for f in files), 'size mismatch'
+        LOCAL_COPIES.append(dst)
+        print(f'local_copy: {src} -> {dst} {need/1e9:.1f} GB in {time.time()-t0:.0f}s', flush=True)
+        return dst
+    except Exception as e:
+        print(f'local_copy: FAILED {src}: {e!r}; reading in place', flush=True)
+        shutil.rmtree(dst, ignore_errors=True)
+        return src
+
@@ -83,0 +107,5 @@
+if not FAST_COMMIT:
+    B8 = local_copy(B8, '/tmp/local_models/qwen3-8b-base')
+    B14 = local_copy(B14, '/tmp/local_models/qwen3-14b-base')
+    NATIVE_BASE = local_copy(NATIVE_BASE, '/tmp/local_models/qwen3-embedding-8b')
+    print('LOCAL_COPIES', LOCAL_COPIES, flush=True)
--- cell 24
@@ -10,0 +11,2 @@
+for _d in LOCAL_COPIES:  # v7: free local disk for the GLM stage state files
+    shutil.rmtree(_d, ignore_errors=True)```
