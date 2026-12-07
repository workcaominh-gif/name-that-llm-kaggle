# Stage-1.45 (v6): distilled-student likelihood proxies. Student/base NF4 weights + train features come from kernel output <kaggle-user>/ntl-distill-feats(-b/-c).
# Fusion (fixed, untested): inside the proxy's family only, P_new ∝ P_stack^(1-W) · P_head^W renormalised to the stack's family mass, W = DISTILL_W per signal group.
# Gating: a proxy is used only if its within-family prompt-grouped CV (report json from the feature kernel) beats chance by >= DISTILL_MIN_GAIN. Any failure leaves FINAL_LOGITS untouched.
import glob, json, os, subprocess, sys, time, traceback, shutil
import numpy as np, pandas as pd
DISTILL_ENABLED = True
DISTILL_W = 0.15            # tuneable: weight per signal group
DISTILL_MIN_GAIN = 0.03
DISTILL_END_H = 7.30        # all proxies must be finished by this notebook hour (GLM/exact stages keep the rest)
DISTILL_MIN_FAM_MASS = 0.30
DISTILL_ORDER = [('qwen9_gemini', 'gemini', 1200), ('gemma_opus', 'claude', 1500), ('qwen27_fable', 'claude', 2700)]   # cheapest first; (tag, family, per-proxy cap s)
_dist_report = {}
_SRC_SCORER = __SCORER_SRC__
_SRC_RUNNER = __RUNNER_SRC__
if DISTILL_ENABLED and not FAST_COMMIT:
    _t0 = time.time()
    try:
        os.makedirs('/kaggle/temp/distill', exist_ok=True)
        open('/kaggle/temp/distill/exact_lm_scorer.py', 'w').write(_SRC_SCORER); open('/kaggle/temp/distill/distill_runner.py', 'w').write(_SRC_RUNNER)
        _wh = glob.glob('/kaggle/input/**/wheels', recursive=True)
        if _wh:
            _p = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--find-links', _wh[0], 'transformers', 'accelerate', 'bitsandbytes', 'tokenizers', 'huggingface_hub', 'safetensors'], capture_output=True, text=True)
            _dist_report['pip_rc'] = _p.returncode; _dist_report['pip_tail'] = (_p.stderr or _p.stdout)[-300:]
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        with np.load(FINAL_LOGITS, allow_pickle=False) as _d:
            _dd = {k: _d[k] for k in _d.files}
        _lab = [str(x) for x in _dd['labels']]; _Z = _dd['logits'].astype(np.float64)
        _te = pd.read_csv(V1_TEST_CSV, dtype={'id': str}); assert len(_te) == len(_Z)
        shutil.copyfile(FINAL_LOGITS, FINAL_LOGITS + '.pre_distill.npz')
        _sub0 = pd.read_parquet(OUT); shutil.copyfile(OUT, OUT + '.pre_distill.parquet')
        _P0 = np.exp(_Z - _Z.max(1, keepdims=True)); _P0 /= _P0.sum(1, keepdims=True); _P = _P0.copy()
        for _tag, _fam, _cap in DISTILL_ORDER:
            _r = {}; _dist_report[_tag] = _r
            try:
                if (time.time() - NB_T0) / 3600 > DISTILL_END_H - _cap / 3600 - 0.1: _r['skipped'] = 'time'; continue
                _rep = [json.load(open(f)) for f in glob.glob('/kaggle/input/**/report_' + _tag + '.json', recursive=True)]
                _pr = _rep[0]['proxies'][_tag]; _r['cv'] = _pr.get('within_family_cv_bal_acc'); _r['chance'] = _pr.get('chance')
                if _r['cv'] is None or _r['cv'] < _r['chance'] + DISTILL_MIN_GAIN: _r['skipped'] = 'cv gain too small / missing'; continue
                _sd = os.path.dirname(glob.glob(f'/kaggle/input/**/models/{_tag}/student/config.json', recursive=True)[0])
                _bh = glob.glob(f'/kaggle/input/**/models/{_tag}/base/config.json', recursive=True); _bd = os.path.dirname(_bh[0]) if _bh else '-'
                _trf = glob.glob(f'/kaggle/input/**/feats_{_tag}.parquet', recursive=True)[0]
                _fi = np.array([i for i, l in enumerate(_lab) if l.startswith(_fam + '-')])
                _mass = _P[:, _fi].sum(1)
                _sel = np.flatnonzero(_mass >= DISTILL_MIN_FAM_MASS); _sel = _sel[np.argsort(-_mass[_sel])]
                _tok_s = 0.20 if _tag == 'qwen27_fable' else 0.06               # rough s/passage guess (T4, NF4) to size the queue
                _cost = _tok_s * (2 if _bd != '-' else 1)
                _room = min(_cap, DISTILL_END_H * 3600 - (time.time() - NB_T0)) - 240
                if len(_sel) * _cost > _room:                                    # short on time: only rows where the stack's top-2 are both in the family
                    _t2 = np.argsort(-_P, 1)[:, :2]; _both = np.isin(_t2, _fi).all(1)
                    _sel = _sel[_both[_sel]]
                _sel = _sel[:max(0, int(_room / _cost))]; _r['queued'] = int(len(_sel))
                if len(_sel) < 50: _r['skipped'] = 'too few rows'; continue
                _sub = _te.iloc[_sel][['id', 'text']]; _sub.to_csv(f'/kaggle/temp/distill/{_tag}_in.csv', index=False)
                _o = f'/kaggle/temp/distill/{_tag}_out.parquet'
                _run = subprocess.run([sys.executable, '/kaggle/temp/distill/distill_runner.py', f'/kaggle/temp/distill/{_tag}_in.csv', _sd, _bd, _o, repr(time.time() + _room)],
                                      env=dict(os.environ, CUDA_VISIBLE_DEVICES='0,1' if _tag == 'qwen27_fable' else '0', SPLIT='1' if _tag == 'qwen27_fable' else '0', TOKENIZERS_PARALLELISM='false'),
                                      timeout=_room + 120, capture_output=True, text=True)
                print(_tag, _run.stdout[-600:], _run.stderr[-600:], flush=True)
                assert _run.returncode == 0 and os.path.exists(_o), f'runner rc={_run.returncode}'
                _tr = pd.read_parquet(_trf); _tr = _tr[_tr.model.str.startswith(_fam + '-')]; _tf = pd.read_parquet(_o).set_index('id')
                _cols = [c for c in _tr.columns if c not in ('id', 'model', 'prompt_id') and c in _tf.columns]
                _clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight='balanced', max_iter=3000))
                _clf.fit(_tr[_cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(), _tr.model.values)
                _Xt = _tf[_cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(); _Ph = _clf.predict_proba(_Xt); _cl = [str(c) for c in _clf.classes_]
                _rows = np.array([int(np.flatnonzero(_te.id.values == i)[0]) for i in _tf.index])
                _famlabs = [_lab[i] for i in _fi]; _Ph = _Ph[:, [_cl.index(l) for l in _famlabs]]
                _pf = _P[np.ix_(_rows, _fi)]; _m = _pf.sum(1, keepdims=True)
                _w = (_pf / np.clip(_m, 1e-30, None)) ** (1 - DISTILL_W) * np.clip(_Ph / _Ph.sum(1, keepdims=True), 1e-9, None) ** DISTILL_W
                _P[np.ix_(_rows, _fi)] = _m * _w / _w.sum(1, keepdims=True)
                _r['applied_rows'] = int(len(_rows)); _r['status'] = 'applied'
            except Exception:
                _r['error'] = traceback.format_exc()[-1200:]
        _moved = float((_P.argmax(1) != _P0.argmax(1)).mean()); _dist_report['moved_argmax'] = _moved
        if np.isfinite(_P).all() and 0 < _moved <= 0.20:
            _dd['logits'] = np.log(np.clip(_P, 1e-30, None)).astype(_dd['logits'].dtype); np.savez_compressed(FINAL_LOGITS, **_dd)
            _sub0 = pd.read_parquet(OUT); _mv = np.flatnonzero(_P.argmax(1) != _P0.argmax(1)); _m2 = _sub0.model.values.copy()
            if _sub0.id.astype(str).tolist() == _te.id.tolist():
                for _i in _mv: _m2[_i] = _lab[int(_P[_i].argmax())]
                _sub0['model'] = _m2; _sub0.to_parquet(OUT, index=False)
            _dist_report['status'] = 'applied'
        else:
            _dist_report['status'] = 'nothing applied / rejected'
    except Exception:
        _dist_report['error'] = traceback.format_exc()[-1500:]
        if os.path.exists(FINAL_LOGITS + '.pre_distill.npz'): shutil.copyfile(FINAL_LOGITS + '.pre_distill.npz', FINAL_LOGITS)
        if os.path.exists(OUT + '.pre_distill.parquet'): shutil.copyfile(OUT + '.pre_distill.parquet', OUT)
    _dist_report['s'] = round(time.time() - _t0)
    os.makedirs('/kaggle/working/distill', exist_ok=True); json.dump(_dist_report, open('/kaggle/working/distill/report.json', 'w'), indent=1, default=str)
    print(json.dumps(_dist_report, indent=1, default=str), flush=True)
