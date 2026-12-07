"""usage: distill_runner.py SUBSET_CSV STUDENT_DIR BASE_DIR|- OUT_PARQUET DEADLINE_UNIX   (needs exact_lm_scorer.py beside it)"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from exact_lm_scorer import DistillScorer, pair_features
csv, sdir, bdir, out, dl = sys.argv[1:6]
dl = float(dl); mono = time.monotonic() + (dl - time.time())
df = pd.read_csv(csv, dtype={'id': str}); ids = df.id.tolist(); texts = df.text.fillna('').astype(str).tolist(); tby = dict(zip(ids, texts))
s = DistillScorer(sdir, 'student', max_memory=({0: '13GiB', 1: '13GiB'} if os.environ.get('SPLIT') == '1' else None), quant='none')
rs = s.score(ids, texts, mono - 40); s.unload(); print('student', rs.status, len(rs.scores), flush=True)
rb = None
if bdir != '-' and rs.scores:
    done = [i for i in ids if i in rs.scores]
    b = DistillScorer(bdir, 'base', quant='none')
    rb = b.score(done, [tby[i] for i in done], mono - 10); b.unload(); print('base', rb.status, len(rb.scores), flush=True)
    rs.scores = {i: v for i, v in rs.scores.items() if i in rb.scores}
F = pair_features(rs, rb, tby); F.index.name = 'id'; F.reset_index().to_parquet(out, index=False); print('DONE', len(F), flush=True)
