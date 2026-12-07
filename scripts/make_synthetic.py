"""Write a tiny SYNTHETIC stand-in for the competition data (no real text, no competition files).

Usage: python scripts/make_synthetic.py OUT_DIR
Creates OUT_DIR/train_synth.csv (id, prompt_id, text, model) and OUT_DIR/features_synth.npz in the
format that slm/analyze.py reads (per-label summed NLL, token counts, base NLL).
Each fake 'model' gets its own em-dash rate, curly-apostrophe rate and length, so typography features
can separate it. Accuracy on this data says nothing about the real task.
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ntl"))
from common import LABELS

out = sys.argv[1] if len(sys.argv) > 1 else "work/synth"
os.makedirs(out, exist_ok=True)
rng = np.random.RandomState(0)
WORDS = "the river light quiet window memory winter engine paper garden voice slow bright small old city rain".split()
n_prompts, rows = 20, []
prof = {l: dict(em=rng.uniform(0, 3), curly=rng.rand() < 0.5, nw=int(rng.uniform(50, 150))) for l in LABELS}
for p in range(n_prompts):
    for l in LABELS:
        q = prof[l]; n = max(20, int(rng.normal(q["nw"], 10)))
        w = list(rng.choice(WORDS, n))
        for _ in range(rng.poisson(q["em"] * n / 100)):
            w[rng.randint(n)] += " —"
        for _ in range(3):
            w[rng.randint(n)] += "’s" if q["curly"] else "'s"
        rows.append(dict(id=len(rows), prompt_id=p, text=" ".join(w) + ".", model=l))
df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "train_synth.csv"), index=False)
# synthetic 'per-label adapter NLL': the true label's adapter fits slightly better
N = df.text.str.split().str.len().values.astype(float) * 1.3
base = N * 3.4
d = dict(labels=np.array(LABELS), N=N, base_S=base)
for l in LABELS:
    d[l] = base - N * (0.12 * (df.model.values == l) + rng.normal(0.02, 0.05, len(df)))
np.savez(os.path.join(out, "features_synth.npz"), **d)
print("wrote", len(df), "rows to", out)
