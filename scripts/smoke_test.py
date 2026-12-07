"""Smoke test that needs NO competition data: synthetic input -> style features -> grouped CV -> slm/analyze.py.

Usage: python scripts/smoke_test.py   (needs numpy, pandas, scikit-learn)
Steps that need the real competition data are listed in the README; they are not run here.
"""
import os, subprocess, sys, tempfile
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "ntl"))
from style_feats import style_df

tmp = tempfile.mkdtemp(prefix="ntl_synth_")
subprocess.run([sys.executable, os.path.join(HERE, "make_synthetic.py"), tmp], check=True)
df = pd.read_csv(os.path.join(tmp, "train_synth.csv"))
X = style_df(df.text.tolist()).fillna(-1).values.astype(float); y = df.model.values
P = np.empty(len(y), dtype=object)
for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, df.prompt_id):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(X[a], y[a]); P[b] = m.predict(X[b])
ba = balanced_accuracy_score(y, P.astype(str))
print(f"[style features, synthetic] balanced accuracy {ba:.3f} (chance {1/18:.3f})")
assert ba > 2 / 18, "style features should beat chance on the synthetic data"

r = subprocess.run([sys.executable, os.path.join(ROOT, "slm", "analyze.py"),
                    os.path.join(tmp, "features_synth.npz"), os.path.join(tmp, "train_synth.csv")],
                   capture_output=True, text=True, check=True)
print(r.stdout.split('"logreg_cv_bal_acc"')[1].split(",")[0].replace(":", "[slm/analyze.py, synthetic] logreg_cv_bal_acc"))
assert "logreg_cv_bal_acc" in r.stdout
print("SMOKE TEST OK")
