import numpy as np, pandas as pd, sys, json
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score
f=np.load(sys.argv[1]); ev=pd.read_csv(sys.argv[2]); labs=list(f["labels"]); N=f["N"]
have=[l for l in labs if l in f.files]; print("labels scored",len(have))
S=np.stack([f[l] for l in have],1); B=f["base_S"][:,None]
keep=ev.model.isin(have).values; ev=ev[keep].reset_index(drop=True); S=S[keep]; B=B[keep]; N=N[keep]; y=ev.model.values; idx=np.array([labs.index(l) for l in have])
def acc(p): return balanced_accuracy_score(y,np.array(have)[p]) 
R={}
R["argmax_raw_nll"]=acc((-S).argmax(1))
R["argmax_base_minus_nll"]=acc((B-S).argmax(1))
# per-label bias calibration: subtract per-column mean of (B-S)
D=(B-S)/N[:,None]; Dz=(D-D.mean(0))/D.std(0)
R["argmax_zcal_per_token"]=acc(Dz.argmax(1))
X=np.hstack([Dz,(B/N[:,None]),np.log(N)[:,None]])
cv=StratifiedGroupKFold(5,shuffle=True,random_state=0); P=np.empty(len(y),dtype=object)
for a,b in cv.split(X,y,ev.prompt_id):
    m=make_pipeline(StandardScaler(),LogisticRegression(C=0.3,max_iter=2000)).fit(X[a],y[a]); P[b]=m.predict(X[b])
R["logreg_cv_bal_acc"]=balanced_accuracy_score(y,P.astype(str))
lab={l:l.split("-")[0] for l in have}
lab_of=lambda s: np.array([i.split("-")[0] for i in s])
R["lab_acc"]=float((lab_of(y)==lab_of(P)).mean())
w=(lab_of(y)==lab_of(P)); R["within_lab_acc_given_lab_right"]=float((y[w]==P[w]).mean())
sib={"gpt-5.6 trio":["gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra"],"gemini 3.6/3.7/3.8":["gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash"],"glm pair":["glm-5.3","glm-5.3-flash"],"opus 4-6/4-8":["claude-opus-4-6","claude-opus-4-8"],"glm vs claude":["glm-5.3","glm-5.3-flash","claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5","claude-sonnet-5"]}
for k,g in sib.items():
    g=[x for x in g if x in have]; mk=np.isin(y,g)
    R["sibling_"+k]=float((P[mk]==y[mk]).mean()) if mk.any() else None
R["per_label_recall"]={l:float((P[y==l]==l).mean()) for l in have}
print(json.dumps(R,indent=1))
