import sys, glob, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0,__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"..","ntl"))
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score
import lightgbm as lgb
R=__import__("os").environ.get("NTL_DIR","./work")+"/"
f=np.load(R+"slm/features.npz"); ev=pd.read_csv(R+"slm/train_eval.csv")
labs=sorted(str(x) for x in f["labels"]); L=len(labs)
S=np.stack([f[l] for l in labs],1); B=f["base_S"]; N=f["N"].astype(float)
y=ev.model.values; yi=np.array([labs.index(v) for v in y]); grp=ev.prompt_id.values
lab_of=lambda s: np.array([i.split("-")[0] for i in s])
# ---------- features
nll=S/N[:,None]; bpt=B/N
rel=nll-nll.min(1,keepdims=True)
gain=bpt[:,None]-nll
rank=nll.argsort(1).argsort(1).astype(float)
slm=np.hstack([rel,gain,rank,np.log(N)[:,None],bpt[:,None]])
slm_names=[f"rel_{l}" for l in labs]+[f"gain_{l}" for l in labs]+[f"rank_{l}" for l in labs]+["logN","base_nll"]
from style_feats import style_df
sd=style_df(ev.text.tolist()); sty_names=list(sd.columns); sty=sd.fillna(-1).values.astype(float)
pr=[]
for p in sorted(glob.glob(R+"probes/out/*.parquet")):
    d=pd.read_parquet(p).set_index("id").reindex(ev.id); d.columns=[p.split("/")[-1][:12]+"_"+c for c in d.columns]; pr.append(d)
prb=pd.concat(pr,axis=1); prb_names=list(prb.columns); prb=prb.fillna(0).values.astype(float)
FS={"slm":(slm,slm_names),"slm+style":(np.hstack([slm,sty]),slm_names+sty_names),
    "slm+style+probes":(np.hstack([slm,sty,prb]),slm_names+sty_names+prb_names)}
SIB={"gpt-5.6 trio":["gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra"],"gemini 3.6/3.7/3.8":["gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash"],"glm pair":["glm-5.3","glm-5.3-flash"],"opus 4-6/4-8":["claude-opus-4-6","claude-opus-4-8"],"glm vs claude":["glm-5.3","glm-5.3-flash","claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5","claude-sonnet-5"]}
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(slm,y,grp))
def score(P):
    P=np.asarray(P); pl=np.array(labs)[P]; r={"bal_acc":balanced_accuracy_score(y,pl)}
    r["lab_acc"]=float((lab_of(y)==lab_of(pl)).mean()); w=lab_of(y)==lab_of(pl); r["within_lab"]=float((y[w]==pl[w]).mean())
    for k,g in SIB.items():
        mk=np.isin(y,g); r[k]=float((pl[mk]==y[mk]).mean())
    r["recall"]={l:float((pl[y==l]==l).mean()) for l in labs}
    return r
def lr(): return make_pipeline(StandardScaler(),LogisticRegression(C=0.3,max_iter=3000))
def oof_proba(make,X):
    P=np.zeros((len(y),L))
    for a,b in folds:
        m=make().fit(X[a],yi[a]); P[np.ix_(b,m.classes_)]=m.predict_proba(X[b])
    return P
def lgbm(): return lgb.LGBMClassifier(n_estimators=150,learning_rate=0.05,num_leaves=15,min_child_samples=15,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,reg_lambda=1,verbose=-1,n_jobs=8)
def rf(): return RandomForestClassifier(500,min_samples_leaf=2,max_features="sqrt",n_jobs=8,random_state=0,class_weight="balanced")
labfam=sorted(set(lab_of(labs)))
def cascade(X,names):
    """step1 lab clf (LR), step2 per-lab clf on that lab's rows with its sibling NLL features (+ style)"""
    P=np.zeros((len(y),L)); fam_of=lab_of(labs)
    for a,b in folds:
        yl=lab_of(y)
        m1=lr().fit(X[a],yl[a]); pl=m1.predict_proba(X[b]); cl=list(m1.classes_)
        for fm in labfam:
            idx=np.where(fam_of==fm)[0]; pc=pl[:,cl.index(fm)]
            if len(idx)==1: P[b,idx[0]]+=pc; continue
            cols=[i for i,n in enumerate(names) if any(n.endswith("_"+labs[j]) for j in idx) and not n.startswith("rank_")]
            cols+= [i for i,n in enumerate(names) if n in ("logN","base_nll") or n in sty_names]
            ra=a[lab_of(y[a])==fm]
            m2=lr().fit(X[ra][:,cols],yi[ra]); P[np.ix_(b,m2.classes_)]+=pc[:,None]*m2.predict_proba(X[b][:,cols])
    return P
def ruleout(X,order,prec=0.85,verbose=False):
    pred=np.full(len(y),-1); step=np.full(len(y),-1); thr_log=[]
    for a,b in folds:
        rem=list(range(L)); undec=np.ones(len(b),bool); ina=np.ones(len(a),bool)
        for s,lbl in enumerate(order):
            ti=labs.index(lbl); tr=a[np.isin(yi[a],rem)]
            # inner OOF to pick threshold
            inner=StratifiedGroupKFold(3,shuffle=True,random_state=1); oo=np.zeros(len(tr)); t=(yi[tr]==ti).astype(int)
            for c,d in inner.split(X[tr],t,grp[a][np.isin(yi[a],rem)] if False else grp[tr]):
                oo[d]=lr().fit(X[tr][c],t[c]).predict_proba(X[tr][d])[:,1]
            ths=np.unique(np.round(oo,3)); best=1.01
            for th in sorted(ths,reverse=True):
                sel=oo>=th
                if sel.sum()>=10 and (t[sel].mean()>=prec): best=th
            m=lr().fit(X[tr],t); p=m.predict_proba(X[b])[:,1]
            hit=undec&(p>=best)
            pred[b[hit]]=ti; step[b[hit]]=s; undec&=~hit; rem.remove(ti); thr_log.append((lbl,float(best)))
        tr=a[np.isin(yi[a],rem)]; m=lr().fit(X[tr],yi[tr]); pp=m.predict(X[b[undec]])
        pred[b[undec]]=pp; step[b[undec]]=len(order)
    return pred,step
out={}; rows=[]
def add(name,P):
    P=P if P.ndim==1 else P.argmax(1); r=score(P); out[name]=r; rows.append((name,r)); print(name,round(r["bal_acc"],4),round(r["lab_acc"],3),round(r["within_lab"],3),flush=True); return P
X0,n0=FS["slm"]
add("flat LR (our rel/gain/rank feats), slm",oof_proba(lr,X0))
for fs,(X,nm) in FS.items():
    if fs!="slm": add(f"flat LR, {fs}",oof_proba(lr,X))
    for d in (3,4,5,6):
        add(f"tree depth{d}, {fs}",oof_proba(lambda d=d:DecisionTreeClassifier(max_depth=d,min_samples_leaf=10,class_weight="balanced",random_state=0),X))
    add(f"random forest, {fs}",oof_proba(rf,X))
    add(f"LightGBM, {fs}",oof_proba(lgbm,X))
    add(f"cascade lab->model (LR), {fs}",cascade(X,nm))
order=["gpt-6-astra","gemini-3.1-pro-preview","claude-opus-5","qwen3.8-max","claude-opus-4-6"]
ro={}
for fs in ("slm","slm+style"):
    X,nm=FS[fs]; pred,step=ruleout(X,order); add(f"rule-out cascade, {fs}",pred)
    tab=[]
    for s in range(len(order)+1):
        mk=step==s
        tab.append((order[s] if s<len(order) else "rest (multiclass LR)",int(mk.sum()),float((pred[mk]==yi[mk]).mean()) if mk.any() else float("nan"),
                    int((pred[mk]==yi[mk]).sum())))
    ro[fs]=tab
# readable tree on all data
txt={}
for fs in ("slm","slm+style"):
    X,nm=FS[fs]
    for d in (3,4):
        t=DecisionTreeClassifier(max_depth=d,min_samples_leaf=10,class_weight="balanced",random_state=0).fit(X,yi)
        txt[(fs,d)]=export_text(t,feature_names=nm,class_names=labs,show_weights=False)
# ---------- report
best=max(rows,key=lambda r:r[1]["bal_acc"])
sk=list(SIB)
md=["# Tree / cascade experiments on SLM features (Name That LLM)\n",
"StratifiedGroupKFold(5, shuffle, rs=0) grouped by prompt_id on train.csv (2,699 rows); metric balanced accuracy. CPU only; script `tree_cascade.py`.",
"Features: relative per-token NLL (NLL_l - min), gain (base - NLL_l, per token), ranks, log length, base NLL; style = 38 EDA typography feats; probes = 20 HF probe classifier outputs.\n",
"Flat LR reference from analyze.py (A_scores.txt): 0.458, lab 0.790, within-lab 0.580.\n",
"## Results\n","| variant | bal acc | lab acc | within-lab | "+" | ".join(sk)+" |","|---|---|---|---|"+"---|"*len(sk)]
md.insert(3,"")
md.append("| flat LR analyze.py (reference) | 0.458 | 0.790 | 0.580 | 0.296 | 0.411 | 0.190 | 0.550 | 0.426 |")
for n,r in rows: md.append(f"| {n} | {r['bal_acc']:.3f} | {r['lab_acc']:.3f} | {r['within_lab']:.3f} | "+" | ".join(f"{r[k]:.3f}" for k in sk)+" |")
md.append(f"\nBest variant: **{best[0]}** = {best[1]['bal_acc']:.3f} (vs flat LR 0.458).\n")
md.append("## Per-label recall (best variant vs flat LR reference)\n\n| label | flat LR (A_scores) | "+best[0]+" |\n|---|---|---|")
A=json.load(open(R+"slm/A_scores.json")) if False else None
ref={"claude-fable-5":0.161,"claude-opus-4-6":0.673,"claude-opus-4-8":0.427,"claude-opus-5":0.8,"claude-sonnet-5":0.54,"gemini-3.1-pro-preview":0.813,"gemini-3.6-flash":0.413,"gemini-3.7-flash":0.293,"gemini-3.8-flash":0.527,"glm-5.3":0.12,"glm-5.3-flash":0.26,"gpt-5.5":0.44,"gpt-5.6-luna":0.467,"gpt-5.6-sol":0.167,"gpt-5.6-terra":0.253,"gpt-6-astra":0.82,"kimi-k3":0.447,"qwen3.8-max":0.627}
for l in labs: md.append(f"| {l} | {ref[l]:.3f} | {best[1]['recall'][l]:.3f} |")
md.append("\n## Rule-out cascade: passages decided per step (OvR LR, threshold chosen in-fold by inner 3-fold CV for precision >= 0.85; counts pooled over 5 outer folds)\n")
for fs,tab in ro.items():
    md.append(f"### features: {fs}\n\n| step | decided | accuracy of decided |\n|---|---|---|")
    for nme,c,a,_ in tab: md.append(f"| {nme} | {c} | {a:.3f} |")
    md.append("")
md.append("## Readable decision trees (fit on all 2,699 rows, class_weight=balanced, min_leaf 10; features are per-token NLL differences, so 'rel_X <= v' means X is within v nats/token of the best-fitting adapter)\n")
for (fs,d),t in txt.items(): md.append(f"### depth {d}, {fs}\n```\n{t}```\n")
open(R+"slm/TREE_RESULTS.md","w").write("\n".join(md))
json.dump(out,open(R+"slm/tree_cascade_scores.json","w"),indent=1)
print("BEST",best[0],best[1]["bal_acc"])
