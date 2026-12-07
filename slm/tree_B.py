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
f=np.load(sys.argv[1]); ev=pd.read_csv(R+"slm/train_eval.csv")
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
for fs in ("slm","slm+style","slm+style+probes"):
    X,nm=FS[fs]; add(f"LightGBM, {fs}",oof_proba(lgbm,X)); r=out[f"LightGBM, {fs}"]
    print(fs,json.dumps({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if k!="recall"}))
json.dump(out,open(sys.argv[2],"w"),indent=1,default=float)
