import os,sys,glob,io,base64,pickle,json,time,warnings
warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import Parallel,delayed
sys.path.insert(0,__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"..","ntl")); from common import *
PR=ROOT+'/probes/'; T0=time.time()
def log(*a): print(f"[{time.time()-T0:5.0f}s]",*a,flush=True)
tr=load_train(); y=tr.model.map({l:i for i,l in enumerate(LABELS)}).values; groups=tr.prompt_id.values
fy=np.array([FAMS.index(FAM[LABELS[i]]) for i in y])
FOLDS=list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(tr,y,groups))
def short(l): return l.replace('gemini-','gem-').replace('claude-','cl-').replace('-preview','').replace('gpt-5.6-','gpt5.6-')
SL=[short(l) for l in LABELS]
# ---- load probes
P={}
for f in sorted(glob.glob(PR+'out/*.parquet')):
    d=pd.read_parquet(f); assert (d.id.values==tr.id.values).all()
    nm=os.path.basename(f)[:-8].split('__')[-1]; d=d.drop(columns='id')
    RN={'bert-base-personality':['extraversion','neuroticism','agreeableness','conscientiousness','openness'],'roberta-base-CoLA':['ungrammatical','grammatical'],'mdebertav3-subjectivity-english':['objective','subjective']}
    if nm in RN: d.columns=RN[nm]
    P[nm]=d
log('probes',list(P))
def logit(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))
FEAT={k:logit(v.values.astype(float)) for k,v in P.items()}
FIGS={}
def fig2b64(fig,name):
    b=io.BytesIO(); fig.savefig(b,format='png',dpi=100,bbox_inches='tight'); plt.close(fig); FIGS[name]=base64.b64encode(b.getvalue()).decode()
# ---- (a) heatmaps, prompt-centred means
gid=pd.Series(groups)
def centred(v): return v-pd.DataFrame(v).groupby(groups).transform('mean').values
from scipy import stats
SPREAD={}  # (clf)->DataFrame label stats
for k,v in P.items():
    V=v.values.astype(float); Vc=centred(V); cols=list(v.columns)
    M=np.vstack([Vc[y==i].mean(0) for i in range(18)])  # 18 x L (prompt-centred prob diff)
    Z=(M-M.mean(0))/(M.std(0)+1e-12)
    Fs=[stats.f_oneway(*[Vc[y==i,j] for i in range(18)])[0] for j in range(V.shape[1])]
    Fm=[stats.f_oneway(*[Vc[fy==i,j] for i in range(6)])[0] for j in range(V.shape[1])]
    raw=np.vstack([V[y==i].mean(0) for i in range(18)])
    SPREAD[k]=dict(cols=cols,M=M,Z=Z,F=np.array(Fs),Flab=np.array(Fm),raw=raw)
    L=len(cols); order=np.argsort(-np.array(Fs)); top=set(order[:min(5,L)])
    fig,ax=plt.subplots(figsize=(max(5.5,0.42*L+3),7.2))
    im=ax.imshow(Z,cmap='RdBu_r',vmin=-3,vmax=3,aspect='auto')
    ax.set_yticks(range(18)); ax.set_yticklabels(SL,fontsize=9)
    ax.set_xticks(range(L)); ax.set_xticklabels([('★ ' if j in top else '')+cols[j] for j in range(L)],rotation=60,ha='right',fontsize=8)
    for j in top: ax.get_xticklabels()[j].set_color('#b00020'); ax.get_xticklabels()[j].set_fontweight('bold')
    for i,l in enumerate(LABELS): ax.get_yticklabels()[i].set_color(FC[FAM[l]] if (FC:={'openai':'#2a9d8f','google':'#c98a00','anthropic':'#c8553d','qwen':'#6a5acd','zhipu':'#3a7bd5','moonshot':'#555555'}) else 'k')
    ax.set_title(f'{k}: per-model mean, z-scored per label (★ = biggest ANOVA F)\nprompt-centred; red = higher than other models',fontsize=10)
    fig.colorbar(im,ax=ax,shrink=.6,label='z'); fig.tight_layout(); fig2b64(fig,'hm_'+k)
    # per-lab
    ML=np.vstack([Vc[fy==i].mean(0) for i in range(6)]); ZL=(ML-ML.mean(0))/(ML.std(0)+1e-12)
    fig,ax=plt.subplots(figsize=(max(5.5,0.42*L+3),3.2)); im=ax.imshow(ZL,cmap='RdBu_r',vmin=-2.4,vmax=2.4,aspect='auto')
    ax.set_yticks(range(6)); ax.set_yticklabels(FAMS,fontsize=9); ax.set_xticks(range(L)); ax.set_xticklabels(cols,rotation=60,ha='right',fontsize=8)
    ax.set_title(f'{k}: per-lab means (z per label)',fontsize=10); fig.colorbar(im,ax=ax,shrink=.8); fig.tight_layout(); fig2b64(fig,'lab_'+k)
log('heatmaps')
# ---- (b) signal tests
def lr(): return make_pipeline(StandardScaler(),LogisticRegression(C=0.05,max_iter=500))
def oof18(X,mk=lr):
    S=np.zeros((len(y),18))
    def one(a,b):
        m=mk().fit(X[a],y[a]); s=np.full((len(b),18),-50.0); s[:,m.classes_]=m.decision_function(X[b]) if len(m.classes_)>2 else 0; return b,s
    res=Parallel(n_jobs=5)(delayed(one)(a,b) for a,b in FOLDS)
    for b,s in res: S[b]=s
    return S
def oof_proba(X,mk=lr):
    S=np.zeros((len(y),18))
    def one(a,b):
        m=mk().fit(X[a],y[a]); s=np.zeros((len(b),18)); s[:,m.classes_]=m.predict_proba(X[b]); return b,s
    res=Parallel(n_jobs=5)(delayed(one)(a,b) for a,b in FOLDS)
    for b,s in res: S[b]=s
    return S
def ba18(S): return bacc(y,S.argmax(1))
def famsets():
    return {f:[i for i,l in enumerate(LABELS) if FAM[l]==f] for f in FAMS}
FS=famsets()
def within_fam(S):
    ok=[];pred=[]
    for i in range(len(y)):
        ids=FS[FAMS[fy[i]]]
        if len(ids)>1: ok.append(i); pred.append(ids[int(np.argmax(S[i,ids]))])
    ok=np.array(ok); return float((np.array(pred)==y[ok]).mean())
PAIRS=[('gpt5.6 luna v sol',['gpt-5.6-luna','gpt-5.6-sol']),('gpt5.6 luna v terra',['gpt-5.6-luna','gpt-5.6-terra']),('gpt5.6 sol v terra',['gpt-5.6-sol','gpt-5.6-terra']),
 ('gem 3.6 v 3.7',['gemini-3.6-flash','gemini-3.7-flash']),('gem 3.6 v 3.8',['gemini-3.6-flash','gemini-3.8-flash']),('gem 3.7 v 3.8',['gemini-3.7-flash','gemini-3.8-flash']),
 ('glm-5.3 v flash',['glm-5.3','glm-5.3-flash']),('opus 4-6 v 4-8',['claude-opus-4-6','claude-opus-4-8'])]
TRIOS=[('gpt5.6 trio',['gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra']),('gemini flash trio',['gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash'])]
def sub_acc(X,labs,mk=lr,seed=0):
    ids=[LABELS.index(l) for l in labs]; msk=np.isin(y,ids); Xs=X[msk]; ys=y[msk]; gs=groups[msk]
    pr=np.zeros(len(ys),int)
    for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(Xs,ys,gs):
        m=mk().fit(Xs[a],ys[a]); pr[b]=m.predict(Xs[b])
    return bacc(ys,pr)
def glm_claude(X,mk=lr):
    glm=[LABELS.index(l) for l in LABELS if FAM[l]=='zhipu']; cl=[LABELS.index(l) for l in LABELS if FAM[l]=='anthropic']
    msk=np.isin(y,glm+cl); yy=np.isin(y[msk],glm).astype(int); Xs=X[msk]; gs=groups[msk]; pr=np.zeros(len(yy),int)
    for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(Xs,yy,gs):
        m=make_pipeline(StandardScaler(),LogisticRegression(C=0.05,max_iter=500,class_weight='balanced')).fit(Xs[a],yy[a]); pr[b]=m.predict(Xs[b])
    return bacc(yy,pr)
def evaluate(X,name,do_pairs=True):
    S=oof18(X); r=dict(name=name,nfeat=X.shape[1],ba=ba18(S),acc=float((S.argmax(1)==y).mean()),
        lab=bacc(fy,np.array([FAMS.index(FAM[LABELS[i]]) for i in S.argmax(1)])),within=within_fam(S))
    if do_pairs:
        for pn,labs in PAIRS: r['P:'+pn]=sub_acc(X,labs)
        for pn,labs in TRIOS: r['T:'+pn]=sub_acc(X,labs)
        r['P:GLM v Claude']=glm_claude(X)
        r['pair_mean']=float(np.mean([r['P:'+pn] for pn,_ in PAIRS]))
    return r,S
RES=[];OOF={}
for k,X in FEAT.items():
    r,S=evaluate(X,k); RES.append(r); OOF[k]=S; log(k,'BA %.3f lab %.3f within %.3f pairmean %.3f'%(r['ba'],r['lab'],r['within'],r['pair_mean']))
# permutation null for pair accuracy: shuffle labels within the pair on one classifier (go_emotions) to get sd
# ---- (c) all combined
Xall=np.hstack(list(FEAT.values())); log('Xall',Xall.shape)
rA,SA=evaluate(Xall,'ALL probes (LR)'); RES.append(rA); OOF['ALL_LR']=SA; log('ALL LR',rA['ba'],rA['pair_mean'])
import lightgbm as lgb
def lg(): return lgb.LGBMClassifier(n_estimators=150,learning_rate=0.05,num_leaves=8,min_child_samples=10,subsample=.8,subsample_freq=1,colsample_bytree=.3,verbose=-1,n_jobs=1)
SG=oof_proba(Xall,lg); rG=dict(name='ALL probes (LightGBM)',nfeat=Xall.shape[1],ba=ba18(SG),acc=float((SG.argmax(1)==y).mean()),lab=bacc(fy,np.array([FAMS.index(FAM[LABELS[i]]) for i in SG.argmax(1)])),within=within_fam(SG))
RES.append(rG); log('ALL LGBM',rG['ba'])
# ---- (d) stack with EDA features
C=pickle.load(open(ROOT+'/eda/cache/oof_char.pkl','rb')); St=pickle.load(open(ROOT+'/eda/cache/oof_style.pkl','rb')); W=pickle.load(open(ROOT+'/eda/cache/oof_word.pkl','rb'))
zs=lambda S:(S-S.mean(1,keepdims=True))/S.std(1,keepdims=True)
fold2=list(StratifiedGroupKFold(5,shuffle=True,random_state=1).split(tr,y,groups))
def stack(blocks,C_=0.3):
    Z=np.hstack(blocks); S=np.zeros((len(y),18))
    for a,b in fold2:
        m=LogisticRegression(C=C_,max_iter=3000).fit(Z[a],y[a]); S[b]=m.decision_function(Z[b])
    return S
def rowdict(name,S):
    return dict(name=name,ba=ba18(S),acc=float((S.argmax(1)==y).mean()),lab=bacc(fy,np.array([FAMS.index(FAM[LABELS[i]]) for i in S.argmax(1)])),within=within_fam(S))
STK=[]
base=stack([zs(W),zs(C),zs(St)]); STK.append(rowdict('EDA stack (word+char+style)',base))
base2=stack([zs(C),zs(St)]); STK.append(rowdict('EDA char+style',base2))
STK.append(rowdict('char only OOF',C)); 
STK.append(rowdict('+ ALL-probe LR OOF scores',stack([zs(W),zs(C),zs(St),zs(SA)])))
STK.append(rowdict('+ ALL-probe LightGBM OOF scores',stack([zs(W),zs(C),zs(St),zs(np.log(SG+1e-4))])))
sc=StandardScaler().fit(Xall); Xs=sc.transform(Xall)
STK.append(rowdict('+ raw probe logits (PCA-free, C=0.05)',stack([zs(W),zs(C),zs(St),Xs*0.15],0.1)))
best_single=sorted([r for r in RES if r['name'] in FEAT],key=lambda r:-r['ba'])[:3]
STK.append(rowdict('+ top-3 single-probe OOF scores',stack([zs(W),zs(C),zs(St)]+[zs(OOF[r['name']]) for r in best_single])))
STK.append(rowdict('+ all per-probe OOF scores',stack([zs(W),zs(C),zs(St)]+[zs(OOF[k]) for k in FEAT],0.1)))
for s in STK: log(s['name'],'%.4f'%s['ba'])
# sibling pairs: does stack gain? binary pair accuracy of base vs base+probes using stacked scores restricted to pair
def pair_from_scores(S,labs):
    ids=[LABELS.index(l) for l in labs]; msk=np.isin(y,ids); sub=S[msk][:,ids]; yy=np.searchsorted(ids,y[msk]) if len(ids)==2 else None
    pr=np.array(ids)[sub.argmax(1)]; return bacc(y[msk],pr)
bestS=stack([zs(W),zs(C),zs(St),zs(SA)])
PAIRCMP=[(pn,pair_from_scores(base,labs),pair_from_scores(bestS,labs)) for pn,labs in PAIRS]
# ---- findings
rows=[]
for k,s in SPREAD.items():
    for j,c in enumerate(s['cols']):
        i=int(np.argmax(s['Z'][:,j])); i2=int(np.argmin(s['Z'][:,j]))
        rows.append(dict(clf=k,label=c,F=s['F'][j],Flab=s['Flab'][j],hi=SL[i],hi_mean=s['raw'][i,j],lo=SL[i2],lo_mean=s['raw'][i2,j],avg=s['raw'][:,j].mean(),maxz=s['Z'][i,j]))
FD=pd.DataFrame(rows).sort_values('F',ascending=False)
pickle.dump(dict(RES=RES,STK=STK,PAIRCMP=PAIRCMP,FD=FD,FIGS=FIGS,rG=rG,best=[r['name'] for r in best_single]),open(PR+'results.pkl','wb'))
log('saved')
