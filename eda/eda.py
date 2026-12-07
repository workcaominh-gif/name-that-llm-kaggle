import sys, os, re, json, io, base64, time, pickle, warnings, hashlib
warnings.filterwarnings('ignore')
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","ntl"))
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from common import *
from style_feats import *
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from joblib import Parallel, delayed
plt.rcParams.update({'font.size':9,'figure.dpi':100,'axes.spines.top':False,'axes.spines.right':False})
T0=time.time(); R={}   # results for html
FIGS={}                # name -> base64
def log(*a): print(f"[{time.time()-T0:6.0f}s]",*a,flush=True)
def fig2b64(fig,name):
    b=io.BytesIO(); fig.savefig(b,format='png',dpi=105,bbox_inches='tight'); plt.close(fig)
    FIGS[name]=base64.b64encode(b.getvalue()).decode()
def short(l): return l.replace('gemini-','gem-').replace('claude-','cl-').replace('-preview','').replace('gpt-5.6-','gpt5.6-')
FC={'openai':'#2a9d8f','google':'#e9a100','anthropic':'#c8553d','qwen':'#6a5acd','zhipu':'#3a7bd5','moonshot':'#777777'}
CACHE=OUT+'cache/'
def cached(name,fn):
    p=CACHE+name+'.pkl'
    if os.path.exists(p): return pickle.load(open(p,'rb'))
    v=fn(); pickle.dump(v,open(p,'wb')); return v
tr=load_train(); tr['lab']=tr.model.map(FAM); tr['fam']=tr.lab
tr['fam']=tr.model.map(FAM)
y=tr.model.map({l:i for i,l in enumerate(LABELS)}).values; fy=tr.model.map(FAM).values
groups=tr.prompt_id.values
sf=StratifiedGroupKFold(5,shuffle=True,random_state=0)
FOLDS=list(sf.split(tr,y,groups))
def mdl_metrics(pred_idx,yt=y):
    pl=np.array(LABELS)[pred_idx]; tl=np.array(LABELS)[yt]
    bal=balanced_accuracy_score(yt,pred_idx)
    pf=np.array([FAM[l] for l in pl]); tf=np.array([FAM[l] for l in tl])
    famacc=(pf==tf).mean(); famba=balanced_accuracy_score(tf,pf)
    ok=pf==tf; within=(pl[ok]==tl[ok]).mean()
    # within-family acc given true family & pred restricted to family is not possible without scores; report P(exact | family right)
    return dict(bal_acc=bal,family_acc=famacc,family_bal_acc=famba,exact_given_family_right=within)

# ---------------- A1 ----------------
log('A1')
st=cached('style_train',lambda:style_df(tr.text.tolist()))
st['model']=tr.model.values; st['fam']=tr.model.map(FAM).values
st['prompt_id']=tr.prompt_id.values
R['n_rows']=len(tr); R['n_prompts']=tr.prompt_id.nunique()
cnt=tr.model.value_counts().reindex(LABELS)
R['rows_per_label_min']=int(cnt.min()); R['rows_per_label_max']=int(cnt.max())
ppp=tr.groupby('prompt_id').size(); R['answers_per_prompt']=(int(ppp.min()),float(ppp.median()),int(ppp.max()))
R['prompt_label_coverage']=float((tr.groupby('prompt_id').model.nunique()==18).mean())
fig,axs=plt.subplots(2,1,figsize=(11,7.5))
for ax,col,tt in zip(axs,['words','words_per_sent'],['Words per passage','Words per sentence']):
    data=[st.loc[st.model==l,col] for l in LABELS]
    bp=ax.boxplot(data,patch_artist=True,showfliers=False)
    for p,l in zip(bp['boxes'],LABELS): p.set_facecolor(FC[FAM[l]]); p.set_alpha(.7)
    ax.set_xticklabels([short(l) for l in LABELS],rotation=45,ha='right'); ax.set_title(tt)
fig.tight_layout(); fig2b64(fig,'len_box')
lenm=st.groupby('model')[['words','sents','words_per_sent']].agg(['mean','median']).reindex(LABELS)
R['len_table']=lenm.round(1)
LENF=['words','chars','sents','words_per_sent','avg_word_len']
Xl=np.column_stack([np.log1p(st[c]) for c in LENF])
def cv_sk(model_fn,X,yy=y):
    pred=np.zeros(len(yy),int)
    for a,b in FOLDS:
        m=model_fn().fit(X[a],yy[a]); pred[b]=m.predict(X[b])
    return pred
pl=cv_sk(lambda:make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)),Xl)
R['A1_len_only']=mdl_metrics(pl)
log('len-only',R['A1_len_only'])
# ---------------- A2 ----------------
log('A2')
MK=['em','en','dbl_hyphen','curly_apos_frac','curly_dq_frac','semicolon','colon','comma','paren','excl','quest','ellipsis','digits','latex','first_I','you','we','contraction','newline','markdown','avg_word_len','ttr','words_per_sent','words','cap_frac','hyphen']
mm=st.groupby('model')[MK].mean().reindex(LABELS)
fm=st.groupby('fam')[MK].mean().reindex(FAMS)
R['marker_means']=mm; R['marker_fam']=fm
z=(mm-mm.mean())/mm.std().replace(0,1); z=z.fillna(0)
fig,ax=plt.subplots(figsize=(13,7.5))
im=ax.imshow(z.values,cmap='RdBu_r',vmin=-3,vmax=3,aspect='auto')
ax.set_xticks(range(len(MK))); ax.set_xticklabels(MK,rotation=60,ha='right')
ax.set_yticks(range(18)); ax.set_yticklabels(LABELS)
for i in range(18):
    for j in range(len(MK)): ax.text(j,i,f"{mm.values[i,j]:.2f}" if abs(mm.values[i,j])<100 else f"{mm.values[i,j]:.0f}",ha='center',va='center',fontsize=5.5,color='k')
fig.colorbar(im,ax=ax,label='z-score across 18 labels'); ax.set_title('Style markers per label (cell text = raw mean; colour = z-score)')
fig.tight_layout(); fig2b64(fig,'marker_heat')
# openers & closers
def opener(t,n=2): return ' '.join(re.findall(r"[A-Za-z’']+",t)[:n]).lower()
def closer(t): return ' '.join(re.findall(r"[A-Za-z’']+",t)[-3:]).lower()
op={};cl={}
for f in FAMS:
    sub=tr[tr.fam==f]
    op[f]=Counter(sub.text.map(lambda t:opener(t,1))).most_common(10)
    cl[f]=Counter(sub.text.map(closer)).most_common(6)
R['openers']=op; R['closers']=cl
# opener first sentence start per label top1
R['top_opener_label']={l:Counter(tr[tr.model==l].text.map(lambda t:opener(t,2))).most_common(3) for l in LABELS}
# ---------------- A3 log-odds ----------------
log('A3')
TOK=re.compile(r"[A-Za-z]+(?:[’'][a-z]+)?|\d+|[—–“”‘’\"';:()!?$%-]")
def toks(t): return [w.lower() for w in TOK.findall(t)]
tt=[toks(t) for t in tr.text]
def bigr(x): return [a+' '+b for a,b in zip(x,x[1:])]
uni=[Counter(x) for x in tt]; bi=[Counter(bigr(x)) for x in tt]
def agg(cs,mask):
    c=Counter()
    for i in np.where(mask)[0]: c.update(cs[i])
    return c
bg_u=agg(uni,np.ones(len(tr),bool)); bg_b=agg(bi,np.ones(len(tr),bool))
def logodds(c1,c2,bg,a0=500.0,minc=8,top=12):
    tot=sum(bg.values()); n1=sum(c1.values()); n2=sum(c2.values()); res=[]
    for w,b in bg.items():
        if c1.get(w,0)+c2.get(w,0)<minc: continue
        a=a0*b/tot; y1=c1.get(w,0); y2=c2.get(w,0)
        d=np.log((y1+a)/(n1+a0-y1-a))-np.log((y2+a)/(n2+a0-y2-a))
        v=1/(y1+a)+1/(y2+a); res.append((w,d/np.sqrt(v)))
    res.sort(key=lambda x:x[1]); return res[::-1][:top],res[:top][::-1]
masks={l:(tr.model==l).values for l in LABELS}
cu={l:agg(uni,masks[l]) for l in LABELS}; cb={l:agg(bi,masks[l]) for l in LABELS}
def comb(ls,cs):
    c=Counter()
    for l in ls: c.update(cs[l])
    return c
PAIRS=[('gpt-5.6-luna','gpt-5.6-sol'),('gpt-5.6-luna','gpt-5.6-terra'),('gpt-5.6-sol','gpt-5.6-terra'),('gemini-3.6-flash','gemini-3.7-flash'),('gemini-3.7-flash','gemini-3.8-flash'),('gemini-3.6-flash','gemini-3.8-flash'),('glm-5.3','glm-5.3-flash'),('claude-opus-4-6','claude-opus-4-8')]
lo={}
for a,b in PAIRS:
    wu=logodds(cu[a],cu[b],bg_u); wb=logodds(cb[a],cb[b],bg_b)
    lo[f'{a} vs {b}']=dict(a=[w for w,_ in wu[0][:10]],b=[w for w,_ in wu[1][:10]],a_bi=[w for w,_ in wb[0][:8]],b_bi=[w for w,_ in wb[1][:8]],maxz=float(max(abs(wu[0][0][1]),abs(wu[1][0][1]))))
glm=[l for l in LABELS if l.startswith('glm')]; cla=[l for l in LABELS if l.startswith('claude')]
wu=logodds(comb(glm,cu),comb(cla,cu),bg_u); wb=logodds(comb(glm,cb),comb(cla,cb),bg_b)
lo['GLM (both) vs Claude (all 5)']=dict(a=[w for w,_ in wu[0][:10]],b=[w for w,_ in wu[1][:10]],a_bi=[w for w,_ in wb[0][:8]],b_bi=[w for w,_ in wb[1][:8]],maxz=float(max(abs(wu[0][0][1]),abs(wu[1][0][1]))))
R['pair_logodds']=lo
lab_lo={}
for l in LABELS:
    rest_u=Counter(); 
    for k in LABELS:
        if k!=l: rest_u.update(cu[k])
    w=logodds(cu[l],rest_u,bg_u,top=10); lab_lo[l]=[x for x,_ in w[0]]
R['label_words']=lab_lo
# ---------------- A4 same-prompt similarity ----------------
log('A4')
tv=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2); Xw_all=tv.fit_transform(tr.text)
rows=[]
simsum=np.zeros((18,18)); simn=np.zeros((18,18))
idx=tr.groupby('prompt_id').indices
firstw=tr.text.map(lambda t:opener(t,1)).values
for pid,ii in idx.items():
    S=(Xw_all[ii]@Xw_all[ii].T).toarray()
    for a in range(len(ii)):
        for b in range(a+1,len(ii)):
            la,lb=tr.model.iat[ii[a]],tr.model.iat[ii[b]]
            if la==lb: continue
            ia,ib=LABELS.index(la),LABELS.index(lb)
            simsum[ia,ib]+=S[a,b]; simsum[ib,ia]+=S[a,b]; simn[ia,ib]+=1; simn[ib,ia]+=1
            rows.append((FAM[la]==FAM[lb],S[a,b],firstw[ii[a]]==firstw[ii[b]]))
sd=pd.DataFrame(rows,columns=['sib','cos','same_first_word'])
R['A4']=sd.groupby('sib').agg(mean_cos=('cos','mean'),same_first_word=('same_first_word','mean'),n=('cos','size')).rename(index={True:'same lab (siblings)',False:'cross lab'}).round(4)
M=simsum/np.maximum(simn,1); np.fill_diagonal(M,np.nan)
R['A4_pair_cos']=pd.DataFrame(M,index=LABELS,columns=LABELS)
fig,ax=plt.subplots(figsize=(8.5,7.2)); im=ax.imshow(M,cmap='viridis')
ax.set_xticks(range(18)); ax.set_xticklabels([short(l) for l in LABELS],rotation=60,ha='right'); ax.set_yticks(range(18)); ax.set_yticklabels([short(l) for l in LABELS])
fig.colorbar(im,ax=ax,label='mean TF-IDF cosine (same prompt)'); ax.set_title('Same-prompt answer similarity between labels'); fig.tight_layout(); fig2b64(fig,'sibling_cos')
# top-5 most similar pairs & stats within-family
pairs=[(M[i,j],LABELS[i],LABELS[j]) for i in range(18) for j in range(i+1,18)]
pairs.sort(reverse=True); R['A4_top_pairs']=[(round(a,3),b,c) for a,b,c in pairs[:8]]
# ---------------- A5 baselines ----------------
log('A5 baselines')
texts=tr.text.values
def fit_pred_scores(vec_fn,clf_fn,tr_idx,te_idx,Xfull=None):
    pass
def run_fold(kind,a,b):
    if kind=='word':
        v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2,lowercase=True,token_pattern=r"(?u)\b\w+\b|[—–“”‘’]")
        Xa=v.fit_transform(texts[a]); Xb=v.transform(texts[b])
        m=LogisticRegression(C=20,max_iter=300).fit(Xa,y[a]); s=m.decision_function(Xb)
    elif kind=='char':
        v=TfidfVectorizer(analyzer='char',ngram_range=(1,5),sublinear_tf=True,min_df=3,lowercase=False,max_features=400000)
        Xa=v.fit_transform(texts[a]); Xb=v.transform(texts[b])
        m=LinearSVC(C=0.3).fit(Xa,y[a]); s=m.decision_function(Xb)
    elif kind=='style':
        import lightgbm as lgb
        F=style_feats; m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=10,subsample=.8,subsample_freq=1,colsample_bytree=.7,verbose=-1,n_jobs=2)
        m.fit(F[a],y[a]); s=np.log(m.predict_proba(F[b])+1e-6)
    return b,s
SF=[c for c in st.columns if c not in('model','fam','prompt_id')]
style_feats=st[SF].fillna(-1).values
def oof(kind):
    out=np.zeros((len(tr),18))
    res=Parallel(n_jobs=5)(delayed(run_fold)(kind,a,b) for a,b in FOLDS)
    for b,s in res: out[b]=s
    return out
S_w=cached('oof_word',lambda:oof('word')); log('word done')
S_c=cached('oof_char',lambda:oof('char')); log('char done')
S_s=cached('oof_style',lambda:oof('style')); log('style done')
def zs(S): return (S-S.mean(1,keepdims=True))/S.std(1,keepdims=True)
Zs=np.hstack([zs(S_w),zs(S_c),zs(S_s)])
# stack: second-level LR via CV with different group split
fold2=list(StratifiedGroupKFold(5,shuffle=True,random_state=1).split(tr,y,groups))
S_st=np.zeros((len(tr),18))
for a,b in fold2:
    m=LogisticRegression(C=0.3,max_iter=2000).fit(Zs[a],y[a]); S_st[b]=m.decision_function(Zs[b])
Zbc=np.hstack([zs(S_c),zs(S_s)]); S_bc=np.zeros((len(tr),18))
for a,b in fold2:
    m=LogisticRegression(C=0.3,max_iter=2000).fit(Zbc[a],y[a]); S_bc[b]=m.decision_function(Zbc[b])
def within_fam(S):
    # restrict argmax to true family's labels -> within-family accuracy given true family
    pred=np.zeros(len(S),int)
    for i in range(len(S)):
        ids=[LABELS.index(l) for l in LABELS if FAM[l]==FAM[LABELS[y[i]]]]
        pred[i]=ids[int(np.argmax(S[i,ids]))]
    multi=np.array([sum(FAM[l]==FAM[LABELS[t]] for l in LABELS)>1 for t in y])
    return float((pred==y)[multi].mean())
models={'(a) word 1-2gram TF-IDF + LR':S_w,'(b) char 1-5gram TF-IDF + LinearSVC':S_c,'(c) style markers + LightGBM':S_s,'(d) stack of a+b+c':S_st,'(b)+(c) stack':S_bc}
tab={}
for k,S in models.items():
    r=mdl_metrics(S.argmax(1)); r['within_family_given_true_family']=within_fam(S); tab[k]=r
tab['length features only (LR)']={**R['A1_len_only'],'within_family_given_true_family':np.nan}
R['A5']=pd.DataFrame(tab).T
best=max(models,key=lambda k:tab[k]['bal_acc']); R['A5_best']=best
log(R['A5'])
Sb=models[best]; pb=Sb.argmax(1); cm=confusion_matrix(y,pb,labels=range(18),normalize='true')
fig,ax=plt.subplots(figsize=(9.5,8)); im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=1)
ax.set_xticks(range(18)); ax.set_xticklabels([short(l) for l in LABELS],rotation=60,ha='right'); ax.set_yticks(range(18)); ax.set_yticklabels([short(l) for l in LABELS])
for i in range(18):
    for j in range(18):
        if cm[i,j]>=0.04: ax.text(j,i,f"{cm[i,j]*100:.0f}",ha='center',va='center',fontsize=6,color='w' if cm[i,j]>.5 else 'k')
ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(f'Row-normalised confusion (%), best = {best}\nGroupKFold-by-prompt out-of-fold')
fig.colorbar(im,ax=ax,fraction=.04); fig.tight_layout(); fig2b64(fig,'confusion')
errs=Counter(); 
for t,p in zip(y,pb):
    if t!=p: errs[(LABELS[t],LABELS[p])]+=1
tot_err=sum(errs.values())
R['A5_top_errors']=[(a,b,c,round(c/tot_err*100,1)) for (a,b),c in errs.most_common(12)]
inlab=sum(c for (a,b),c in errs.items() if FAM[a]==FAM[b]); R['A5_inlab_err_share']=inlab/tot_err
rec=pd.Series(np.diag(cm),index=LABELS); R['A5_recall']=rec.round(3)
fr={f:float(np.mean([rec[l] for l in LABELS if FAM[l]==f])) for f in FAMS}; R['A5_fam_recall']=fr
fig,ax=plt.subplots(figsize=(10,3.6)); ax.bar(range(18),rec.values,color=[FC[FAM[l]] for l in LABELS]); ax.axhline(1/18,ls='--',c='k',lw=.8)
ax.set_xticks(range(18)); ax.set_xticklabels([short(l) for l in LABELS],rotation=45,ha='right'); ax.set_ylabel('recall'); ax.set_title('Per-label recall of best baseline (dashed = chance 5.6%)'); fig.tight_layout(); fig2b64(fig,'recall')
# length bucket
wb=pd.cut(st.words,[0,60,100,160,1000],labels=['<60','60-100','100-160','>160'])
R['A5_by_len']={str(k):float(balanced_accuracy_score(y[wb==k],pb[wb==k])) for k in wb.cat.categories}
R['A5_by_len_n']={str(k):int((wb==k).sum()) for k in wb.cat.categories}
# pairwise (sibling) accuracy using stacked scores restricted to the two labels
pp=[]
for a_,b_ in PAIRS+[('claude-opus-4-8','claude-sonnet-5'),('claude-fable-5','claude-opus-5'),('glm-5.3','claude-fable-5')]:
    ia,ib=LABELS.index(a_),LABELS.index(b_); m_=(y==ia)|(y==ib)
    p_=np.where(S_bc[m_][:,ia]>S_bc[m_][:,ib],ia,ib); pp.append((a_,b_,float((p_==y[m_]).mean()),int(m_.sum())))
R['A5_pairs']=pp
# null for log-odds max z: shuffle luna/sol labels
rng=np.random.RandomState(0); ids=np.where(masks['gpt-5.6-luna']|masks['gpt-5.6-sol'])[0]; nulls=[]
for _ in range(5):
    perm=rng.permutation(ids); h=len(ids)//2
    c1=agg(uni,np.isin(np.arange(len(tr)),perm[:h])); c2=agg(uni,np.isin(np.arange(len(tr)),perm[h:]))
    r_=logodds(c1,c2,bg_u,top=1); nulls.append(max(abs(r_[0][0][1]),abs(r_[1][0][1])))
R['logodds_null_maxz']=float(np.mean(nulls))
pickle.dump(dict(R=R,FIGS=FIGS),open(CACHE+'partA.pkl','wb')); log('A done')
if 'A' in sys.argv[1:] and 'B' not in sys.argv[1:]: sys.exit()
exec(open(OUT+'eda_b.py').read())
