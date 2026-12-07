# ---------------- Part B (exec'd from eda.py; shares namespace) ----------------
log('B6/B7')
from pandas.util import hash_array
def nrm(s): return s.str.lower().str.replace(r'[^a-z0-9]+','',regex=True)
def hsh(texts): return hash_array(nrm(pd.Series(texts)).values.astype(object))
tr_h=hsh(tr.text.values); tr_hs=set(tr_h.tolist()); tr_hmap=dict(zip(tr_h.tolist(),tr.model.values))
off_fast=st.assign(model=tr.model.values)
OFF=dict(em=off_fast.groupby('model').has_em.mean().reindex(LABELS),curly=off_fast.groupby('model').has_curly.mean().reindex(LABELS),
         md=off_fast.groupby('model').markdown.mean().reindex(LABELS),nl=off_fast.groupby('model').newline.mean().reindex(LABELS),
         words=off_fast.groupby('model').words.median().reindex(LABELS))
def pool_stats(name):
    d=load_pool(name); n=len(d)
    hh=hsh(d.text.values); d['_h']=hh
    cnts=d.model.value_counts().reindex(LABELS).fillna(0).astype(int)
    exact_within=1-len(np.unique(hh))/n
    in_tr=np.array([h in tr_hs for h in hh.tolist()]); in_tr_same=np.array([ (h in tr_hs) and tr_hmap[h]==m for h,m in zip(hh.tolist(),d.model.values)])
    sm=d.sample(frac=1,random_state=0).groupby('model').head(1000).reset_index(drop=True)
    F=pd.DataFrame([fast_row(t) for t in sm.text],columns=FAST); F['model']=sm.model.values
    g=F.groupby('model'); rates=dict(em=g.em.mean(),curly=g.curly_apos.mean(),md=g.markdown.mean(),nl=g.newline.mean(),words=g.words.median())
    # near-dup NN vs train on random 1500 rows
    ss=d.sample(min(n,1500),random_state=1)
    Xs=tv.transform(ss.text.values); S=(Xs@Xw_all.T).tocsr()
    mx=np.asarray(S.max(axis=1).todense()).ravel(); am=np.asarray(S.argmax(axis=1)).ravel()
    same=(tr.model.values[am]==ss.model.values)
    extra={}
    for c in ['flag_near_train_prompt','flag_train_prompt_regen','keep_clean','flag_kb_proxy','flag_gemini37_routing_risk']:
        if c in d: extra[c]=float(d[c].astype(float).mean())
    npr=None
    for c in ['prompt_id','prompt_group','prompt_key','grp','prompt_canon']:
        if c in d: npr=int(d[c].nunique()); break
    out=dict(name=name,rows=n,labels=int((cnts>0).sum()),counts=cnts,exact_dup_within=exact_within,in_train=float(in_tr.mean()),in_train_n=int(in_tr.sum()),in_train_same_label=int(in_tr_same.sum()),
        nn_ge90=float((mx>=.9).mean()),nn_ge70=float((mx>=.7).mean()),nn_ge50=float((mx>=.5).mean()),nn_ge70_samelabel=float(((mx>=.7)&same).sum()/max((mx>=.7).sum(),1)),nn_med=float(np.median(mx)),
        rates=rates,hashes=np.unique(hh),extra=extra,n_prompts=npr,
        words_med=float(d.text.str.split().str.len().median()),
        wp=(d.text.str.split().str.len().quantile([.1,.9]).values),
        em=float(d.text.str.contains('—').mean()),curly=float(d.text.str.contains('[’“”]').mean()),md=float(d.text.str.contains(r'\*\*|^\s*(?:[-*#]|\d+\.)\s',regex=True,flags=re.M).mean()),nl=float(d.text.str.contains('\n').mean()))
    if name=='open-pool v17':
        # keep cleaned sample for B8
        keep=d.copy(); keep['nw']=keep.text.str.split().str.len()
        c=(keep.nw.between(40,250))&(~keep.text.str.contains('\n'))
        for f in ['flag_near_train_prompt','flag_train_prompt_regen']: c&=~keep[f].astype(bool)
        c&=keep.max_sim_train_prompt.fillna(0)<0.3
        out['b8_pool']=keep[c].sample(frac=1,random_state=0).groupby('model').head(400)[['text','model']].reset_index(drop=True)
    log('  pool',name,n)
    return out
PS={}
for nme in POOLS:
    PS[nme]=cached('pool_'+re.sub(r'\W+','_',nme),lambda nme=nme:pool_stats(nme))
R['pools']=PS
# tables
rows=[]
allh=[PS[n]['hashes'] for n in PS if n!='open-pool gem37_unverified']
for n,p in PS.items():
    rows.append(dict(pool=n,rows=p['rows'],labels=p['labels'],words_med=p['words_med'],em_pct=p['em']*100,curly_pct=p['curly']*100,md_pct=p['md']*100,multiline_pct=p['nl']*100,
      dup_within_pct=p['exact_dup_within']*100,exact_in_train=p['in_train_n'],near_ge90_pct=p['nn_ge90']*100,near_ge70_pct=p['nn_ge70']*100,near_ge50_pct=p['nn_ge50']*100))
PT=pd.DataFrame(rows).set_index('pool'); R['B_table']=PT
offrow=dict(rows=len(tr),labels=18,words_med=float(st.words.median()),em_pct=st.has_em.mean()*100,curly_pct=st.has_curly.mean()*100,md_pct=st.markdown.mean()*100,multiline_pct=st.newline.mean()*100)
R['B_off']=offrow
# coverage heat
CM=pd.DataFrame({n:p['counts'] for n,p in PS.items()}).T[LABELS]
fig,ax=plt.subplots(figsize=(11,9)); im=ax.imshow(np.log10(CM.values+1),cmap='YlGnBu',aspect='auto')
ax.set_xticks(range(18)); ax.set_xticklabels([short(l) for l in LABELS],rotation=60,ha='right'); ax.set_yticks(range(len(CM))); ax.set_yticklabels(CM.index)
for i in range(len(CM)):
    for j in range(18):
        v=CM.values[i,j]; ax.text(j,i,'.' if v==0 else (f"{v/1000:.1f}k" if v>=1000 else str(v)),ha='center',va='center',fontsize=5.5)
fig.colorbar(im,ax=ax,label='log10(rows+1)'); ax.set_title('Rows per label per pool'); fig.tight_layout(); fig2b64(fig,'pool_cov')
R['pool_cov_total']=CM.sum()
# domain shift heatmaps (pool - official)
def shift(key,scale=100,rel=False):
    M=np.full((len(PS),18),np.nan)
    for i,(n,p) in enumerate(PS.items()):
        r=p['rates'][key]
        for j,l in enumerate(LABELS):
            if l in r.index and not np.isnan(r[l]):
                M[i,j]=(r[l]-OFF[key][l])/OFF[key][l]*100 if rel else (r[l]-OFF[key][l])*scale
    return M
SH={}
for key,ttl,kw in [('em','Em-dash row-share: pool minus official (percentage points)',{}),('curly','Curly apostrophe row-share: pool minus official (pp)',{}),('words','Median words: pool vs official (% diff)',dict(rel=True))]:
    M=shift(key,**kw); SH[key]=M
    fig,ax=plt.subplots(figsize=(11,8.5)); lim=60 if key!='words' else 40
    im=ax.imshow(M,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(18)); ax.set_xticklabels([short(l) for l in LABELS],rotation=60,ha='right'); ax.set_yticks(range(len(PS))); ax.set_yticklabels(list(PS))
    for i in range(M.shape[0]):
        for j in range(18):
            if not np.isnan(M[i,j]): ax.text(j,i,f"{M[i,j]:.0f}",ha='center',va='center',fontsize=5.5)
    fig.colorbar(im,ax=ax); ax.set_title(ttl); fig.tight_layout(); fig2b64(fig,'shift_'+key)
# summary of domain shift: mean abs diff per pool
ds=pd.DataFrame({k:np.nanmean(np.abs(M),axis=1) for k,M in SH.items()},index=list(PS)); ds.columns=['|em-dash| pp','|curly| pp','|median words| %']
mdrate=pd.Series({n:np.nanmean(np.abs(p['rates']['md'].values-0)) *100 for n,p in PS.items()}); ds['markdown % (official 0)']=mdrate
R['B_shift']=ds
# overlap with open pool
base=PS['open-pool v17']['hashes']
R['B_overlap']={n:float(np.isin(p['hashes'],base).mean()) for n,p in PS.items() if n!='open-pool v17'}
allcat=np.concatenate(allh); R['B_total_rows']=int(sum(len(h) for h in allh)); R['B_union_unique']=int(len(np.unique(allcat))); R['B_sum_rows']=int(sum(PS[n]['rows'] for n in PS if n!='open-pool gem37_unverified'))
R['B_union_in_train']=int(np.isin(np.unique(allcat),np.array(sorted(tr_hs),dtype=np.uint64)).sum())
# same-label per-label gap on open pool: how label rates differ
# ---------------- B8 ----------------
log('B8')
pool8=PS['open-pool v17']['b8_pool']; R['B8_pool_rows']=len(pool8)
ptexts=pool8.text.values; py=pool8.model.map({l:i for i,l in enumerate(LABELS)}).values
def b8_fold(variant,a,b):
    v=TfidfVectorizer(analyzer='char',ngram_range=(1,5),sublinear_tf=True,min_df=3,lowercase=False,max_features=400000)
    if variant=='official':
        Xtxt=texts[a]; yy=y[a]; w=None
    else:
        Xtxt=np.concatenate([texts[a],ptexts]); yy=np.concatenate([y[a],py]); w=np.concatenate([np.full(len(a),5.0 if variant=='both_w5' else 1.0),np.ones(len(ptexts))])
    Xa=v.fit_transform(Xtxt); Xb=v.transform(texts[b])
    m=LinearSVC(C=0.3).fit(Xa,yy,sample_weight=w); return b,m.decision_function(Xb)
B8={}
for var in ['official','both','both_w5']:
    def run(var=var):
        out=np.zeros((len(tr),18))
        for b,s in Parallel(n_jobs=5)(delayed(b8_fold)(var,a,b) for a,b in FOLDS): out[b]=s
        return out
    S=cached('b8_'+var,run); B8[var]=dict(**mdl_metrics(S.argmax(1)))
    log('  b8',var,B8[var]['bal_acc'])
def pool_only():
    v=TfidfVectorizer(analyzer='char',ngram_range=(1,5),sublinear_tf=True,min_df=3,lowercase=False,max_features=400000)
    Xa=v.fit_transform(ptexts); m=LinearSVC(C=0.3).fit(Xa,py); return m.decision_function(v.transform(texts))
Sp=cached('b8_poolonly',pool_only); B8['pool_only']=mdl_metrics(Sp.argmax(1))
R['B8']=pd.DataFrame(B8).T
cmp=pd.DataFrame({'official-only':np.diag(confusion_matrix(y,S_c.argmax(1),normalize='true')),'+pool':np.diag(confusion_matrix(y,cached('b8_both',None).argmax(1),normalize='true')),'pool-only':np.diag(confusion_matrix(y,Sp.argmax(1),normalize='true'))},index=LABELS)
R['B8_recall']=cmp
fig,ax=plt.subplots(figsize=(10,3.8)); x=np.arange(18); w=.28
for k,(c,col) in enumerate(zip(cmp.columns,['#666','#3a7bd5','#e9a100'])): ax.bar(x+(k-1)*w,cmp[c],w,label=c,color=col)
ax.set_xticks(x); ax.set_xticklabels([short(l) for l in LABELS],rotation=45,ha='right'); ax.set_ylabel('recall'); ax.legend(); ax.set_title('Per-label recall of char-ngram model: official only vs +pool vs pool only (tested on official)'); fig.tight_layout(); fig2b64(fig,'b8')
pickle.dump(dict(R=R,FIGS=FIGS),open(CACHE+'partAB.pkl','wb')); log('B done')
