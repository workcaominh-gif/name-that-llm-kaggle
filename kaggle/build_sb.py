"""Build the Name-That-LLM local scoreboard set (SB, SB-mini). Run: .venv/bin/python build_sb.py"""
import pickle, re, hashlib, glob, numpy as np, pandas as pd
P=__import__("os").environ.get("NTL_DIR","./work")+"/"
SRC=pickle.load(open('/tmp/src_all.pkl','rb'))   # produced by dedup_scan.py
# aggregator pools that the public adapters / prefit heads were trained on (see README)
SEEN_SRC=['train','crt_open_pool','morginalium_full','dhruv_pool_v5','dhruv_matched_clean','nuri_merged_external','nuri_encoder122k']
seen=set()
for k in SEEN_SRC: seen|=set(SRC[k].h)
# prompt-group keys per candidate source
def grp(name):
    r=lambda p:pd.read_parquet(P+'pool/'+p); c=lambda p:pd.read_csv(P+'pool/'+p)
    if name=='ankit_curated': d=r('ankiteshtiwari__ntl-curated-pool-routed/curated_pool.parquet'); return d.block_key.astype(str).values
    if name=='prvsiyan_extended': d=c('prvsiyan__prvsiyans-extended-name-that-llm-dataset/passages.csv'); return d.prompt_id.astype(str).values
    if name=='darragh': d=pd.concat([pd.read_csv(f) for f in glob.glob(P+'pool/darragh1walsh__ntl-kaggle-ai-gen-run-1/*.csv')]); return d.prompt_id.astype(str).values
    if name=='elliot_orpaid_join': d=r('elliotthankinson__ntl-exact-gens-v3/or_paid_join.parquet'); return d.prompt_id.astype(str).values
    if name=='lucas_free_proxy': d=c('lucasboesen__ntl-free-proxy-generations/gen_passages.csv'); return d.prompt_id.astype(str).values
    if name=='markbarney': d=c('markbarney__ntl-matched-passages-four-models/passages.csv'); return d.prompt_id.astype(str).values
    if name=='zeming': d=c('zeminglii__ntl-own-exact-route-generations/passages.csv'); return d.prompt_canon.astype(str).values
    if name=='abdullah_fal': d=c('abdullah1afify__ntl-generations/ntl_fal_paid.csv'); return d.prompt_id.astype(str).values
    if name=='oleg_all':
        w=r('olegzholobov__name-that-llm-response-corpus/external_all_wide.parquet'); labs=[x for x in w.columns if x not in('id','prompt')]
        return w.melt(id_vars=['id'],value_vars=labs,var_name='model',value_name='text').dropna(subset=['text']).id.astype(str).values
CAND=['ankit_curated','prvsiyan_extended','darragh','elliot_orpaid_join','lucas_free_proxy','markbarney','zeming','abdullah_fal','oleg_all']
md=re.compile(r'(?:^|\n)\s*(?:[-*#]|\d+\.)\s|\*\*')
tr=pd.read_csv(P+'data/train.csv'); tr['nw']=tr.text.str.split().str.len()
labels=sorted(tr.model.unique())
bins=[0,60,100,160,251]
def cell(nw,em): return pd.cut(nw.clip(40,250),bins,labels=False,right=False).astype(int)*2+em.astype(int)
tr['cell']=cell(tr.nw,tr.text.str.contains('—'))
frames=[]
for k in CAND:
    v=SRC[k].copy(); v['grp']=k+':'+pd.Series(grp(k)).values; v['source']=k
    v=v[~v.h.isin(seen)]
    ok=(~v.text.str.contains('\n'))&(~v.text.str.contains(md))&(v.nw>=40)&(v.nw<=250)
    frames.append(v[ok])
C=pd.concat(frames).drop_duplicates('h').reset_index(drop=True)
C['em']=C.text.str.contains('—'); C['cell']=cell(C.nw,C.em)
# keep prompts with >=3 distinct labels among clean unseen rows (so twin/group heads see siblings)
ng=C.groupby('grp').model.nunique(); C['grp_n']=C.grp.map(ng)
rng=np.random.RandomState(0)
src_w={'ankit_curated':0.5}  # routed/unverified labels get lower weight
out=[]; report=[]
for lab in labels:
    t=tr[tr.model==lab]; pt=t.cell.value_counts(normalize=True)
    c=C[(C.model==lab)].copy()
    c['w']=c.cell.map(pt).fillna(0.01)/c.groupby('cell').cell.transform('size')
    c['w']*=c.source.map(src_w).fillna(1.0)*np.where(c.grp_n>=3,1.0,0.3)
    n=min(110,len(c))
    pick=c.sample(n=n,weights='w',random_state=rng) if n else c
    out.append(pick); report.append((lab,len(c),n))
SB=pd.concat(out).reset_index(drop=True)
# SB-mini: 30/label, drawn from SB, preferring rows whose prompt group has >=2 SB rows
SB['id']=['sb'+hashlib.md5((t).encode()).hexdigest()[:10] for t in SB.text]
SB=SB.rename(columns={'grp':'prompt_group'})
SB['sb_mini']=False
for lab,g in SB.groupby('model'):
    g=g.assign(gs=g.prompt_group.map(SB.prompt_group.value_counts())).sort_values('gs',ascending=False,kind='stable')
    SB.loc[g.index[:30],'sb_mini']=True
SB[['id','text','model','source','prompt_group','nw','sb_mini']].to_csv('SB.csv',index=False)
SB[SB.sb_mini][['id','text','model','source','prompt_group']].to_csv('SB_mini.csv',index=False)
rep=pd.DataFrame(report,columns=['label','candidates','selected']); rep.to_csv('sb_label_counts.csv',index=False)
print(rep.to_string()); print('SB',len(SB),'mini',SB.sb_mini.sum())
print(SB.source.value_counts().to_string())
print('em-dash SB %.3f train %.3f | median words SB %.0f train %.0f'%(SB.text.str.contains('—').mean(),tr.text.str.contains('—').mean(),SB.nw.median(),tr.nw.median()))
gs=SB.prompt_group.value_counts(); print('rows in groups >=2:', (SB.prompt_group.map(gs)>=2).mean(), 'groups',len(gs))
