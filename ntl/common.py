import pandas as pd, numpy as np, re, glob, os
ROOT=__import__("os").environ.get("NTL_DIR","./work"); P=ROOT+"/pool/"; OUT=ROOT+"/eda/"
LABELS=['gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','qwen3.8-max','glm-5.3','glm-5.3-flash','kimi-k3']
def fam(l):
    return ('openai' if l.startswith('gpt') else 'google' if l.startswith('gemini') else 'anthropic' if l.startswith('claude')
            else 'qwen' if l.startswith('qwen') else 'zhipu' if l.startswith('glm') else 'moonshot')
FAM={l:fam(l) for l in LABELS}; FAMS=['openai','google','anthropic','qwen','zhipu','moonshot']
def norm_label(s):
    s=str(s).lower().strip()
    s=s.split('/')[-1].split('@')[0]
    return s
def load_train(): return pd.read_csv(ROOT+"/data/train.csv")
# name -> (relative path, label col)
POOLS={
 'open-pool v17':('crtproduction__name-that-llm-open-pool/ntl_open_pool.parquet','model'),
 'open-pool gem37_unverified':('crtproduction__name-that-llm-open-pool/gemini37_unverified.parquet','model'),
 'seyit extra-api (claude)':('seyitkaangunes__ntl-extra-api-passages/ntl_extra_passages_claude.csv','model'),
 'prvsiyan extended':('prvsiyan__prvsiyans-extended-name-that-llm-dataset/passages.csv','model'),
 'prvsiyan extended_clean':('prvsiyan__prvsiyans-extended-name-that-llm-dataset/passages_clean.csv','model'),
 'zakir benchmarks-proxy':('zakirkhanaleemi__name-that-llm-benchmarks-proxy-generations/ntl_proxy_generations.csv','model'),
 'prvsiyan in-style v1':('prvsiyan__ntl-public-in-style-pool-v1/pool_v1.parquet','model'),
 'prvsiyan own-prompt v1':('prvsiyan__ntl-own-prompt-generations-v1/generated_v1.csv','label'),
 'oleg response-corpus':('olegzholobov__name-that-llm-response-corpus/external_short_wide.parquet','WIDE'),
 'willrice openrouter':('willrice__name-that-llm-openrouter-harvest/passages.csv','label'),
 'lucas free-proxy':('lucasboesen__ntl-free-proxy-generations/gen_passages.csv','model'),
 'zbigniew extra-gpt':('zbigniewkirchner__ntl-extra-gpt-passages/ntl_gpt_passages.csv','model'),
 'darragh kaggle-gen':('darragh1walsh__ntl-kaggle-ai-gen-run-1/ntl-kaggle-ai-gen-*.csv','model'),
 'hailey same-prompt':('haileycheng__name-that-llm-same-prompt-passages/passages.csv','label'),
 'dhruv nlm-v5':('dhruvtibarewal__nlm-matched-clean/nlm_pool_v5.parquet','model'),
 'morginalium clean-v1':('morginalium__name-that-llm-clean-pool-v1/ntl_pool_full_v1.parquet','model'),
 'dhananjay panel-gap':('dhananjayk2609__ntl-panel-gap-passages-kaggle-benchmarks/ntl_kbench_gaps.parquet','model'),
 'markbarney matched4':('markbarney__ntl-matched-passages-four-models/passages.csv','model'),
 'abdullah generations':('abdullah1afify__ntl-generations/ntl_generations.csv','label'),
 'abdullah fal_paid':('abdullah1afify__ntl-generations/ntl_fal_paid.csv','label'),
 'abdullah claude_plain':('abdullah1afify__ntl-generations/ntl_claude_plain.csv','label'),
 'dophuchung proxy':('dophuchung__ntl-proxy-generations/ntl_proxy_generations.csv','label'),
 'mathleteutd 12-model':('mathleteutd__ntl-12-model-proxy-passages/ntl12_proxy_passages.parquet','model'),
 'zeminglii own-exact':('zeminglii__ntl-own-exact-route-generations/passages.csv','model'),
 'elliott exact_pass_v3':('elliotthankinson__ntl-exact-gens-v3/exact_pass_v3.parquet','model'),
 'elliott or_paid_join':('elliotthankinson__ntl-exact-gens-v3/or_paid_join.parquet','model'),
 'michael own-extra':('michaelsemenoff__ntl-own-extra-v1/ntl_own_extra_v1.csv','model'),
 'nuridudak 130k':('nuridudak__ntl-130k-clean-passages/ntl_encoder_pool_122k.parquet','model'),
 'ankitesh curated':('ankiteshtiwari__ntl-curated-pool-routed/curated_pool.parquet','model'),
}
def load_pool(name):
    rel,lc=POOLS[name]; fs=sorted(glob.glob(P+rel))
    dfs=[pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f) for f in fs]
    d=pd.concat(dfs,ignore_index=True)
    if lc=='WIDE':
        cols=[c for c in d.columns if norm_label(c) in LABELS]
        d=d.melt(id_vars=['id'],value_vars=cols,var_name='model',value_name='text').dropna(subset=['text'])
        lc='model'
    d=d.rename(columns={lc:'model'}) if lc!='model' else d
    d['model']=d['model'].map(norm_label)
    keep=[c for c in d.columns if c in('text','model','prompt_id','prompt_group','prompt_key','grp','prompt_canon','flag_near_train_prompt','flag_train_prompt_regen','max_sim_train_prompt','max_cos_train','keep_clean','flag_kb_proxy','flag_gemini37_routing_risk')]
    d=d[keep].copy(); d['text']=d['text'].fillna('').astype(object).map(str)
    n0=len(d); d=d[d.model.isin(LABELS)].reset_index(drop=True)
    d.attrs['dropped']=n0-len(d); d.attrs['n_raw']=n0
    return d
