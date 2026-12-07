import pandas as pd, re, numpy as np
R=__import__("os").environ.get("NTL_DIR","./work")+"/"
d=pd.read_parquet(R+"pool/crtproduction__name-that-llm-open-pool/ntl_open_pool.parquet")
tr=pd.read_csv(R+"data/train.csv")
n0=len(d)
d=d[~d.flag_kb_proxy_after_ruling & ~d.flag_near_train_prompt & ~d.flag_train_prompt_regen]
d=d[d.max_cos_train.fillna(0)<0.5]
d=d[~d.text.str.contains("\n")]
md=d.text.str.contains(r"\*\*|^\s*[-*#]|^\d+\.",regex=True)
d=d[~md]
nw=d.text.str.split().str.len(); d=d[(nw>=40)&(nw<=250)]
norm=lambda s: re.sub(r"\W+"," ",s.lower()).strip()
d=d.assign(k=d.text.map(norm)).drop_duplicates("k")
d=d[~d.k.isin(set(tr.text.map(norm)))]
print(n0,len(d))
rng=np.random.RandomState(0)
out=[]
for m,g in d.groupby("model"):
    g=g.sample(frac=1,random_state=0).head(6000)
    g=g.assign(split=np.where(np.arange(len(g))<int(0.05*len(g)),"val","train"))
    out.append(g[["text","model","split"]])
o=pd.concat(out); print(o.groupby(["model","split"]).size().unstack())
o.to_parquet("ds/pool.parquet",index=False)
tr.to_csv("ds/train_eval.csv",index=False)
import json
json.dump({"title":"ntl-slm-pool","id":"<kaggle-user>/ntl-slm-pool","licenses":[{"name":"CC-BY-SA-4.0"}],"isPrivate":True},open("ds/dataset-metadata.json","w"))
