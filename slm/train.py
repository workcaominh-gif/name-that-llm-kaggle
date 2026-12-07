import os, time, json, subprocess, sys, glob
subprocess.run([sys.executable,"-m","pip","install","-q","peft"],check=False)
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
BASE=os.environ.get("BASE","HuggingFaceTB/SmolLM2-135M")
PER=int(os.environ.get("PER","5700")); BS=16; LR=2e-4; MAXLEN=320
PRE="Write a short paragraph.\n\n"
dev="cuda"
root=os.path.dirname(glob.glob("/kaggle/input/**/pool.parquet",recursive=True)[0])
pool=pd.read_parquet(root+"/pool.parquet"); ev=pd.read_csv(root+"/train_eval.csv")
labels=sorted(pool.model.unique()); print(labels, flush=True)
tok=AutoTokenizer.from_pretrained(BASE); tok.pad_token=tok.pad_token or tok.eos_token
pre_ids=tok(PRE)["input_ids"]
def enc(texts):
    out=[]
    for t in texts:
        ids=tok(t)["input_ids"][:MAXLEN-len(pre_ids)-1]+[tok.eos_token_id]
        out.append((pre_ids+ids, len(pre_ids)))
    return out
def collate(items):
    L=max(len(i) for i,_ in items)
    x=torch.full((len(items),L),tok.pad_token_id); m=torch.zeros(len(items),L,dtype=torch.long); lm=torch.zeros(len(items),L)
    for j,(i,p) in enumerate(items):
        x[j,:len(i)]=torch.tensor(i); m[j,:len(i)]=1; lm[j,p:len(i)]=1
    return x.to(dev),m.to(dev),lm.to(dev)
def nll(model,x,m,lm):
    with torch.autocast("cuda",dtype=torch.float16):
        lg=model(input_ids=x,attention_mask=m).logits
    lg=lg[:,:-1].float(); y=x[:,1:]; w=lm[:,1:]
    l=F.cross_entropy(lg.reshape(-1,lg.size(-1)),y.reshape(-1),reduction="none").view(y.shape)*w
    return l.sum(1), w.sum(1)
@torch.no_grad()
def score(model,items):
    order=np.argsort([len(i) for i,_ in items]); S=np.zeros(len(items)); N=np.zeros(len(items))
    model.eval()
    for b in range(0,len(items),64):
        idx=order[b:b+64]; s,n=nll(model,*collate([items[i] for i in idx]))
        S[idx]=s.cpu().numpy(); N[idx]=n.cpu().numpy()
    return S,N
evit=enc(ev.text.tolist())
def load(): return AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.float32).to(dev)
base=load()
bS,bN=score(base,evit); print("base scored",flush=True)
feats={"base_S":bS,"N":bN}; log={}
os.makedirs("/kaggle/working/adapters",exist_ok=True)
for lab in labels:
    t0=time.time()
    g=pool[pool.model==lab]; tr=g[g.split=="train"].head(PER); va=g[g.split=="val"]
    trit=enc(tr.text.tolist()); vait=enc(va.text.tolist())
    model=get_peft_model(load(),LoraConfig(r=64,lora_alpha=128,lora_dropout=0.0,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"))
    ps=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(ps,lr=LR,weight_decay=0.0); sc=torch.cuda.amp.GradScaler()
    rng=np.random.RandomState(0); perm=rng.permutation(len(trit))
    # bucket by length within chunks for speed
    batches=[]
    for c in range(0,len(perm),BS*50):
        ch=sorted(perm[c:c+BS*50],key=lambda i:len(trit[i][0]))
        batches+= [ch[k:k+BS] for k in range(0,len(ch),BS)]
    rng.shuffle(batches); T=len(batches)
    model.train()
    for st,bi in enumerate(batches):
        for gp in opt.param_groups: gp["lr"]=LR*min(1,(st+1)/20)*0.5*(1+np.cos(np.pi*st/T))
        s,n=nll(model,*collate([trit[i] for i in bi])); loss=s.sum()/n.sum()
        opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps,1.0); sc.step(opt); sc.update()
        if st%100==0: print(lab,st,T,round(loss.item(),3),flush=True)
    vs,vn=score(model,vait); es,en=score(model,evit)
    with model.disable_adapter(): vb,_=score(model,vait)
    feats[lab]=es
    log[lab]={"train_n":len(trit),"sec":round(time.time()-t0),"val_nll_tok":float(vs.sum()/vn.sum()),"val_base_nll_tok":float(vb.sum()/vn.sum())}
    print(lab,log[lab],flush=True)
    model.save_pretrained(f"/kaggle/working/adapters/{lab}")
    np.savez("/kaggle/working/features.npz",labels=np.array(labels),**feats); json.dump(log,open("/kaggle/working/train_log.json","w"),indent=1)
    del model,opt; torch.cuda.empty_cache()
print("DONE",flush=True)
