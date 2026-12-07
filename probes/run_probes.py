import os,sys,time,json,traceback
os.environ.setdefault("HF_HOME",os.path.join(os.environ.get("NTL_DIR","./work"),"hf_cache"))
import numpy as np,pandas as pd,torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
R=__import__("os").environ.get("NTL_DIR","./work")+"/"; OUT=R+"probes/out/"
# name -> activation override (None = infer)
CANDS={
 'SamLowe/roberta-base-go_emotions':'sigmoid',
 'j-hartmann/emotion-english-distilroberta-base':'softmax',
 'cardiffnlp/twitter-roberta-base-sentiment-latest':'softmax',
 'cardiffnlp/tweet-topic-21-multi':'sigmoid',
 'cardiffnlp/twitter-roberta-base-emotion-multilabel-latest':'sigmoid',
 's-nlp/roberta-base-formality-ranker':'softmax',
 'cardiffnlp/twitter-roberta-base-irony':'softmax',
 'unitary/toxic-bert':'sigmoid',
 'Intel/polite-guard':'softmax',
 'openai-community/roberta-base-openai-detector':'softmax',
 'Hello-SimpleAI/chatgpt-detector-roberta':'softmax',
 'Minej/bert-base-personality':'sigmoid',
 'JanSt/albert-base-v2_mbti-classification':'softmax',
 'AbdulSami/bert-base-cased-cefr':'softmax',
 'nlptown/bert-base-multilingual-uncased-sentiment':'softmax',
 'dstefa/roberta-base_topic_classification_nyt_news':'softmax',
 'GroNLP/mdebertav3-subjectivity-english':'softmax',
 'cardiffnlp/twitter-roberta-base-hate-latest':'softmax',
 'textattack/roberta-base-CoLA':'softmax',
 'distilbert/distilbert-base-uncased-finetuned-sst-2-english':'softmax',
}
dev='mps' if torch.backends.mps.is_available() else 'cpu'
tr=pd.read_csv(R+"data/train.csv"); texts=tr.text.tolist()
only=sys.argv[1:]
for name,act in CANDS.items():
    if only and name not in only: continue
    fn=OUT+name.replace('/','__')+'.parquet'
    if os.path.exists(fn): continue
    t0=time.time()
    try:
        tok=AutoTokenizer.from_pretrained(name); m=AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval()
        npar=sum(p.numel() for p in m.parameters())/1e6
        if npar>520: print('SKIP big',name,npar,flush=True); continue
        ml=min(getattr(tok,'model_max_length',512) or 512,512)
        if ml>1e5: ml=512
        order=np.argsort([len(t) for t in texts]); res=[None]*len(texts); bs=16
        with torch.no_grad():
            for i in range(0,len(texts),bs):
                idx=order[i:i+bs]
                enc=tok([texts[j] for j in idx],truncation=True,max_length=ml,padding=True,return_tensors='pt').to(dev)
                lg=m(**enc).logits.float().cpu()
                p=torch.sigmoid(lg) if act=='sigmoid' else torch.softmax(lg,-1)
                for k,j in enumerate(idx): res[j]=p[k].numpy()
        P=np.vstack(res)
        id2=m.config.id2label; cols=[str(id2.get(i,i)) for i in range(P.shape[1])]
        df=pd.DataFrame(P,columns=cols); df.insert(0,'id',tr.id.values); df.to_parquet(fn)
        print(f'OK {name} {npar:.0f}M labels={P.shape[1]} {time.time()-t0:.0f}s {cols[:8]}',flush=True)
        del m; 
        if dev=='mps': torch.mps.empty_cache()
    except Exception as e:
        print('FAIL',name,repr(e)[:200],flush=True)
