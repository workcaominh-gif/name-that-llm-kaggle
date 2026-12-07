import re, numpy as np, pandas as pd
CONTR=re.compile(r"[A-Za-z][’'](?:t|s|re|ve|ll|d|m)\b")
WORD=re.compile(r"[A-Za-z0-9’']+")
SENT=re.compile(r"(?<=[.!?])[\"”’')\]]*\s+(?=[A-Z0-9\"“‘(])")
def style_row(t):
    nw=max(len(t.split()),1)
    words=WORD.findall(t); lw=[w.lower() for w in words]
    sents=[s for s in SENT.split(t.strip()) if s]; ns=max(len(sents),1)
    ca=t.count('’'); sa=len(re.findall(r"[A-Za-z]'[A-Za-z]",t))
    cq=t.count('“')+t.count('”'); sq=t.count('"')
    contr=len(CONTR.findall(t))
    d=dict(words=nw,chars=len(t),sents=ns,words_per_sent=nw/ns,avg_word_len=np.mean([len(w) for w in words]) if words else 0,
      ttr=len(set(lw))/max(len(lw),1),
      em=t.count('—')/nw*100,en=t.count('–')/nw*100,dbl_hyphen=len(re.findall(r"\s--\s|\w--\w",t))/nw*100,hyphen=len(re.findall(r"\w-\w",t))/nw*100,
      curly_apos=ca/nw*100,straight_apos=sa/nw*100,curly_dq=cq/nw*100,straight_dq=sq/nw*100,
      curly_apos_frac=(ca/(ca+sa)) if ca+sa else np.nan,curly_dq_frac=(cq/(cq+sq)) if cq+sq else np.nan,
      semicolon=t.count(';')/nw*100,colon=t.count(':')/nw*100,comma=t.count(',')/nw*100,paren=t.count('(')/nw*100,
      excl=t.count('!')/nw*100,quest=t.count('?')/nw*100,ellipsis=(t.count('…')+t.count('...'))/nw*100,
      digits=sum(c.isdigit() for c in t)/max(len(t),1)*100,latex=(t.count('$')+t.count('\\'))/nw*100,
      markdown=float(bool(re.search(r"\*\*|^\s*([-*#]|\d+\.)\s",t,re.M))),newline=float('\n' in t),
      first_I=len(re.findall(r"\bI\b",t))/nw*100,you=len(re.findall(r"\b[Yy]ou(?:r|rs|rself)?\b",t))/nw*100,
      we=len(re.findall(r"\b[Ww]e\b",t))/nw*100,contraction=contr/nw*100,
      has_em=float('—' in t),has_curly=float(ca+cq>0),cap_frac=sum(c.isupper() for c in t)/max(len(t),1)*100)
    return d
def style_df(texts): return pd.DataFrame([style_row(t) for t in texts])
FAST=['words','em','curly_apos','markdown','newline']
def fast_row(t):
    nw=len(t.split()); return (nw,float('—' in t),float(('’' in t) or ('“' in t) or ('”' in t)),float(bool(re.search(r"\*\*|^\s*([-*#]|\d+\.)\s",t,re.M))),float('\n' in t))
