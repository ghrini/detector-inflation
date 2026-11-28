"""Second reimplementation, written from the text of the paper without access to the other code (own folds and
bootstrap). Threshold-based results agree with the paper up to fold noise."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(v,'2')
import json, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import os.path as P
B=P.dirname(P.dirname(P.dirname(P.abspath(__file__))))
DET=['mc_roberta','mc_deberta','mc_ft5','factcg','alignscore','summac_zs','qwen_judge']
MC={'mc_roberta','mc_deberta','mc_ft5'}
FIX={d:0.5 for d in DET}; FIX['summac_zs']=0.0; FIX['qwen_judge_7b']=0.5
def jl(f): return [json.loads(l) for l in open(P.join(B,'data','processed',f),encoding='utf-8')]
def relation(a,b):
    if a==b: return 'self'
    return 'family' if (a in MC and b in MC) else 'cross'
def load_scores():
    r={}
    for d in DET+['qwen_judge_7b']:
        x=pd.read_parquet(P.join(B,'results','scores',d+'.parquet')); r[d]=dict(zip(x.pair_id,x.score.astype(float)))
    return r
class Group: pass
def load(names=('FRANK-CNNDM','FRANK-XSum','SummEval','RAGTruth'),agg='min',lenient=False):
    S=jl('summaries.jsonl'); sc=load_scores(); out={}
    for n in names:
        sel=[s for s in S if {'FRANK-CNNDM':s['dataset']=='frank' and s['subset']=='cnndm','FRANK-XSum':s['dataset']=='frank' and s['subset']=='xsum','SummEval':s['dataset']=='summeval','RAGTruth':s['dataset']=='ragtruth'}[n]]
        g=Group(); g.name=n
        docs=sorted({s['doc_id'] for s in sel}); systems=sorted({s['system'] for s in sel})
        ix={(s['doc_id'],s['system']):s for s in sel}
        g.docs=docs; g.systems=systems; g.S=[[ix[(d,y)] for y in systems] for d in docs]
        g.D,g.K=len(docs),len(systems)
        lab=lambda s: (0. if any(not t for t in s['implicit_true']) else 1.) if (lenient and n=='RAGTruth') else float(s['label'])
        g.h=np.array([[lab(s) for s in r] for r in g.S])
        g.sent={d:[[np.array([sc[d][p] for p in s['pair_ids']]) for s in r] for r in g.S] for d in DET+['qwen_judge_7b']}
        f={'min':np.min,'mean':np.mean}[agg]
        g.s={d:np.array([[f(x) for x in r] for r in g.sent[d]]) for d in g.sent}
        g.slab=None if sel[0]['sent_labels'] is None else [[np.array(s['sent_labels']) for s in r] for r in g.S]
        out[n]=g
    return out
def folds(D,seed,k=5):
    r=np.random.default_rng(seed); f=np.arange(D)%k; r.shuffle(f); return f
def sel_w(s):
    m=s.max(1,keepdims=True); w=(s==m).astype(float); return w/w.sum(1,keepdims=True)
def tune_bal(s,h):
    s=s.ravel();h=h.ravel(); o=np.argsort(s,kind='stable'); s=s[o];h=h[o]
    P1=h.sum();N=len(h)-P1
    if P1==0 or N==0: return np.median(s)
    cp=np.cumsum(h); cn=np.cumsum(1-h)
    ends=np.r_[np.nonzero(np.diff(s))[0]]          # cut after each unique value
    ba=.5*((P1-cp[ends])/P1+cn[ends]/N)
    i=ends[np.argmax(ba)]
    return (s[i]+s[i+1])/2
def rate_thr(s,h):
    s=np.sort(s.ravel()); rate=h.mean(); n=len(s)
    ends=np.nonzero(np.diff(s))[0]; share=1-(ends+1)/n
    i=ends[np.argmin(np.abs(share-rate))]
    return (s[i]+s[i+1])/2
def iso(s,h): return IsotonicRegression(out_of_bounds='clip',y_min=0,y_max=1).fit(s.ravel(),h.ravel())
EST=['fixed','tuned','rate','calib','docaware']
def feats(s): return np.c_[s.ravel(),np.repeat(s.mean(1),s.shape[1])]
def platt(s,h,C=None):
    X=feats(s)
    m=LogisticRegression(C=C if C else np.inf,max_iter=5000)
    return m.fit(X,h.ravel())
def estimates(s,h,det,f,est=EST,C=None,mask=None):
    """cross-fitted estimates DxK per estimator"""
    out={e:np.zeros_like(s) for e in est}; mask=np.ones(s.shape[1],bool) if mask is None else mask
    for k in np.unique(f):
        te=f==k; tr=~te; a,b=s[tr],h[tr]
        for e in est:
            if e=='fixed': v=(s[te]>FIX[det]).astype(float)
            elif e=='tuned': v=(s[te]>tune_bal(a,b)).astype(float)
            elif e=='rate': v=(s[te]>rate_thr(a,b)).astype(float)
            elif e=='calib': v=iso(a,b).predict(s[te].ravel()).reshape(s[te].shape)
            elif e=='docaware': v=platt(a,b,C).predict_proba(feats(s[te]))[:,1].reshape(s[te].shape)
            elif e=='docaware_C1': v=platt(a,b,1.0).predict_proba(feats(s[te]))[:,1].reshape(s[te].shape)
            out[e][te]=v
    return out
def gvec(w,y): return (w*y).sum(1)-y.mean(1)
def boot_counts(D,n=1000,seed=0):
    r=np.random.default_rng(seed); return r.multinomial(D,np.ones(D)/D,size=n)/D
