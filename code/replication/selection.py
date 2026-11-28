import sys; sys.path.insert(0,__file__.rsplit('selection.py',1)[0])
from lib import *
import pickle
def run(groups,dets,seed,est,nb=1000,bca=False):
    rows=[]
    for gi,(n,g) in enumerate(groups.items()):
        f=folds(g.D,seed*97+gi+1); W=boot_counts(g.D,nb,seed*13+gi+5)
        Es={b:estimates(g.s[b],g.h,b,f,est) for b in dets}
        sw={a:sel_w(g.s[a]) for a in dets}
        for a in dets:
            gh=gvec(sw[a],g.h); H=gh.mean(); bh=W@gh; lo,hi=np.percentile(bh,[2.5,97.5])
            for b in dets:
                for e in est:
                    gb=gvec(sw[a],Es[b][e]); X=gb.mean(); bb=W@gb
                    infl=np.percentile(bb-bh,[2.5,97.5])
                    with np.errstate(all='ignore'): rb=np.percentile(bb/bh,[2.5,97.5])
                    # Fieller
                    D=g.D; v11=gb.var(ddof=1)/D;v22=gh.var(ddof=1)/D;v12=np.cov(gb,gh)[0,1]/D
                    z=1.96; A=H*H-z*z*v22; Bq=H*X-z*z*v12; Cq=X*X-z*z*v11; disc=Bq*Bq-A*Cq
                    fl,fh=((Bq-disc**.5)/A,(Bq+disc**.5)/A) if A>0 and disc>=0 else (np.nan,np.nan)
                    d=gb-gh; t=d.mean()/(d.std(ddof=1)/D**.5) if d.std()>0 else 0
                    # BCa for inflation
                    rows.append(dict(seed=seed,group=n,A=a,B=b,rel=relation(a,b),est=e,H=H,Hlo=lo,Hhi=hi,X=X,R=X/H,Rlo=rb[0],Rhi=rb[1],Ilo=infl[0],Ihi=infl[1],Flo=fl,Fhi=fh,t=t,Ht=H/(gh.std(ddof=1)/D**.5),share=Es[b][e].mean(),hrate=g.h.mean()))
    return pd.DataFrame(rows)
if __name__=='__main__':
    est=EST+['docaware_C1']; D7=DET[:-1]+['qwen_judge_7b']
    out={}
    G=load()
    for sd in range(10): out['main',sd]=run(G,DET,sd,est)
    for sd in range(10): out['j7b',sd]=run(G,D7,sd,est)
    Gm=load(agg='mean')
    for sd in range(5): out['mean',sd]=run(Gm,DET,sd,est)
    Gl=load(names=('RAGTruth',),lenient=True)
    for sd in range(5): out['lenient',sd]=run(Gl,DET,sd,est)
    d=pd.concat([v.assign(variant=k[0]) for k,v in out.items()])
    d.to_pickle(P.join(B,'results','replication','selection.pkl')); print(d.shape)
