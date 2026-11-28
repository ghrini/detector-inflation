"""Separate reimplementation (no imports from the other scripts) that compares itself with results/*.csv. Run from the top folder."""
import json,numpy as np,pandas as pd,sys
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
D=["mc_roberta","mc_deberta","mc_ft5","factcg","alignscore","summac_zs","qwen_judge"]; F0={d:(0. if d=="summac_zs" else .5) for d in D}
sc={d:pd.read_parquet(f"results/scores/{d}.parquet").set_index("pair_id").score.to_dict() for d in D}
R=[json.loads(l) for l in open("data/processed/summaries.jsonl",encoding="utf8")]
gn=lambda r:{"ragtruth":"RAGTruth","summeval":"SummEval"}.get(r["dataset"]) or ("FRANK-XSum" if r["subset"]=="xsum" else "FRANK-CNN/DM")
X=pd.DataFrame([dict(g=gn(r),doc=r["doc_id"],sys=r["system"],y=float(r["label"]),sl=r["sent_labels"],split=r.get("split"),sents=r["sentences"],summ=r["summary"],**{"s_"+d:np.array([sc[d][p] for p in r["pair_ids"]]) for d in D}) for r in R])
for d in D: X[d]=X["s_"+d].map(np.min)
def folds(docs,seed=0):  # same split as the paper (shuffle of sorted ids), re-implemented
    u=np.array(sorted(set(docs))); np.random.RandomState(seed).shuffle(u); m={k:i%5 for i,k in enumerate(u)}; return np.array([m[k] for k in docs])
def bestt(x,y):
    c=np.unique(np.quantile(x,np.linspace(.005,.995,199))); return c[np.argmax([(x[y==1]>t).mean()+(x[y==0]<=t).mean() for t in c])]
SEEDS=range(20)
def fitpred(kind,x,y,docs,d):
    ps=[fitpred1(kind,x,y,docs,d,s) for s in (SEEDS if kind!='thr05' else [0])]
    return lambda z: np.mean([q(z) for q in ps],0)
def fitpred1(kind,x,y,docs,d,seed):
    f=folds(docs,seed); mods=[]
    for i in range(5):
        tr=f!=i
        if kind=="cal": m=IsotonicRegression(out_of_bounds="clip",y_min=0,y_max=1).fit(x[tr],y[tr]); mods.append(m.predict)
        elif kind=="thr": t=bestt(x[tr],y[tr]); mods.append(lambda z,t=t:(z>t)*1.)
        elif kind=="thr_rate": t=np.quantile(x[tr],1-y[tr].mean()); mods.append(lambda z,t=t:(z>t)*1.)
        else: mods.append(lambda z:(z>F0[d])*1.)
    def pr(z):
        o=np.empty(len(z))
        for i in range(5): o[f==i]=mods[i](z[f==i])
        return o
    return pr
def W(s):
    m=np.isclose(s,s.max(),rtol=0,atol=1e-12); return m/m.sum()
def gain(ix,s,v): return np.mean([W(s[i])@v[i]-v[i].mean() for i in ix])
bad=0
def cmp(name,a,b,tol=1e-6):
    global bad
    e=np.nanmax(np.abs(np.asarray(a,float)-np.asarray(b,float))); ok=e<=tol; bad+=not ok
    print(f"{'OK ' if ok else 'DIFF'} {name}: n={np.size(a)} max|d|={e:.2e}",flush=True)
sel=pd.read_csv("results/selection_min.csv"); meta=pd.read_csv("results/meta.csv"); dele=pd.read_csv("results/deletion_min.csv"); best=pd.read_csv("results/best_system_min.csv").set_index("group")
est=["thr05","thr","thr_rate","cal"]
PR=("he ","she ","it ","they ","his ","her ","its ","their ","this ","these ","that ","those ","him ","them ")
for g in ["FRANK-CNN/DM","FRANK-XSum","SummEval","RAGTruth"]:
    G=X[X.g==g].reset_index(drop=True); y=G.y.values; docs=G.doc.values; ix=[v for _,v in sorted(G.groupby("doc").indices.items())]
    P={}
    for e in est:
        for d in D: P[e,d]=fitpred(e,G[d].values,y,docs,d)(G[d].values)
    f=folds(docs)
    for d in D:
        x=G[d].values; mu=pd.Series(x).groupby(docs).transform("mean").values; Z=np.c_[x,mu]; oo=[]
        for sd in SEEDS:
            f=folds(docs,sd); o=np.empty(len(x))
            for i in range(5): o[f==i]=LogisticRegression(C=1e4,max_iter=2000).fit(Z[f!=i],y[f!=i]).predict_proba(Z[f==i])[:,1]
            oo.append(o)
        P["cal_doc",d]=np.mean(oo,0)
    for e in est+["cal_doc"]:
        for a in D: P["e",e,a]=np.mean([P[e,d] for d in D if d!=a],0)
    s=sel[sel.group==g]; dH={a:gain(ix,G[a].values,y) for a in D}
    cmp(g+" dH",[dH[r.selector] for r in s.itertuples()],s.dH)
    pp=lambda r: P["e",r.estimator,r.selector] if r.evaluator=="ens_heldout" else P[r.estimator,r.evaluator]
    cmp(g+" dP all selector x evaluator x estimator (incl. ensemble, doc-aware)",[gain(ix,G[r.selector].values,pp(r)) for r in s.itertuples()],s.dP,1e-4)
    rk={a:np.zeros(len(G)) for a in D}
    for i in ix:
        for a in D: rk[a][i]=(pd.Series(G[a].values[i]).rank().values-1)/(len(i)-1)
    cw=lambda u,v:sum(((u[i]-u[i].mean())*(v[i]-v[i].mean())).sum() for i in ix)
    cmp(g+" cov-ratio prediction",[cw(rk[r.selector],pp(r))/cw(rk[r.selector],y) for r in s.itertuples()],s.ratio_pred,1e-3)
    cmp(g+" oracle",[np.mean([y[i].max()-y[i].mean() for i in ix])],[s.oracle_gain.iloc[0]])
    bg=[]
    for sd in SEEDS:
      f=folds(docs,sd)
      for i in ix:
        tr=f!=f[i[0]]; b=G[tr].groupby("sys").y.mean().idxmax(); k=[j for j in i if G.sys[j]==b]; bg.append(y[k].mean()-y[i].mean() if k else 0)
    cmp(g+" best system",[np.mean(bg)],[best.best_system_gain[g]])
    m=meta[meta.group==g].set_index("detector")
    cmp(g+" summary AUROC",[roc_auc_score(y,G[d]) for d in D],m.auroc_summ[D])
    def icc(x):
        k=len(G)/len(ix); msb=np.var([x[i].mean() for i in ix],ddof=1)*k; msw=np.mean([np.var(x[i],ddof=1) for i in ix]); return (msb-msw)/(msb+(k-1)*msw)
    cmp(g+" ICC",[icc(G[d].values) for d in D]+[icc(y)],list(m.icc_score[D])+[m.icc_label.iloc[0]])
    if g!="SummEval":
        yl=np.concatenate(G.sl.map(np.array).values); cmp(g+" sentence AUROC",[roc_auc_score(yl,np.concatenate(G["s_"+d].values)) for d in D],m.auroc_sent[D])
        Q=dele[(dele.group==g)&dele.gate.isin(D+["oracle"])]; L=[np.array(l) for l in G.sl]
        prs={(e,d):fitpred(e,G[d].values,y,docs,d) for e in ["thr05","thr","cal"] for d in D}
        out={k:[] for k in ["over","rec","dH","dP","ne","dang"]}; cache={}
        for r in Q.itertuples():
            key=(r.gate,round(r.q,6))
            if key not in cache:
                if r.gate=="oracle": K=[l==1 for l in L]
                else:
                    t=np.quantile(np.concatenate(G["s_"+r.gate].values),r.q); K=[v>t for v in G["s_"+r.gate]]
                cat=np.concatenate(K); ne=np.array([k.any() for k in K]); h1=np.array([float((l[k]==1).all()) for l,k in zip(L,K)])
                n=c=0
                for tx,k in zip(G.sents,K):
                    if k.all() or not k.any(): continue
                    for j in range(1,len(k)):
                        if k[j]: c+=1; n+=(not k[j-1]) and tx[j].strip().lower().startswith(PR)
                cache[key]=(K,ne,(~cat[yl==1]).mean(),(~cat[yl==0]).mean(),h1[ne].mean()-y[ne].mean(),n/max(c,1))
            K,ne,ov,rc,dh,dg=cache[key]; z=np.array([v[k].min() if k.any() else 0. for v,k in zip(G["s_"+r.evaluator],K)])
            p1=prs[r.estimator,r.evaluator](z); p0=P[r.estimator,r.evaluator]
            for k_,v_ in zip(["over","rec","dH","dP","ne","dang"],[ov,rc,dh,p1[ne].mean()-p0[ne].mean(),ne.mean(),dg]): out[k_].append(v_)
        for k_,c_ in [("over","over_correction"),("rec","error_recall"),("dH","dH"),("dP","dP"),("ne","nonempty"),("dang","dangling")]: cmp(f"{g} deletion {c_}",out[k_],Q[c_],1e-4 if k_=="dP" else 1e-6)
        rng=np.random.default_rng(99); dr=[]
        for _ in range(200):
            K=[rng.random(len(l))>=.1 for l in L]; ne=np.array([k.any() for k in K]); h1=np.array([float((l[k]==1).all()) for l,k in zip(L,K)]); dr.append(h1[ne].mean()-y[ne].mean())
        q=dele[(dele.group==g)&(dele.gate=="random")&np.isclose(dele.q,.1)&(dele.estimator=="cal")&(dele.evaluator=="factcg")]
        print(f"   random deletion 10%: mine(200 draws) {np.mean(dr)*100:.2f} sd {np.std(dr)*100:.2f}; paper mean of {len(q)} {q.dH.mean()*100:.2f}, first draw {q.dH.iloc[0]*100:.2f}")
    if g=="RAGTruth":
        pools=pd.read_csv("results/extra_pools.csv"); sp=pd.read_csv("results/extra_split.csv")
        names={"GPT-3.5 vs GPT-4":["gpt-3.5-turbo-0613","gpt-4-0613"],"Llama-2-13B vs 70B":["llama-2-13b-chat","llama-2-70b-chat"],"Llama-2-7B vs Mistral-7B":["llama-2-7b-chat","mistral-7B-instruct"],"all six systems":list(G.sys.unique())}
        a=[];b=[]
        for nm,ss in names.items():
            jx=[i[np.isin(G.sys.values[i].astype(str),ss)] for i in ix]
            for r in pools[pools.subset==nm].itertuples(): a+=[gain(jx,G[r.selector].values,y),gain(jx,G[r.selector].values,P[r.estimator,r.evaluator])]; b+=[r.dH,r.dP]
        cmp("pools dH,dP",a,b,1e-4); a=[];b=[]
        for nm in ["train","test"]:
            jx=[i for i in ix if G.split[i[0]]==nm]
            for r in sp[sp.subset==nm].itertuples(): a+=[gain(jx,G[r.selector].values,P[r.estimator,r.evaluator])]; b+=[r.dP]
        cmp("train/test split dP",a,b,1e-4)
        gp=names["GPT-3.5 vs GPT-4"]; jx=[i[np.isin(G.sys.values[i].astype(str),gp)] for i in ix]; H=G[G.sys.isin(gp)]; v=[]
        for d in D:
            p=np.zeros(len(G)); p[H.index]=fitpred("cal",H[d].values,H.y.values,H.doc.values,d)(H[d].values); v.append(gain(jx,G[d].values,p))
        print("   PoolGptDCalOwn mine %.2f"%(100*np.median(v)))
    if g=="SummEval":
        w=G.summ.map(lambda t:len(t.split())).values; xx=pd.read_csv("results/extra_summeval.csv").set_index("selector")
        cmp("SummEval words",[gain(ix,G[d].values,w) for d in D],xx.words[D]); print("   mean-agg words",[round(gain(ix,G["s_"+d].map(np.mean).values,w),2) for d in D])
    # K subsampling (own draws; Monte-Carlo agreement only), tuned self factor, significant selectors
    if g!="FRANK-XSum":
        kk=pd.read_csv("results/selection_K_min.csv"); kk=kk[(kk.group==g)&(kk.selector==kk.evaluator)&(kk.estimator=="thr")]; r2=np.random.default_rng(3)
        for K in sorted(kk.K.unique()):
            num=[];den=[]
            for d in D:
                a=[];b=[]
                for _ in range(20):
                    jx=[r2.choice(i,K,replace=False) for i in ix]; a.append(gain(jx,G[d].values,P["thr",d])); b.append(gain(jx,G[d].values,y))
                num.append(np.mean(a)); den.append(np.mean(b))
            q=kk[kk.K==K]; print(f"   K={K} tuned self: mean dP mine {np.mean(num):.4f} paper {q.dP.mean():.4f}; mean dH mine {np.mean(den):.4f} paper {q.dH.mean():.4f}")
# ---- label budget (own RNG: Monte-Carlo agreement only; transfer is exact)
bu=pd.read_csv("results/budget.csv"); rng=np.random.default_rng(5); rowsb=[]
for g in ["FRANK-CNN/DM","SummEval","RAGTruth"]:
    G=X[X.g==g].reset_index(drop=True); y=G.y.values; ix=[v for _,v in sorted(G.groupby("doc").indices.items())]; O=X[(X.g!=g)&(X.g!="FRANK-XSum")]
    tr=bu[(bu.group==g)&(bu.n=="transfer")].set_index("selector"); a=[];b=[]
    for d in D:
        x=G[d].values; hg=gain(ix,x,y); a+=[gain(ix,x,IsotonicRegression(out_of_bounds="clip",y_min=0,y_max=1).fit(O[d].values,O.y.values).predict(x))-hg]; b+=[tr.bias_cal[d]]
        t=bestt(O[d].values,O.y.values); a+=[gain(ix,x,(x>t)*1.)-hg]; b+=[tr.bias_thr[d]]
        for n in [10,20,50,100,200]:
            if n>len(ix)//2: continue
            ec=[];et=[];ed=[]
            for _ in range(100):
                p=rng.permutation(len(ix)); c=np.concatenate([ix[j] for j in p[:n]]); te=[ix[j] for j in p[n:]]
                if len(set(y[c]))<2: continue
                gh=gain(te,x,y); ec.append(gain(te,x,IsotonicRegression(out_of_bounds="clip",y_min=0,y_max=1).fit(x[c],y[c]).predict(x))-gh); t=bestt(x[c],y[c]); et.append(gain(te,x,(x>t)*1.)-gh); ed.append(gain([ix[j] for j in p[:n]],x,y)-gh)
            q=lambda v:np.sqrt(np.mean(np.square(v))); r=bu[(bu.group==g)&(bu.selector==d)&(bu.n==str(n))].iloc[0]
            rowsb.append(dict(g=g,n=n,rc=q(ec),rc_p=r.rmse_cal,bc=np.mean(ec),bc_p=r.bias_cal,rt=q(et),rt_p=r.rmse_thr,bt=np.mean(et),bt_p=r.bias_thr,rd=q(ed),rd_p=r.rmse_direct))
    cmp(g+" transfer bias",a,b,1e-6)
B=pd.DataFrame(rowsb); print((100*B.groupby(["g","n"]).mean(numeric_only=True)).round(2).to_string()); print("n=10 average",(100*B[B.n==10].mean(numeric_only=True)).round(2).to_dict()); print("n>=100 cal bias mine/paper",round(100*B[B.n>=100].bc.mean(),2),round(100*B[B.n>=100].bc_p.mean(),2))
print("TOTAL DIFF FLAGS",bad)
