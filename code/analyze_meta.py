"""Experiment 0: how well does each detector agree with humans, and how correlated are their errors?

Outputs results/meta.csv   (group, detector, summary AUROC, sentence AUROC, BAcc@0.5)
        results/errcorr_<group>.csv  (pooled within-document correlation of calibrated errors p_B - h)
"""
import os
import numpy as np
import pandas as pd
from common import *

S, dets = load_summaries()
rows = []


def icc(x, groups):
    """One-way ANOVA intraclass correlation (share of variance between documents)."""
    df = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(groups)})
    k = df.groupby("g").size().mean()
    msb = df.groupby("g").x.mean().var(ddof=1) * k
    msw = df.groupby("g").x.var(ddof=1).mean()
    return (msb - msw) / (msb + (k - 1) * msw)
for gname, gsel in GROUPS.items():
    G = S[gsel(S)].copy()
    for d in dets:
        r = dict(group=gname, detector=d, n_summ=len(G), faithful_rate=G.label.mean(),
                 icc_label=icc(G.label, G.doc_id), icc_score=icc(G[f"min_{d}"], G.doc_id),
                 auroc_summ=auroc(G.label, G[f"min_{d}"]),
                 auroc_summ_mean=auroc(G.label, G[f"mean_{d}"]))
        if d != "summac_zs":
            r["bacc05_summ"] = balanced_acc(G.label, G[f"min_{d}"], 0.5)
        if G.sent_labels.notna().all():
            y = np.concatenate([np.array(v) for v in G.sent_labels])
            x = np.concatenate([np.array(v) for v in G[f"sent_{d}"]])
            r["auroc_sent"] = auroc(y, x)
            r["n_sent"] = len(y)
        rows.append(r)
    # error correlation (within-document, calibrated scale)
    E = {}
    for d in dets:
        cal = CrossFitCalibrator(k=5, seed=0).fit(G[f"min_{d}"], G.label, G.doc_id)
        e = cal.predict(G[f"min_{d}"], G.doc_id) - G.label.values
        E[d] = e - G.assign(e=e).groupby("doc_id").e.transform("mean").values
    C = pd.DataFrame(E).corr()
    C.to_csv(os.path.join(RES, f"errcorr_{gname.replace('/', '_')}.csv"))
    # Label-conditional error correlation: correlate scores after centring within (document, human label)
    # cells, so the shared label term cannot create correlation (pooled over both label classes).
    Gc = G.copy()
    Gc["cell"] = Gc.doc_id + "|" + Gc.label.astype(str)
    Gc = Gc[Gc.groupby("cell").uid.transform("size") >= 2]
    Z = {}
    for d in dets:
        from scipy.stats import rankdata
        x = pd.Series(rankdata(Gc[f"min_{d}"]) / len(Gc), index=Gc.index)  # rank scale: comparable across detectors
        Z[d] = (x - x.groupby(Gc.cell).transform("mean")).values
    Cc = pd.DataFrame(Z).corr()
    Cc.to_csv(os.path.join(RES, f"condcorr_{gname.replace('/', '_')}.csv"))
    print(gname, "label-conditional within-doc correlation (n=%d)" % len(Gc)); print(Cc.round(2))
M = pd.DataFrame(rows)
M.to_csv(os.path.join(RES, "meta.csv"), index=False)
pd.set_option("display.width", 200)
print(M.round(3).to_string())
