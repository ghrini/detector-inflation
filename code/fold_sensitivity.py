"""How much do headline numbers depend on one fold assignment? Writes results/fold_sensitivity.csv

For each of 50 single fold assignments (seeds 100-149, disjoint from the 20 that are averaged in the paper): pooled median
self-evaluation factor (FRANK-CNN/DM, SummEval, RAGTruth; significant human gain) for each estimator.
"""
import os
import numpy as np
import pandas as pd
from common import *

S, dets = load_summaries()
sel = pd.read_csv(os.path.join(RES, "selection_min.csv"))
sig = set(map(tuple, sel[(sel.dH_lo > 0) & sel.self_eval & (sel.estimator == "cal")][["group", "selector"]].values))


def gains(d, s, v):
    n = d.max() + 1
    mx = np.full(n, -np.inf); np.maximum.at(mx, d, s)
    top = np.isclose(s, mx[d], rtol=0, atol=1e-12)
    w = top / np.bincount(d, weights=top, minlength=n)[d]
    return (np.bincount(d, weights=w * v, minlength=n) - np.bincount(d, weights=v, minlength=n) / np.bincount(d, minlength=n)).mean()


rows = []
for g in ["FRANK-CNN/DM", "SummEval", "RAGTruth"]:
    G = S[GROUPS[g](S)]
    d = pd.factorize(G.doc_id, sort=True)[0]
    for A in dets:
        if (g, A) not in sig:
            continue
        x = G[f"min_{A}"].values; dH = gains(d, x, G.label.values.astype(float))
        for seed in range(100, 150):
            for e in ["thr", "thr_rate", "cal", "cal_doc"]:
                rows.append(dict(group=g, selector=A, seed=seed, estimator=e,
                                 ratio=gains(d, x, ESTIMATORS[e](k=5, seed=seed).fit(x, G.label, G.doc_id).predict(x, G.doc_id)) / dH))
R = pd.DataFrame(rows)
m = R.groupby(["estimator", "seed"]).ratio.median().reset_index()
out = m.groupby("estimator").ratio.agg(["mean", "std", "min", "max"])
out.to_csv(os.path.join(RES, "fold_sensitivity.csv")); print(out.round(3))
