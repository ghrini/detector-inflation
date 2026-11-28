"""Best-of-K selection among outputs of ONE model (Falke et al. 2019, prep_falke.py; HelpSteer, prep_helpsteer.py).

helpsteer  : 1122 docs x 4 temperature samples, label = correctness >= 3 (main); helpsteer4: label = correctness == 4.
*_mean     : mean instead of min aggregation of sentence scores (post hoc, added after seeing that HelpSteer's ratings rise
             with response length, which min aggregation penalizes).

val : 107 docs x 5 beam hypotheses, released only for docs with mixed human labels ("filtered"). For the full 200 docs the
      human gain is exactly (107/200) of the filtered gain (unmixed docs have gain 0), and the self-estimated gain of any
      fixed-threshold (or other non-decreasing) estimate on an omitted doc is >= 0. So for the fixed threshold
      R_full >= R_filtered.
test: 100 docs x 2 outputs (first hypothesis, ESIM-reranked hypothesis), not filtered.
Output: results/samemodel.csv, results/samemodel_meta.csv, results/samemodel_base.csv
"""
import os
os.environ.setdefault("PROC_DIR", "x")
import json
import numpy as np, pandas as pd
import common as C
from common import *

def mean_variant(s, names):
    """same data with mean instead of min aggregation of sentence scores (robustness), subset names get suffix _mean"""
    m = s[s.subset.isin(names)].copy()
    for d in dets:
        m[f"min_{d}"] = m[f"mean_{d}"]
    m["subset"] = m["subset"] + "_mean"
    return m


parts = []
for ds in ["falke", "helpsteer"]:
    C.PROC = os.path.join(ROOT, "data", f"processed_{ds}"); C.SCORES = os.path.join(RES, f"scores_{ds}")
    s, dets = C.load_summaries(); parts += [s, mean_variant(s, s.subset.unique())]
    if ds == "helpsteer":
        s4 = s.copy(); s4["label"] = s4["label4"]; s4["subset"] = "helpsteer4"; parts.append(s4)
S = pd.concat(parts, ignore_index=True)
assert dets == DETECTORS and not S[[f"min_{d}" for d in dets]].isna().any().any()
rng = np.random.RandomState(0)
FAMILY = {"mc_roberta": "MiniCheck", "mc_deberta": "MiniCheck", "mc_ft5": "MiniCheck", "factcg": "FactCG",
          "alignscore": "AlignScore", "summac_zs": "SummaC", "qwen_judge": "LLM"}


def weights(s):
    m = np.isclose(s, s.max(), rtol=0, atol=1e-12); return m / m.sum()


def icc(x, d):
    x = pd.Series(np.asarray(x, float)); g = x.groupby(np.asarray(d)); n = g.size(); k = n.mean()
    msb = (n * (g.mean() - x.mean()) ** 2).sum() / (len(n) - 1); msw = ((x - g.transform("mean")) ** 2).sum() / (len(x) - len(n))
    return (msb - msw) / (msb + (k - 1) * msw)


rows, meta, base = [], [], []
for subset, G in S.groupby("subset"):
    G = G.copy(); docs = sorted(G.doc_id.unique()); nd = len(docs)
    for est, Est in ESTIMATORS.items():
        for B in dets:
            G[f"{est}_{B}"] = Est(k=5).fit(G[f"min_{B}"], G.label, G.doc_id).predict(G[f"min_{B}"], G.doc_id)
    by = [G[G.doc_id == d] for d in docs]
    H = [g.label.values.astype(float) for g in by]; hr = np.array([h.mean() for h in H])
    bidx = rng.randint(0, nd, size=(2000, nd))
    core = subset.replace("_mean", "")
    if core.startswith("helpsteer"):
        first = np.full(nd, np.nan)  # samples have no ranking
    else:  # the model's own ranking: lowest beam index / first hypothesis
        first = np.array([h[int(np.argmin(g.system.values))] if core == "val" else h[list(g.system).index("first")] for g, h in zip(by, H)])
    gf = first - hr
    base.append(dict(subset=subset, n_docs=nd, n_summ=len(G), K=len(G) / nd, H_rand=hr.mean(), first=first.mean(), first_gain=gf.mean(),
                     first_lo=np.percentile(gf[bidx].mean(1), 2.5), first_hi=np.percentile(gf[bidx].mean(1), 97.5),
                     oracle_gain=np.mean([h.max() for h in H] - hr), icc_label=icc(G.label, G.doc_id),
                     mixed=np.mean([0 < h.mean() < 1 for h in H])))
    for A in dets:
        x = f"min_{A}"
        con = [(a > b) + .5 * (a == b) for g in by for a in g[x][g.label == 1] for b in g[x][g.label == 0]]
        meta.append(dict(subset=subset, detector=A, auroc=auroc(G.label, G[x]), within=np.mean(con), n_pairs=len(con), icc=icc(G[x], G.doc_id)))
        W = [weights(g[x].values) for g in by]
        gH = np.array([np.sum(w * h) for w, h in zip(W, H)]) - hr; bH = gH[bidx].mean(1)
        for est in ESTIMATORS:
            for B in dets:
                P = [g[f"{est}_{B}"].values for g in by]
                gP = np.array([np.sum(w * p) - p.mean() for w, p in zip(W, P)]); bP = gP[bidx].mean(1)
                u = np.mean(np.concatenate(P))
                K = len(G) / nd
                rows.append(dict(subset=subset, estimator=est, selector=A, evaluator=B,
                                 kind="self" if A == B else "family" if FAMILY[A] == FAMILY[B] else "cross",
                                 dH=gH.mean(), dH_lo=np.percentile(bH, 2.5), dH_hi=np.percentile(bH, 97.5),
                                 dP=gP.mean(), dP_lo=np.percentile(bP, 2.5), dP_hi=np.percentile(bP, 97.5),
                                 infl=gP.mean() - gH.mean(), infl_lo=np.percentile(bP - bH, 2.5), infl_hi=np.percentile(bP - bH, 97.5),
                                 ratio=gP.mean() / gH.mean() if gH.mean() > 0 else np.nan, pass_rate=u,
                                 fK=(1 - u) - (1 - u) ** K, min_gP=gP.min()))
R, M, Bx = pd.DataFrame(rows), pd.DataFrame(meta), pd.DataFrame(base)
R.to_csv(os.path.join(RES, "samemodel.csv"), index=False); M.to_csv(os.path.join(RES, "samemodel_meta.csv"), index=False)
Bx.to_csv(os.path.join(RES, "samemodel_base.csv"), index=False)
pd.set_option("display.width", 250)
print(Bx.round(3).to_string()); print(M.round(3).to_string())
Z = R[R.kind == "self"]
print(Z.round(3).drop(columns=["evaluator", "kind"]).to_string())
for k in ["self", "family", "cross"]:
    z = R[R.kind == k]; print(k); print(z.groupby(["subset", "estimator"])[["dH", "dP", "infl", "ratio"]].median().round(3))
