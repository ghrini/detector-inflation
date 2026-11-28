"""Supplementary checks of the selection results. Writes results/checks_*.csv

1. raw scores as the estimate (mean detector score, no threshold)
2. Platt scaling on the score only (control for the document-aware calibrator)
3. exact operating-point formula for independent candidates: a thresholded self-estimate with judged-faithful share u
   has expected gain f(u) = (1-u) - (1-u)^K
4. bootstrap that refits thresholds and calibrators inside every resample (self-evaluation)
5. prediction-powered inference (PPI++) against calibration and labels only
6. calibrated cross-family estimates inside the similar-quality pools
7. GPT-3.5 vs GPT-4 pool in detail (estimators fitted on all six systems / on the pool)
8. baselines for the covariance-ratio prediction
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import *

S, dets = load_summaries()
FAM = {"mc_roberta": "M", "mc_deberta": "M", "mc_ft5": "M", "factcg": "F", "alignscore": "A", "summac_zs": "S", "qwen_judge": "L"}
MAIN = ["FRANK-CNN/DM", "SummEval", "RAGTruth"]
sel = pd.read_csv(os.path.join(RES, "selection_min.csv"))
sig = set(map(tuple, sel[(sel.dH_lo > 0) & sel.self_eval & (sel.estimator == "cal")][["group", "selector"]].values))


class Platt(CrossFitDocCalibrator):
    @staticmethod
    def feats(x, docs):
        return np.asarray(x, float)[:, None]


def gains(G, s, v):
    """per-document gain of v under argmax-s selection (ties averaged); G sorted by doc, returns array over docs"""
    d = G.doc_ix.values
    n = d.max() + 1
    mx = np.full(n, -np.inf); np.maximum.at(mx, d, s)
    top = np.isclose(s, mx[d], rtol=0, atol=1e-12)
    w = top / np.bincount(d, weights=top, minlength=n)[d]
    c = np.bincount(d, minlength=n)
    return np.bincount(d, weights=w * v, minlength=n) - np.bincount(d, weights=v, minlength=n) / c


def prep(gname, systems=None):
    G = S[GROUPS[gname](S)]
    if systems is not None:
        G = G[G.system.isin(systems)]
    G = G[G.groupby("doc_id").uid.transform("size") >= 2].copy()
    u = {d: i for i, d in enumerate(sorted(G.doc_id.unique()))}
    G["doc_ix"] = G.doc_id.map(u)
    return G


# ---------------------------------------------------------------- 1-3
rows, op = [], []
for g in list(GROUPS):
    G = prep(g)
    K = G.groupby("doc_id").size().mean()
    for A in dets:
        x = G[f"min_{A}"].values
        raw = (x + 1) / 2 if x.min() < -1e-9 else x
        platt = repeated(Platt)(k=5).fit(x, G.label, G.doc_id).predict(x, G.doc_id)
        doc = ESTIMATORS['cal_doc'](k=5).fit(x, G.label, G.doc_id).predict(x, G.doc_id)
        dH = gains(G, x, G.label.values.astype(float)).mean()
        rows.append(dict(group=g, selector=A, sig=(g, A) in sig, dH=dH, raw=gains(G, x, raw).mean() / dH,
                         platt=gains(G, x, platt).mean() / dH, docaware=gains(G, x, doc).mean() / dH))
        r = sel[(sel.group == g) & (sel.selector == A) & sel.self_eval].set_index("estimator")
        p = G.label.mean(); f = lambda u: (1 - u) - (1 - u) ** K
        for e in ["thr05", "thr", "thr_rate"]:
            m = ESTIMATORS[e](k=5).fit(x, G.label, G.doc_id)
            share = m.predict(x, G.doc_id).mean()
            op.append(dict(group=g, selector=A, estimator=e, sig=(g, A) in sig, K=K, p=p, share=share, dH=dH, dP=r.loc[e, "dP"],
                           dP_formula=f(share), r=r.loc[e, "ratio"], r_rate=r.loc["thr_rate", "ratio"],
                           f_ratio=f(share) / f(p)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(RES, "checks_estimators.csv"), index=False)
O = pd.DataFrame(op); O.to_csv(os.path.join(RES, "checks_operating_point.csv"), index=False)
print(R[R.sig & R.group.isin(MAIN)].groupby("group")[["raw", "platt", "docaware"]].median().round(2))
print("pooled", R[R.sig & R.group.isin(MAIN)][["raw", "platt", "docaware"]].median().round(2).to_dict(),
      "raw>1:", (R[R.sig & R.group.isin(MAIN)].raw > 1).mean())
X = O[O.sig & O.estimator.isin(["thr05", "thr"])]
print("exact rule f(u)>f(p):", int(((X.f_ratio > 1) == (X.r > X.r_rate)).sum()), "of", len(X))
from scipy.stats import norm
zz = norm.ppf(X.share).__abs__() < np.abs(norm.ppf(X.p))
print("50% rule:", int((zz == (X.r > X.r_rate)).sum()))
print("disagreements\n", X[((X.f_ratio > 1) != (X.r > X.r_rate)) | (zz != (X.r > X.r_rate))].round(3).to_string())
Y = O[O.sig]
print("dP vs iid formula: mean abs rel err", (Y.dP / Y.dP_formula - 1).abs().groupby(Y.group).median().round(3).to_dict(),
      "ratio median", (Y.dP / Y.dP_formula).groupby(Y.group).median().round(3).to_dict())

# ---------------------------------------------------------------- 4 refit bootstrap
B = int(os.environ.get("BOOT", 500))
rng = np.random.RandomState(11)
out = []
for g in list(GROUPS):
    G = prep(g); nd = G.doc_ix.max() + 1
    groups = [np.where(G.doc_ix.values == i)[0] for i in range(nd)]
    for b in range(B):
        pick = rng.randint(0, nd, nd)
        idx = np.concatenate([groups[i] for i in pick])
        H = G.iloc[idx]
        # copies of a document stay in one fold (folds are assigned to original documents) but are separate units
        new_ix = np.repeat(np.arange(nd), [len(groups[i]) for i in pick])
        odoc = H.doc_id.values; lab = H.label.values
        D = pd.DataFrame({"doc_ix": new_ix})
        for A in dets:
            x = H[f"min_{A}"].values
            rec = dict(group=g, selector=A, b=b, dH=gains(D, x, lab.astype(float)).mean())
            for e in ["thr05", "thr", "thr_rate", "cal"]:
                rec[e] = gains(D, x, ESTIMATORS[e](k=5, seed=b).fit(x, lab, odoc).predict(x, odoc)).mean()
            out.append(rec)
    print("refit boot", g, flush=True)
Bt = pd.DataFrame(out); Bt.to_parquet(os.path.join(RES, "checks_refit_boot.parquet"))
rec = []
for (g, A), z in Bt.groupby(["group", "selector"]):
    for e in ["thr05", "thr", "thr_rate", "cal"]:
        d = z[e] - z.dH
        s = sel[(sel.group == g) & (sel.selector == A) & sel.self_eval & (sel.estimator == e)].iloc[0]
        rec.append(dict(group=g, selector=A, estimator=e, sig=(g, A) in sig, lo=d.quantile(.025), hi=d.quantile(.975),
                        old_lo=s.infl_lo, old_hi=s.infl_hi, infl=s.infl))
C = pd.DataFrame(rec); C.to_csv(os.path.join(RES, "checks_refit_ci.csv"), index=False)
Cm = C[C.sig & C.group.isin(MAIN)]
for e, z in Cm.groupby("estimator"):
    print(e, "sig over refit %.0f%% fixed %.0f%% | sig under refit %.0f%% fixed %.0f%% | width ratio %.2f" % (
        100 * (z.lo > 0).mean(), 100 * (z.old_lo > 0).mean(), 100 * (z.hi < 0).mean(), 100 * (z.old_hi < 0).mean(),
        ((z.hi - z.lo) / (z.old_hi - z.old_lo)).median()))
dh = Bt.groupby(["group", "selector"]).dH.quantile(.025)
print("dH CI excludes 0:", int((dh > 0).sum()), "of", len(dh))

# ---------------------------------------------------------------- 5 PPI++
rng = np.random.RandomState(21)
rows = []
for g in MAIN:
    G = prep(g); nd = G.doc_ix.max() + 1
    other = S[~GROUPS[g](S) & ~GROUPS["FRANK-XSum"](S)]
    for A in dets:
        x = G[f"min_{A}"].values; lab = G.label.values.astype(float)
        h = gains(G, x, lab)
        f = gains(G, x, (x > (0 if A == "summac_zs" else 0.5)).astype(float))
        for n in [10, 20, 50, 100, 200]:
            if n > nd // 2:
                continue
            for r in range(100):
                pm = rng.permutation(nd); L, T = pm[:n], pm[n:]
                m_lab = np.isin(G.doc_ix.values, L)
                from sklearn.isotonic import IsotonicRegression
                cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x[m_lab], lab[m_lab]).predict(x)
                c = gains(G, x, cal)
                truth = h[T].mean()
                v = np.var(f[L], ddof=1)
                lam = np.clip(np.cov(h[L], f[L])[0, 1] / ((1 + n / len(T)) * v), 0, 1) if v > 0 else 0.0
                rows.append(dict(group=g, selector=A, n=n, rep=r, cal=c[T].mean() - truth, direct=h[L].mean() - truth,
                                 ppi=f[T].mean() + h[L].mean() - f[L].mean() - truth,
                                 ppipp=lam * f[T].mean() + h[L].mean() - lam * f[L].mean() - truth))
P = pd.DataFrame(rows)
sm = P.groupby(["group", "selector", "n"])[["cal", "direct", "ppi", "ppipp"]].agg([lambda e: np.sqrt(np.mean(e ** 2)), "mean"])
sm.columns = [a + ("_rmse" if "lambda" in b else "_bias") for a, b in sm.columns]
sm = sm.reset_index(); sm.to_csv(os.path.join(RES, "checks_ppi.csv"), index=False)
print((100 * sm.groupby(["group", "n"])[["cal_rmse", "direct_rmse", "ppi_rmse", "ppipp_rmse", "cal_bias", "ppipp_bias"]].mean()).round(2))
t = sm[sm.n == 10]; print("n=10 mean", (100 * t[["cal_rmse", "direct_rmse", "ppi_rmse", "ppipp_rmse"]].mean()).round(2).to_dict())
print("worst n=10\n", (100 * t.sort_values("cal_rmse", ascending=False).head(6).set_index(["group", "selector"])[["cal_rmse", "direct_rmse", "ppipp_rmse"]]).round(1))

bud = pd.read_csv(os.path.join(RES, "budget.csv")); tr = bud[bud.n == "transfer"]
print("transfer signed", (100 * tr.groupby("group").bias_cal.mean()).round(1).to_dict(), "abs", (100 * tr.groupby("group").bias_cal.apply(lambda v: v.abs().mean())).round(1).to_dict(),
      "range", (100 * tr.groupby("group").bias_cal.min()).round(1).to_dict(), (100 * tr.groupby("group").bias_cal.max()).round(1).to_dict())

# ---------------------------------------------------------------- 6, 7 pools
POOLS = {"GPT-3.5 vs GPT-4": ["gpt-3.5-turbo-0613", "gpt-4-0613"], "Llama-2-13B vs 70B": ["llama-2-13b-chat", "llama-2-70b-chat"],
         "Llama-2-7B vs Mistral-7B": ["llama-2-7b-chat", "mistral-7B-instruct"]}
full = prep("RAGTruth")
rows = []
for name, sy in POOLS.items():
    G = prep("RAGTruth", sy); nd = G.doc_ix.max() + 1
    bidx = np.random.RandomState(3).randint(0, nd, (1000, nd))
    for A in dets:
        x = G[f"min_{A}"].values; h = gains(G, x, G.label.values.astype(float)); bh = h[bidx].mean(1)
        for Bv in dets:
            for where in ["all six", "own pool"]:
                F = full if where == "all six" else G
                for e in ["thr05", "thr", "thr_rate", "cal"]:
                    m = ESTIMATORS[e](k=5).fit(F[f"min_{Bv}"], F.label, F.doc_id)
                    v = m.predict(G[f"min_{Bv}"], G.doc_id)
                    rows.append(dict(pool=name, selector=A, evaluator=Bv, fit=where, estimator=e,
                                     kind="self" if A == Bv else ("family" if FAM[A] == FAM[Bv] else "cross"),
                                     dH=h.mean(), dH_lo=np.percentile(bh, 2.5), dH_hi=np.percentile(bh, 97.5),
                                     dP=gains(G, x, v).mean(), share=v.mean(), p=G.label.mean(),
                                     sysgap=G.groupby("system").label.mean().max() - G.groupby("system").label.mean().min()))
Q = pd.DataFrame(rows); Q.to_csv(os.path.join(RES, "checks_pools.csv"), index=False)
for (pn, ft), z in Q.groupby(["pool", "fit"]):
    s = z[z.kind == "self"]; c = z[(z.kind == "cross") & (z.estimator == "cal")]
    print(pn, "|", ft, "| gap %.3f dH med %.1f" % (z.sysgap.iloc[0], 100 * s.dH.median()), {e: round(100 * s[s.estimator == e].dP.median(), 1) for e in ["thr05", "thr", "thr_rate", "cal"]},
          "cross cal med %.1f; > human in %d/%d; only sig %s" % (100 * c.dP.median(), (c.dP > c.dH).sum(), len(c), ((c[c.dH_lo > 0].dP > c[c.dH_lo > 0].dH).sum(), (c.dH_lo > 0).sum())))
z = Q[(Q.pool.str.startswith("GPT")) & (Q.kind == "self") & (Q.fit == "all six") & (Q.estimator == "thr")]
print((z.set_index("selector")[["dH", "dH_lo", "dH_hi", "dP"]] * 100).round(2))
print("GPT medians over sig selectors:", (100 * z[z.dH_lo > 0][["dH", "dP"]].median()).round(2).to_dict(), int((z.dH_lo > 0).sum()))

# ---------------------------------------------------------------- 8 covariance-ratio baselines
q = sel[(sel.evaluator != "ens_heldout") & (sel.group != "FRANK-XSum") & (sel.dH_lo > 0) & sel.estimator.isin(["thr05", "thr", "thr_rate", "cal"])].copy()
print("N", len(q), "dH<=.02 among sig:", int((q.dH <= .02).sum()))
q = q[(q.ratio > 0) & (q.ratio_pred > 0)]
q["kind"] = ["self" if a == b else ("family" if FAM[a] == FAM[b] else "cross") for a, b in zip(q.selector, q.evaluator)]
ly = np.log(q.ratio)
print("cov ratio", np.median(np.abs(ly - np.log(q.ratio_pred))).round(3), "raw", np.median(np.abs(ly - np.log(q.ratio_pred_raw))).round(3))
for keys in [["estimator"], ["estimator", "kind"], ["estimator", "kind", "group"]]:
    # leave-one-selector-out median baselines
    e = []
    for i, r in q.iterrows():
        m = (q.selector != r.selector)
        for k in keys:
            m &= q[k] == r[k]
        if m.any():
            e.append(abs(np.log(r.ratio) - ly[m].median()))
    print("baseline", keys, round(float(np.median(e)), 3), len(e))
