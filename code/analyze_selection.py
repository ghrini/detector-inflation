"""Experiment 1: best-of-K selection with a factuality detector.

For every document with K candidate summaries, selector A keeps the candidate with the highest
summary-level score (min over sentence scores by default; ties are averaged = random tie-break in
expectation). We compare
  true gain      dH   = mean_d h(selected) - mean_d mean_c h(c)              (human labels)
  measured gain  dP_B = mean_d est_B(selected) - mean_d mean_c est_B(c)       (evaluator B)
for several ways of turning evaluator scores into a faithfulness estimate est_B (see common.ESTIMATORS).
Inflation I = dP_B - dH (points, primary) ; overstatement factor R = dP_B / dH.
Selection-free prediction (Prop. 2):  R_pred = Cov_w(est_B, x_A) / Cov_w(h, x_A), with x_A either the raw
score or its within-document rank (rank is invariant to monotone transformations, like argmax selection).
Out-of-sample check: prediction computed on a random half of the documents, observed R on the other half.
Baseline: always choose the system with the highest faithful rate on the other folds ('best system').
"""
import argparse, os
import numpy as np
import pandas as pd
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--agg", default="min", choices=["min", "mean"])
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--suffix", default="")
ap.add_argument("--no_k", action="store_true")
ap.add_argument("--tag", default="", help="extra output-name tag for robustness variants")
args = ap.parse_args()
rng = np.random.RandomState(0)

S, dets = load_summaries(suffix=args.suffix)
print("detectors:", dets)
rows, krows, brows = [], [], []


def selection_weights(scores_by_doc):
    w = []
    for s in scores_by_doc:
        m = np.isclose(s, s.max(), rtol=0, atol=1e-12)
        w.append(m / m.sum())
    return w


def within_cov(x_by_doc, y_by_doc, idx=None):
    num, n = 0.0, 0
    for i in (range(len(x_by_doc)) if idx is None else idx):
        x, y = x_by_doc[i], y_by_doc[i]
        if len(x) < 2:
            continue
        num += np.sum((x - x.mean()) * (y - y.mean())); n += len(x) - 1
    return num / max(n, 1)


def within_rank(s):
    from scipy.stats import rankdata
    return (rankdata(s) - 1) / max(len(s) - 1, 1)


SPLITS = [np.random.RandomState(100 + i).permutation for i in range(10)]

for gname, gsel in GROUPS.items():
    G = S[gsel(S)].copy()
    G = G[G.groupby("doc_id").uid.transform("size") >= 2]
    docs = sorted(G.doc_id.unique())
    nd = len(docs)
    for est, Est in ESTIMATORS.items():
        for B in dets:
            m = Est(k=5).fit(G[f"{args.agg}_{B}"], G.label, G.doc_id)
            G[f"{est}_{B}"] = m.predict(G[f"{args.agg}_{B}"], G.doc_id)
    by = {d: g for d, g in G.groupby("doc_id")}
    H = [by[d].label.values.astype(float) for d in docs]
    Sraw = {A: [by[d][f"{args.agg}_{A}"].values for d in docs] for A in dets}
    Srank = {A: [within_rank(s) for s in Sraw[A]] for A in dets}
    h_rand = np.array([h.mean() for h in H])
    oracle = np.array([h.max() for h in H]) - h_rand
    bidx = rng.randint(0, nd, size=(args.boot, nd))
    halves = [sp(nd) for sp in SPLITS]
    # --- best-system baseline (system chosen on the other folds)
    # (averaged over the same 20 fold assignments)
    gBs = []
    for s_ in range(N_FOLD_SEEDS):
        fold = doc_folds(docs, 5, s_)
        sysrate = {i: G[G.doc_id.map(fold) != i].groupby("system").label.mean() for i in range(5)}
        gB = []
        for d, h in zip(docs, H):
            best = sysrate[fold[d]].idxmax()
            g = by[d]
            gB.append(g.label.values[g.system.values == best].mean() - h.mean() if (g.system.values == best).any() else 0.0)
        gBs.append(gB)
    gB = np.mean(gBs, axis=0)
    brows.append(dict(group=gname, best_system_gain=gB.mean(), lo=np.percentile(gB[bidx].mean(1), 2.5),
                      hi=np.percentile(gB[bidx].mean(1), 97.5), systems=",".join(sorted(set(sysrate[0].index)))))
    for A in dets:
        W = selection_weights(Sraw[A])
        Wa = np.array([np.sum(w * h) for w, h in zip(W, H)])
        gH = Wa - h_rand
        bH = gH[bidx].mean(1)
        cov_h = {"raw": within_cov(Sraw[A], H), "rank": within_cov(Srank[A], H)}
        for est in ESTIMATORS:
            evals = [(B, [by[d][f"{est}_{B}"].values for d in docs]) for B in dets]
            others = [P for B, P in evals if B != A]
            if len(others) >= 2:  # ensemble of all held-out evaluators (mean estimate), cf. Kovacs et al. 2024
                evals.append(("ens_heldout", [np.mean([P[i] for P in others], axis=0) for i in range(nd)]))
            for B, P in evals:
                p_rand = np.array([p.mean() for p in P])
                gP = np.array([np.sum(w * p) for w, p in zip(W, P)]) - p_rand
                bP = gP[bidx].mean(1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    bR = np.where(bH > 0, bP / bH, np.nan)
                pred = {k: (within_cov(X, P) / cov_h[k] if cov_h[k] > 0 else np.nan)
                        for k, X in (("raw", Sraw[A]), ("rank", Srank[A]))}
                # out of sample: predict (rank) on half 1, observe on half 2, over 10 random splits
                oos_err, oos_pred, oos_obs = [], [], []
                for perm in halves:
                    h1, h2 = perm[: nd // 2], perm[nd // 2:]
                    ch = within_cov(Srank[A], H, h1)
                    pr = within_cov(Srank[A], P, h1) / ch if ch > 0 else np.nan
                    dh2 = gH[h2].mean()
                    ob = gP[h2].mean() / dh2 if dh2 > 0 else np.nan
                    oos_pred.append(pr); oos_obs.append(ob)
                    if pr > 0 and ob > 0:
                        oos_err.append(abs(np.log(ob) - np.log(pr)))
                rows.append(dict(
                    group=gname, agg=args.agg, estimator=est, selector=A, evaluator=B, self_eval=A == B,
                    n_docs=nd, K_mean=float(np.mean([len(h) for h in H])),
                    H_rand=h_rand.mean(), H_sel=h_rand.mean() + gH.mean(), dH=gH.mean(),
                    dH_lo=np.percentile(bH, 2.5), dH_hi=np.percentile(bH, 97.5),
                    P_rand=p_rand.mean(), P_sel=p_rand.mean() + gP.mean(), dP=gP.mean(),
                    dP_lo=np.percentile(bP, 2.5), dP_hi=np.percentile(bP, 97.5),
                    infl=gP.mean() - gH.mean(),
                    infl_lo=np.percentile(bP - bH, 2.5), infl_hi=np.percentile(bP - bH, 97.5),
                    ratio=gP.mean() / gH.mean() if gH.mean() > 0 else np.nan,
                    ratio_lo=np.nanpercentile(bR, 2.5), ratio_hi=np.nanpercentile(bR, 97.5),
                    ratio_pred=pred["rank"], ratio_pred_raw=pred["raw"],
                    oos_pred=np.nanmean(oos_pred), oos_obs=np.nanmean(oos_obs),
                    oos_mae_log=np.mean(oos_err) if oos_err else np.nan,
                    oracle_gain=oracle.mean(),
                ))
    # K scaling (random candidate subsets of size K per document); main estimators only
    Kmax = int(min(len(h) for h in H))
    if not args.no_k and Kmax >= 4:
        Pk = {(est, B): [by[d][f"{est}_{B}"].values for d in docs] for est in ["thr05", "thr", "cal"] for B in dets}
        Ks = sorted(set([2, 3, 4, 6, 8, 12, Kmax]) & set(range(2, Kmax + 1)))
        for K in Ks:
            krng = np.random.RandomState(1000 + K)  # own generator; small groups need more random subsets
            subs = [[krng.choice(len(h), K, replace=False) for h in H] for _ in range(200 if nd <= 100 else 20)]
            for A in dets:
                dh, dp = [], {k: [] for k in Pk}
                for sub in subs:
                    W = selection_weights([Sraw[A][i][sb] for i, sb in enumerate(sub)])
                    dh.append(np.mean([np.sum(w * H[i][sb]) - H[i][sb].mean() for i, (w, sb) in enumerate(zip(W, sub))]))
                    for k, P in Pk.items():
                        dp[k].append(np.mean([np.sum(w * P[i][sb]) - P[i][sb].mean() for i, (w, sb) in enumerate(zip(W, sub))]))
                for (est, B), v in dp.items():
                    krows.append(dict(group=gname, agg=args.agg, K=K, estimator=est, selector=A, evaluator=B,
                                      dH=np.mean(dh), dP=np.mean(v)))
    print(gname, "done", nd, "docs", flush=True)

out = pd.DataFrame(rows)
tag = args.agg + args.suffix + args.tag
out.to_csv(os.path.join(RES, f"selection_{tag}.csv"), index=False)
pd.DataFrame(brows).to_csv(os.path.join(RES, f"best_system_{tag}.csv"), index=False)
if krows:
    pd.DataFrame(krows).to_csv(os.path.join(RES, f"selection_K_{tag}.csv"), index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(brows))
print(out[out.self_eval][["group", "estimator", "selector", "H_rand", "dH", "dP", "ratio", "ratio_pred", "ratio_pred_raw", "oos_pred", "oos_obs"]].round(3).to_string())
