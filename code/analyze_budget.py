"""Experiment 3: how many human-labelled documents does calibration need?

For each group and selector A, repeatedly draw n calibration documents; fit (i) an isotonic calibrator and
(ii) a balanced-accuracy threshold for A on their candidates; then, on the remaining test documents, run
best-of-K selection with A and compare A's estimated gain (self-evaluation) with the human gain.
'transfer' instead fits the calibrator/threshold on all OTHER groups (no in-domain labels).
Output: results/budget.csv with per-replicate errors (estimate - human) and their summaries.
"""
import os
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from common import *

rng = np.random.RandomState(7)
S, dets = load_summaries()
NS = [10, 20, 50, 100, 200]
REPS = 100
rows = []


def sel_gain(scores, vals, docidx):
    """Mean over test docs of value(selected) - mean value; selection = argmax score (ties averaged)."""
    g = []
    for ix in docidx:
        s, v = scores[ix], vals[ix]
        m = np.isclose(s, s.max(), rtol=0, atol=1e-12)
        g.append(np.sum(v * m) / m.sum() - v.mean())
    return float(np.mean(g))


for gname, gsel in GROUPS.items():
    if gname == "FRANK-XSum":
        continue
    G = S[gsel(S)]
    docs = sorted(G.doc_id.unique())
    by = {d: g for d, g in G.groupby("doc_id")}
    H = [by[d].label.values.astype(float) for d in docs]
    # transfer pool: the other groups, excluding FRANK-XSum (5% base rate) -- label definitions still differ
    other = S[~gsel(S) & ~GROUPS["FRANK-XSum"](S)]
    K = float(np.mean([len(h) for h in H]))
    for A in dets:
        sc = [by[d][f"min_{A}"].values for d in docs]
        allx = np.concatenate(sc)
        # transfer: calibrate on all other groups
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(other[f"min_{A}"], other.label)
        tau = CrossFitThreshold.best_tau(other[f"min_{A}"].values, other.label.values)
        all_ix = range(len(docs))
        hg = sel_gain(sc, H, all_ix)
        rows.append(dict(group=gname, selector=A, n="transfer", rep=0, human=hg, K=K,
                         cal=sel_gain(sc, [iso.predict(x) for x in sc], all_ix),
                         thr=sel_gain(sc, [(x > tau).astype(float) for x in sc], all_ix), direct=np.nan))
        for n in NS:
            if n > len(docs) // 2:
                continue
            for r in range(REPS):
                perm = rng.permutation(len(docs))
                cal_ix, test_ix = perm[:n], perm[n:]
                x = np.concatenate([sc[i] for i in cal_ix]); y = np.concatenate([H[i] for i in cal_ix])
                if len(set(y)) < 2:
                    continue
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x, y)
                tau = CrossFitThreshold.best_tau(x, y.astype(int))
                rows.append(dict(group=gname, selector=A, n=str(n), rep=r, human=sel_gain(sc, H, test_ix), K=K,
                                 cal=sel_gain(sc, [iso.predict(v) for v in sc], test_ix),
                                 thr=sel_gain(sc, [(v > tau).astype(float) for v in sc], test_ix),
                                 # baseline: estimate the gain directly from the human labels of the n labelled docs
                                 direct=sel_gain(sc, H, cal_ix)))
    print(gname, "done", flush=True)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(RES, f"budget_raw{os.environ.get('OUT_TAG', '')}.csv"), index=False)
D["err_cal"] = D.cal - D.human
D["err_thr"] = D.thr - D.human
D["err_direct"] = D.direct - D.human
summ = D.groupby(["group", "selector", "n"]).agg(
    human=("human", "mean"), bias_cal=("err_cal", "mean"), rmse_cal=("err_cal", lambda e: np.sqrt(np.mean(e ** 2))),
    bias_thr=("err_thr", "mean"), rmse_thr=("err_thr", lambda e: np.sqrt(np.mean(e ** 2))),
    bias_direct=("err_direct", "mean"), rmse_direct=("err_direct", lambda e: np.sqrt(np.mean(e ** 2))),
    K=("K", "mean"), reps=("rep", "size")).reset_index()
summ.to_csv(os.path.join(RES, f"budget{os.environ.get('OUT_TAG', '')}.csv"), index=False)
pd.set_option("display.width", 200)
print(summ.groupby(["group", "n"])[["human", "bias_cal", "rmse_cal", "bias_thr", "rmse_thr", "rmse_direct"]].mean().round(3))
