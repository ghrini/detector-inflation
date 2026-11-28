"""Separate recompute of the same-model results (no imports from common.py) -> compares with results/samemodel*.csv."""
import json, os, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET = "mc_roberta mc_deberta mc_ft5 factcg alignscore summac_zs qwen_judge".split()
ref = pd.read_csv(f"{R}/results/samemodel.csv").set_index(["subset", "estimator", "selector", "evaluator"])
worst = {}


def load(ds, agg=min):
    rows = [json.loads(l) for l in open(f"{R}/data/processed_{ds}/summaries.jsonl", encoding="utf8")]
    sc = {d: pd.read_parquet(f"{R}/results/scores_{ds}/{d}.parquet").set_index("pair_id").score.to_dict() for d in DET}
    return [(r, [agg([sc[d][p] for p in r["pair_ids"]]) for d in DET]) for r in rows]


def fold(docs, seed):
    u = np.array(sorted(set(docs))); np.random.RandomState(seed).shuffle(u)
    pos = {d: i % 5 for i, d in enumerate(u)}
    return np.array([pos[d] for d in docs])


for ds, subset, key in [("falke", "val", "label"), ("falke", "test", "label"), ("helpsteer", "helpsteer", "label"), ("helpsteer", "helpsteer4", "label4"),
                        ("falke", "val_mean", "label"), ("falke", "test_mean", "label"), ("helpsteer", "helpsteer_mean", "label")]:
    if not os.path.exists(f"{R}/results/scores_{ds}/qwen_judge.parquet"):
        continue
    L = [(r, x) for r, x in load(ds, np.mean if subset.endswith("_mean") else min) if ds != "falke" or r["subset"] == subset.replace("_mean", "")]
    docs = np.array([r["doc_id"] for r, _ in L]); y = np.array([r[key] for r, _ in L], float); X = np.array([x for _, x in L])
    ix = [np.flatnonzero(docs == d) for d in sorted(set(docs))]
    E = {}
    for j, d in enumerate(DET):
        x = X[:, j]; E["thr05", d] = (x > (0 if x.min() < -1e-9 else .5)).astype(float)
        mu = np.empty(len(x))
        for i in ix: mu[i] = x[i].mean()
        acc = {k: np.zeros(len(x)) for k in ("thr", "thr_rate", "cal", "cal_doc")}
        for s in range(20):
            f = fold(docs, s)
            for k in range(5):
                a, b = f != k, f == k
                c = np.unique(np.quantile(x[a], np.linspace(.005, .995, 199)))
                ba = [((x[a] > t)[y[a] == 1].mean() + (x[a] <= t)[y[a] == 0].mean()) for t in c]
                acc["thr"][b] += x[b] > c[int(np.argmax(np.round(ba, 12)))]
                acc["thr_rate"][b] += x[b] > np.quantile(x[a], 1 - y[a].mean())
                acc["cal"][b] += IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x[a], y[a]).predict(x[b])
                Z = np.c_[x, mu]
                acc["cal_doc"][b] += LogisticRegression(C=1e4, max_iter=2000).fit(Z[a], y[a]).predict_proba(Z[b])[:, 1]
        for k in acc: E[k, d] = acc[k] / 20
    for j, A in enumerate(DET):
        pick = [i[np.abs(X[i, j] - X[i, j].max()) <= 1e-12] for i in ix]
        gain = lambda v: np.mean([v[p].mean() - v[i].mean() for p, i in zip(pick, ix)])
        for (e, B), v in E.items():
            r = ref.loc[(subset, e, A, B)]
            for nm, g in (("dH", gain(y)), ("dP", gain(v))):
                worst[subset, e, nm] = max(worst.get((subset, e, nm), 0), abs(r[nm] - g))
w = pd.Series(worst).unstack(); print((w * 100).round(4).to_string()); print("max abs difference (points):", round(100 * w.max().max(), 6))
