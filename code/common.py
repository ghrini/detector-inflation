"""Shared loading, aggregation and calibration utilities for the analyses."""
import json, os
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
SCORES = os.path.join(ROOT, "results", "scores")
RES = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "paper", "figs")

DETECTORS = ["mc_roberta", "mc_deberta", "mc_ft5", "factcg", "alignscore", "summac_zs", "qwen_judge"]
PRETTY = {
    "mc_roberta": "MiniCheck-RBTA", "mc_deberta": "MiniCheck-DBTA", "mc_ft5": "MiniCheck-FT5",
    "factcg": "FactCG-DBTA", "alignscore": "AlignScore-L", "summac_zs": "SummaC-ZS",
    "qwen_judge": "Qwen2.5-3B judge",
}
# evaluation groups: each group = set of documents with several candidate summaries
GROUPS = {
    "FRANK-CNN/DM": lambda s: (s.dataset == "frank") & (s.subset == "cnndm"),
    "FRANK-XSum": lambda s: (s.dataset == "frank") & (s.subset == "xsum"),
    "RAGTruth": lambda s: s.dataset == "ragtruth",
    "SummEval": lambda s: s.dataset == "summeval",
}


def load_summaries(detectors=DETECTORS, suffix=""):
    rows = [json.loads(l) for l in open(os.path.join(PROC, "summaries.jsonl"), encoding="utf8")]
    s = pd.DataFrame(rows)
    sc = {}
    for d in detectors:
        p = os.path.join(SCORES, f"{d}{suffix}.parquet")
        if d == "qwen_judge" and os.environ.get("JUDGE_SUFFIX"):
            # robustness variant: replace the LLM judge's scores (e.g. Qwen2.5-7B instead of 3B)
            p = os.path.join(SCORES, f"{d}{os.environ['JUDGE_SUFFIX']}.parquet")
        if os.path.exists(p):
            df = pd.read_parquet(p)
            sc[d] = dict(zip(df.pair_id, df.score))
    dets = [d for d in detectors if d in sc]
    if os.environ.get("LABEL_VARIANT") == "lenient":
        # RAGTruth: treat spans annotated as 'implicit_true' (baseless but true) as faithful
        m = s.dataset == "ragtruth"
        s.loc[m, "label"] = [int(all(v)) if len(v) else 1 for v in s.loc[m, "implicit_true"]]
    for d in dets:
        s[f"sent_{d}"] = s.pair_ids.map(lambda ids, m=sc[d]: [m.get(i, np.nan) for i in ids])
        s[f"min_{d}"] = s[f"sent_{d}"].map(lambda v: float(np.min(v)) if len(v) else np.nan)
        s[f"mean_{d}"] = s[f"sent_{d}"].map(lambda v: float(np.mean(v)) if len(v) else np.nan)
    return s, dets


def doc_folds(doc_ids, k=5, seed=0):
    u = np.array(sorted(set(doc_ids)))
    rng = np.random.RandomState(seed)
    rng.shuffle(u)
    return {d: i % k for i, d in enumerate(u)}


class CrossFitCalibrator:
    """Isotonic map score -> P(human faithful), cross-fitted over document folds.

    fit(scores, labels, doc_ids) learns one isotonic model per fold on the other folds.
    predict(scores, doc_ids) applies the model that never saw that document.
    """

    def __init__(self, k=5, seed=0):
        self.k, self.seed = k, seed

    def fit(self, x, y, docs):
        self.fold = doc_folds(docs, self.k, self.seed)
        f = np.array([self.fold[d] for d in docs])
        x, y = np.asarray(x, float), np.asarray(y, float)
        self.models = []
        for i in range(self.k):
            m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            m.fit(x[f != i], y[f != i])
            self.models.append(m)
        return self

    def predict(self, x, docs):
        x = np.asarray(x, float)
        out = np.empty(len(x))
        f = np.array([self.fold[d] for d in docs])
        for i in range(self.k):
            m = f == i
            if m.any():
                out[m] = self.models[i].predict(x[m])
        return out


class CrossFitThreshold:
    """Binary 'judged faithful' estimate 1[score > tau], with tau chosen to maximise balanced accuracy
    on the other document folds (the usual way detectors are deployed, e.g. LLM-AggreFact)."""

    def __init__(self, k=5, seed=0):
        self.k, self.seed = k, seed

    @staticmethod
    def best_tau(x, y):
        cand = np.unique(np.quantile(x, np.linspace(0.005, 0.995, 199)))
        P, N = (y == 1).sum(), (y == 0).sum()
        best, bt = -1, cand[0]
        for t in cand:
            p = x > t
            b = ((p & (y == 1)).sum() / max(P, 1) + (~p & (y == 0)).sum() / max(N, 1)) / 2
            if b > best:
                best, bt = b, t
        return bt

    def fit(self, x, y, docs):
        self.fold = doc_folds(docs, self.k, self.seed)
        f = np.array([self.fold[d] for d in docs])
        x, y = np.asarray(x, float), np.asarray(y, int)
        self.taus = [self.best_tau(x[f != i], y[f != i]) for i in range(self.k)]
        return self

    def predict(self, x, docs):
        x = np.asarray(x, float)
        f = np.array([self.fold[d] for d in docs])
        tau = np.array(self.taus)[f]
        return (x > tau).astype(float)


class FixedThreshold:
    """1[score > 0.5] (0 for SummaC, whose score lies in [-1, 1]); no tuning. Used as a robustness check."""

    def __init__(self, k=5, seed=0, tau=0.5):
        self.tau = tau

    def fit(self, x, y, docs):
        x = np.asarray(x, float)
        if x.min() < -1e-9:
            self.tau = 0.0
        return self

    def predict(self, x, docs):
        return (np.asarray(x, float) > self.tau).astype(float)


class CrossFitRateThreshold(CrossFitThreshold):
    """tau chosen on other folds so that the share judged faithful equals the human faithful rate there
    (removes the 'operating point' component of thresholded overstatement)."""

    @staticmethod
    def best_tau(x, y):
        return float(np.quantile(x, 1.0 - np.mean(y)))


class CrossFitDocCalibrator:
    """Document-aware Platt scaling: logistic regression of h on (score, document-mean score),
    cross-fitted over document folds. Addresses document-level detector effects (Prop. 1 assumption)."""

    def __init__(self, k=5, seed=0):
        self.k, self.seed = k, seed

    @staticmethod
    def feats(x, docs):
        x = np.asarray(x, float)
        s = pd.Series(x).groupby(np.asarray(docs)).transform("mean").values
        return np.c_[x, s]

    def fit(self, x, y, docs):
        from sklearn.linear_model import LogisticRegression
        self.fold = doc_folds(docs, self.k, self.seed)
        f = np.array([self.fold[d] for d in docs])
        X, y = self.feats(x, docs), np.asarray(y, int)
        self.models = [LogisticRegression(C=1e4, max_iter=2000).fit(X[f != i], y[f != i]) for i in range(self.k)]
        return self

    def predict(self, x, docs):
        X = self.feats(x, docs)
        f = np.array([self.fold[d] for d in docs])
        out = np.empty(len(X))
        for i in range(self.k):
            m = f == i
            if m.any():
                out[m] = self.models[i].predict_proba(X[m])[:, 1]
        return out


N_FOLD_SEEDS = int(os.environ.get("FOLD_SEEDS", 20))


def repeated(Est, n=None):
    """Average a cross-fitted estimator over several random fold assignments (the estimate, and hence every gain that is
    linear in it, no longer depends on one particular split). An explicit seed >= 0 gives a single assignment."""
    class Repeated:
        def __init__(self, k=5, seed=None):
            seeds = range(n or N_FOLD_SEEDS) if seed is None else [seed]
            self.models = [Est(k=k, seed=s) for s in seeds]

        def fit(self, x, y, docs):
            for m in self.models:
                m.fit(x, y, docs)
            return self

        def predict(self, x, docs):
            return np.mean([m.predict(x, docs) for m in self.models], axis=0)
    return Repeated


# thr05: fixed threshold, needs no labels (common practice); thr: balanced-accuracy-tuned threshold;
# thr_rate: rate-matched threshold; cal: isotonic calibration; cal_doc: document-aware calibration.
ESTIMATORS = {"thr05": repeated(FixedThreshold, 1), "thr": repeated(CrossFitThreshold), "thr_rate": repeated(CrossFitRateThreshold),
              "cal": repeated(CrossFitCalibrator), "cal_doc": repeated(CrossFitDocCalibrator)}
EST_DELETION = ["thr05", "thr", "cal"]


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    if len(set(y)) < 2:
        return np.nan
    return roc_auc_score(y, s)


def balanced_acc_best(y, s):
    """Balanced accuracy at the best threshold (oracle; for reference only)."""
    y = np.asarray(y); s = np.asarray(s)
    best = 0
    for t in np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99))):
        p = s > t
        tpr = (p & (y == 1)).sum() / max((y == 1).sum(), 1)
        tnr = (~p & (y == 0)).sum() / max((y == 0).sum(), 1)
        best = max(best, (tpr + tnr) / 2)
    return best


def balanced_acc(y, s, t=0.5):
    y = np.asarray(y); p = np.asarray(s) > t
    tpr = (p & (y == 1)).sum() / max((y == 1).sum(), 1)
    tnr = (~p & (y == 0)).sum() / max((y == 0).sum(), 1)
    return (tpr + tnr) / 2
