"""Extra controls.

1. Similar-quality candidate pools (RAGTruth): selection between two systems of similar faithfulness, where a
   detector cannot win by recognising the better system.
2. Contamination check (RAGTruth): selection results on the official test split (used by LLM-AggreFact)
   versus the train split.
3. Side effects of selection (SummEval): relevance, coherence, fluency and length of selected summaries.
Outputs results/extra_pools.csv, results/extra_split.csv, results/extra_summeval.csv
"""
import os
import numpy as np
import pandas as pd
from common import *

S, dets = load_summaries()
EST = ["thr05", "thr", "cal"]


def add_estimates(G):
    for est in EST:
        for B in dets:
            m = ESTIMATORS[est](k=5).fit(G[f"min_{B}"], G.label, G.doc_id)
            G[f"{est}_{B}"] = m.predict(G[f"min_{B}"], G.doc_id)
    return G


def selection_stats(G, tag):
    """Self and cross-family overstatement for best-of-K selection within each document of G."""
    out = []
    by = [g for _, g in G.groupby("doc_id") if len(g) >= 2]
    H = [g.label.values.astype(float) for g in by]
    for A in dets:
        W = []
        for g in by:
            s = g[f"min_{A}"].values
            m = np.isclose(s, s.max(), rtol=0, atol=1e-12); W.append(m / m.sum())
        dH = np.mean([np.sum(w * h) - h.mean() for w, h in zip(W, H)])
        for est in EST:
            for B in dets:
                P = [g[f"{est}_{B}"].values for g in by]
                dP = np.mean([np.sum(w * p) - p.mean() for w, p in zip(W, P)])
                kind = "self" if A == B else ("family" if FAMILY[A] == FAMILY[B] else "cross")
                out.append(dict(subset=tag, selector=A, evaluator=B, estimator=est, kind=kind, n_docs=len(by),
                                H_rand=np.mean([h.mean() for h in H]), dH=dH, dP=dP,
                                ratio=dP / dH if dH > 0 else np.nan))
    return out


FAMILY = {"mc_roberta": "MiniCheck", "mc_deberta": "MiniCheck", "mc_ft5": "MiniCheck", "factcg": "FactCG",
          "alignscore": "AlignScore", "summac_zs": "SummaC", "qwen_judge": "LLM"}

# ---------------------------------------------------------------- 1 + 2: RAGTruth
R = add_estimates(S[GROUPS["RAGTruth"](S)].copy())
print("RAGTruth faithful rate by system:\n", R.groupby("system").label.mean().round(3))
pools = {"GPT-3.5 vs GPT-4": ["gpt-3.5-turbo-0613", "gpt-4-0613"],
         "Llama-2-13B vs 70B": ["llama-2-13b-chat", "llama-2-70b-chat"],
         "Llama-2-7B vs Mistral-7B": ["llama-2-7b-chat", "mistral-7B-instruct"]}
rows = selection_stats(R, "all six systems")
for name, systems in pools.items():
    rows += selection_stats(R[R.system.isin(systems)], name)
P = pd.DataFrame(rows)
P.to_csv(os.path.join(RES, "extra_pools.csv"), index=False)
print(P.groupby(["subset", "estimator", "kind"]).ratio.median().unstack().round(2))
print(P[P.kind == "self"].groupby("subset")[["H_rand", "dH"]].mean().round(3))

rows = []
for split in ["train", "test"]:
    rows += selection_stats(R[R.split == split], split)
SP = pd.DataFrame(rows)
SP.to_csv(os.path.join(RES, "extra_split.csv"), index=False)
print(SP.groupby(["subset", "estimator", "kind"]).ratio.median().unstack().round(2))

# ---------------------------------------------------------------- 3: SummEval side effects
se = pd.read_parquet(os.path.join(ROOT, "data", "summeval.parquet"))
extra = {}
for _, row in se.iterrows():
    for k in range(len(row["machine_summaries"])):
        extra[f"summeval-{row['id']}-{k}"] = dict(relevance=float(row["relevance"][k]), coherence=float(row["coherence"][k]),
                                                  fluency=float(row["fluency"][k]), consistency=float(row["consistency"][k]),
                                                  words=len(row["machine_summaries"][k].split()))
E = S[GROUPS["SummEval"](S)].copy()
for c in ["relevance", "coherence", "fluency", "consistency", "words"]:
    E[c] = E.uid.map(lambda u: extra[u][c])
rows = []
for A in dets + ["oracle"]:
    sel = []
    for _, g in E.groupby("doc_id"):
        s = g.label.values.astype(float) if A == "oracle" else g[f"min_{A}"].values
        m = np.isclose(s, s.max(), rtol=0, atol=1e-12); w = m / m.sum()
        sel.append({c: np.sum(w * g[c].values) - g[c].mean() for c in ["relevance", "coherence", "fluency", "consistency", "words"]})
    d = pd.DataFrame(sel).mean().to_dict()
    d["selector"] = A
    rows.append(d)
SE = pd.DataFrame(rows)
SE.to_csv(os.path.join(RES, "extra_summeval.csv"), index=False)
print("SummEval: change (selected - random) in human ratings (1-5) and length (words)\n", SE.round(3).to_string())
