"""Experiment 2: detect-and-delete correction, scored against sentence-level human labels.

Gate A flags every summary sentence whose score is at or below a threshold tau_A and deletes it.
tau_A is set per group so that A flags a target fraction q of all sentences (comparable across gates).
Because deletion adds no new content, the human label of the edited summary is known exactly:
it is faithful iff every kept sentence is faithful. Edited summaries that become empty are counted
separately (abstentions) and excluded from the before/after comparison.

Reported per (group, gate, q):
  over-correction = share of human-faithful sentences deleted
  error recall    = share of human-unfaithful sentences deleted
  dH              = human faithful rate after - before (non-empty edited summaries)
  dP_B            = evaluator B's calibrated estimate after - before (summary score = min over kept sentences;
                    isotonic calibrator fitted on unedited summaries, cross-fitted over document folds)
Controls: random deletion at the same sentence flag rate, and oracle deletion of exactly the unfaithful sentences.
"""
import argparse, os
import numpy as np
import pandas as pd
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--suffix", default="")
ap.add_argument("--agg", default="min", choices=["min", "mean"])
args = ap.parse_args()
rng = np.random.RandomState(1)
AGG = np.min if args.agg == "min" else np.mean

S, dets = load_summaries(suffix=args.suffix)
rows = []
QS = [0.05, 0.10, 0.20, 0.30]

for gname in ["FRANK-CNN/DM", "FRANK-XSum", "RAGTruth"]:
    G = S[GROUPS[gname](S)].reset_index(drop=True)
    labels = [np.array(l) for l in G.sent_labels]
    docs = G.doc_id.values
    ud = sorted(set(docs)); dpos = {d: i for i, d in enumerate(ud)}
    dix = np.array([dpos[d] for d in docs])
    cals = {(e, B): ESTIMATORS[e](k=5).fit(G[f"{args.agg}_{B}"], G.label, docs) for e in EST_DELETION for B in dets}
    p_before = {k: m.predict(G[f"{args.agg}_{k[1]}"], docs) for k, m in cals.items()}
    sent = {B: [np.array(v) for v in G[f"sent_{B}"]] for B in dets}
    h0 = G.label.values.astype(float)
    n_faith = sum((l == 1).sum() for l in labels); n_unf = sum((l == 0).sum() for l in labels)
    u_rate = n_unf / (n_faith + n_unf)
    sent_txt = list(G.sentences)
    PRON = ("he ", "she ", "it ", "they ", "his ", "her ", "its ", "their ", "this ", "these ", "that ", "those ", "him ", "them ")

    def dangling(keep_masks):
        """Kept sentences that start with a pronoun right after a deleted sentence (possible new coreference error)."""
        n = k = 0
        for txt, m in zip(sent_txt, keep_masks):
            if m.all() or not m.any():
                continue
            for i in range(1, len(m)):
                if m[i]:
                    k += 1
                    n += (not m[i - 1]) and txt[i].strip().lower().startswith(PRON)
        return n / max(k, 1)

    def evaluate(keep_masks, gate, q, tau, draw=0):
        nonempty = np.array([m.any() for m in keep_masks])
        h1 = np.array([float(l[m].all()) if m.any() else np.nan for l, m in zip(labels, keep_masks)])
        over = sum(((~m) & (l == 1)).sum() for l, m in zip(labels, keep_masks)) / n_faith
        rec = sum(((~m) & (l == 0)).sum() for l, m in zip(labels, keep_masks)) / max(n_unf, 1)
        modified = np.mean([(~m).any() for m in keep_masks])
        ne = nonempty
        # per-document aggregation for the bootstrap (documents are the resampling unit)
        def per_doc(v):
            s = np.bincount(dix[ne], weights=v[ne], minlength=len(ud)); c = np.bincount(dix[ne], minlength=len(ud))
            return s, c
        sH1, c = per_doc(np.nan_to_num(h1)); sH0, _ = per_doc(h0)
        bidx = rng.randint(0, len(ud), size=(args.boot, len(ud)))
        cb = c[bidx].sum(1)
        dH_b = (sH1[bidx].sum(1) - sH0[bidx].sum(1)) / cb
        dH = (np.nansum(h1[ne]) - h0[ne].sum()) / ne.sum()
        flag = sum((~m).sum() for m in keep_masks) / (n_faith + n_unf)
        base = dict(group=gname, gate=gate, q=q, tau=tau, draw=draw, flag_rate=flag,
                    over_floor=max(0.0, (flag - u_rate) / (1 - u_rate)), unfaithful_sent_rate=u_rate,
                    dangling=dangling(keep_masks), n_summ=len(G), nonempty=ne.mean(), modified=modified,
                    over_correction=over, error_recall=rec, H_before=h0[ne].mean(), H_after=np.nanmean(h1[ne]),
                    dH=dH, dH_lo=np.percentile(dH_b, 2.5), dH_hi=np.percentile(dH_b, 97.5))
        for (est, B), cal in cals.items():
            sc_after = np.array([AGG(sv[m]) if m.any() else np.nan for sv, m in zip(sent[B], keep_masks)])
            pa = np.full(len(G), np.nan)
            pa[ne] = cal.predict(sc_after[ne], docs[ne])
            pb = p_before[(est, B)]
            sP1, _ = per_doc(np.nan_to_num(pa)); sP0, _ = per_doc(pb)
            dP_b = (sP1[bidx].sum(1) - sP0[bidx].sum(1)) / cb
            dP = (pa[ne].sum() - pb[ne].sum()) / ne.sum()
            r = dict(base, estimator=est, evaluator=B, self_eval=(B == gate), P_before=pb[ne].mean(), P_after=pa[ne].mean(),
                     dP=dP, dP_lo=np.percentile(dP_b, 2.5), dP_hi=np.percentile(dP_b, 97.5),
                     infl=dP - dH, infl_lo=np.percentile(dP_b - dH_b, 2.5), infl_hi=np.percentile(dP_b - dH_b, 97.5),
                     ratio=dP / dH if dH > 0 else np.nan)
            rows.append(r)

    for A in dets:
        allsc = np.concatenate(sent[A])
        for q in QS:
            tau = float(np.quantile(allsc, q))
            masks = [sv > tau for sv in sent[A]]
            evaluate(masks, A, q, tau)
    # controls
    for q in QS:
        for k in range(20):
            masks = [rng.rand(len(l)) >= q for l in labels]
            evaluate(masks, "random", q, np.nan, draw=k)
    evaluate([l == 1 for l in labels], "oracle", float(n_unf / (n_faith + n_unf)), np.nan)
    print(gname, "done")

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, f"deletion_{args.agg}{args.suffix}{os.environ.get('OUT_TAG', '')}.csv"), index=False)
pd.set_option("display.width", 250)
v = out[(out.self_eval) | (out.gate.isin(["random", "oracle"]) & (out.evaluator == out.evaluator.iloc[0]))]
print(v[["group", "estimator", "gate", "q", "over_correction", "error_recall", "nonempty", "H_before", "H_after", "dH", "dP", "ratio"]].round(3).to_string())
