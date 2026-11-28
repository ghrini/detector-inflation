"""Build every figure, table and quoted number of the paper from the results CSVs.

Writes figs/*.pdf, paper/tables/*.tex and paper/numbers.tex (LaTeX macros for every number quoted in the text),
so the text cannot drift from the data.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

PAPER = os.path.join(ROOT, "paper")
TAB = os.path.join(PAPER, "tables")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titlesize": 8.5, "legend.fontsize": 7})
FAMILY = {"mc_roberta": "MiniCheck", "mc_deberta": "MiniCheck", "mc_ft5": "MiniCheck", "factcg": "FactCG",
          "alignscore": "AlignScore", "summac_zs": "SummaC", "qwen_judge": "LLM"}
C_HUM, C_05, C_THR, C_RATE, C_CAL = "#222222", "#E69F00", "#D55E00", "#CC79A7", "#0072B2"  # Okabe-Ito
EST_LAB = {"thr05": "fixed 0.5", "thr": "tuned", "thr_rate": "rate-matched", "cal": "calibrated", "cal_doc": "doc-aware cal."}
macros = {}


def mac(name, val, fmt="{:.1f}"):
    v = fmt.format(val) if not isinstance(val, str) else val
    macros[name] = "\\ensuremath{-}" + v[1:] if v[:1] == "-" and v[1:2].isdigit() else v


def pct(x):
    return 100 * x


def kind_of(a, b):
    return "self" if a == b else ("family" if FAMILY[a] == FAMILY[b] else "cross")


sel = pd.read_csv(os.path.join(RES, "selection_min.csv"))
ens = sel[sel.evaluator == "ens_heldout"].copy()
sel = sel[sel.evaluator != "ens_heldout"].copy()
dele = pd.read_csv(os.path.join(RES, "deletion_min.csv"))
meta = pd.read_csv(os.path.join(RES, "meta.csv"))
dets = [d for d in DETECTORS if d in set(sel.selector)]
sel["kind"] = [kind_of(a, b) for a, b in zip(sel.selector, sel.evaluator)]
G_ORDER = ["FRANK-CNN/DM", "FRANK-XSum", "SummEval", "RAGTruth"]
GKEY = {"FRANK-CNN/DM": "FC", "FRANK-XSum": "FX", "SummEval": "SE", "RAGTruth": "RT"}
EKEY = {"thr05": "Fix", "thr": "Tun", "thr_rate": "Rate", "cal": "Cal", "cal_doc": "Doc"}
KKEY = {"self": "Self", "family": "Fam", "cross": "Cross"}
# Overstatement ratios are only meaningful when the human gain is clearly positive: ratio summaries use settings whose
# selector has a 95% bootstrap interval for the human gain above zero (additive inflation is reported for all settings).
sel["sig_gain"] = sel.dH_lo > 0
SELR = sel[sel.sig_gain]
POOLED = SELR[SELR.group != "FRANK-XSum"]   # pooled ratios also exclude FRANK-XSum (5% base rate)
mac("NSigSettings", int(POOLED[(POOLED.estimator == "cal") & (POOLED.kind == "self")].shape[0]), "{:d}")
mac("NDet", len(dets), "{:d}")

# ------------------------------------------------------------------ Table 1: data
S, _ = load_summaries(detectors=[])
rows = []
for g in G_ORDER:
    X = S[GROUPS[g](S)]
    sl = X.sent_labels.dropna()
    rows.append(dict(g=g, docs=X.doc_id.nunique(), K=X.groupby("doc_id").size().mean(), summ=len(X),
                     sent=int(sum(len(v) for v in X.sentences)), fr=pct(X.label.mean()),
                     sfr=pct(np.mean([l for v in sl for l in v])) if len(sl) == len(X) else np.nan))
T1 = pd.DataFrame(rows)
src = {"FRANK-CNN/DM": "5 pre-2021 systems", "FRANK-XSum": "4 pre-2021 systems", "SummEval": "16 pre-2021 systems",
       "RAGTruth": "6 LLMs (2023)"}
with open(os.path.join(TAB, "data.tex"), "w") as f:
    for r in T1.itertuples():
        sfr = "--" if np.isnan(r.sfr) else f"{r.sfr:.1f}"
        f.write(f"{r.g} & {src[r.g]} & {r.docs} & {r.K:.0f} & {r.summ:,} & {r.sent:,} & {r.fr:.1f} & {sfr} \\\\\n")
mac("NDocsTotal", T1.docs.sum(), "{:,}"); mac("NSummTotal", T1.summ.sum(), "{:,}"); mac("NSentTotal", T1.sent.sum(), "{:,}")
for r in T1.itertuples():
    mac(f"FaithRate{GKEY[r.g]}", r.fr)
    if not np.isnan(r.sfr):
        mac(f"UnfSentRate{GKEY[r.g]}", 100 - r.sfr)

# ------------------------------------------------------------------ Table 2: detector quality + clustering
with open(os.path.join(TAB, "meta.tex"), "w") as f:
    for d in dets:
        cells = []
        for g in G_ORDER:
            cells.append(f"{meta[(meta.group == g) & (meta.detector == d)].auroc_summ.iloc[0]:.2f}")
        for g in ["FRANK-CNN/DM", "RAGTruth"]:
            cells.append(f"{meta[(meta.group == g) & (meta.detector == d)].auroc_sent.iloc[0]:.2f}")
        icc_rt = meta[(meta.group == "RAGTruth") & (meta.detector == d)].icc_score.iloc[0]
        f.write(f"{PRETTY[d]} & " + " & ".join(cells) + f" & {icc_rt:.2f} \\\\\n")
for g in G_ORDER:
    m = meta[meta.group == g]
    mac(f"AurocMin{GKEY[g]}", m.auroc_summ.min(), "{:.2f}"); mac(f"AurocMax{GKEY[g]}", m.auroc_summ.max(), "{:.2f}")
    mac(f"IccLabel{GKEY[g]}", m.icc_label.iloc[0], "{:.2f}")
    mac(f"IccScoreMin{GKEY[g]}", m.icc_score.min(), "{:.2f}"); mac(f"IccScoreMax{GKEY[g]}", m.icc_score.max(), "{:.2f}")
    mac(f"IccScoreMed{GKEY[g]}", m.icc_score.median(), "{:.2f}")

# label-conditional within-document score correlations
cc = {}
for g in G_ORDER:
    C = pd.read_csv(os.path.join(RES, f"condcorr_{g.replace('/', '_')}.csv"), index_col=0).loc[dets, dets]
    v = {"family": [], "cross": []}
    for i, a in enumerate(dets):
        for b in dets[i + 1:]:
            v["family" if FAMILY[a] == FAMILY[b] else "cross"].append(C.loc[a, b])
    cc[g] = {k: (np.mean(x) if x else np.nan) for k, x in v.items()}
mac("CondCorrFamilyMean", np.nanmean([cc[g]["family"] for g in G_ORDER]), "{:.2f}")
mac("CondCorrCrossMean", np.nanmean([cc[g]["cross"] for g in G_ORDER]), "{:.2f}")
mac("CondCorrFamilyRT", cc["RAGTruth"]["family"], "{:.2f}"); mac("CondCorrCrossRT", cc["RAGTruth"]["cross"], "{:.2f}")
_v = []
for g in G_ORDER:
    C = pd.read_csv(os.path.join(RES, f"condcorr_{g.replace('/', '_')}.csv"), index_col=0).loc[dets, dets]
    _d = [d for d in dets if d != "summac_zs"]
    _v.append(np.mean([C.loc[a, b] for i, a in enumerate(_d) for b in _d[i + 1:] if FAMILY[a] != FAMILY[b]]))
mac("CondCorrCrossNoSCMean", np.mean(_v), "{:.2f}")

# ------------------------------------------------------------------ Table 3: selection summary
best = pd.read_csv(os.path.join(RES, "best_system_min.csv")).set_index("group")
lines = []
for g in G_ORDER:
    X = sel[sel.group == g]
    base = X[X.self_eval & (X.estimator == "cal")]
    hg = pct(base.dH)
    fm = lambda v: f"{v:.1f}".replace("-", "$-$")
    row = [g, f"{X.K_mean.iloc[0]:.0f}", f"{pct(X.H_rand.iloc[0]):.1f}", f"{fm(hg.min())}--{fm(hg.max())}",
           f"{pct(best.loc[g, 'best_system_gain']):.1f}", f"{pct(X.oracle_gain.iloc[0]):.1f}"]
    XR = X[X.sig_gain]
    for est, kind in [("thr05", "self"), ("thr", "self"), ("thr_rate", "self"), ("cal", "self"),
                      ("thr05", "cross"), ("thr", "cross"), ("cal", "cross")]:
        r = XR[(XR.estimator == est) & (XR.kind == kind)].ratio.dropna()
        row.append(f"{r.median():.2f}" if len(r) else "--")
    lines.append(" & ".join(row) + " \\\\")
    mac(f"HumanGainMin{GKEY[g]}", hg.min()); mac(f"HumanGainMax{GKEY[g]}", hg.max()); mac(f"HumanGainMed{GKEY[g]}", hg.median())
    mac(f"HumanGainLoMin{GKEY[g]}", pct(base.dH_lo.min()))
    mac(f"OracleGain{GKEY[g]}", pct(X.oracle_gain.iloc[0])); mac(f"RandRate{GKEY[g]}", pct(X.H_rand.iloc[0]))
    mac(f"BestSysGain{GKEY[g]}", pct(best.loc[g, "best_system_gain"]))
    mac(f"NSelBeatBest{GKEY[g]}", int((base.dH > best.loc[g, "best_system_gain"]).sum()), "{:d}")
    for est in ESTIMATORS:
        for kind in ["self", "family", "cross"]:
            Y = XR[(XR.estimator == est) & (XR.kind == kind)]
            if len(Y.ratio.dropna()):
                mac(f"R{EKEY[est]}{KKEY[kind]}{GKEY[g]}", Y.ratio.median(), "{:.2f}")
                mac(f"I{EKEY[est]}{KKEY[kind]}{GKEY[g]}", pct(Y.infl.median()))
open(os.path.join(TAB, "selection.tex"), "w").write("\n".join(lines) + "\n")
mac("NSelPosGain", int((sel[sel.self_eval & (sel.estimator == 'cal')].dH_lo > 0).sum()), "{:d}")
_ns = sel[sel.self_eval & (sel.estimator == "cal") & (sel.dH_lo <= 0)]
_by = {}
for r in _ns.itertuples():
    _by.setdefault(PRETTY[r.selector], []).append(r.group)
mac("SelNotSig", "; ".join(f"{k} on {', '.join(v)}" for k, v in _by.items()) or "none", "{}")
mac("NSelTotal", int(len(sel[sel.self_eval & (sel.estimator == 'cal')])), "{:d}")
# pooled (excl. FRANK-XSum)
for est in ESTIMATORS:
    for kind in ["self", "family", "cross"]:
        Y = POOLED[(POOLED.estimator == est) & (POOLED.kind == kind)]
        r = Y.ratio.dropna()
        if not len(r):
            continue
        k = f"{EKEY[est]}{KKEY[kind]}"
        mac(f"R{k}Pooled", r.median(), "{:.2f}")
        mac(f"R{k}QLo", r.quantile(0.25), "{:.2f}"); mac(f"R{k}QHi", r.quantile(0.75), "{:.2f}")
        mac(f"I{k}Pooled", pct(Y.infl.median()))
        mac(f"FracAbove{k}", 100 * np.mean(r > 1), "{:.0f}")
        mac(f"FracSigOver{k}", 100 * np.mean(Y.infl_lo > 0), "{:.0f}")
        mac(f"FracSigUnder{k}", 100 * np.mean(Y.infl_hi < 0), "{:.0f}")
        mac(f"N{k}", len(Y), "{:d}")
# XSum additive inflation (excluded from ratio summaries)
XS = sel[(sel.group == "FRANK-XSum")]
for est in ["thr05", "thr", "cal"]:
    mac(f"I{EKEY[est]}SelfFX", pct(XS[(XS.estimator == est) & XS.self_eval].infl.median()))
# ensemble of held-out evaluators
ens = ens.merge(sel[sel.self_eval & (sel.estimator == "cal")][["group", "selector", "sig_gain"]], on=["group", "selector"])
E_ = ens[(ens.group != "FRANK-XSum") & ens.sig_gain]
for est in ESTIMATORS:
    r = E_[E_.estimator == est].ratio.dropna()
    if len(r):
        mac(f"REns{EKEY[est]}Pooled", r.median(), "{:.2f}")

# headline example: pre-specified selector MiniCheck-FT5 (the MiniCheck authors' recommended small model)
HS = "mc_ft5" if "mc_ft5" in dets else dets[0]
mac("HeadSel", PRETTY[HS], "{}")
hb = sel[(sel.group == "RAGTruth") & (sel.selector == HS) & sel.self_eval]
mac("HeadRand", pct(hb.H_rand.iloc[0])); mac("HeadSelRate", pct(hb.H_sel.iloc[0])); mac("HeadGain", pct(hb.dH.iloc[0]))
for est in ["thr05", "thr", "thr_rate", "cal"]:
    h = hb[hb.estimator == est].iloc[0]
    mac(f"Head{EKEY[est]}Gain", pct(h.dP)); mac(f"Head{EKEY[est]}R", h.ratio, "{:.2f}")

# ------------------------------------------------------------------ operating-point check (Cor. 1c)
# Prop. 1(b): with independent candidates a thresholded self-estimate with judged-faithful share u has expected gain
# f_K(u) = (1-u) - (1-u)^K; it overstates more than the rate-matched one iff f_K(u) > f_K(human rate).
S_all, _ = load_summaries()
fK = lambda u, K: (1 - u) - (1 - u) ** K
CO = pd.read_csv(os.path.join(RES, "checks_operating_point.csv"))
agree, total, rows_op = 0, 0, []
for r_ in CO[CO.sig & CO.estimator.isin(["thr05", "thr"])].itertuples():
    ok = (fK(r_.share, r_.K) > fK(r_.p, r_.K)) == (r_.r > r_.r_rate)
    agree += ok; total += 1
    rows_op.append(dict(group=r_.group, selector=r_.selector, estimator=r_.estimator, share=r_.share, human=r_.p, r_est=r_.r, r_rate=r_.r_rate, agree=ok))
for g in G_ORDER:
    z = CO[CO.sig & (CO.group == g)]
    mac(f"ExactErr{GKEY[g]}", 100 * (z.dP / z.dP_formula - 1).abs().median(), "{:.0f}")
mac("NoiseGain", 100 * fK(0.70, 6))
pd.DataFrame(rows_op).to_csv(os.path.join(RES, "operating_point_check.csv"), index=False)
# how often the fold assignment alone changes headline medians is logged by fold_sensitivity.py
assert agree == total, "text says the prediction holds in all settings"
mac("OpAgree", agree, "{:d}"); mac("OpTotal", total, "{:d}")
_ex = [r for r in rows_op if not r["agree"]]
if len(_ex) == 1:
    e_ = _ex[0]
    mac("OpExc", f"{PRETTY[e_['selector']]}, {EST_LAB[e_['estimator']]} threshold, {e_['group']}", "{}")
    mac("OpExcShare", 100 * e_["share"]); mac("OpExcHuman", 100 * e_["human"])

# ------------------------------------------------------------------ prediction accuracy (Prop. 2)
Q = SELR[(SELR.group != "FRANK-XSum") & SELR.ratio.notna() & (SELR.dH > 0.02) & SELR.estimator.isin(["thr05", "thr", "thr_rate", "cal"])].copy()
for col, tag in [("ratio_pred", "Rank"), ("ratio_pred_raw", "Raw"), ("oos_pred", "Oos")]:
    obs = Q.oos_obs if tag == "Oos" else Q.ratio
    ok = (Q[col] > 0) & (obs > 0)
    lr, lp = np.log(obs[ok]), np.log(Q[col][ok])
    mac(f"Pred{tag}Corr", np.corrcoef(lr, lp)[0, 1], "{:.2f}")
    mac(f"Pred{tag}MedAbsLog", np.median(np.abs(lr - lp)), "{:.2f}")
    mac(f"Pred{tag}WithinTwenty", 100 * np.mean(np.abs(lr - lp) < np.log(1.2)), "{:.0f}")
    mac(f"Pred{tag}N", int(ok.sum()), "{:d}")
    for est in ["thr05", "thr", "cal"]:
        m = ok & (Q.estimator == est)
        if m.sum() > 3:
            mac(f"Pred{tag}Corr{EKEY[est]}", np.corrcoef(np.log(obs[m]), np.log(Q[col][m]))[0, 1], "{:.2f}")
mac("PredN", int(len(Q)), "{:d}")
mac("PredOosSplitMedErr", Q.oos_mae_log.median(), "{:.2f}")
_Qn = Q[(Q.evaluator != "summac_zs") & (Q.ratio > 0) & (Q.ratio_pred > 0)]
mac("PredNoSCCorr", np.corrcoef(np.log(_Qn.ratio), np.log(_Qn.ratio_pred))[0, 1], "{:.2f}")
mac("PredNoSCMedAbsLog", np.median(np.abs(np.log(_Qn.ratio) - np.log(_Qn.ratio_pred))), "{:.2f}")
mac("PredNSC", int(((Q.evaluator == "summac_zs") & (Q.ratio > 0) & (Q.ratio_pred > 0)).sum()), "{:d}")
for est in ["thr05", "thr", "cal"]:
    _m = _Qn[_Qn.estimator == est]
    mac(f"PredNoSCCorr{EKEY[est]}", np.corrcoef(np.log(_m.ratio), np.log(_m.ratio_pred))[0, 1], "{:.2f}")
for est in ["thr05", "thr", "cal"]:
    X_ = Q[Q.self_eval & (Q.estimator == est) & (Q.ratio > 0) & (Q.ratio_pred > 0)]
    if len(X_) > 3:
        mac(f"PredSelfCorr{EKEY[est]}", np.corrcoef(np.log(X_.ratio), np.log(X_.ratio_pred))[0, 1], "{:.2f}")

_Qb = Q[(Q.ratio > 0) & (Q.ratio_pred > 0)]; _ly = np.log(_Qb.ratio)
for keys, tag in [(["estimator"], "Est"), (["estimator", "kind", "group"], "Full")]:
    e_ = []
    for _, r_ in _Qb.iterrows():
        m_ = _Qb.selector != r_.selector
        for k_ in keys:
            m_ &= _Qb[k_] == r_[k_]
        if m_.any():
            e_.append(abs(np.log(r_.ratio) - _ly[m_].median()))
    mac(f"PredBase{tag}", np.median(e_), "{:.2f}")
for est in ["thr_rate"]:
    m_ = _Qb.estimator == est
    mac("PredRankCorrRate", np.corrcoef(_ly[m_], np.log(_Qb.ratio_pred[m_]))[0, 1], "{:.2f}")
_x = _Qb[(_Qb.group == "RAGTruth") & _Qb.self_eval & (_Qb.estimator == "thr05")]
mac("PredFixSelfRTPred", _x.ratio_pred.median(), "{:.2f}"); mac("PredFixSelfRTObs", _x.ratio.median(), "{:.2f}")
fig, ax0 = plt.subplots(1, 1, figsize=(3.1, 2.8))
axes = [ax0]
for ax, (col, obscol, title) in zip(axes, [("ratio_pred", "ratio", "")]):
    for est, colr, mk in [("thr05", C_05, "^"), ("thr", C_THR, "o"), ("thr_rate", C_RATE, "D"), ("cal", C_CAL, "s")]:
        X = Q[Q.estimator == est]
        ax.scatter(X[col], X[obscol], s=7, c=colr, marker=mk, alpha=0.6, lw=0, label=EST_LAB[est])
    _pos = Q[(Q[col] > 0) & (Q[obscol] > 0)]
    lo = min(0.15, 0.8 * min(_pos[col].min(), _pos[obscol].min())); hi = max(6, 1.2 * max(_pos[col].max(), _pos[obscol].max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    tk = [t for t in [0.01, 0.03, 0.1, 0.25, 0.5, 1, 2, 4] if lo <= t <= hi]
    ax.minorticks_off(); ax.set_xticks(tk); ax.set_xticklabels([str(t) for t in tk]); ax.set_yticks(tk); ax.set_yticklabels([str(t) for t in tk])
    ax.set_xlabel("Predicted by covariance ratio (Eq. 2)"); ax.set_title(title)
axes[0].set_ylabel("Observed overstatement $\\Delta_B/\\Delta_H$"); axes[0].legend(frameon=False, loc="upper left", fontsize=6)
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "fig_prediction.pdf"), bbox_inches="tight"); plt.close()

# ------------------------------------------------------------------ Figure 1: headline (points)
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.15))
cats = [("human", None, None, C_HUM), ("self: fixed", "thr05", "self", C_05), ("self: tuned", "thr", "self", C_THR),
        ("self: rate-matched", "thr_rate", "self", C_RATE),
        ("self: calibrated", "cal", "self", C_CAL), ("cross: fixed", "thr05", "cross", C_05), ("cross: calibrated", "cal", "cross", C_CAL)]
for ax, g in zip(axes, ["FRANK-CNN/DM", "SummEval", "RAGTruth"]):
    X = sel[sel.group == g]
    for i, (lab, est, kind, col) in enumerate(cats):
        if est is None:
            v = pct(X[X.self_eval & (X.estimator == "cal")].dH)
        else:
            v = pct(X[(X.estimator == est) & (X.kind == kind)].dP)
        ax.bar(i, v.median(), color=col, alpha=0.45 if kind == "cross" else 1.0, width=0.75)
        ax.errorbar(i, v.median(), yerr=[[v.median() - v.quantile(0.1)], [v.quantile(0.9) - v.median()]], color="k", lw=0.7, capsize=1.5)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[0] for c in cats], fontsize=6, rotation=40, ha="right")
    ax.set_title(f"{g} (best of {X.K_mean.iloc[0]:.0f})"); ax.axhline(0, color="k", lw=0.5)
axes[0].set_ylabel("Gain in faithful rate (pts)")
plt.tight_layout(); plt.savefig(os.path.join(FIGS, "fig_headline.pdf"), bbox_inches="tight"); plt.close()

# ------------------------------------------------------------------ Figure 2: heatmaps
for g in ["RAGTruth", "SummEval", "FRANK-CNN/DM"]:
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.9))
    for ax, est in zip(axes, ["thr05", "thr", "cal"]):
        X = sel[(sel.group == g) & (sel.estimator == est)]
        M = X.pivot(index="selector", columns="evaluator", values="ratio").loc[dets, dets]
        sig = X.drop_duplicates("selector").set_index("selector").sig_gain.reindex(dets).values
        Mv = np.where(sig[:, None], M.values, np.nan)
        im = ax.imshow(np.log2(np.clip(Mv, 0.2, 8)), cmap="RdBu_r", vmin=-1.6, vmax=1.6)
        for i in range(len(dets)):
            for j in range(len(dets)):
                v = M.values[i, j]
                if not sig[i]:
                    ax.text(j, i, "n.s.", ha="center", va="center", fontsize=5.4, color="grey"); continue
                ax.text(j, i, f"{v:.1f}" if v >= 10 else f"{v:.2f}", ha="center", va="center", fontsize=5.9,
                        color="white" if abs(np.log2(max(v, 1e-3))) > 1.0 else "black")
        ax.set_xticks(range(len(dets))); ax.set_xticklabels([PRETTY[d] for d in dets], rotation=50, ha="right", fontsize=6)
        ax.set_yticks(range(len(dets))); ax.set_yticklabels([PRETTY[d] for d in dets] if est == "thr05" else [], fontsize=6)
        ax.set_title(f"{EST_LAB[est]} estimate"); ax.set_xlabel("Evaluator B", fontsize=6.5)
        if est == "thr05":
            ax.set_ylabel("Selector A", fontsize=6.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_ticks(np.log2([0.5, 0.71, 1, 1.41, 2, 3])); cb.set_ticklabels(["0.5", "0.71", "1", "1.41", "2", "3"])
    cb.set_label("$\\Delta_B/\\Delta_H$", fontsize=7)
    plt.savefig(os.path.join(FIGS, f"fig_heatmap_{GKEY[g]}.pdf"), bbox_inches="tight"); plt.close()

# ------------------------------------------------------------------ Figure: K scaling
KS = pd.read_csv(os.path.join(RES, "selection_K_min.csv"))
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.0))
_sigK = set(map(tuple, sel[sel.self_eval & (sel.estimator == "cal") & sel.sig_gain][["group", "selector"]].values))
for ax, g in zip(axes, ["FRANK-CNN/DM", "RAGTruth", "SummEval"]):
    X = KS[KS.group == g]
    sx = X[X.selector == X.evaluator]
    sx = sx[[(g, a) in _sigK for a in sx.selector]]
    h = sx.groupby("K").dH.mean()
    ax.plot(h.index, pct(h), "-", color=C_HUM, label="human", lw=1.5)
    for est, col in [("thr05", C_05), ("thr", C_THR), ("cal", C_CAL)]:
        v = sx[sx.estimator == est].groupby("K").dP.mean()
        ax.plot(v.index, pct(v), "-", color=col, label=f"self, {EST_LAB[est]}")
    ax.set_title(g); ax.set_xlabel("Candidates per document K")
axes[0].set_ylabel("Gain in faithful rate (pts)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig(os.path.join(FIGS, "fig_K.pdf"), bbox_inches="tight"); plt.close()
_sig = set(map(tuple, sel[sel.self_eval & (sel.estimator == "cal") & sel.sig_gain][["group", "selector"]].values))
for g in ["RAGTruth", "SummEval", "FRANK-CNN/DM"]:
    k = KS[(KS.group == g) & (KS.selector == KS.evaluator)]
    k = k[[(g, a) in _sig for a in k.selector]]
    for est in ["thr05", "thr", "cal"]:
        rr = k[k.estimator == est].groupby("K").dP.mean() / k[k.estimator == est].groupby("K").dH.mean()
        mac(f"KRatio{EKEY[est]}Min{GKEY[g]}", rr.min(), "{:.2f}"); mac(f"KRatio{EKEY[est]}Max{GKEY[g]}", rr.max(), "{:.2f}")
        mac(f"KRatio{EKEY[est]}KTwo{GKEY[g]}", rr.loc[2], "{:.2f}")
        if 4 in rr.index:
            mac(f"KRatio{EKEY[est]}KFour{GKEY[g]}", rr.loc[4], "{:.2f}")
        mac(f"KRatio{EKEY[est]}KLast{GKEY[g]}", rr.iloc[-1], "{:.2f}")
    mac(f"KMax{GKEY[g]}", int(k.K.max()), "{:d}")

# ------------------------------------------------------------------ Table: similar-quality pools + contamination split
P = pd.read_csv(os.path.join(RES, "extra_pools.csv"))
P = P[P.selector.isin(dets) & P.evaluator.isin(dets)]
P["kind"] = [kind_of(a, b) for a, b in zip(P.selector, P.evaluator)]
lines = []
order = ["all six systems", "Llama-2-7B vs Mistral-7B", "Llama-2-13B vs 70B", "GPT-3.5 vs GPT-4"]
PK = {"all six systems": "All", "Llama-2-7B vs Mistral-7B": "Small", "Llama-2-13B vs 70B": "Llama", "GPT-3.5 vs GPT-4": "Gpt"}
for name in order:
    X = P[P.subset == name]
    s = X[X.kind == "self"]
    cells = [name, f"{s.n_docs.iloc[0]}", f"{pct(s.H_rand.mean()):.1f}", f"{pct(s[s.estimator == 'cal'].dH.median()):+.1f}"]
    for est in ["thr05", "thr", "cal"]:
        cells.append(f"{pct(s[s.estimator == est].dP.median()):+.1f}")
        mac(f"Pool{PK[name]}D{EKEY[est]}", pct(s[s.estimator == est].dP.median()))
        mac(f"Pool{PK[name]}R{EKEY[est]}", s[s.estimator == est].ratio.median(), "{:.1f}")
    cells.append(f"{pct(X[(X.kind == 'cross') & (X.estimator == 'thr05')].dP.median()):+.1f}")
    mac(f"Pool{PK[name]}Gain", pct(s[s.estimator == 'cal'].dH.median())); mac(f"Pool{PK[name]}Rand", pct(s.H_rand.mean()))
    lines.append(" & ".join(cells) + " \\\\")
open(os.path.join(TAB, "pools.tex"), "w").write("\n".join(lines) + "\n")
SP = pd.read_csv(os.path.join(RES, "extra_split.csv"))
SP = SP[SP.selector.isin(dets) & SP.evaluator.isin(dets)]
SP["kind"] = [kind_of(a, b) for a, b in zip(SP.selector, SP.evaluator)]
for split in ["train", "test"]:
    for est in ["thr05", "thr", "cal"]:
        v = SP[(SP.subset == split) & (SP.estimator == est) & (SP.kind == "self")].ratio
        mac(f"Split{split.capitalize()}R{EKEY[est]}", v.median(), "{:.2f}")
    mac(f"Split{split.capitalize()}NDocs", int(SP[SP.subset == split].n_docs.iloc[0]), "{:d}")

# SummEval side effects
SEx = pd.read_csv(os.path.join(RES, "extra_summeval.csv"))
D_ = SEx[SEx.selector.isin(dets)]
for c in ["relevance", "coherence", "fluency", "words"]:
    mac(f"SeSide{c.capitalize()}Min", D_[c].min(), "{:+.2f}" if c != "words" else "{:+.1f}")
    mac(f"SeSide{c.capitalize()}Max", D_[c].max(), "{:+.2f}" if c != "words" else "{:+.1f}")

# ------------------------------------------------------------------ Figure + Table: detect-and-delete
D = dele.copy()
D = D[D.gate.isin(dets + ["random", "oracle"])]
Dr = D[D.gate == "random"].groupby(["group", "q", "estimator", "evaluator"], as_index=False).mean(numeric_only=True)
Dr["gate"] = "random"; Dr["self_eval"] = False
D = pd.concat([D[D.gate != "random"], Dr], ignore_index=True)
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3))
for ax, g in zip(axes, ["FRANK-CNN/DM", "RAGTruth"]):
    X = D[(D.group == g) & (D.evaluator == dets[0]) & (D.estimator == "cal")]
    for gate in dets:
        Y = X[X.gate == gate].sort_values("q")
        ax.plot(pct(Y.over_correction), pct(Y.dH), "-o", ms=2.5, lw=0.9, label=PRETTY[gate])
    Y = X[X.gate == "random"].sort_values("q")
    ax.plot(pct(Y.over_correction), pct(Y.dH), ":", color="grey", lw=1.2, label="random deletion")
    O = X[X.gate == "oracle"].iloc[0]
    ax.scatter([0], [pct(O.dH)], marker="*", color="k", s=30, zorder=5, label="oracle deletion")
    ax.set_title(g); ax.set_xlabel("Over-correction: faithful sentences deleted (%)")
axes[0].set_ylabel("Human gain in faithful rate (pts)")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.12, 1, 1)); plt.savefig(os.path.join(FIGS, "fig_deletion.pdf"), bbox_inches="tight"); plt.close()

Q10 = 0.10
for g in ["FRANK-CNN/DM", "RAGTruth"]:
    lines = []
    for gate in dets + ["random", "oracle"]:
        X = D[(D.group == g) & (D.gate == gate)]
        if gate != "oracle":
            X = X[np.isclose(X.q, Q10)]
        b0 = X.iloc[0]
        if gate == "random":  # average the 20 random draws
            b0 = X[["over_correction", "error_recall", "nonempty", "H_before", "H_after", "dH"]].mean()
        if gate in dets:
            selfv = [f"{pct(X[X.self_eval & (X.estimator == e)].dP.iloc[0]):+.1f}" for e in ["thr05", "thr", "cal"]]
            H_ = X[~X.self_eval]
        else:
            selfv = ["--", "--", "--"]; H_ = X
        heldv = [f"{pct(H_[(H_.estimator == e)].groupby('evaluator').dP.mean().median()):+.1f}" for e in ["thr05", "cal"]]  # mean over draws, median over detectors
        name = PRETTY.get(gate, f"\\textit{{{gate}}}")
        over = "0.0" if gate == "oracle" else f"{pct(b0.over_correction):.1f}"
        rec = "100.0" if gate == "oracle" else f"{pct(b0.error_recall):.1f}"
        lines.append(f"{name} & {over} & {rec} & {pct(b0.nonempty):.1f} & "
                     f"{pct(b0.H_before):.1f}$\\to${pct(b0.H_after):.1f} & {pct(b0.dH):+.1f} & " + " & ".join(selfv + heldv) + " \\\\")
    open(os.path.join(TAB, "deletion_" + GKEY[g] + ".tex"), "w").write("\n".join(lines) + "\n")
for g in ["FRANK-CNN/DM", "RAGTruth"]:
    X = D[(D.group == g) & D.gate.isin(dets) & np.isclose(D.q, Q10)]
    first = X.drop_duplicates("gate")
    k = GKEY[g]
    mac(f"DelOverMin{k}", pct(first.over_correction.min())); mac(f"DelOverMax{k}", pct(first.over_correction.max()))
    mac(f"DelFloor{k}", pct(first.over_floor.mean()))
    mac(f"DelRecMin{k}", pct(first.error_recall.min())); mac(f"DelRecMax{k}", pct(first.error_recall.max()))
    mac(f"DelGainMin{k}", pct(first.dH.min())); mac(f"DelGainMax{k}", pct(first.dH.max()))
    mac(f"DelDangling{k}", pct(first.dangling.median()))
    mac(f"DelNonemptyMin{k}", pct(first.nonempty.min()))
    for e in ["thr05", "thr", "cal"]:
        st = X[X.self_eval & (X.estimator == e)]
        mac(f"DelR{EKEY[e]}Self{k}", (st.dP / st.dH).median(), "{:.2f}")
        mac(f"DelI{EKEY[e]}Self{k}", pct((st.dP - st.dH).median()))
    O = D[(D.group == g) & (D.gate == "oracle")]
    mac(f"DelOracleGain{k}", pct(O.dH.iloc[0]))
    mac(f"DelOracleCalR{k}", (O[O.estimator == "cal"].dP / O.dH.iloc[0]).median(), "{:.2f}")
    R_ = D[(D.group == g) & (D.gate == "random") & np.isclose(D.q, Q10)]
    mac(f"DelRandGain{k}", pct(R_.dH.mean()))

# ------------------------------------------------------------------ Figure: label budget
Bu = pd.read_csv(os.path.join(RES, "budget.csv"))
Bn = Bu[Bu.n != "transfer"].copy(); Bn["n"] = Bn.n.astype(int)
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1), sharey=True)
for ax, g in zip(axes, ["FRANK-CNN/DM", "SummEval", "RAGTruth"]):
    X = Bn[Bn.group == g].groupby("n")[["bias_cal", "rmse_cal", "bias_thr", "rmse_thr", "rmse_direct"]].mean()
    ax.plot(X.index, pct(X.rmse_thr), "-o", ms=2.5, color=C_THR, label="tuned threshold: RMSE")
    ax.plot(X.index, pct(X.bias_thr), "--", color=C_THR, label="tuned threshold: bias")
    ax.plot(X.index, pct(X.rmse_cal), "-o", ms=2.5, color=C_CAL, label="calibrated: RMSE")
    ax.plot(X.index, pct(X.bias_cal), "--", color=C_CAL, label="calibrated: bias")
    ax.plot(X.index, pct(X.rmse_direct), ":", color="grey", label="labels only: RMSE")
    ax.axhline(0, color="k", lw=0.5); ax.set_xscale("log"); ax.minorticks_off(); ax.set_title(g); ax.set_xlabel("Labelled documents")
    ax.set_xticks(X.index); ax.set_xticklabels(X.index)
axes[0].set_ylabel("Error of estimated gain (pts)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig(os.path.join(FIGS, "fig_budget.pdf"), bbox_inches="tight"); plt.close()
for n, tag in [(10, "Ten"), (50, "Fifty")]:
    B_ = Bn[Bn.n == n]
    mac(f"Bud{tag}RmseCal", pct(B_.rmse_cal.mean())); mac(f"Bud{tag}RmseThr", pct(B_.rmse_thr.mean()))
    mac(f"Bud{tag}BiasCal", pct(B_.bias_cal.mean())); mac(f"Bud{tag}BiasThr", pct(B_.bias_thr.mean()))
    mac(f"Bud{tag}RmseDirect", pct(B_.rmse_direct.mean()))
    mac(f"Bud{tag}RmseCalWorst", pct(B_.groupby("group").rmse_cal.mean().max()))
mac("BudBiasCalLarge", pct(Bn[Bn.n >= 100].bias_cal.mean()))
for g in ["FRANK-CNN/DM", "SummEval", "RAGTruth"]:
    mac(f"BudLabelsTen{GKEY[g]}", int(round(10 * Bn[Bn.group == g].K.mean())), "{:d}")
Bt = Bu[Bu.n == "transfer"]
for g in ["FRANK-CNN/DM", "SummEval", "RAGTruth"]:
    mac(f"BudTransferBias{GKEY[g]}", pct(Bt[Bt.group == g].bias_cal.mean()))
mac("BudTransferAbsMax", pct(Bt.groupby("group").bias_cal.mean().abs().max()))

# SummEval side effects (SummaC-ZS reported separately for relevance and length) and budget detail
_D = SEx[SEx.selector.isin(dets) & (SEx.selector != "summac_zs")]
_sc = SEx[SEx.selector == "summac_zs"].iloc[0]
mac("SeRelSC", _sc.relevance, "{:+.2f}"); mac("SeShorterSC", -_sc.words, "{:.1f}")
mac("SeCohMin", SEx[SEx.selector.isin(dets)].coherence.min(), "{:+.2f}"); mac("SeCohMax", SEx[SEx.selector.isin(dets)].coherence.max(), "{:+.2f}")
mac("SeRelMin", _D.relevance.min(), "{:+.2f}"); mac("SeRelMax", _D.relevance.max(), "{:+.2f}")
_W = _D
mac("SeShorterMin", -_W.words.max(), "{:.1f}"); mac("SeShorterMax", -_W.words.min(), "{:.1f}")
mac("SeOracleWords", SEx[SEx.selector == "oracle"].words.iloc[0], "{:+.1f}")
mac("BudBiasCalSEFifty", pct(Bn[(Bn.group == "SummEval") & (Bn.n == 50)].bias_cal.mean()))
mac("BudRmseCalSETen", pct(Bn[(Bn.group == "SummEval") & (Bn.n == 10)].rmse_cal.mean()))
mac("BudBiasCalSETen", pct(Bn[(Bn.group == "SummEval") & (Bn.n == 10)].bias_cal.mean()))
mac("HumanGainMeanSE", pct(sel[(sel.group == "SummEval") & sel.self_eval & (sel.estimator == "cal")].dH.mean()))
_bt = Bt.groupby("group").bias_cal.mean().abs() * 100
mac("BudTransferAbsMin", _bt.min()); mac("BudTransferAbsMaxB", _bt.max())
# deletion: which gate/threshold combinations are NOT inflated in self-evaluation (10% flag rate)
_X = D[D.group.isin(["FRANK-CNN/DM", "RAGTruth"]) & D.gate.isin(dets) & np.isclose(D.q, 0.10) & D.self_eval & D.estimator.isin(["thr05", "thr"])]
_bad = _X[(_X.dP / _X.dH) <= 1]
mac("DelSelfNotInflated", "; ".join(f"{PRETTY[r.gate]} ({EST_LAB[r.estimator].replace("fixed 0.5", "fixed threshold")}, {r.group})" for r in _bad.itertuples()) or "none", "{}")
mac("DelNSelfThr", len(_X), "{:d}"); mac("DelNSelfThrInflated", int(((_X.dP / _X.dH) > 1).sum()), "{:d}")
mac("DelDanglingFCx", pct(D[(D.group == "FRANK-CNN/DM") & D.gate.isin(dets) & np.isclose(D.q, 0.10)].drop_duplicates("gate").dangling.median()))
_O = D[(D.group == "FRANK-CNN/DM") & (D.gate == "oracle") & (D.estimator == "cal")]
mac("DelOracleCalRFCx", (_O.dP / _O.dH).median(), "{:.2f}")
# additive inflation table (all settings, points): medians by group / estimator / kind
lines = []
for g in G_ORDER:
    X = sel[sel.group == g]
    cells = []
    for kind in ["self", "cross"]:
        for est in ["thr05", "thr", "cal"]:
            v = pct(X[(X.estimator == est) & (X.kind == kind)].infl.median())
            cells.append(f"{v:+.1f}".replace("-", "$-$"))
    lines.append(f"{g} & " + " & ".join(cells) + " \\\\")
open(os.path.join(TAB, "inflation.tex"), "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ robustness table (appendix)
variants = [("Main", "selection_min.csv", None), ("Mean aggregation", "selection_mean.csv", None),
            ("RAGTruth lenient labels", "selection_min_lenient.csv", "RAGTruth"),
            ("Qwen2.5-7B as judge", "selection_min_judge7b.csv", None)]
lines = []
for name, fn, only in variants:
    p = os.path.join(RES, fn)
    if not os.path.exists(p):
        continue
    V = pd.read_csv(p)
    V = V[(V.evaluator != "ens_heldout") & V.selector.isin(dets) & V.evaluator.isin(dets) & (V.dH_lo > 0)]
    V["kind"] = [kind_of(a, b) for a, b in zip(V.selector, V.evaluator)]
    V = V[V.group == only] if only else V[V.group != "FRANK-XSum"]
    for est in ["thr05", "thr", "thr_rate", "cal", "cal_doc"]:
        cells = []
        for kind in ["self", "family", "cross"]:
            r = V[(V.estimator == est) & (V.kind == kind)].ratio.dropna()
            cells.append(f"{r.median():.2f}" if len(r) else "--")
        lines.append(f"{name if est == 'thr05' else ''} & {EST_LAB[est]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
lines = lines[:-1]
open(os.path.join(TAB, "robust.tex"), "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ full Qwen2.5-7B judge (robustness)
p7f = os.path.join(SCORES, "qwen_judge_7b.parquet")
if os.path.exists(p7f) and "qwen_judge" in dets:
    _q7 = pd.read_parquet(p7f); s7f = dict(zip(_q7.pair_id, _q7.score))
    _q3 = pd.read_parquet(os.path.join(SCORES, "qwen_judge.parquet")); s3f = dict(zip(_q3.pair_id, _q3.score))
    ids = [i for i in s3f if i in s7f]
    mac("JudgeCorrAll", np.corrcoef([s3f[i] for i in ids], [s7f[i] for i in ids])[0, 1], "{:.2f}")
    mac("JudgeNAll", len(ids), "{:,}")
    for g in G_ORDER:
        X = S_all[GROUPS[g](S_all)]
        mac(f"JudgeAurocSeven{GKEY[g]}", auroc(X.label, X.pair_ids.map(lambda v: min(s7f[i] for i in v))), "{:.2f}")
        mac(f"JudgeAurocThree{GKEY[g]}", auroc(X.label, X.pair_ids.map(lambda v: min(s3f[i] for i in v))), "{:.2f}")
    pj = os.path.join(RES, "selection_min_judge7b.csv")
    if os.path.exists(pj):
        J7 = pd.read_csv(pj)
        J7 = J7[(J7.evaluator != "ens_heldout") & (J7.dH_lo > 0) & (J7.group != "FRANK-XSum")]
        J7["kind"] = [kind_of(a, b) for a, b in zip(J7.selector, J7.evaluator)]
        for est in ["thr05", "thr", "thr_rate", "cal"]:
            for kind in ["self", "cross"]:
                r = J7[(J7.estimator == est) & (J7.kind == kind)].ratio.dropna()
                mac(f"JSeven{EKEY[est]}{KKEY[kind]}Pooled", r.median(), "{:.2f}")
            # the judge itself as selector and evaluator
            r = J7[(J7.estimator == est) & (J7.selector == "qwen_judge") & (J7.evaluator == "qwen_judge")].ratio
            mac(f"JSevenSelf{EKEY[est]}", r.median(), "{:.2f}")
        J3 = SELR[(SELR.group != "FRANK-XSum") & (SELR.selector == "qwen_judge") & (SELR.evaluator == "qwen_judge")]
        for est in ["thr05", "thr", "thr_rate", "cal"]:
            mac(f"JThreeSelf{EKEY[est]}", J3[J3.estimator == est].ratio.median(), "{:.2f}")
        # judge self-factors per group (7B vs 3B)
        for g in ["FRANK-CNN/DM", "SummEval", "RAGTruth"]:
            for est in ["thr", "thr_rate"]:
                a7 = J7[(J7.group == g) & (J7.estimator == est) & (J7.selector == "qwen_judge") & (J7.evaluator == "qwen_judge")].ratio
                a3 = J3[(J3.group == g) & (J3.estimator == est)].ratio
                if len(a7) and len(a3):
                    mac(f"JSevenSelf{EKEY[est]}{GKEY[g]}", a7.iloc[0], "{:.2f}"); mac(f"JThreeSelf{EKEY[est]}{GKEY[g]}", a3.iloc[0], "{:.2f}")

# ------------------------------------------------------------------ 7B judge: deletion and label budget
pd7 = os.path.join(RES, "deletion_min_judge7b.csv")
if os.path.exists(pd7):
    D7 = pd.read_csv(pd7)
    X7 = D7[D7.group.isin(["FRANK-CNN/DM", "RAGTruth"]) & D7.gate.isin(dets) & np.isclose(D7.q, 0.10) & D7.self_eval]
    T7 = X7[X7.estimator.isin(["thr05", "thr"])]
    mac("JSevenDelNSelfThr", len(T7), "{:d}"); mac("JSevenDelNSelfThrInflated", int(((T7.dP / T7.dH) > 1).sum()), "{:d}")
    for e in ["thr", "cal"]:
        Y = X7[(X7.group == "RAGTruth") & (X7.estimator == e)]
        mac(f"JSevenDelR{EKEY[e]}SelfRT", (Y.dP / Y.dH).median(), "{:.2f}")
        jj = Y[Y.gate == "qwen_judge"]
        mac(f"JSevenDelJudgeR{EKEY[e]}RT", (jj.dP / jj.dH).iloc[0], "{:.2f}")
        j3 = D[(D.group == "RAGTruth") & (D.gate == "qwen_judge") & np.isclose(D.q, 0.10) & D.self_eval & (D.estimator == e)]
        mac(f"JThreeDelJudgeR{EKEY[e]}RT", (j3.dP / j3.dH).iloc[0], "{:.2f}")
    g7 = X7[(X7.group == "RAGTruth") & (X7.gate == "qwen_judge")].iloc[0]
    g3 = D[(D.group == "RAGTruth") & (D.gate == "qwen_judge") & np.isclose(D.q, 0.10)].iloc[0]
    mac("JSevenDelJudgeOverRT", pct(g7.over_correction)); mac("JThreeDelJudgeOverRT", pct(g3.over_correction))
    mac("JSevenDelJudgeRecRT", pct(g7.error_recall)); mac("JThreeDelJudgeRecRT", pct(g3.error_recall))
pb7 = os.path.join(RES, "budget_judge7b.csv")
if os.path.exists(pb7):
    B7 = pd.read_csv(pb7); B7 = B7[B7.n != "transfer"].copy(); B7["n"] = B7.n.astype(int)
    b7 = B7[B7.n == 10]
    mac("JSevenBudTenRmseCal", pct(b7.rmse_cal.mean())); mac("JSevenBudTenRmseThr", pct(b7.rmse_thr.mean()))
    mac("JSevenBudTenBiasThr", pct(b7.bias_thr.mean()))
    mac("JSevenBudJudgeTenRmseCal", pct(b7[b7.selector == "qwen_judge"].rmse_cal.mean()))
    mac("JThreeBudJudgeTenRmseCal", pct(Bn[(Bn.n == 10) & (Bn.selector == "qwen_judge")].rmse_cal.mean()))

# ------------------------------------------------------------------ length effect under mean aggregation (SummEval)
_SE = S_all[GROUPS["SummEval"](S_all)].copy()
_SE["words"] = _SE.summary.map(lambda t: len(t.split()))
_dw = []
for A in dets:
    v = []
    for _, g in _SE.groupby("doc_id"):
        sc_ = g[f"mean_{A}"].values; m_ = np.isclose(sc_, sc_.max(), rtol=0, atol=1e-12)
        v.append(np.sum(g.words.values * m_) / m_.sum() - g.words.mean())
    _dw.append(np.mean(v))
_dw = dict(zip(dets, _dw)); _dwn = [v for k, v in _dw.items() if k != "summac_zs"]
mac("SeShorterMeanMin", -max(_dwn), "{:.1f}"); mac("SeShorterMeanMax", -min(_dwn), "{:.1f}"); mac("SeLongerMeanSC", _dw["summac_zs"], "{:+.1f}")

# ------------------------------------------------------------------ GPT pool with a pool-specific calibrator
_R = S_all[GROUPS["RAGTruth"](S_all) & S_all.system.isin(["gpt-3.5-turbo-0613", "gpt-4-0613"])].copy()
_dp = []
for A in dets:
    cal_ = ESTIMATORS['cal'](k=5).fit(_R[f"min_{A}"], _R.label, _R.doc_id)
    _R["p_"] = cal_.predict(_R[f"min_{A}"], _R.doc_id)
    v = []
    for _, g in _R.groupby("doc_id"):
        if len(g) < 2:
            continue
        sc_ = g[f"min_{A}"].values; m_ = np.isclose(sc_, sc_.max(), rtol=0, atol=1e-12); w_ = m_ / m_.sum()
        v.append(np.sum(w_ * g.p_.values) - g.p_.mean())
    _dp.append(np.mean(v))
mac("PoolGptDCalOwn", pct(np.median(_dp)))

# ------------------------------------------------------------------ mechanism checks across detectors
from scipy.stats import spearmanr
_M = pd.read_csv(os.path.join(RES, "meta.csv")).rename(columns={"detector": "selector"})
_s = SELR[SELR.self_eval & SELR.selector.isin(dets)].merge(_M[["group", "selector", "auroc_summ", "icc_score"]], on=["group", "selector"])
for g in G_ORDER:
    x = _s[(_s.group == g) & (_s.estimator == "thr_rate")]
    mac(f"RhoAurocRate{GKEY[g]}", spearmanr(x.auroc_summ, x.ratio)[0], "{:.2f}")
    x = _s[(_s.group == g) & (_s.estimator == "cal")]
    mac(f"RhoIccCal{GKEY[g]}", spearmanr(x.icc_score, x.ratio)[0], "{:.2f}")
_rt = _s[_s.group == "RAGTruth"].pivot(index="selector", columns="estimator", values="ratio")
mac("DocCloserRT", int((np.log(_rt.cal_doc).abs() < np.log(_rt.cal).abs()).sum()), "{:d}")
mac("RCalSCRT", _rt.loc["summac_zs", "cal"], "{:.2f}"); mac("RRateSCRT", _rt.loc["summac_zs", "thr_rate"], "{:.2f}")
mac("IccSCRT", _M[(_M.group == "RAGTruth") & (_M.selector == "summac_zs")].icc_score.iloc[0], "{:.2f}")
_sp = sel[(sel.group != "FRANK-XSum") & sel.sig_gain]
mac("FracBelowCalSelf", 100 * (_sp[(_sp.estimator == "cal") & (_sp.kind == "self")].ratio < 1).mean(), "{:.0f}")
mac("FracBelowCalCross", 100 * (_sp[(_sp.estimator == "cal") & (_sp.kind == "cross")].ratio < 1).mean(), "{:.0f}")
_fr = {"mc_roberta", "mc_deberta", "mc_ft5"}
def _shared(a, b):  # detectors from different families that still share weights or training data
    return {a, b} == {"mc_roberta", "alignscore"} or ("factcg" in (a, b) and (a in _fr or b in _fr))
_st = _sp[(_sp.kind == "cross")]
_st = _st[[not _shared(a, b) for a, b in zip(_st.selector, _st.evaluator)]]
for _e in ["thr05", "thr", "cal"]:
    mac(f"R{EKEY[_e]}CrossStrict", _st[_st.estimator == _e].ratio.median(), "{:.2f}")
mac("PredNSCBelow", int(((Q.evaluator == "summac_zs") & (Q.ratio > 0) & (Q.ratio < 1) & (Q.ratio_pred > 0)).sum()), "{:d}")
_sh = {(g, A): 100 * float((S_all[GROUPS[g](S_all)][f"mean_{A}"] > (0 if A == "summac_zs" else 0.5)).mean()) for g in ["FRANK-CNN/DM", "SummEval", "RAGTruth"] for A in dets}
_o = [v for k, v in _sh.items() if k != ("RAGTruth", "summac_zs")]
mac("MeanShareMin", min(_o), "{:.0f}"); mac("MeanShareMax", max(_o), "{:.0f}"); mac("MeanShareSCRT", _sh[("RAGTruth", "summac_zs")], "{:.0f}")

# ------------------------------------------------------------------ supplementary checks (analyze_checks.py)
CE = pd.read_csv(os.path.join(RES, "checks_estimators.csv")); CE = CE[CE.sig & (CE.group != "FRANK-XSum")]
mac("RRawSelfPooled", CE.raw.median(), "{:.2f}"); mac("FracAboveRaw", 100 * (CE.raw > 1).mean(), "{:.0f}")
for g in ["FRANK-CNN/DM", "SummEval", "RAGTruth"]:
    z = CE[CE.group == g]
    mac(f"RRawSelf{GKEY[g]}", z.raw.median(), "{:.2f}"); mac(f"RPlattSelf{GKEY[g]}", z.platt.median(), "{:.2f}")
CC = pd.read_csv(os.path.join(RES, "checks_refit_ci.csv")); CC = CC[CC.sig & (CC.group != "FRANK-XSum")]
for e in ["thr05", "thr", "thr_rate", "cal"]:
    z = CC[CC.estimator == e]
    mac(f"RefitOver{EKEY[e]}", 100 * (z.lo > 0).mean(), "{:.0f}"); mac(f"RefitUnder{EKEY[e]}", 100 * (z.hi < 0).mean(), "{:.0f}")
CP = pd.read_csv(os.path.join(RES, "checks_ppi.csv")); z = CP[CP.n == 10]
mac("PpiTen", 100 * z.ppipp_rmse.mean()); mac("PpiDirectTen", 100 * z.direct_rmse.mean()); mac("PpiCalTen", 100 * z.cal_rmse.mean())
z = CP[(CP.group == "RAGTruth") & (CP.n == 200)]
mac("PpiTwoHund", 100 * z.ppipp_rmse.mean()); mac("DirectTwoHund", 100 * z.direct_rmse.mean()); mac("CalTwoHund", 100 * z.cal_rmse.mean())
_t = Bt.assign(a=Bt.bias_cal.abs()).groupby("group").a.mean() * 100
for g in ["FRANK-CNN/DM", "SummEval", "RAGTruth"]:
    mac(f"TransferAbs{GKEY[g]}", _t[g])
mac("TransferAbsMin", _t.min()); mac("TransferAbsMax", _t.max())
z = Bn[Bn.n == 10].sort_values("rmse_cal").iloc[-1]
mac("BudTenWorstRmse", pct(z.rmse_cal)); mac("BudTenWorstName", f"{PRETTY[z.selector]} on {z.group}", "{}")
CQ = pd.read_csv(os.path.join(RES, "checks_pools.csv"))
for f_, tg in [("all six", "Six"), ("own pool", "Own")]:
    z = CQ[CQ.pool.str.startswith("GPT") & (CQ.fit == f_)]
    c = z[(z.kind == "cross") & (z.estimator == "cal")]
    mac(f"GptCrossOver{tg}", int((c.dP > c.dH).sum()), "{:d}"); mac("GptCrossN", len(c), "{:d}")
    s_ = z[z.kind == "self"]
    mac(f"GptRate{tg}", pct(s_[s_.estimator == "thr_rate"].dP.median())); mac(f"GptTun{tg}", pct(s_[s_.estimator == "thr"].dP.median()))
z = CQ[CQ.pool.str.startswith("GPT") & (CQ.fit == "all six") & (CQ.kind == "self") & (CQ.estimator == "thr")]
mac("GptSigGain", pct(z[z.dH_lo > 0].dH.median())); mac("GptSigTun", pct(z[z.dH_lo > 0].dP.median()))
_w = z[z.selector == "summac_zs"].iloc[0]
mac("GptSCGain", pct(_w.dH)); mac("GptSCLo", pct(_w.dH_lo)); mac("GptSCHi", pct(_w.dH_hi))

FS = pd.read_csv(os.path.join(RES, "fold_sensitivity.csv"), index_col=0)
mac("NFoldSeeds", N_FOLD_SEEDS, "{:d}")
for e, k_ in [("thr", "Tun"), ("cal", "Cal"), ("thr_rate", "Rate")]:
    mac(f"Fold{k_}Min", FS.loc[e, "min"], "{:.2f}"); mac(f"Fold{k_}Max", FS.loc[e, "max"], "{:.2f}")
# ------------------------------------------------------------------ additions after the blind replication
from scipy.stats import norm as _norm
_g = sel[sel.self_eval & (sel.estimator == "cal")]
_pv = np.sort(2 * (1 - _norm.cdf((_g.dH / ((_g.dH_hi - _g.dH_lo) / 3.92)).abs())))
mac("GainBonf", int((_pv < 0.05 / len(_pv)).sum()), "{:d}")
_hm = 0
for i_, p_ in enumerate(_pv):
    if p_ >= 0.05 / (len(_pv) - i_):
        break
    _hm += 1
mac("GainHolm", _hm, "{:d}")
_a = sel[(sel.group != "FRANK-XSum") & sel.self_eval]
for e in ["thr05", "thr", "thr_rate", "cal"]:
    mac(f"RmsInfl{EKEY[e]}", 100 * np.sqrt((_a[_a.estimator == e].infl ** 2).mean()))
mac("NAllSelf", len(_a[_a.estimator == "cal"]), "{:d}")
_c = POOLED[(POOLED.estimator == "cal") & (POOLED.kind == "self")].ratio
mac("RCalSelfMin", _c.min(), "{:.2f}"); mac("RCalSelfMax", _c.max(), "{:.2f}")
for q_, tg in [(0.05, "Five"), (0.30, "Thirty")]:
    x_ = D[D.group.isin(["FRANK-CNN/DM", "RAGTruth"]) & D.gate.isin(dets) & np.isclose(D.q, q_) & D.self_eval & D.estimator.isin(["thr05", "thr"])]
    mac(f"DelInflated{tg}", int((x_.dP > x_.dH).sum()), "{:d}")
_s3 = {g: [np.concatenate([np.array([m_[i] for i in ids]) for ids in S_all[GROUPS[g](S_all)].pair_ids]) for m_ in (s3f, s7f)] for g in ["RAGTruth"]}
mac("JudgeCorrRT", np.corrcoef(*_s3["RAGTruth"])[0, 1], "{:.2f}")
_x7 = _s[(_s.group == "SummEval") & (_s.estimator == "thr_rate")]
mac("NRhoSE", len(_x7), "{:d}")
_y7 = sel[(sel.group == "SummEval") & sel.self_eval & (sel.estimator == "thr_rate")].merge(_M[["group", "selector", "auroc_summ"]], on=["group", "selector"])
mac("RhoAurocRateSEall", spearmanr(_y7.auroc_summ, _y7.ratio)[0], "{:.2f}")

# ------------------------------------------------------------------ candidates from one model (analyze_samemodel.py)
# Gains in points, not ratios: on HelpSteer the human gain is about zero. Medians are over all detectors or cross-family pairs.
_sm = pd.read_csv(os.path.join(RES, "samemodel.csv")); _sb = pd.read_csv(os.path.join(RES, "samemodel_base.csv")).set_index("subset")
_sa = pd.read_csv(os.path.join(RES, "samemodel_meta.csv"))
SMKEY = {"test": "FalT", "val": "FalV", "helpsteer": "HS", "helpsteer4": "HSFour", "helpsteer_mean": "HSMean", "test_mean": "FalTMean", "val_mean": "FalVMean"}
SMLAB = {"test": "Falke test", "val": "Falke val.", "helpsteer": "HelpSteer ($\\geq 3$)", "helpsteer4": "HelpSteer ($=4$)",
         "helpsteer_mean": "HelpSteer ($\\geq 3$), mean agg.", "test_mean": "Falke test, mean agg.", "val_mean": "Falke val., mean agg."}
assert set(_sm.subset) == set(SMKEY)
lines = []
for s_, k_ in SMKEY.items():
    b_ = _sb.loc[s_]; q_ = _sm[_sm.subset == s_]
    g_ = q_[(q_.kind == "self") & (q_.estimator == "cal")]
    assert len(g_) == len(dets)
    mac(f"Sm{k_}Docs", int(b_.n_docs), "{:,}"); mac(f"Sm{k_}Rand", pct(b_.H_rand)); mac(f"Sm{k_}Oracle", pct(b_.oracle_gain))
    mac(f"Sm{k_}Mixed", pct(b_.mixed), "{:.0f}"); mac(f"Sm{k_}IccLabel", b_.icc_label, "{:.2f}")
    mac(f"Sm{k_}GainMin", pct(g_.dH.min())); mac(f"Sm{k_}GainMax", pct(g_.dH.max())); mac(f"Sm{k_}GainMed", pct(g_.dH.median()))
    mac(f"Sm{k_}NSig", int((g_.dH_lo > 0).sum()), "{:d}"); mac(f"Sm{k_}NNeg", int((g_.dH_hi < 0).sum()), "{:d}")
    a_ = _sa[_sa.subset == s_]
    for c_, n_ in [("auroc", "Auroc"), ("within", "Within")]:
        mac(f"Sm{k_}{n_}Min", a_[c_].min(), "{:.2f}"); mac(f"Sm{k_}{n_}Max", a_[c_].max(), "{:.2f}"); mac(f"Sm{k_}{n_}Med", a_[c_].median(), "{:.2f}")
    md_ = {}
    for e in EKEY:
        for kd, n_ in [("self", "Self"), ("cross", "Cross")]:
            z_ = q_[(q_.kind == kd) & (q_.estimator == e)]; md_[e, kd] = pct(z_.dP.median())
            mac(f"Sm{k_}{EKEY[e]}{n_}", md_[e, kd])
            if kd == "self":
                mac(f"Sm{k_}{EKEY[e]}Over", int((z_.dP > z_.dH).sum()), "{:d}"); mac(f"Sm{k_}{EKEY[e]}SigOver", int((z_.infl_lo > 0).sum()), "{:d}")
                mac(f"Sm{k_}{EKEY[e]}SigUnder", int((z_.infl_hi < 0).sum()), "{:d}")
    if not np.isnan(b_.first_gain):
        mac(f"Sm{k_}First", pct(b_.first_gain))
    n1 = lambda x: f"{x:.1f}" if x >= 0 else f"${x:.1f}$"
    lines.append(f"{SMLAB[s_]} & {int(b_.n_docs):,} & {b_.K:.0f} & {pct(b_.H_rand):.1f} & {n1(pct(g_.dH.median()))} & [{n1(pct(g_.dH.min()))}, {n1(pct(g_.dH.max()))}] & "
                 f"{int((g_.dH_lo > 0).sum())} & " + " & ".join(n1(md_[e, "self"]) for e in ["thr05", "thr", "thr_rate", "cal", "cal_doc"])
                 + " & " + " & ".join(n1(md_[e, "cross"]) for e in ["thr", "cal"]) + " \\\\")
import json as _json
_h = pd.DataFrame([_json.loads(l) for l in open(os.path.join(ROOT, "data", "processed_helpsteer", "summaries.jsonl"), encoding="utf8")])
_h["nw"] = _h.sentences.map(lambda v: sum(len(x.split()) for x in v))
_dev = lambda c: _h[c] - _h.groupby("doc_id")[c].transform("mean")
mac("SmHSLenR", np.corrcoef(_dev("nw"), _dev("label"))[0, 1], "{:.2f}")
open(os.path.join(TAB, "samemodel.tex"), "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ write macros
with open(os.path.join(PAPER, "numbers.tex"), "w") as f:
    f.write("% Auto-generated by code/make_figs_tables.py -- do not edit by hand\n")
    for k, v in sorted(macros.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {len(macros)} macros")
for k in sorted(macros):
    print(k, macros[k])
