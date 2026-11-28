import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import itertools, pickle
G = load()
out = {}
D8 = DET + ['qwen_judge_7b']
E4 = ['fixed', 'tuned', 'rate', 'calib']


def icc(x):
    D, K = x.shape
    m = x.mean(1)
    msb = K * ((m - x.mean()) ** 2).sum() / (D - 1)
    msw = ((x - m[:, None]) ** 2).sum() / (D * (K - 1))
    return (msb - msw) / (msb + (K - 1) * msw)


cat = lambda L: np.concatenate([x for r in L for x in r])
out['t1'] = {n: dict(D=g.D, K=g.K, N=g.D * g.K, sents=sum(len(x['sentences']) for r in g.S for x in r), faith=g.h.mean(),
                     sfaith=None if g.slab is None else cat(g.slab).mean()) for n, g in G.items()}
out['auc'] = {(n, d): roc_auc_score(g.h.ravel(), g.s[d].ravel()) for n, g in G.items() for d in D8}
out['sauc'] = {(n, d): roc_auc_score(cat(g.slab), cat(g.sent[d])) for n, g in G.items() if g.slab is not None for d in D8}
out['icc'] = {(n, d): icc(g.s[d]) for n, g in G.items() for d in D8}
out['icc_h'] = {n: icc(g.h) for n, g in G.items()}


def resid(g, d):
    s = g.s[d]
    r = np.zeros_like(s)
    for lab in (0, 1):
        m = g.h == lab
        cnt = np.maximum(m.sum(1, keepdims=True), 1)
        r += np.where(m, s - (s * m).sum(1, keepdims=True) / cnt, 0)
    return r


rc = {}
for n, g in G.items():
    R = {d: resid(g, d).ravel() for d in D8}
    for a, b in itertools.combinations(D8, 2):
        rc[n, a, b] = np.corrcoef(R[a], R[b])[0, 1]
out['rescorr'] = rc
for n, g in G.items():
    out['c7', n] = (np.corrcoef(g.s['qwen_judge'].ravel(), g.s['qwen_judge_7b'].ravel())[0, 1],
                    np.corrcoef(cat(g.sent['qwen_judge']), cat(g.sent['qwen_judge_7b']))[0, 1])
sc = load_scores()
pk = list(sc['qwen_judge'])
out['c7_all'] = np.corrcoef([sc['qwen_judge'][p] for p in pk], [sc['qwen_judge_7b'][p] for p in pk])[0, 1]
bs = {}
for gi, (n, g) in enumerate(G.items()):
    v = []
    for sd in range(10):
        f = folds(g.D, sd * 7 + gi)
        z = 0
        for k in range(5):
            y = np.argmax(g.h[f != k].mean(0))
            z += g.h[f == k][:, y].sum()
        v.append(z / g.D - g.h.mean())
    bs[n] = (np.mean(v), np.min(v), np.max(v), g.h.max(1).mean() - g.h.mean(), g.h.mean(0).max() - g.h.mean())
out['best'] = bs
# pools
g = G['RAGTruth']
SY = g.systems
pools = {'all': SY, 'l7b_mistral': ['llama-2-7b-chat', 'mistral-7B-instruct'],
         'l13_l70': ['llama-2-13b-chat', 'llama-2-70b-chat'], 'gpt': ['gpt-3.5-turbo-0613', 'gpt-4-0613']}
pr = []
for sd in range(8):
    f = folds(g.D, sd * 11 + 3)
    E = {b: estimates(g.s[b], g.h, b, f, E4) for b in DET}
    W = boot_counts(g.D, 1000, sd)
    for pn, sy in pools.items():
        ci = [SY.index(y) for y in sy]
        own = {b: estimates(g.s[b][:, ci], g.h[:, ci], b, f, ['calib']) for b in DET}
        for a in DET:
            w = sel_w(g.s[a][:, ci])
            gh = gvec(w, g.h[:, ci])
            hi = np.percentile(W @ gh, [2.5, 97.5])
            for b in DET:
                for e in E4 + ['own']:
                    y = own[b]['calib'] if e == 'own' else E[b][e][:, ci]
                    gb = gvec(w, y)
                    i = np.percentile(W @ (gb - gh), [2.5, 97.5])
                    pr.append(dict(seed=sd, pool=pn, A=a, B=b, rel=relation(a, b), est=e, H=gh.mean(), Hlo=hi[0],
                                   Hhi=hi[1], X=gb.mean(), Ilo=i[0], Ihi=i[1], rand=g.h[:, ci].mean()))
out['pools'] = pd.DataFrame(pr)
# covariance ratio
cr = []
for sd in range(4):
    for gi, (n, g) in enumerate(G.items()):
        f = folds(g.D, sd * 5 + gi + 100)
        E = {b: estimates(g.s[b], g.h, b, f, E4) for b in DET}
        for a in DET:
            rk = np.apply_along_axis(rankdata, 1, g.s[a])
            rk -= rk.mean(1, keepdims=True)
            w = sel_w(g.s[a])
            ghv = gvec(w, g.h)
            ch = (rk * g.h).sum(1)
            for b in DET:
                for e in E4:
                    gb = gvec(w, E[b][e])
                    cb = (rk * E[b][e]).sum(1)
                    d = dict(seed=sd, group=n, A=a, B=b, rel=relation(a, b), est=e, H=ghv.mean(),
                             R=gb.mean() / ghv.mean(), pred=cb.sum() / ch.sum())
                    for t in range(10):
                        p = np.random.default_rng(1000 * sd + t).permutation(g.D)
                        i, j = p[:g.D // 2], p[g.D // 2:]
                        d['p%d' % t] = cb[i].sum() / ch[i].sum()
                        d['q%d' % t] = cb[j].sum() / ch[j].sum()
                        d['o%d' % t] = gb[j].mean() / ghv[j].mean()
                        d['h%d' % t] = ghv[j].mean()
                    cr.append(d)
out['cov'] = pd.DataFrame(cr)
en, ln, ks, sp = [], [], [], []
for sd in range(4):
    for gi, (n, g) in enumerate(G.items()):
        f = folds(g.D, sd * 5 + gi + 300)
        E = {b: estimates(g.s[b], g.h, b, f, E4) for b in DET}
        wc = np.array([[len(x['summary'].split()) for x in r] for r in g.S], float)
        for a in DET:
            w = sel_w(g.s[a])
            H = gvec(w, g.h).mean()
            for e in E4:
                oth = np.mean([E[b][e] for b in DET if b != a], 0)
                cro = np.mean([E[b][e] for b in DET if relation(a, b) == 'cross'], 0)
                en.append(dict(seed=sd, group=n, A=a, est=e, H=H, Roth=gvec(w, oth).mean() / H, Rcro=gvec(w, cro).mean() / H))
            if sd == 0:
                mean = np.array([[x.mean() for x in r] for r in g.sent[a]])
                ln.append(dict(group=n, A=a, dw=gvec(w, wc).mean(), dw_mean=gvec(sel_w(mean), wc).mean()))
            if n == 'RAGTruth':
                split = np.array([r[0]['split'] for r in g.S])
                for q in ('train', 'test'):
                    m = split == q
                    h_ = gvec(w, g.h)[m]
                    for e in E4:
                        sp.append(dict(seed=sd, split=q, n=m.sum(), A=a, est=e, R=gvec(w, E[a][e])[m].mean() / h_.mean(),
                                       t=h_.mean() / (h_.std() / m.sum() ** .5)))
            if sd < 3:
                rng = np.random.default_rng(sd + 50)
                for K in range(2, g.K + 1):
                    if g.K == 16 and K not in (2, 3, 4, 6, 8, 12, 16):
                        continue
                    acc = {e: [] for e in ['h'] + E4}
                    for t in range(20 if K < g.K else 1):
                        idx = np.argsort(rng.random((g.D, g.K)), 1)[:, :K]
                        tk = lambda x: np.take_along_axis(x, idx, 1)
                        w2 = sel_w(tk(g.s[a]))
                        acc['h'].append(gvec(w2, tk(g.h)).mean())
                        for e in E4:
                            acc[e].append(gvec(w2, tk(E[a][e])).mean())
                    ks.append(dict(seed=sd, group=n, A=a, K=K, **{k: np.mean(v) for k, v in acc.items()}))
g = G['SummEval']
wc = np.array([[len(x['summary'].split()) for x in r] for r in g.S], float)
out['oracle_len'] = gvec(sel_w(g.h), wc).mean()
out['ens'] = pd.DataFrame(en)
out['len'] = pd.DataFrame(ln)
out['ks'] = pd.DataFrame(ks)
out['split'] = pd.DataFrame(sp)
tr = []
for n, g in G.items():
    for a in D8:
        for inc in (True, False):
            oth = [x for m, x in G.items() if m != n and (inc or m != 'FRANK-XSum')]
            m = iso(np.concatenate([x.s[a].ravel() for x in oth]), np.concatenate([x.h.ravel() for x in oth]))
            w = sel_w(g.s[a])
            tr.append(dict(group=n, A=a, incX=inc, H=gvec(w, g.h).mean(),
                           X=gvec(w, m.predict(g.s[a].ravel()).reshape(g.s[a].shape)).mean()))
out['transfer'] = pd.DataFrame(tr)
pickle.dump(out, open(P.join(B, 'results', 'replication', 'misc.pkl'), 'wb'))
print('done')
