import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
PRON = {'he','she','it','they','him','her','them','his','hers','its','their','theirs','this','that','these','those'}
PRON2 = {'he','she','it','they','his','her','their','its','him','them'}
ESTS = ('fixed', 'tuned', 'rate', 'calib')


def fitall(g, dets, f):
    M = {}
    for b in dets:
        for k in range(5):
            tr = f != k
            s, h = g.s[b][tr], g.h[tr]
            M[b, k] = dict(tuned=tune_bal(s, h), calib=iso(s, h), rate=rate_thr(s, h))
    return M


def est1(b, k, M, e, v):
    if e == 'fixed':
        return (v > FIX[b]).astype(float)
    if e in ('tuned', 'rate'):
        return (v > M[b, k][e]).astype(float)
    return M[b, k][e].predict(v)


def flat(g, dets):
    d, c, l = [], [], []
    sc = {b: [] for b in dets}
    for i in range(g.D):
        for m in range(g.K):
            n = len(g.slab[i][m])
            d += [i] * n
            c += [i * g.K + m] * n
            l += list(g.slab[i][m])
            for b in dets:
                sc[b] += list(g.sent[b][i][m])
    return np.array(d), np.array(c), np.array(l, float), {b: np.array(x) for b, x in sc.items()}


def evaluate(g, keep, F, dets, M, f):
    d, c, l, sc = F
    N = g.D * g.K
    ne = np.bincount(c[keep], minlength=N) > 0
    bad = np.bincount(c[keep], weights=1 - l[keep], minlength=N) > 0
    hb = g.h.ravel()
    ha = (~bad).astype(float)
    dd = np.repeat(np.arange(g.D), g.K)
    ff = f[dd]
    res = dict(ne=ne.mean(), before=hb[ne].mean(), after=ha[ne].mean(), flag=1 - keep.mean(),
               oc=1 - keep[l == 1].mean(), rec=1 - keep[l == 0].mean())
    num = {'H': np.bincount(dd[ne], weights=(ha - hb)[ne], minlength=g.D)}
    cnt = np.bincount(dd[ne], minlength=g.D).astype(float)
    for b in dets:
        sb = g.s[b].ravel()
        sa = np.full(N, np.inf)
        np.minimum.at(sa, c[keep], sc[b][keep])
        for e in ESTS:
            de = np.zeros(N)
            for k in range(5):
                q = (ff == k) & ne
                de[q] = est1(b, k, M, e, sa[q]) - est1(b, k, M, e, sb[q])
            num[b, e] = np.bincount(dd[ne], weights=de[ne], minlength=g.D)
    return res, num, cnt


def keepmask(g, F, f, gate, q, mode='crossfit'):
    d, c, l, sc = F
    s = sc[gate]
    keep = np.ones(len(s), bool)
    if mode == 'global':
        return s > np.quantile(s, q)
    for k in range(5):
        te = f[d] == k
        keep[te] = s[te] > np.quantile(s[~te], q)
    return keep


def main():
    G = load(names=('FRANK-CNNDM', 'RAGTruth'))
    rows, prow = [], []
    for dets, tag in ((DET, '3B'), (DET[:-1] + ['qwen_judge_7b'], '7B')):
        for sd in range(5):
            for gi, (n, g) in enumerate(G.items()):
                f = folds(g.D, sd * 31 + gi)
                M = fitall(g, dets, f)
                F = flat(g, dets)
                d, c, l, sc = F
                W = boot_counts(g.D, 1000, sd + gi)

                def rec(gate, q, mode, keep):
                    res, num, cnt = evaluate(g, keep, F, dets, M, f)
                    wc = W @ cnt
                    H = num['H'].sum() / cnt.sum()
                    bH = (W @ num['H']) / wc
                    hi = np.percentile(bH, [2.5, 97.5])
                    for b in dets:
                        for e in ESTS:
                            X = num[b, e].sum() / cnt.sum()
                            bX = (W @ num[b, e]) / wc
                            i = np.percentile(bX - bH, [2.5, 97.5])
                            with np.errstate(all='ignore'):
                                r = np.percentile(bX / bH, [2.5, 97.5])
                            rr = num[b, e] - num['H']
                            th = rr.sum() / cnt.sum()
                            z = rr - th * cnt
                            t = th / (z.std(ddof=1) / cnt.mean() / g.D ** .5) if z.std() > 0 else 0
                            rows.append(dict(tag=tag, seed=sd, group=n, gate=gate, q=q, mode=mode, B=b,
                                             rel=relation(gate, b) if gate in dets else 'other', est=e, H=H, Hlo=hi[0],
                                             Hhi=hi[1], X=X, Ilo=i[0], Ihi=i[1], Rlo=r[0], Rhi=r[1], t=t, **res))
                for gate in dets:
                    for q in (.05, .1, .2, .3):
                        rec(gate, q, 'crossfit', keepmask(g, F, f, gate, q))
                    rec(gate, .1, 'global', keepmask(g, F, f, gate, .1, 'global'))
                    if sd == 0:
                        km = keepmask(g, F, f, gate, .1)
                        ed = set(c[~km])
                        tot = h1 = h2 = p = 0
                        for i in range(g.D):
                            for m in range(g.K):
                                sents = g.S[i][m]['sentences']
                                for x in range(len(sents)):
                                    if km[p] and c[p] in ed:
                                        tot += 1
                                        if x > 0 and not km[p - 1]:
                                            w = sents[x].strip().lower().replace("'", ' ').replace('’', ' ').split()
                                            w = w[0].strip('",.`') if w else ''
                                            h1 += w in PRON
                                            h2 += w in PRON2
                                    p += 1
                        prow.append(dict(tag=tag, group=n, gate=gate, tot=tot, p_wide=h1 / tot, p_narrow=h2 / tot))
                rec('oracle', 0, 'oracle', l == 1)
                if sd == 0:
                    r = np.random.default_rng(1)
                    for t in range(20):
                        rec('random%d' % t, .1, 'random', r.random(len(l)) > .1)
    pd.DataFrame(rows).to_pickle(P.join(B, 'results', 'replication', 'deletion.pkl'))
    pd.DataFrame(prow).to_pickle(P.join(B, 'results', 'replication', 'pron.pkl'))


main()
