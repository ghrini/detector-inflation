"""Percentile vs BCa vs studentized/Fieller vs refit-bootstrap for dH, inflation and R (self settings + all pairs)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from scipy.stats import norm, t as tdist
E4 = ['fixed', 'tuned', 'rate', 'calib']


def bca(stat_boot, theta, jack):
    z0 = norm.ppf(np.clip((np.sum(stat_boot < theta) + .5 * np.sum(stat_boot == theta)) / len(stat_boot), 1e-6, 1 - 1e-6))
    d = jack.mean() - jack
    a = (d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5 + 1e-300)
    q = []
    for al in (.025, .975):
        z = z0 + norm.ppf(al)
        q.append(norm.cdf(z0 + z / (1 - a * z)))
    return np.quantile(stat_boot, q)


rows = []
G = load()
for gi, (n, g) in enumerate(G.items()):
    f = folds(g.D, 77 + gi)
    W = boot_counts(g.D, 4000, 5 + gi)
    Es = {b: estimates(g.s[b], g.h, b, f, E4) for b in DET}
    for a in DET:
        w = sel_w(g.s[a])
        gh = gvec(w, g.h)
        H = gh.mean()
        bh = W @ gh
        jh = (gh.sum() - gh) / (g.D - 1)
        for b in DET:
            for e in E4:
                gb = gvec(w, Es[b][e])
                X = gb.mean()
                bb = W @ gb
                jb = (gb.sum() - gb) / (g.D - 1)
                r = dict(group=n, A=a, B=b, rel=relation(a, b), est=e, H=H, X=X, R=X / H)
                r['Hp'] = np.percentile(bh, [2.5, 97.5])
                r['Hb'] = bca(bh, H, jh)
                r['Ip'] = np.percentile(bb - bh, [2.5, 97.5])
                r['Ib'] = bca(bb - bh, X - H, jb - jh)
                se = (gb - gh).std(ddof=1) / g.D ** .5
                q = tdist.ppf(.975, g.D - 1)
                r['It'] = (X - H - q * se, X - H + q * se)
                with np.errstate(all='ignore'):
                    r['Rp'] = np.percentile(bb / bh, [2.5, 97.5])
                    r['Rb'] = bca(bb / bh, X / H, jb / jh) if (bh > 0).all() else (np.nan, np.nan)
                v11, v22, v12 = gb.var(ddof=1) / g.D, gh.var(ddof=1) / g.D, np.cov(gb, gh)[0, 1] / g.D
                A_, B_, C_ = H * H - q * q * v22, H * X - q * q * v12, X * X - q * q * v11
                disc = B_ * B_ - A_ * C_
                r['Rf'] = ((B_ - disc ** .5) / A_, (B_ + disc ** .5) / A_) if A_ > 0 and disc > 0 else (np.nan, np.nan)
                rows.append(r)
pd.DataFrame(rows).to_pickle(P.join(B, 'results', 'replication', 'bca.pkl'))
# refit bootstrap: resample docs, re-fold with duplicated docs kept together, refit (self only, 300 reps)
rr = []
for gi, (n, g) in enumerate(G.items()):
    if n == 'FRANK-XSum':
        continue
    rng = np.random.default_rng(900 + gi)
    for rep in range(300):
        idx = rng.integers(0, g.D, g.D)
        f = folds(g.D, 5000 + rep)[idx]
        for a in DET:
            s, h = g.s[a][idx], g.h[idx]
            w = sel_w(s)
            E = estimates(s, h, a, f, E4)
            H = gvec(w, h).mean()
            for e in E4:
                rr.append((n, a, e, rep, H, gvec(w, E[e]).mean()))
pd.DataFrame(rr, columns='group A est rep H X'.split()).to_pickle(P.join(B, 'results', 'replication', 'refit.pkl'))
print('done')
