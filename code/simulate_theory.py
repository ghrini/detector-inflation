"""Simulation check of the propositions and the Gaussian corollary (Appendix, proofs). Writes results/theory_simulation.txt"""
import os
import numpy as np
from scipy.stats import norm
from common import RES

rng = np.random.default_rng(0)
D, K = 200_000, 6
log = open(os.path.join(RES, "theory_simulation.txt"), "w")


def say(*a):
    print(*a); print(*a, file=log)


def sim(sb, s, wa, ta, wb, tb, rho):
    mu = rng.normal(0, sb, (D, 1)); q = mu + rng.normal(0, s, (D, K)); e = rng.normal(size=(D, K))
    z = rho * e + np.sqrt(1 - rho ** 2) * rng.normal(size=(D, K))
    return q, q + rng.normal(0, wa, (D, 1)) + ta * e, q + rng.normal(0, wb, (D, 1)) + tb * z, rho * ta * tb


def gain(score, v):
    i = score.argmax(1)
    return (v[np.arange(D), i] - v.mean(1)).mean()


say("Cor. (a), (b): simulated factor vs formula")
for pr in [(0, 1, 0, 1, 0, 1, .5), (.5, 1, .7, .8, .4, 1.2, .3), (.2, .3, 0, 1, .3, .8, .6), (1, 1, .1, .5, .1, .5, .2)]:
    sb, s, wa, ta, wb, tb, rho = pr
    q, a, b, gam = sim(*pr); gh = gain(a, q)
    lb = (sb**2 + s**2) / (sb**2 + s**2 + wb**2 + tb**2); la = (sb**2 + s**2) / (sb**2 + s**2 + wa**2 + ta**2)
    say(pr, "raw cross %.3f / %.3f | raw self %.3f / %.3f | cal cross %.3f / %.3f | cal self %.3f / %.3f" % (
        gain(a, b) / gh, 1 + gam / s**2, gain(a, a) / gh, 1 + ta**2 / s**2, gain(a, lb * b) / gh,
        lb * (s**2 + gam) / s**2, gain(a, la * a) / gh, la * (s**2 + ta**2) / s**2))
say("Cor. (c): covariance ratio vs formula; actual self factors; exact self gain (1-u)-(1-u)^K")
for s, ta, tb, rho, t, u in [(1, 1, 1, .3, 0, 0), (1, 1, 1, .3, -1, -.5), (1, .5, 1, .8, .8, .8), (.3, 1, 1, .5, 0, .1)]:
    q, a, b, gam = sim(0, s, 0, ta, 0, tb, rho); h = (q > t) * 1.; sdb = np.hypot(s, tb); e = (b > u) * 1.
    cov = lambda x, y: ((x - x.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).sum()
    th = norm.pdf(u / sdb) / norm.pdf(t / s) * (s**2 + gam) / (s * sdb)
    ea = (a > t / s * np.hypot(s, ta)) * 1.; share = ea.mean(); ex = (1 - share) - (1 - share) ** K
    say((s, ta, tb, rho, t, u), "cov-ratio %.3f / %.3f | rate-matched self: cov %.3f / 1/sqrt(rho) %.3f, actual R %.3f | self gain %.4f / exact %.4f" % (
        cov(e, a) / cov(h, a), th, cov(ea, a) / cov(h, a), np.sqrt((s**2 + ta**2) / s**2), gain(a, ea) / gain(a, h), gain(a, ea), ex))
say("Prop. (rate matching): minimum rate-matched self factor over random, non-Gaussian score/label models (iid candidates)")
lo = np.inf
for trial in range(300):
    n = 20000; k = int(rng.integers(2, 10)); sc = rng.random((n, k))
    knots = np.sort(rng.random(5)); vals = rng.random(6)            # arbitrary (non-monotone) P(h=1|s)
    g = vals[np.searchsorted(knots, sc)]; h = (rng.random((n, k)) < g) * 1.
    i = sc.argmax(1); ix = np.arange(n); p = h.mean()
    est = (sc > np.quantile(sc, 1 - p)) * 1.
    dh = (h[ix, i] - h.mean(1)).mean(); db = (est[ix, i] - est.mean(1)).mean()
    lo = min(lo, db - dh)
say("min (Delta_B - Delta_H) over 300 models: %.4f (theory: >= 0)" % lo)
say("Prediction 2 counterexample: rho=.5, K=16, human rate .82, share .10")
s = ta = 1.0; K = 16; D = 40000
q = rng.normal(0, 1, (D, K)); a = q + rng.normal(0, 1, (D, K)); t = norm.ppf(.18); h = (q > t) * 1.
gh = gain(a, h); er = (a > t * np.sqrt(2)) * 1.; e1 = (a > norm.ppf(.9) * np.sqrt(2)) * 1.
say("R(share .10) %.2f  R(rate-matched) %.2f  phi-ratio %.2f" % (gain(a, e1) / gh, gain(a, er) / gh, norm.pdf(norm.ppf(.9)) / norm.pdf(t)))
