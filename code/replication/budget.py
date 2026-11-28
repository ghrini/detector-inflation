import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
G = load(names=('FRANK-CNNDM', 'SummEval', 'RAGTruth'))
rows = []
for sd in range(3):
    for gi, (n, g) in enumerate(G.items()):
        rng = np.random.default_rng(sd * 1000 + gi)
        for nn in (10, 20, 50, 100, 200):
            if nn > {'FRANK-CNNDM': 100, 'SummEval': 50, 'RAGTruth': 200}[n]:
                continue
            for rep in range(100):
                p = rng.permutation(g.D)
                tr, te = p[:nn], p[nn:]
                for a in DET + ['qwen_judge_7b']:
                    w = sel_w(g.s[a])
                    gh = gvec(w, g.h)
                    s, h = g.s[a][tr], g.h[tr]
                    t = tune_bal(s, h)
                    ec = iso(s, h).predict(g.s[a][te].ravel()).reshape(-1, g.K)
                    et = (g.s[a][te] > t).astype(float)
                    rows.append((sd, n, nn, rep, a, gh[te].mean(), gvec(w[te], ec).mean(), gvec(w[te], et).mean(), gh[tr].mean(), gh.mean()))
pd.DataFrame(rows, columns='seed group n rep A H calib tuned lab Hall'.split()).to_pickle(P.join(B, 'results', 'replication', 'budget.pkl'))
print('done')
