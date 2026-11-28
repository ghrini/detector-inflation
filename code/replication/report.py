"""Print the numbers of the second reimplementation (no values from the paper in this file)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import pickle, itertools
from scipy.stats import spearmanr
pd.set_option('display.width', 250, 'display.max_columns', 50, 'display.max_rows', 400, 'display.precision', 3)
R = lambda f: P.join(B, 'results', 'replication', f)
d = pd.read_pickle(R('selection.pkl'))
d['sig'] = d.Hlo > 0
NX = ['FRANK-CNNDM', 'SummEval', 'RAGTruth']


def spread(x):
    return f"{np.mean(x):.3f} [{np.min(x):.3f},{np.max(x):.3f}]"


print('##### SELECTION: human gains')
m = d[(d.variant == 'main') & (d.A == d.B) & (d.est == 'fixed')]
t = m.groupby(['group', 'A']).agg(H=('H', 'first'), lo_min=('Hlo', 'min'), lo_max=('Hlo', 'max'), hi=('Hhi', 'mean'), z=('Ht', 'first'))
print((t * 100).round(2).assign(z=t.z.round(2)))
print('n significant by seed', m[m.sig].groupby('seed').size().tolist())
print('\n##### pooled medians by variant (excl XSum, sig H): mean over seeds [min,max]')
for v in ['main', 'mean', 'lenient', 'j7b']:
    for e in EST + ['docaware_C1']:
        x = d[(d.variant == v) & (d.est == e) & d.group.isin(NX) & d.sig]
        r = [spread(x[x.rel == r].groupby('seed').R.median()) for r in ('self', 'family', 'cross')]
        print(f'{v:8s} {e:12s}', *r, 'n=', x[x.seed == 0].groupby('rel').size().to_dict())
    x = d[(d.variant == v) & (d.est == 'fixed') & (d.A == d.B)]
    print('   share judged faithful fixed:', x[x.seed == 0].set_index(['group', 'A']).share.round(3).to_dict() if v in ('mean',) else '')
print('\n##### per-group medians (self, cross)')
for v in ['main', 'j7b']:
    for n in ['FRANK-CNNDM', 'FRANK-XSum', 'SummEval', 'RAGTruth']:
        for r in ('self', 'family', 'cross'):
            x = d[(d.variant == v) & (d.group == n) & d.sig & (d.rel == r)]
            print(v, n, r, {e: spread(x[x.est == e].groupby('seed').R.median()) for e in EST})
print('\n##### additive inflation medians over all settings (pts)')
for n in ['FRANK-CNNDM', 'FRANK-XSum', 'SummEval', 'RAGTruth']:
    for r in ('self', 'family', 'cross'):
        x = d[(d.variant == 'main') & (d.group == n) & (d.rel == r)].assign(I=lambda z: 100 * (z.X - z.H))
        print(n, r, {e: spread(x[x.est == e].groupby('seed').I.median()) for e in EST})
print('\n##### IQR, share>1, significance in self settings (sig H, excl XSum)')
for e in EST + ['docaware_C1']:
    x = d[(d.variant == 'main') & (d.A == d.B) & (d.est == e) & d.group.isin(NX) & d.sig]
    print(e, 'IQR', spread(x.groupby('seed').R.quantile(.25)), spread(x.groupby('seed').R.quantile(.75)), 'sig over (infl CI>0)',
          spread(x.assign(q=x.Ilo > 0).groupby('seed').q.mean()), '(R CI>1)', spread(x.assign(q=x.Rlo > 1).groupby('seed').q.mean()),
          'Fieller>1', spread(x.assign(q=x.Flo > 1).groupby('seed').q.mean()), 'share R>1', spread(x.assign(q=x.R > 1).groupby('seed').q.mean()),
          'sig under', spread(x.assign(q=x.Ihi < 0).groupby('seed').q.mean()), 'n', x[x.seed == 0].shape[0])
x = d[(d.variant == 'main') & (d.rel == 'cross') & d.group.isin(NX) & d.sig]
for e in EST:
    y = x[x.est == e]
    print('cross', e, 'share R<1', spread(y.assign(q=y.R < 1).groupby('seed').q.mean()), 'sig under', spread(y.assign(q=y.Ihi < 0).groupby('seed').q.mean()))
drop = lambda z: ~(((z.A == 'mc_roberta') & (z.B == 'alignscore')) | ((z.B == 'mc_roberta') & (z.A == 'alignscore')) | ((z.A == 'factcg') & z.B.isin(MC)) | ((z.B == 'factcg') & z.A.isin(MC)))
y = x[drop(x)]
print('cross dropping overlaps', {e: spread(y[y.est == e].groupby('seed').R.median()) for e in EST})
print('\n##### matrices seed-mean R')
for n in ['RAGTruth', 'SummEval', 'FRANK-CNNDM', 'FRANK-XSum']:
    for e in EST:
        x = d[(d.variant == 'main') & (d.group == n) & (d.est == e)]
        print(n, e)
        print(x.pivot_table(index='A', columns='B', values='R', aggfunc='mean').loc[DET, DET].round(2).to_string())
        sd = x.pivot_table(index='A', columns='B', values='R', aggfunc='std').loc[DET, DET].values
        print('   max fold-seed sd', np.round(np.nanmax(sd), 3))
print('\n##### rate-matched vs AUROC Spearman')
mi = pickle.load(open(R('misc.pkl'), 'rb'))
for n in ['FRANK-CNNDM', 'FRANK-XSum', 'SummEval', 'RAGTruth']:
    x = d[(d.variant == 'main') & (d.A == d.B) & (d.group == n) & (d.est == 'rate')]
    print(n, 'rate~auc', spread([spearmanr(y.set_index('A').R.loc[DET], [mi['auc'][n, a] for a in DET])[0] for _, y in x.groupby('seed')]),
          'calib~icc', spread([spearmanr(y.set_index('A').R.loc[DET], [mi['icc'][n, a] for a in DET])[0] for _, y in d[(d.variant == 'main') & (d.A == d.B) & (d.group == n) & (d.est == 'calib')].groupby('seed')]))
print('\n##### operating-point prediction')
x = d[(d.variant == 'main') & (d.A == d.B) & d.sig]
for sd, y in x.groupby('seed'):
    p = y.pivot(index=['group', 'A'], columns='est', values='R')
    s = y.pivot(index=['group', 'A'], columns='est', values='share')
    hr = y.groupby(['group', 'A']).hrate.first()
    bad = []
    for e in ('fixed', 'tuned'):
        pred = (s[e] - .5).abs() < (hr - .5).abs()
        obs = p[e] > p['rate']
        bad += [(e,) + i + (round(s[e][i], 4),) for i in p.index if pred[i] != obs[i]]
    print(sd, 2 * len(p), 'violations', bad)
print('\n##### doc-aware closer to 1 (RAGTruth), 7 self')
for dv in ('docaware', 'docaware_C1'):
    x = d[(d.variant == 'main') & (d.A == d.B) & (d.group == 'RAGTruth')]
    print(dv, [int(((y[y.est == dv].set_index('A').R - 1).abs() < (y[y.est == 'calib'].set_index('A').R - 1).abs()).sum()) for _, y in x.groupby('seed')])
print(d[(d.variant == 'main') & (d.A == d.B) & d.est.isin(['calib', 'docaware', 'docaware_C1'])].pivot_table(index=['group', 'A'], columns='est', values='R').round(3))
print('\n##### 7B vs 3B judge self')
for v, j in (('main', 'qwen_judge'), ('j7b', 'qwen_judge_7b')):
    x = d[(d.variant == v) & (d.A == j) & (d.B == j)]
    print(j)
    print(x.groupby(['group', 'est'])[['R', 'Rlo', 'Rhi', 'H']].mean().round(3).to_string())
print('\n##### AUROC/ICC etc')
for k in ('t1', 'best', 'icc_h', 'c7_all', 'oracle_len'):
    print(k, mi[k])
for n in NX + ['FRANK-XSum']:
    print(n, 'sum/sent corr 3B-7B', mi['c7', n])
print(pd.Series(mi['auc']).unstack(0).round(3)); print(pd.Series(mi['sauc']).unstack(0).round(3)); print(pd.Series(mi['icc']).unstack(0).round(3))
print('median ICC over 7:', {n: np.median([mi['icc'][n, a] for a in DET]).round(3) for n in NX})
for n in NX + ['FRANK-XSum']:
    fam = [mi['rescorr'][n, a, b] for a, b in itertools.combinations(DET, 2) if relation(a, b) == 'family']
    cr = [mi['rescorr'][n, a, b] for a, b in itertools.combinations(DET, 2) if relation(a, b) == 'cross']
    cs = [mi['rescorr'][n, a, b] for a, b in itertools.combinations(DET, 2) if relation(a, b) == 'cross' and 'summac_zs' not in (a, b)]
    print('resid corr', n, np.mean(fam).round(3), np.mean(cr).round(3), np.mean(cs).round(3))
print('\n##### pools')
p = mi['pools']
for pn in ['all', 'l7b_mistral', 'l13_l70', 'gpt']:
    x = p[p.pool == pn]
    s = x[x.rel == 'self']
    med = lambda z: spread(z.groupby('seed').X.median() * 100)
    print(pn, 'rand', x['rand'].iloc[0].round(4), 'H med', round(100 * s[(s.seed == 0) & (s.est == 'fixed')].H.median(), 2), 'self', {e: med(s[s.est == e]) for e in ['fixed', 'tuned', 'rate', 'calib', 'own']},
          'cross', {e: med(x[(x.rel == 'cross') & (x.est == e)]) for e in ['fixed', 'tuned', 'calib']})
    q = s[(s.seed == 0)]
    print('   human gain per selector', (100 * q[q.est == 'fixed'].set_index('A')[['H', 'Hlo', 'Hhi']]).round(2).values.tolist(), 'tuned infl sig', int((q[q.est == 'tuned'].Ilo > 0).sum()), 'calib infl sig', int((q[q.est == 'calib'].Ilo > 0).sum()))
print('\n##### covariance ratio')
c = mi['cov']
for crit, filt in (('excl XSum, H>2pt', lambda z: z.group.isin(NX) & (z.H > .02)), ('excl XSum, sig', lambda z: z.group.isin(NX) & ~((z.group == 'SummEval') & (z.A == 'mc_deberta'))), ('all groups, H>2pt', lambda z: z.H > .02)):
    for es in (['fixed', 'tuned', 'rate', 'calib'], ['fixed', 'tuned', 'calib']):
        for nosc in (False, True):
            res = []
            for sd, x in c[filt(c) & c.est.isin(es)].groupby('seed'):
                if nosc: x = x[x.B != 'summac_zs']
                ok = x[(x.R > 0) & (x.pred > 0)]
                lr, lp = np.log(ok.R), np.log(ok.pred)
                cc = {e: np.corrcoef(lr[ok.est == e], lp[ok.est == e])[0, 1].round(2) for e in es}
                sf = ok[ok.rel == 'self']
                cself = {e: np.corrcoef(np.log(sf[sf.est == e].R), np.log(sf[sf.est == e].pred))[0, 1].round(2) for e in es} if not nosc or True else 0
                oos = [];  ins = []
                for t in range(10):
                    z = x[(x['h%d' % t] > .02)]
                    a = np.log(z['p%d' % t]) - np.log(z['o%d' % t]); oos.append(np.nanmedian(np.abs(a)))
                    a = np.log(z['q%d' % t]) - np.log(z['o%d' % t]); ins.append(np.nanmedian(np.abs(a)))
                res.append((len(ok), len(x), round(np.corrcoef(lr, lp)[0, 1], 3), cc, cself, 'medabs', round((lr - lp).abs().median(), 3), 'oos', round(np.mean(oos), 3), 'half-in', round(np.mean(ins), 3),
                            'summac_eval', (x.B == 'summac_zs').sum(), ((x.B == 'summac_zs') & (x.R < 1)).sum()))
            print(crit, es, 'noSummaC' if nosc else '', *res[:2], sep='\n   ')
print('\n##### held-out ensemble (median over sig selectors excl XSum)')
e_ = mi['ens']; e_ = e_[e_.group.isin(NX) & ~((e_.group == 'SummEval') & (e_.A == 'mc_deberta'))]
for e in ('fixed', 'tuned', 'calib'):
    x = e_[e_.est == e].groupby('seed'); print(e, 'all others', spread(x.Roth.median()), 'cross only', spread(x.Rcro.median()))
print('\n##### lengths'); print(mi['len'].round(2).to_string())
print('\n##### split'); x = mi['split']; print(x.groupby(['seed', 'split', 'est']).R.median().unstack().groupby('split').agg(['mean', 'min', 'max']).round(3).to_string(), x.groupby('split').n.first().to_dict())
print(x[x.seed == 0].groupby(['split', 'A']).t.first().unstack(0).round(2))
print('\n##### K subsets')
x = mi['ks']; x = x[~((x.group == 'SummEval') & (x.A == 'mc_deberta')) & (x.group != 'FRANK-XSum')]
for n in NX:
    for K, y in x[x.group == n].groupby('K'):
        o = {}
        for e in ('fixed', 'tuned', 'rate', 'calib'):
            o[e] = 'ratioOfMeans %.2f meanR %.2f medianR %.2f' % (y[e].mean() / y.h.mean(), (y[e] / y.h).mean(), (y[e] / y.h).median())
        print(n, K, o)
print('\n##### transfer (pts)')
x = mi['transfer'].assign(I=lambda z: 100 * (z.X - z.H)); x = x[x.A != 'qwen_judge_7b']
print(x.groupby(['group', 'incX']).I.agg(['mean', 'median']).round(2))
print('\n##### label budget')
b = pd.read_pickle(R('budget.pkl'))
for dets, tag in ((DET, '3B'), (DET[:-1] + ['qwen_judge_7b'], '7B')):
    x = b[b.A.isin(dets)].copy()
    for e in ('calib', 'tuned', 'lab'):
        x['e_' + e] = (x[e] - x.H) * 100; x['f_' + e] = (x[e] - x.Hall) * 100
    g_ = x.groupby(['seed', 'group', 'n', 'A'])
    rm = g_[['e_calib', 'e_tuned', 'e_lab', 'f_lab']].agg(lambda z: (z ** 2).mean() ** .5); bi = g_[['e_calib', 'e_tuned']].mean()
    a = rm.groupby(['seed', 'group', 'n']).mean(); bb = bi.groupby(['seed', 'group', 'n']).mean()
    print(tag, 'RMSE (mean over selectors)'); print(a.groupby(['group', 'n']).mean().round(2)); print('bias'); print(bb.groupby(['group', 'n']).mean().round(2))
    print('n=10 avg over groups, per seed'); print(a.xs(10, level='n').groupby('seed').mean().round(2))
    po = x.groupby(['seed', 'group', 'n'])[['e_calib', 'e_tuned']].agg(lambda z: (z ** 2).mean() ** .5); print('pooled RMSE', po.xs(10, level='n').groupby('seed').mean().round(2).values.tolist())
print('mean human gain SummEval', 100 * b[(b.group == 'SummEval') & b.A.isin(DET)].groupby('A').Hall.first().mean())
print('\n##### DELETION')
z = pd.read_pickle(R('deletion.pkl')); pr = pd.read_pickle(R('pron.pkl'))
for mode in ('crossfit', 'global'):
    x = z[(z.tag == '3B') & (z['mode'] == mode) & (z.q == .1)]
    s = x[x.gate == x.B]
    tb = s.pivot_table(index=['group', 'gate'], columns='est', values='X') * 100
    oth = x[x.rel == 'cross'].groupby(['seed', 'group', 'gate', 'est']).X.median().groupby(['group', 'gate', 'est']).mean().unstack() * 100
    oth2 = x[x.rel.isin(['cross', 'family'])].groupby(['seed', 'group', 'gate', 'est']).X.median().groupby(['group', 'gate', 'est']).mean().unstack() * 100
    bs_ = s[s.est == 'fixed'].groupby(['group', 'gate'])[['flag', 'oc', 'rec', 'ne', 'before', 'after', 'H', 'Hlo', 'Hhi']].mean() * 100
    print(mode); print(pd.concat([bs_, tb, oth[['fixed', 'calib']].add_prefix('cross_'), oth2[['fixed', 'calib']].add_prefix('others_')], axis=1).round(2).to_string())
    print('seed sd of X', (s.groupby(['group', 'gate', 'est']).X.std() * 100).max().round(2))
    for tag in ('3B', '7B'):
        s = z[(z.tag == tag) & (z['mode'] == mode) & (z.q == .1) & (z.gate == z.B)].assign(R=lambda q: q.X / q.H)
        th = s[s.est.isin(['fixed', 'tuned'])]
        print(tag, 'inflated (point) per seed', th.assign(q=th.X > th.H).groupby('seed').q.sum().tolist(), 'significantly inflated (pct CI)', th.assign(q=th.Ilo > 0).groupby('seed').q.sum().tolist(), 'studentised t>1.96', th.assign(q=th.t > 1.96).groupby('seed').q.sum().tolist(), 'R CI>1', th.assign(q=th.Rlo > 1).groupby('seed').q.sum().tolist())
        print('   rate-matched inflated', s[s.est == 'rate'].assign(q=lambda w: w.X > w.H).groupby('seed').q.sum().tolist())
        print('   not sig:', th[(th.Ilo <= 0)].groupby(['group', 'gate', 'est'])[['X', 'H', 'Ilo', 'Ihi']].mean().round(4).to_string())
        print('   median R', {(n, e): spread(s[(s.group == n) & (s.est == e)].groupby('seed').R.median()) for n in ('RAGTruth', 'FRANK-CNNDM') for e in ('fixed', 'tuned', 'rate', 'calib')})
        j = 'qwen_judge' if tag == '3B' else 'qwen_judge_7b'
        print('   judge row', s[s.gate == j].groupby(['group', 'est'])[['R', 'Rlo', 'Rhi', 'oc', 'rec', 'H', 'Hlo', 'Hhi']].mean().round(3).to_string())
for q in (.05, .1, .2, .3):
    for tag in ('3B', '7B'):
        s = z[(z.tag == tag) & (z['mode'] == 'crossfit') & (z.q == q) & (z.gate == z.B) & z.est.isin(['fixed', 'tuned'])]
        print('flag', q, tag, 'inflated', s.assign(w=s.X > s.H).groupby('seed').w.sum().tolist(), 'sig infl', s.assign(w=s.Ilo > 0).groupby('seed').w.sum().tolist(), 'sig human gain', z[(z.tag == tag) & (z['mode'] == 'crossfit') & (z.q == q) & (z.gate == z.B) & (z.est == 'fixed')].assign(w=lambda a: a.Hlo > 0).groupby('seed').w.sum().tolist())
x = z[(z['mode'] == 'oracle') & (z.tag == '3B')].assign(R=lambda q: q.X / q.H)
print('oracle', x.groupby('group')[['H', 'ne', 'before', 'after']].mean().round(4).to_string())
print('oracle credit R (median over dets)', x.groupby(['seed', 'group', 'est']).R.median().groupby(['group', 'est']).mean().unstack().round(3).to_string(), 'X pts', (100 * x.groupby(['seed', 'group', 'est']).X.median().groupby(['group', 'est']).mean().unstack()).round(2).to_string())
x = z[(z['mode'] == 'random') & (z.tag == '3B')]
print('random', (100 * x[x.est == 'fixed'].groupby(['group'])[['H', 'ne', 'before', 'after', 'oc', 'rec']].mean()).round(2).to_string(), (100 * x.groupby(['gate', 'group', 'est']).X.median().groupby(['group', 'est']).mean().unstack()).round(2).to_string(),
      (100 * x.groupby(['B', 'group', 'est']).X.mean().groupby(['group', 'est']).median().unstack()).round(2).to_string())
print('pronoun', pr[pr.tag == '3B'].groupby('group')[['p_wide', 'p_narrow']].median().round(4).to_string())
