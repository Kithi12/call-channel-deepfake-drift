"""Sir's task 4 (part 1): the axis-drift predictor against simple baselines, all fitted on the same 22 stages.
Predictors of genuine rejection (test half, clean development threshold):
  always_safe   predict 0
  constant      mean rejection over the training stages
  size17        logistic curve on the drift's size at layer 17 (direction ignored)
  axis17        logistic curve on the drift along the clean class axis at layer 17 (the paper's predictor)
Evaluation: leave-one-stage-out and leave-one-family-out on the 22 stages, and the 12 held-out channels.
Usage: python3 predictor_baselines.py <repo dir> <out prefix>"""
import sys, numpy as np, pandas as pd
from scipy.optimize import curve_fit

repo, out = sys.argv[1], sys.argv[2]
g = pd.read_csv(f'{repo}/week04/geometry_all_stages.csv')
p = pd.read_csv(f'{repo}/week04/predictor_table.csv')
h = pd.read_csv(f'{repo}/week5/heldout_stages.csv')
g17 = g[(g.cls == 'genuine') & (g.layer == 17) & (g.half == 'test')].set_index(['model', 'stage'])

def logistic(m, a, b): return 1 / (1 + np.exp(-a * (m - b)))
def fit(x, y):
    (a, b), _ = curve_fit(logistic, x, y, p0=[8, 0.6], maxfev=20000); return a, b

FAM = lambda s: ('amrnb' if s.startswith('amrnb') or s.startswith('webrtc_amrnb') or s.startswith('chain') else
                 'opus_nb' if s.startswith('opus_nb') else 'g711' if s.startswith('g711') else s)

PRED = ['always_safe', 'constant', 'size17', 'axis17']
def predict(name, xtr, ytr, xte):
    if name == 'always_safe': return np.zeros(len(xte['axis17']))
    if name == 'constant': return np.full(len(xte['axis17']), ytr.mean())
    a, b = fit(xtr[name], ytr); return logistic(xte[name], a, b)

rows, fits = [], []
for m in ('A', 'B', 'SLS'):
    d = p[p.model == m].copy()
    d['axis17'] = d.layer17_proj_genuine
    d['size17'] = [g17.loc[(m, s), 'rel_norm'] for s in d.stage]
    d['fam'] = d.stage.map(FAM)
    y = d.real_rejected.values
    a, b = fit(d.axis17.values, y); fits.append(dict(model=m, a=a, b=b))
    X = {k: d[k].values for k in ('axis17', 'size17')}
    # cross-validation on the 22 stages
    for scheme, groups in (('leave-one-stage-out', d.stage.values), ('leave-one-family-out', d.fam.values)):
        for name in PRED:
            pr = np.zeros(len(d))
            for grp in np.unique(groups):
                te = groups == grp; tr = ~te
                pr[te] = predict(name, {k: v[tr] for k, v in X.items()}, y[tr], {k: v[te] for k, v in X.items()})
            err = pr - y
            rows.append(dict(model=m, eval=scheme, predictor=name, mae=np.abs(err).mean() * 100,
                             mae_damaging=np.abs(err[y > .10]).mean() * 100, mae_harmless=np.abs(err[y <= .10]).mean() * 100,
                             signed=err.mean() * 100, n_damaging=int((y > .10).sum()), n=len(y)))
    # held-out channels: fit on all 22, apply to the 12
    hh = h[h.model == m]
    Xh = {'axis17': hh.l17.values, 'size17': hh.size17.values}; yh = hh.real_rejected.values
    for name in PRED:
        pr = predict(name, X, y, Xh); err = pr - yh
        rows.append(dict(model=m, eval='held-out (12)', predictor=name, mae=np.abs(err).mean() * 100,
                         mae_damaging=np.abs(err[yh > .10]).mean() * 100 if (yh > .10).any() else np.nan,
                         mae_harmless=np.abs(err[yh <= .10]).mean() * 100, signed=err.mean() * 100,
                         n_damaging=int((yh > .10).sum()), n=len(yh)))
    # rank agreement on the 22 stages
    from scipy.stats import spearmanr
    rows.append(dict(model=m, eval='spearman, 22 stages', predictor='axis17', mae=spearmanr(d.axis17, y)[0]))
    rows.append(dict(model=m, eval='spearman, 22 stages', predictor='size17', mae=spearmanr(d.size17, y)[0]))
R = pd.DataFrame(rows); R.to_csv(out + '_results.csv', index=False)
pd.DataFrame(fits).to_csv(out + '_fits.csv', index=False)
print(pd.DataFrame(fits).round(3).to_string(index=False))
print(R.round(2).to_string(index=False))
