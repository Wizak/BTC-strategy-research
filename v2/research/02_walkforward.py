"""Walk-forward backtest: every forecast uses parameters fitted only on data before its origin.

Origins: every 14 days from 2014-01-01. Compares the v2 model with its building blocks,
with "no change", and with a v1-style power law + damped harmonics model.
Also prints the empirical error quantiles used for the probability fan and their calibration.
"""
import datetime as dt

import numpy as np

import btcmodel as bm

data, args = bm.cli(__doc__)
d = data
HZ = [30, 90, 180, 365, 730, 1460]
DD = d.Dall - bm.GENESIS


def harm_feats(idx, beta=0.763, T=1461.0):
    """Power law plus three harmonics of the halving period with a power-law damped amplitude (v1 M13 form)."""
    x = DD[idx]
    damp = (x / 1000.0) ** (-beta)
    X = [d.LT[idx]]
    for k in (1, 2, 3):
        X += [damp * np.cos(2 * np.pi * k * x / T), damp * np.sin(2 * np.pi * k * x / T)]
    return X


NAMES = ['no change', 'supply line', 'power-law line', 'supply line + reversion', 'power law + reversion',
         'v2 (final)', 'v2 without power-law leg', 'v2 without cycle profile',
         'harmonics (v1-style), free', 'harmonics (v1-style), anchored']
err = {h: {n: [] for n in NAMES} for h in HZ}
org = {h: [] for h in HZ}

for i in d.origins():
    p = bm.fit(d, i)
    tr = np.arange(i + 1)
    X = harm_feats(tr)
    w = bm.ols(X, d.Y[:i + 1])
    hm = lambda j: w[0] + sum(w[k + 1] * harm_feats(np.array([j]))[k][0] for k in range(7))
    h0 = hm(i)
    for h in HZ:
        t = i + h
        if t >= d.N:
            continue
        f = bm.forecast(d, i, h, p)
        pr = {'no change': f['no_change'], 'supply line': f['supply_line'], 'power-law line': f['power_line'],
              'supply line + reversion': f['supply_revert'], 'power law + reversion': f['power_revert'],
              'v2 (final)': f['v2'],
              'v2 without power-law leg': bm.forecast(d, i, h, p, w_pl=0.0)['v2'],
              'v2 without cycle profile': bm.forecast(d, i, h, p, w_cyc=0.0)['v2'],
              'harmonics (v1-style), free': hm(t),
              'harmonics (v1-style), anchored': hm(t) + (d.Y[i] - h0) * 0.5 ** (h / bm.HALF_LIFE)}
        for n in NAMES:
            err[h][n].append(pr[n] - d.Y[t])
        org[h].append(d.D[i])


def table(title, sel):
    print(title)
    print('%-34s' % 'horizon, days', *['%6d' % h for h in HZ])
    for n in NAMES:
        row = []
        for h in HZ:
            v = np.array(err[h][n])[sel(np.array(org[h]))]
            row.append('%6.3f' % bm.rmse(v) if len(v) > 5 else '   n/a')
        print('%-34s' % n, *row)


c20 = bm.day(dt.date(2020, 1, 1))
c23 = bm.day(dt.date(2023, 1, 1))
print('RMSE in log10 units (0.30 = a factor of 2). Forecasts per horizon:', {h: len(org[h]) for h in HZ})
table('\nAll origins 2014+', lambda m: m >= 0)
table('\nOrigins 2014-2019', lambda m: m < c20)
table('\nOrigins 2020+', lambda m: m >= c20)
table('\nOrigins 2023+', lambda m: m >= c23)
print('\nBias of v2 (mean forecast - actual, log10):', {h: round(float(np.mean(err[h]['v2 (final)'])), 3) for h in HZ})

# ---- probability fan: quantiles of actual - forecast for forecasts made in 2018+ ----
c18 = bm.day(dt.date(2018, 1, 1))
qs = [0.05, 0.25, 0.5, 0.75, 0.95]
print('\nError quantiles of v2, log10(actual / forecast), forecasts made in 2018+ (q05 q25 q50 q75 q95):')
for h in HZ[:5]:
    e = -np.array(err[h]['v2 (final)'])[np.array(org[h]) >= c18]
    q = np.quantile(e, qs)
    print('  %4d d  %s   as price multiples %s' % (h, ' '.join('%+.3f' % x for x in q), ' '.join('%.2f' % 10 ** x for x in q)))

print('\nCalibration: band built only from errors already realised at each origin')
for h in HZ[:5]:
    e = -np.array(err[h]['v2 (final)'])
    m = np.array(org[h])
    c50, c90 = [], []
    for k in range(len(e)):
        past = e[m + h <= m[k]]
        if len(past) < 40:
            continue
        lo5, lo25, hi75, hi95 = np.quantile(past, [0.05, 0.25, 0.75, 0.95])
        c50.append(lo25 <= e[k] <= hi75)
        c90.append(lo5 <= e[k] <= hi95)
    print('  %4d d  50%% band covered %.0f%%, 90%% band covered %.0f%%  (n=%d)' % (h, 100 * np.mean(c50), 100 * np.mean(c90), len(c50)))
