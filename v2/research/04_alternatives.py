"""Model zoo: everything that was tried against the v2 model and did not beat it.

Needs the full Coin Metrics file (columns CapMVRVCur, AdrActCnt in addition to PriceUSD).
Walk-forward from 2014, same protocol as 02_walkforward.py.

  ridge        ridge regression of the h-day return on deviations, momentum, volatility,
               drawdown, time since the all-time high and cycle phase
  kNN          mean h-day return of the 40 most similar past states
  realized     price reverts to realized price times its historical mean MVRV
  metcalfe     price reverts to a log-log fit on active addresses
  blends       simple averages / medians of the above with v2
"""
import csv
import datetime as dt

import numpy as np

import btcmodel as bm

data, args = bm.cli(__doc__)
d = data
N, Y = d.N, d.Y
HZ = [30, 90, 180, 365, 730]

rows = {bm.day(dt.date.fromisoformat(r['time'][:10])): r for r in csv.DictReader(open(args.price))}


def column(name):
    v = np.array([float(rows[t][name]) if rows[t].get(name) not in (None, '') else np.nan for t in d.D])
    for k in range(1, N):
        if np.isnan(v[k]):
            v[k] = v[k - 1]
    return v


def lag(v, n):
    o = np.zeros(len(v))
    o[n:] = v[n:] - v[:-n]
    return o


def trailing_mean(v, n):
    c = np.cumsum(np.insert(np.nan_to_num(v), 0, 0))
    return np.array([(c[k + 1] - c[max(0, k - n + 1)]) / (k + 1 - max(0, k - n + 1)) for k in range(len(v))])


have_chain = 'CapMVRVCur' in next(iter(rows.values()))
if have_chain:
    LM = np.log10(column('CapMVRVCur'))
    LRP = Y - LM                                   # log realized price
    lad = np.log10(np.maximum(trailing_mean(column('AdrActCnt'), 30), 1))
    rp_growth = lag(LRP, 365)
else:
    print('no on-chain columns in the price file: realized-price and Metcalfe models are skipped')

r1 = np.diff(Y, prepend=Y[0])
mom30, mom90, mom365 = lag(Y, 30), lag(Y, 90), lag(Y, 365)
vol90 = np.array([r1[max(0, k - 89):k + 1].std() for k in range(N)])
ath = np.maximum.accumulate(Y)
ddn = Y - ath
tath = np.zeros(N)
last = 0
for k in range(N):
    if Y[k] >= ath[k]:
        last = k
    tath[k] = (k - last) / 365.25
ph = d.PH[:N]

NAMES = ['no change', 'v2 (final)', 'power law + reversion', 'ridge', 'kNN', 'mean(v2, ridge)']
if have_chain:
    NAMES += ['realized price', 'metcalfe', 'mean(v2, PL rev, realized)', 'median(v2, PL rev, realized)']
err = {h: {n: [] for n in NAMES} for h in HZ}
org = {h: [] for h in HZ}

for i in d.origins():
    p = bm.fit(d, i)
    zp = Y[:i + 1] - (p['c'] + p['d'] * d.LT[:i + 1])
    F = np.column_stack([p['z'], zp, mom30[:i + 1], mom90[:i + 1], mom365[:i + 1], vol90[:i + 1] * 30, ddn[:i + 1],
                         np.minimum(tath[:i + 1], 3), np.sin(2 * np.pi * ph[:i + 1]), np.cos(2 * np.pi * ph[:i + 1])])
    for h in HZ:
        t = i + h
        if t >= N:
            continue
        f = bm.forecast(d, i, h, p)
        pr = {'no change': Y[i], 'v2 (final)': f['v2'], 'power law + reversion': f['power_revert']}
        J = np.arange(700, i - h, 7)                 # past states whose h-day outcome is already known
        if len(J) > 120:
            X, yv = F[J], Y[J + h] - Y[J]
            mu, sg = X.mean(0), X.std(0) + 1e-9
            Xs, x0 = (X - mu) / sg, (F[i] - mu) / sg
            w = bm.ols([Xs[:, k] for k in range(Xs.shape[1])], yv, lam=30.0)
            pr['ridge'] = Y[i] + w[0] + float(w[1:] @ x0)
            dist = ((Xs[:, [0, 3, 8, 9]] - x0[[0, 3, 8, 9]]) ** 2).sum(axis=1)
            pr['kNN'] = Y[i] + yv[np.argsort(dist)[:40]].mean()
        else:
            pr['ridge'] = pr['kNN'] = f['v2']
        pr['mean(v2, ridge)'] = (f['v2'] + pr['ridge']) / 2
        if have_chain:
            mbar = np.nanmean(LM[400:i + 1])
            g = max(0.0, rp_growth[i]) / 365.0
            pr['realized price'] = LRP[i] + g * h + mbar + (LM[i] - mbar) * 0.5 ** (h / bm.HALF_LIFE)
            a, b = bm.ols([lad[700:i + 1]], Y[700:i + 1])
            pr['metcalfe'] = a + b * lad[i] + (Y[i] - (a + b * lad[i])) * 0.5 ** (h / bm.HALF_LIFE)
            trio = [f['v2'], f['power_revert'], pr['realized price']]
            pr['mean(v2, PL rev, realized)'] = float(np.mean(trio))
            pr['median(v2, PL rev, realized)'] = float(np.median(trio))
        for n in NAMES:
            err[h][n].append(pr[n] - Y[t])
        org[h].append(d.D[i])


def table(title, sel):
    print(title)
    print('%-32s' % 'horizon, days', *['%6d' % h for h in HZ])
    for n in NAMES:
        print('%-32s' % n, *['%6.3f' % bm.rmse(np.array(err[h][n])[sel(np.array(org[h]))]) for h in HZ])


c20 = bm.day(dt.date(2020, 1, 1))
print('data to %s. RMSE in log10 units.' % bm.date(d.D[-1]))
table('\nAll origins 2014+', lambda m: m >= 0)
table('\nOrigins 2014-2019', lambda m: m < c20)
table('\nOrigins 2020+', lambda m: m >= c20)
