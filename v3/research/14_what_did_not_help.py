"""Attempts to make the signal of v3.4 more accurate that failed. Needs fetch_4h.py and, for part 1, about 15 MB of Coin Metrics files.

1. Machine learning: ridge regression and gradient boosting on 40 price features of 18 coins, refitted every year on earlier years only,
   forecast of the next 14 days; used alone and as a veto on entries.  2. Other exits.  3. Stablecoin supply as a filter.
Needs pandas and scikit-learn.
"""
import importlib
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import WINDOWS, breakout_signal

s = importlib.import_module('13_breakout_signal')
COINS = 'ada bch bnb dash doge dot eos etc eth link ltc neo trx xlm xmr xrp zec'.split()
URL = 'https://raw.githubusercontent.com/coinmetrics/data/master/csv/%s.csv'


def coin(c, col='PriceUSD'):
    path = os.path.join(s.DATA, 'cm_%s.csv' % c)
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL % c, path)
    d = pd.read_csv(path, usecols=['time', col])
    return pd.Series(d[col].values, pd.to_datetime(d.time)).dropna()


def features(c, btc, breadth):
    l = np.log(c)
    r, v = l.diff(), l.diff().rolling(90).std()
    F = {'mom%d' % n: (l - l.shift(n)) / (v * n ** .5) for n in (3, 7, 14, 28, 56, 91, 182, 364)}
    F |= {'avg%d' % n: (l - np.log(c.rolling(n).mean())) / (v * n ** .5) for n in (10, 20, 50, 100, 200)}
    for n in (20, 55, 120, 365):
        hi, lo = c.rolling(n).max(), c.rolling(n).min()
        F['high%d' % n], F['place%d' % n] = np.log(c / hi) / (v * n ** .5), (c - lo) / (hi - lo)
    F |= {'vol30_90': np.log(r.rolling(30).std() / v), 'vol7_30': np.log(r.rolling(7).std() / r.rolling(30).std()), 'vol': np.log(v),
          'range20': np.log(c.rolling(20).max() / c.rolling(20).min()) / (v * 20 ** .5), 'skew': r.rolling(60).skew(), 'up14': (r > 0).rolling(14).mean()}
    F |= {'path%d' % n: (l - l.shift(n)).abs() / r.abs().rolling(n).sum() for n in (28, 91)}
    up, dn = r.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-r).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    F['rsi'] = up / (up + dn)
    b = np.log(btc)
    vb = b.diff().rolling(90).std()
    F |= {'btc50': (b - np.log(btc.rolling(50).mean())) / (vb * 50 ** .5), 'btc200': (b - np.log(btc.rolling(200).mean())) / (vb * 200 ** .5),
          'btc28': (b - b.shift(28)) / (vb * 28 ** .5), 'breadth': breadth, 'breadth14': breadth - breadth.shift(14)}
    return pd.DataFrame(F), (l.shift(-14) - l) / (v * 14 ** .5)


def learn():
    day = s.T.astype('datetime64[D]') == s.T
    btc = pd.Series(s.C[day], pd.DatetimeIndex(s.T[day]) - pd.Timedelta(days=1))
    P = pd.DataFrame({c: coin(c) for c in COINS}).reindex(btc.index)
    avg = P.rolling(50).mean()
    breadth = (P > avg).where(avg.notna()).mean(axis=1)
    A = []
    for n, p in [('btc', btc)] + [(c, P[c].dropna()) for c in COINS]:
        f, y = features(p, btc.reindex(p.index), breadth.reindex(p.index))
        A.append(f.assign(y=y, coin=n, t=p.index).iloc[365:])
    A = pd.concat(A).replace([np.inf, -np.inf], np.nan)
    X = A.drop(columns=['y', 'coin', 't']).clip(-6, 6).fillna(0).values
    y, t, yr, me = A.y.values, A.t.values, A.t.dt.year.values, A.coin.values == 'btc'
    out = {}
    for name, make in (('ridge regression', lambda: make_pipeline(StandardScaler(), Ridge(300))),
                       ('gradient boosting', lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=.03, max_iter=200, min_samples_leaf=400, l2_regularization=10, random_state=0))):
        p = np.full(len(A), np.nan)
        for q in range(2014, 2027):
            tr = (t < np.datetime64('%d-12-17' % (q - 1))) & np.isfinite(y)
            p[yr == q] = make().fit(X[tr][::3], np.clip(y[tr][::3], -4, 4)).predict(X[yr == q])
        ok = me & np.isfinite(p) & np.isfinite(y)
        print('   %-18s correlation with the next 14 days of Bitcoin: %s' % (name, ', '.join('%d-%d %+.2f' % (a, b, np.corrcoef(p[ok & (yr >= a) & (yr <= b)], y[ok & (yr >= a) & (yr <= b)])[0, 1]) for a, b in ((2014, 2019), (2020, 2026)))))
        z = pd.Series(p[me], pd.DatetimeIndex(t[me]) + pd.Timedelta(days=1))
        out[name] = z.reindex(pd.DatetimeIndex(s.T), method='ffill').fillna(0).values
    return out


def vetoed(ok, **k):
    """The signal with entries allowed only while `ok`."""
    b, o, p = breakout_signal(s.MODEL, s.C, s.T)[0], np.zeros(len(s.C)), 0
    for i in range(1, len(b)):
        p = int(b[i] and (p or ok[i]))
        o[i] = p
    return o


def exits(kind, x):
    """The signal with an extra exit; after it the next entry needs the signal to start again."""
    b = breakout_signal(s.MODEL, s.C, s.T)[0]
    w = pd.Series(np.log(s.C)).diff().rolling(180).std().values * 42 ** .5
    o, p, used = np.zeros(len(b)), 0, False
    for i in range(1, len(b)):
        if not b[i]:
            p, used = 0, False
        elif p == 0 and not used:
            p, hi, e = 1, s.C[i], i
        elif p:
            hi = max(hi, s.C[i])
            gain = np.log(s.C[i] / s.C[e])
            if (kind == 'trail' and np.log(hi / s.C[i]) > x * w[i]) or (kind == 'target' and gain > x * w[e]) or (kind == 'stop' and gain < -x * w[e]) or \
                    (kind == 'time' and i - e >= 6 * x and gain < 0):
                p, used = 0, True
        o[i] = p
    return o


if __name__ == '__main__':
    buy = breakout_signal(s.MODEL, s.C, s.T)[0]
    print('Per year, worst fall, Sharpe                 2014-2019           2020-2026           2014-2026         trades won  profit factor')
    print(s.line('SIGNAL of v3.4', buy))
    print('\n1. Machine learning')
    for n, z in learn().items():
        print(s.line(n + ' alone', z > 0))
        print(s.line(n + ' as a veto', vetoed(z > 0)))
    print('\n2. Extra exits, in weekly volatility')
    for k, n, xs in (('trail', 'trailing stop', (1, 1.5, 2)), ('target', 'profit target', (2, 4, 8)), ('stop', 'fixed stop', (.5, 1)), ('time', 'losing after days', (3, 7, 14))):
        for x in xs:
            print(s.line('%s %g' % (n, x), exits(k, x)))
    u = sum(coin(c, 'SplyCur').reindex(pd.date_range('2014-01-01', '2026-12-31')).ffill().fillna(0) for c in ('usdt', 'usdc', 'dai'))
    g = np.log(u / u.shift(30)).replace([np.inf, -np.inf], np.nan)
    g.index += pd.Timedelta(days=1)
    g = g.reindex(pd.DatetimeIndex(s.T), method='ffill')
    print('\n3. Stablecoins')
    print(s.line('entries only while their supply grows', vetoed(((g > 0) | (g.index < '2016-06-01')).values)))
    print(s.line('... by more than 1 % in 30 days', vetoed(((g > .01) | (g.index < '2016-06-01')).values)))
