"""What has worked in trading Bitcoin: textbook rules with textbook settings on daily closes, and Fibonacci levels against all others.

Position set at each daily close, 0.1 % cost per trade, no interest on cash, no funding on shorts.
Timing test: the same positions shifted in time by 90 days or more keep the exposure and lose the timing.
p = share of shifts with an equal or better Sharpe ratio; p* = the same against the best of all rules under every shift.
"""
import csv
import datetime as dt

import numpy as np

from model import Model, default_csv, load_weekly

COST = .001
g = np.random.default_rng(1)
raw = {r['time'][:10]: r for r in csv.DictReader(open(default_csv().replace('btc.csv', 'btc_coinmetrics.csv')))}
rows = list(csv.DictReader(open(default_csv())))
D = [dt.date.fromisoformat(r['time'][:10]) for r in rows]
P = np.array([float(r['PriceUSD']) for r in rows])
N, r1 = len(P), np.r_[P[1:] / P[:-1] - 1, 0]
yr = np.array([x.year for x in D])
col = lambda k: np.array([float(raw.get(str(x), {}).get(k) or 'nan') for x in D])


def sma(x, w):
    c = np.r_[0, np.cumsum(x)]
    return np.r_[np.full(w - 1, np.nan), (c[w:] - c[:-w]) / w]


def ema(x, w):
    o = np.array(x, float)
    for i in range(1, len(x)):
        o[i] = o[i - 1] + 2 / (w + 1) * (x[i] - o[i - 1])
    return o


def roll(x, w, f):
    """f over the w days before each day."""
    return np.array([f(x[i - w:i]) if i >= w else np.nan for i in range(len(x))])


def rsi(n):
    a = b = 0.
    o = np.full(N, 50.)
    for i in range(1, N):
        x = P[i] - P[i - 1]
        a, b = (a * (n - 1) + max(x, 0)) / n, (b * (n - 1) + max(-x, 0)) / n
        o[i] = 100 * a / (a + b + 1e-12)
    return o


def swing(buy, sell):
    o, p = np.zeros(N), 0
    for i in range(N):
        p = 1 if p == 0 and buy[i] else 0 if p == 1 and sell[i] else p
        o[i] = p
    return o


def stats(pos, ix):
    p = pos[ix]
    x = p * r1[ix] - COST * np.abs(np.diff(np.r_[0, p]))
    e = np.cumprod(1 + x)
    return e[-1] ** (365.25 / len(ix)) - 1, (np.r_[1, e] / np.maximum.accumulate(np.r_[1, e]) - 1).min(), x.mean() / (x.std() + 1e-12) * 365.25 ** .5


# weekly signals of v3, held for the following week
wd, wy = load_weekly()
m = Model(wd, wy)
wz, wP = m.cheapness(), 10 ** wy
wma = sma(wP, 20)
at = np.searchsorted(np.array([x.toordinal() for x in wd]), [x.toordinal() for x in D], side='right') - 1
week = lambda s: np.where(at >= 0, np.nan_to_num(np.asarray(s, float))[np.maximum(at, 0)], 0.)
rule, under = (wP > wma) & (wz < 1), wP < wma
turn = wma < np.r_[np.full(4, np.nan), wma[:-4]]

lp, R, R2 = np.log(P), rsi(14), rsi(2)
mid, sd = sma(P, 20), np.sqrt(np.maximum(sma(P ** 2, 20) - sma(P, 20) ** 2, 0))
macd = ema(P, 12) - ema(P, 26)
mom = lambda k: np.r_[np.full(k, np.nan), lp[k:] - lp[:-k]]
don = lambda a, b: swing(P > roll(P, a, np.max), P < roll(P, b, np.min))
HALV = [dt.date(2012, 11, 28), dt.date(2016, 7, 9), dt.date(2020, 5, 11), dt.date(2024, 4, 20), dt.date(2028, 4, 15)]
mvrv, hr = col('CapMVRVCur'), col('HashRate')
last = np.flatnonzero(~np.isnan(hr))[-1]
fill = lambda x: np.where(np.arange(N) > last, x[last], np.nan_to_num(x))
mvrv, hr = fill(mvrv), fill(hr)

RULES = [
    ('TREND', None),
    ('price above 200-day average', P > sma(P, 200)),
    ('price above 50-day average', P > sma(P, 50)),
    ('golden cross: 50-day above 200-day', sma(P, 50) > sma(P, 200)),
    ('breakout: 20-day high in, 10-day low out', don(20, 10)),
    ('breakout: 55-day high in, 20-day low out', don(55, 20)),
    ('average of 9 breakouts (5-360 days)', np.mean([don(k, max(2, k // 2)) for k in (5, 10, 20, 30, 60, 90, 150, 250, 360)], 0)),
    ('up over the last 7 days', mom(7) > 0),
    ('up over the last 28 days', mom(28) > 0),
    ('up over the last 365 days', mom(365) > 0),
    ('MACD 12/26 above zero', macd > 0),
    ('MACD above its signal line', macd > ema(macd, 9)),
    ('v3 RULE: 20-week average, below +1 sigma', week(rule)),
    ('BUYING WEAKNESS', None),
    ('RSI 14: buy under 30, sell over 70', swing(R < 30, R > 70)),
    ('RSI 2: buy under 10, sell over 90', swing(R2 < 10, R2 > 90)),
    ('Bollinger: buy lower band, sell upper', swing(P < mid - 2 * sd, P > mid + 2 * sd)),
    ('buy a 30 % fall from the 90-day high, sell a new high', swing(P < .7 * roll(P, 90, np.max), P > roll(P, 90, np.max))),
    ('ON-CHAIN AND CALENDAR', None),
    ('MVRV: buy under 1, sell over 3', swing(mvrv < 1, mvrv > 3)),
    ('hash rate: 30-day average above 60-day', sma(hr, 30) > sma(hr, 60)),
    ('500 days before to 500 days after a halving', np.array([any(abs((x - h).days) <= 500 for h in HALV) for x in D])),
    ('out from May to September', np.array([x.month not in (5, 6, 7, 8, 9) for x in D])),
    ('SHORTS ALONE', None),
    ('short under the 200-day average', -1. * (P < sma(P, 200))),
    ('short under the 20-week average', -week(under)),
    ('... only when price is above trend', -week(under & (wz > 0))),
    ('... only when above trend and the average falls', -week(under & (wz > 0) & turn)),
    ('v3 RULE + that last short', week(rule) - week(under & (wz > 0) & turn)),
]

if __name__ == '__main__':
    seg = [np.flatnonzero((yr >= a) & (yr <= b) & (np.arange(N) < N - 1)) for a, b in ((2014, 2019), (2020, 2026), (2014, 2026))]
    names = [n for n, p in RULES if p is not None]
    X = np.array([np.nan_to_num(np.asarray(p, float)) for n, p in RULES if p is not None])
    ix = seg[2]
    Y, L = X[:, ix], len(ix)

    def sharpes(Y):
        x = Y * r1[ix] - COST * np.abs(np.diff(np.c_[np.zeros(len(Y)), Y], axis=1))
        return x.mean(1) / (x.std(1) + 1e-12) * 365.25 ** .5

    real = sharpes(Y)
    S = np.array([sharpes(np.roll(Y, k, 1)) for k in g.integers(90, L - 90, 2000)])
    ok = [i for i, n in enumerate(names) if 'halving' not in n]
    p1, p2 = (1 + (S >= real).sum(0)) / 2001, (1 + (S[:, ok].max(1)[:, None] >= real).sum(0)) / 2001
    fmt = lambda p: '   '.join('%+4.0f%% %4.0f%% %5.2f' % (100 * s[0], 100 * s[1], s[2]) for s in (stats(p, i) for i in seg))
    print('1. Textbook rules, data to %s: per year, worst fall, Sharpe\n' % D[-1])
    print('%-54s %s   trades/yr  in market   p      p*' % ('', '   '.join('%-17s' % x for x in ('2014-2019', '2020-2026', '2014-2026'))))
    print('%-54s %s' % ('hold', fmt(np.ones(N))))
    k = 0
    for n, p in RULES:
        if p is None:
            print(n)
            continue
        x = Y[k]
        print('  %-52s %s   %6.1f    %4.0f%%     %.3f  %.3f' % (n, fmt(X[k]), np.abs(np.diff(x)).sum() / 2 / L * 365.25, 100 * np.abs(x).mean(), p1[k], p2[k]))
        k += 1

    print('\n2. Where pullbacks end: daily zigzag from 2011, share of pullbacks ending within 0.02 of 0.236 / 0.382 / 0.5 / 0.618 / 0.786')
    FIB, s0 = np.array([.236, .382, .5, .618, .786]), np.searchsorted(yr, 2011)

    def pivots(x, th):
        up, e, o = True, 0, []
        for i in range(1, len(x)):
            if (x[i] > x[e]) if up else (x[i] < x[e]):
                e = i
            elif abs(x[i] - x[e]) >= th:
                o.append(e)
                up, e = not up, i
        return o

    sets = []
    while len(sets) < 5000:
        q = np.sort(g.uniform(.15, .87, 5))
        if np.diff(q).min() > .08:
            sets.append(q)
    sets = np.array(sets)
    for lab, tr in (('price scale', lambda x: x), ('log scale', np.log)):
        for th in (.05, .1, .2, .3):
            v = pivots(lp[s0:], np.log(1 + th))
            q = tr(P[s0:])
            z = np.array([(q[v[i + 1]] - q[v[i + 2]]) / (q[v[i + 1]] - q[v[i]]) for i in range(len(v) - 2)])
            z = z[(z > .15) & (z < .87)]
            hit = lambda Q: (np.abs(z[:, None] - Q[None]).min(1) <= .02).mean()
            a, b = hit(FIB), np.array([hit(q_) for q_ in sets])
            print('   %-11s swings of %2.0f%%+  %3d pullbacks  Fibonacci %2.0f%%  random levels %2.0f%%  random sets doing as well: %2.0f%%' % (lab, 100 * th, len(z), 100 * a, 100 * b.mean(), 100 * (b >= a).mean()))

    print('\n3. Buy a pullback to a level of the last rise (20%+ from a low after which the price rose 10%), sell at the old high,')
    print('   stop at the start of the rise; first pullback of every rise from 2014')
    low, e, up = [], 0, False                                 # lows of a 10 % zigzag and the day each was confirmed
    for i in range(1, N):
        if (P[i] > P[e]) if up else (P[i] < P[e]):
            e = i
        elif (P[i] < P[e] / 1.1) if up else (P[i] > P[e] * 1.1):
            if not up:
                low.append((e, i))
            e, up = i, not up

    def trades(lv):
        o = []
        for (a, c), (a1, c1) in zip(low, low[1:] + [(N, N)]):
            if yr[a] < 2014:
                continue
            for t in range(c, min(c1, N - 1)):
                B = P[a:t + 1].max()
                if P[t] <= P[a]:
                    break
                if B >= 1.2 * P[a] and P[t] <= B - lv * (B - P[a]):
                    x = next((j for j in range(t + 1, N) if P[j] >= B or P[j] <= P[a]), None)
                    if x:
                        o.append((P[x] >= B, (P[t] - P[a]) / (B - P[a]), P[x] / P[t] - 1 - 2 * COST))
                    break
        return np.array(o, float)

    grid = [.2, .236, .27, .3, .34, .382, .42, .46, .5, .54, .58, .618, .65, .7, .74, .786, .83]
    T = {lv: trades(lv) for lv in grid}
    print('   level    trades  reached the high  chance without skill  average trade')
    for lv, t in T.items():
        print('   %.3f%s  %4d     %3.0f%%              %3.0f%%                 %+5.1f%% +- %.1f' % (lv, ' F' if lv in FIB else '  ', len(t), 100 * t[:, 0].mean(), 100 * t[:, 1].mean(), 100 * t[:, 2].mean(), 100 * t[:, 2].std() / len(t) ** .5))
    for n, f in (('Fibonacci levels', True), ('levels between them', False)):
        t = np.concatenate([T[lv] for lv in grid if (lv in FIB) == f])
        print('   %-20s edge over chance %+.0f points, average trade %+.1f%%' % (n, 100 * (t[:, 0] - t[:, 1]).mean(), 100 * t[:, 2].mean()))
