"""The signal of v3.2: trend and forecast must agree, and the length of the average is chosen by its own past.

BUY: weekly close above the average, 6-month forecast of v3 above the price, price below +1 sigma of the trend. Otherwise SELL (cash).
The average has the length, out of 4 to 50 weeks, with the best Sharpe ratio on all earlier weeks.
Compared with the first rule (08_trading_rule.py), by year and inside every bear market; sensitivity; shuffled histories.
"""
import datetime as dt
import importlib
from multiprocessing import Pool

import numpy as np

import model
from model import KNOTS, Model, averages, load_weekly, signal

r8 = importlib.import_module('08_trading_rule')
d, y0 = load_weekly()
N, yr = len(y0), np.array([x.year for x in d])
BEAR = (('2014', dt.date(2013, 12, 1), dt.date(2015, 1, 18)), ('2018', dt.date(2017, 12, 17), dt.date(2018, 12, 16)),
        ('2022', dt.date(2021, 11, 7), dt.date(2022, 11, 27)), ('2025-26', dt.date(2025, 10, 5), d[-1]))


def first_rule(m):
    P = 10 ** m.y
    return (P > r8.sma(P, 20)) & (m.cheapness() < 1)


def family(y):
    """Sharpe ratios: holding, the first rule, this rule, then every other design looked at on the way."""
    m = Model(d, y)
    P, z, ix = 10 ** y, m.cheapness(), np.arange(m.first, N - 1)
    a, b = P > averages(y)[1], P > r8.sma(P, 20)
    F = {h: np.nan_to_num(m.F[list(KNOTS).index(h)] - y) > 0 for h in (13, 26, 39, 52)}
    every = np.ones(N, bool)
    alt = [u & f & q for u in (a, b) for f in (every, *F.values()) for q in (z < 1, every)]
    return np.array([r8.stats(p.astype(float), P, ix)[2] for p in [every, first_rule(m), signal(m)[0]] + alt])


def shuffled(seed):
    g = np.random.default_rng(seed)
    x = np.concatenate([np.concatenate([e[i:i + 2] for i in g.permutation(range(0, len(e), 2))]) for e in np.array_split(np.diff(y0), 5)])
    return family(np.r_[y0[0], y0[0] + np.cumsum(x)])


def other_feed(seed):
    """Holding, the first rule and the signal on closes that differ by 0.9 % (one sigma), as between exchanges."""
    y = y0 + np.random.default_rng(seed).normal(0, .004, N)
    m = Model(d, y)
    ix = [np.array([i for i in range(m.first, N - 1) if a <= yr[i] <= 2026]) for a in (2014, 2020)]
    return [[r8.stats(p.astype(float), 10 ** y, i) for i in ix] for p in (np.ones(N), first_rule(m), signal(m)[0])]


if __name__ == '__main__':
    m = Model(d, y0)
    P, f = 10 ** y0, m.first
    buy, short = signal(m)
    old, L = first_rule(m), averages(y0)[2]
    seg = [np.array([i for i in range(f, N - 1) if a <= yr[i] <= b]) for a, b in ((2014, 2019), (2020, 2026), (2014, 2026))]
    fmt = lambda p: '   '.join('%+4.0f%% %4.0f%% %5.2f' % (100 * s[0], 100 * s[1], s[2]) for s in (r8.stats(np.asarray(p, float), P, ix) for ix in seg))
    print('%-46s %s' % ('per year, worst fall, Sharpe', '   '.join('%-17s' % x for x in ('2014-2019', '2020-2026', '2014-2026'))))
    V = [('hold', np.ones(N)), ('first rule: 20 weeks, no forecast', old), ('SIGNAL: BUY / SELL', buy), ('SHORT alone', -1. * short),
         ('BUY / SELL / SHORT', 1. * buy - short), ('SIGNAL, one week late', np.r_[False, buy[:-1]])]
    for n, p in V:
        print('%-46s %s' % (n, fmt(p)))

    def deals(p):
        T, a = [], None
        for i in range(f, N):
            if a is None and p[i]:
                a = i
            elif a is not None and not p[i]:
                T.append((a, i, P[i] / P[a] - 1))
                a = None
        return T

    T, S = deals(buy), deals(short)
    g, s = np.array([t[2] for t in T]), -np.array([t[2] for t in S])
    for n, x in (('BUY', g), ('SHORT', s)):
        print('%s: %d closed trades, %.0f%% won, average win %+.0f%%, average loss %+.0f%%' % (n, len(x), 100 * (x > 0).mean(), 100 * x[x > 0].mean(), 100 * x[x <= 0].mean()))

    def total(p, a, b):
        ix = np.array([i for i in range(f, N - 1) if a <= d[i] < b])
        q = np.asarray(p, float)[ix]
        return 100 * (np.prod(1 + q * (P[ix + 1] / P[ix] - 1) - .001 * np.abs(np.diff(np.r_[0, q]))) - 1)

    print('\nBear markets, top to bottom: result of the whole period, %')
    for n, p in V[:5]:
        print('   %-43s %s' % (n, '   '.join('%s %+4.0f' % (b, total(p, x, e)) for b, x, e in BEAR)))
    print('\nBy year, %: hold / SIGNAL / with SHORT')
    print('   ' + '   '.join('%d %+.0f/%+.0f/%+.0f' % (q, *(total(p, dt.date(q - 1, 12, 27), dt.date(q, 12, 27)) for p in (np.ones(N), buy, 1. * buy - short))) for q in range(2014, 2027)))
    print('\nLength chosen: ' + ', '.join('%d: %s' % (q, '/'.join(str(x) for x in sorted(set(L[yr == q])))) for q in range(2014, 2027)) + ' weeks')

    print('\nSensitivity, 2014-2026: per year, worst fall, Sharpe')
    one = lambda p: '%+4.0f%% %4.0f%% %5.2f' % tuple(x * k for x, k in zip(r8.stats(np.asarray(p, float), P, seg[2]), (100, 100, 1)))
    for h in (8, 13, 16, 20, 26, 32, 39, 46, 52, 78):
        print('   forecast of %2d weeks          %s' % (h, one(signal(m, h)[0])))
    for l in (.5, .75, 1.25, 1.5, 99):
        print('   limit %-22s %s' % ('%.2f sigma' % l if l < 9 else 'none', one(signal(m, 26, l)[0])))
    keep = model.LENGTHS
    for c in (range(4, 53), (4, 8, 13, 26, 52), (5, 10, 20, 30, 40, 50), (10, 20, 30, 40, 50), (3, 5, 8, 13, 21, 34, 55)):
        model.LENGTHS = tuple(c)
        print('   choice of %-18s %s' % ('every 4 to 52' if len(c) > 9 else '/'.join(map(str, c)), one(signal(m)[0])))
    model.LENGTHS = keep
    for k in keep:
        print('   always %2d weeks               %s' % (k, one((P > r8.sma(P, k)) & (np.nan_to_num(m.F[list(KNOTS).index(26)] - y0) > 0) & (m.cheapness() < 1))))

    with Pool() as pool:
        R = np.array(pool.map(other_feed, range(100)))
    print('\nOther price feeds: 100 versions of history with closes 0.9 % apart. Median and 10 - 90 % range per year, median Sharpe')
    for i, n in enumerate(('hold', 'first rule', 'SIGNAL')):
        print('   %-12s' % n + '   '.join('%s: %+.0f%% (%+.0f to %+.0f), %.2f' % (b, *(100 * np.quantile(R[:, i, j, 0], (.5, .1, .9))), np.median(R[:, i, j, 2])) for j, b in enumerate(('2014-2026', '2020-2026'))))

    real = family(y0)
    with Pool() as pool:
        R = np.array(pool.map(shuffled, range(300)))
    print('\nShuffled histories (300), Sharpe of the signal minus')
    for n, k in (('holding', 0), ('the first rule', 1)):
        x = R[:, 2] - R[:, k]
        print('   %-15s real %+.2f   shuffled median %+.2f, 95th percentile %+.2f, p = %.3f' % (n, real[2] - real[k], np.median(x), np.quantile(x, .95), (1 + (x >= real[2] - real[k]).sum()) / 301))
    x = R[:, 3:].max(1) - R[:, 0]
    print('   holding, against the best of %d designs on every shuffled history: median %+.2f, 95th percentile %+.2f, p = %.3f' % (R.shape[1] - 3, np.median(x), np.quantile(x, .95), (1 + (x >= real[2] - real[0]).sum()) / 301))
