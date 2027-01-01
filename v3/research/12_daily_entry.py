"""Entering on the impulse instead of after it: the signal of 11_signal.py checked at every daily close.

1. Result against waiting for the weekly close.  2. The band around the average.  3. Other price feeds.  4. Shuffled histories.
5. Can the impulse be seen before it starts? Quiet weeks and low prices against what followed.
"""
import csv
import datetime as dt
from multiprocessing import Pool

import numpy as np

from model import KNOTS, Model, daily_signal, default_csv, load_weekly, signal

COST = .001
wd, wy = load_weekly()
rows = list(csv.DictReader(open(default_csv())))
D = [dt.date.fromisoformat(r['time'][:10]) for r in rows]
x0 = np.log10([float(r['PriceUSD']) for r in rows])
N, O = len(x0), np.array([a.toordinal() for a in D])
yr = np.array([a.year for a in D])
W = np.searchsorted(O, [a.toordinal() for a in wd])          # the day of every weekly close
SEG = [np.flatnonzero((yr >= a) & (yr <= b) & (np.arange(N) < N - 1)) for a, b in ((2014, 2019), (2020, 2026), (2014, 2026))]
BEAR = [np.flatnonzero((O >= dt.date(*a).toordinal()) & (O < dt.date(*b).toordinal()) & (np.arange(N) < N - 1)) for a, b in
        (((2013, 12, 1), (2015, 1, 18)), ((2017, 12, 17), (2018, 12, 16)), ((2021, 11, 7), (2022, 11, 27)), ((2025, 10, 5), (2027, 1, 1)))]


def gains(p, x, ix):
    return p[ix] * (10 ** (x[ix + 1] - x[ix]) - 1) - COST * np.abs(np.diff(np.r_[0, p[ix]]))


def stats(p, x, ix):
    g = gains(p, x, ix)
    e = np.r_[1, np.cumprod(1 + g)]
    return e[-1] ** (365.25 / len(ix)) - 1, (e / np.maximum.accumulate(e) - 1).min(), g.mean() / g.std() * 365.25 ** .5


def weekly(m, buy, sell=None):
    k = np.searchsorted([a.toordinal() for a in wd], O, side='right') - 1
    s = buy.astype(float) - (0 if sell is None else sell)
    return np.where(k >= 0, s[np.maximum(k, 0)], 0.)


def deals(p, x):
    T, a = [], None
    for t in range(SEG[2][0], N):
        if a is not None and p[t] != p[a]:
            T.append((a, t, p[a] * (10 ** (x[t] - x[a]) - 1)))
            a = None
        if a is None and p[t] != 0:
            a = t
    return T


def feed(seed):
    x = x0 + np.random.default_rng(seed).normal(0, .003, N)
    m = Model(wd, x[W])
    return [[stats(p, x0, i)[j] for i in SEG[1:] for j in (0, 2)] for p in (weekly(m, signal(m)[0]), daily_signal(m, D, 10 ** x))]


def shuffled(seed):
    g = np.random.default_rng(seed)
    r = np.concatenate([np.concatenate([e[i:i + 14] for i in 14 * g.permutation(len(e) // 14 + 1)]) for e in np.array_split(np.diff(x0), 5)])
    x = np.r_[x0[0], x0[0] + np.cumsum(r)]
    m = Model(wd, x[W])
    return [stats(p, x, SEG[2])[2] for p in (np.ones(N), weekly(m, signal(m)[0]), daily_signal(m, D, 10 ** x))]


if __name__ == '__main__':
    m = Model(wd, wy)
    P = 10 ** x0
    fmt = lambda p: '   '.join('%+4.0f%% %4.0f%% %5.2f' % (100 * s[0], 100 * s[1], s[2]) for s in (stats(p, x0, i) for i in SEG))
    V = [('hold', np.ones(N)), ('weekly close only (11_signal)', weekly(m, signal(m)[0])), ('SIGNAL: daily closes', daily_signal(m, D, P)),
         ('weekly close only, with SHORT', weekly(m, *signal(m))), ('SIGNAL with SHORT', daily_signal(m, D, P, short=True))]
    print('1. %-35s %s   trades  won   bear markets 2014 / 2018 / 2022 / 2025-26' % ('Per year, worst fall, Sharpe', '   '.join('%-17s' % s for s in ('2014-2019', '2020-2026', '2014-2026'))))
    for n, p in V:
        g = np.array([t[2] for t in deals(p, x0)])
        print('   %-35s %s   %s   %s' % (n, fmt(p), '%4d   %3.0f%%' % (len(g), 100 * (g > 0).mean()) if len(g) else ' ' * 11,
                                         ' / '.join('%+.0f%%' % (100 * (np.prod(1 + gains(p, x0, i)) - 1)) for i in BEAR)))
    T = deals(V[2][1], x0)
    g = np.array([t[2] for t in T])
    print('   SIGNAL: average win %+.0f%%, average loss %+.0f%%. Trades since 2025:' % (100 * g[g > 0].mean(), 100 * g[g <= 0].mean()))
    for a, b, r in T:
        if D[b].year >= 2025:
            print('      BUY %s at %6.0f   SELL %s at %6.0f   %+.0f%%' % (D[a], P[a], D[b], P[b], 100 * r))

    print('\n2. Band, in weekly volatility: per year, worst fall, Sharpe 2014-2026 | 2020-2026')
    for a in (0, .25, .5, .75, 1, 1.5):
        for b in (0, .5, 1):
            s, q = (stats(daily_signal(m, D, P, band_in=a, band_out=b), x0, i) for i in (SEG[2], SEG[1]))
            print('   in %.2f  out %.2f   %+4.0f%% %4.0f%% %5.2f  | %+4.0f%% %4.0f%% %5.2f' % (a, b, 100 * s[0], 100 * s[1], s[2], 100 * q[0], 100 * q[1], q[2]))

    with Pool() as pool:
        F, S = np.array(pool.map(feed, range(100))), np.array(pool.map(shuffled, range(300)))
    print('\n3. Other price feeds (100, daily closes 1 % apart): median per year and 10 - 90 % range, median Sharpe')
    for i, n in enumerate(('weekly close only', 'SIGNAL')):
        print('   %-18s' % n + '   '.join('%s: %+.0f%% (%+.0f to %+.0f), %.2f' % (b, *(100 * np.quantile(F[:, i, 2 * j], (.5, .1, .9))), np.median(F[:, i, 2 * j + 1])) for j, b in enumerate(('2020-2026', '2014-2026'))))
    real = [stats(V[i][1], x0, SEG[2])[2] for i in range(3)]
    print('\n4. Shuffled histories (300): Sharpe of the signal minus')
    for n, i in (('holding', 0), ('weekly close only', 1)):
        d = S[:, 2] - S[:, i]
        print('   %-18s real %+.2f   shuffled median %+.2f, 95th percentile %+.2f, p = %.3f' % (n, real[2] - real[i], np.median(d), np.quantile(d, .95), (1 + (d >= real[2] - real[i]).sum()) / 301))

    print('\n5. Before the move: average change, share of rises and average size of the move over the next 28 days, 2014-2026')
    k = np.searchsorted([a.toordinal() for a in wd], O, side='right') - 1
    f = np.nan_to_num(m.F[list(KNOTS).index(26)] - m.y)[k]
    dev = m.y - m.trend
    sd = np.array([np.nanstd(dev[:i + 1]) if i > m.start + 52 else np.nan for i in range(m.n)])
    z = (x0 - m.trend[k]) / sd[k]
    r = np.array([np.ptp(x0[t - 27:t + 1]) if t > 27 else np.nan for t in range(N)])
    q = np.array([(r[t - 730:t + 1] < r[t]).mean() if t > 760 else np.nan for t in range(N)])
    up = P[28:] / P[:-28] - 1
    on = (yr[:-28] >= 2014)
    sig = V[2][1]
    for n, c in (('any day', q >= 0), ('quiet: 28-day range in its lowest 15 % of two years', q < .15), ('quiet and forecast up', (q < .15) & (f > 0)),
                 ('cheap: below -1 sigma', z < -1), ('forecast up, signal still SELL', (f > 0) & (sig == 0)), ('signal BUY', sig == 1), ('forecast down', f < 0)):
        u = up[c[:-28] & on]
        print('   %-52s %4d days  %+5.1f%%  %3.0f%%  %4.1f%%' % (n, len(u), 100 * u.mean(), 100 * (u > 0).mean(), 100 * np.abs(u).mean()))
