"""The signal of v3.4: breakouts of six channels (10 to 60 days) on 4-hour closes, only while the 6-month forecast points up.

Run fetch_4h.py first (and with 1, 2, 3 for the shifted bars). 0.1 % cost per trade, no interest on cash, no funding on shorts.
"""
import csv
import datetime as dt
import os
from multiprocessing import Pool

import numpy as np

from model import KNOTS, WINDOWS, Model, breakout_signal, channel, daily_signal, default_csv, load_weekly

DATA, COST, YEAR = os.path.dirname(default_csv()), .001, 365.25 * 6
wd, wy = load_weekly()


def bars(shift=0):
    r = list(csv.DictReader(open(os.path.join(DATA, 'btc_4h%s.csv' % ('_%dh' % shift if shift else '')))))
    return np.array([x['time'] for x in r], 'datetime64[m]'), np.array([float(x['close']) for x in r])


T, C = bars()
YR = (T - np.timedelta64(1, 'm')).astype('datetime64[Y]').astype(int) + 1970
SEG = [np.flatnonzero((YR >= a) & (YR <= b) & (np.arange(len(C)) < len(C) - 1)) for a, b in ((2014, 2019), (2020, 2026), (2014, 2026))]
BEAR = [('2014', '2013-12-01', '2015-01-18'), ('2018', '2017-12-17', '2018-12-16'), ('2022', '2021-11-07', '2022-11-27'), ('2025-26', '2025-10-05', '2027-01-01')]


def stats(p, c, ix, cost=COST):
    g = p[ix] * (c[ix + 1] / c[ix] - 1) - cost * np.abs(np.diff(np.r_[0, p[ix]]))
    e = np.r_[1, np.cumprod(1 + g)]
    return e[-1] ** (YEAR / len(ix)) - 1, (e / np.maximum.accumulate(e) - 1).min(), g.mean() / g.std() * YEAR ** .5, e[-1] - 1


def deals(p, c):
    o, a = [], None
    for t in range(SEG[2][0], len(c)):
        if a is None and p[t] > 0:
            a = t
        elif a is not None and p[t] <= 0:
            o.append((a, t, c[t] / c[a] - 1 - 2 * COST))
            a = None
    return o


def line(name, p, c=C, ix=SEG):
    p = np.asarray(p, float)
    g = np.array([x[2] for x in deals(p, c)]) if (p > 0).any() and not (p > 0).all() else np.array([])
    s = '   '.join('%+4.0f%% %4.0f%% %5.2f' % tuple(a * b for a, b in zip(stats(p, c, i), (100, 100, 1))) for i in ix)
    return '%-40s %s' % (name, s) + ('   %3d  %3.0f%%  %4.1f' % (len(g), 100 * (g > 0).mean(), g[g > 0].sum() / -g[g <= 0].sum()) if len(g) else '')


def old(m):
    """The signal of v3.3, decided at the daily close (the 00:00 bar) and held for the day."""
    day = T.astype('datetime64[D]') == T
    c, s = C[day], daily_signal(m, [(x - np.timedelta64(1, 'D')).astype('datetime64[D]').item() for x in T[day]], C[day])
    return s[np.maximum(np.searchsorted(T[day], T, side='right') - 1, 0)]


def shifted(s):
    t, c = bars(s)
    n = len(c)
    y = (t - np.timedelta64(1, 'm')).astype('datetime64[Y]').astype(int) + 1970
    ix = [np.flatnonzero((y >= a) & (y <= b) & (np.arange(n) < n - 1)) for a, b in ((2014, 2019), (2020, 2026), (2014, 2026))]
    return line('bars close %d h later' % s, breakout_signal(MODEL, c, t)[0], c, ix)


WEEK = np.searchsorted(T, [np.datetime64(x) + np.timedelta64(1, 'D') for x in wd])           # the bar that closes every week
SHORT = WEEK < len(C)


def shuffled(seed):
    """Two-week blocks reordered inside five eras: no trends longer than two weeks, no cycles. Weekly model refitted."""
    g, x = np.random.default_rng(seed), np.log10(C)
    r = np.concatenate([np.concatenate([e[i:i + 84] for i in 84 * g.permutation(len(e) // 84 + 1)]) for e in np.array_split(np.diff(x), 5)])
    x = np.r_[x[0], x[0] + np.cumsum(r)]
    first = np.searchsorted([a.toordinal() for a in wd], dt.date(2012, 1, 8).toordinal())
    y = wy.copy()
    k = np.array([i for i in range(first, len(wd)) if SHORT[i]])
    y[k] = x[WEEK[k]]
    m = Model(wd, y)
    return [stats(np.asarray(p, float), 10 ** x, SEG[2])[2] for p in (np.ones(len(C)), breakout_signal(m, 10 ** x, T)[0])]


MODEL = Model(wd, wy)

if __name__ == '__main__':
    m = MODEL
    buy, strong, short = breakout_signal(m, C, T)
    now = old(m)
    print('Per year, worst fall, Sharpe                 2014-2019           2020-2026           2014-2026         trades won  profit factor')
    print(line('hold', np.ones(len(C))))
    print(line('v3.3: weekly average, daily closes', now))
    print(line('SIGNAL', buy))
    print(line('SHORT alone', -1. * short))
    print(line('SIGNAL with SHORT', 1. * buy - short))
    print('\nBear markets, top to bottom')
    for n, p in (('hold', np.ones(len(C))), ('v3.3', now), ('SIGNAL', buy), ('SIGNAL with SHORT', 1. * buy - short)):
        print('   %-38s %s' % (n, '   '.join('%s %+4.0f%%' % (b, 100 * stats(np.asarray(p, float), C, np.flatnonzero((T >= np.datetime64(x)) & (T < np.datetime64(e)) & (np.arange(len(C)) < len(C) - 1)))[3]) for b, x, e in BEAR)))
    D = deals(buy, C)
    print('\nStrong: the market was calm before the breakout (volatility of 30 days 14 % below that of 180 days)')
    for n, q in (('strong', True), ('normal', False)):
        for lab, a, b in (('2014-2019', 2014, 2019), ('2020-2026', 2020, 2026)):
            g = np.array([r for i, j, r in D if strong[i] == q and a <= YR[i] <= b])
            print('   %-7s %s  %2d trades, %3.0f%% won, average %+.0f%%, profit factor %.1f' % (n, lab, len(g), 100 * (g > 0).mean(), 100 * g.mean(), g[g > 0].sum() / -g[g <= 0].sum()))
    half, k = np.zeros(len(C)), 0.
    for i in range(1, len(C)):
        if buy[i]:
            k = half[i - 1] or (1. if strong[i] else .5)
            half[i] = k
    print('   ' + line('full size if strong, half if normal', half)[:101])
    print('\nEvery trade')
    for i, j, r in D:
        print('   %s %7.0f  ->  %s %7.0f  %+5.0f%%%s' % (T[i], C[i], T[j], C[j], 100 * r, '  strong' if strong[i] else ''))

    print('\nSensitivity')
    for s in (1, 2, 3):
        print(shifted(s))
    for n, p in (('decided 4 hours late', np.r_[False, buy[:-1]]), ('decided 12 hours late', np.r_[[False] * 3, buy[:-3]])):
        print(line(n, p))
    for w in ((20, 30, 40, 50), (15, 30, 45, 60), (10, 20, 40), (8, 13, 21, 34, 55), (5, 10, 20, 30, 40, 50, 60, 70), (30,), (10,), (60,)):
        print(line('channels ' + '/'.join(map(str, w)), breakout_signal(m, C, T, windows=w)[0]))
    for h in (13, 16, 20, 32, 39, 46, 52):
        print(line('forecast of %d weeks' % h, breakout_signal(m, C, T, h=h)[0]))
    print(line('without the forecast', breakout_signal(m, C, T, gate=False)[0]))
    for l in (.5, .75, 1.25, 1.5, 99):
        print(line('limit %.2f sigma' % l if l < 9 else 'no limit', breakout_signal(m, C, T, limit=l)[0]))
    for n, k in (('0.2 %', .002), ('0.3 %', .003)):
        print('cost %-35s %s' % (n, '   '.join('%+4.0f%% %4.0f%% %5.2f' % tuple(a * b for a, b in zip(stats(buy.astype(float), C, i, k), (100, 100, 1))) for i in SEG)))

    with Pool() as pool:
        R = np.array(pool.map(shuffled, range(300)))
    d, real = R[:, 1] - R[:, 0], stats(buy.astype(float), C, SEG[2])[2] - stats(np.ones(len(C)), C, SEG[2])[2]
    print('\nShuffled histories (300): Sharpe of the signal minus holding: real %+.2f, shuffled median %+.2f, 95th percentile %+.2f, p = %.3f' % (real, np.median(d), np.quantile(d, .95), (1 + (d >= real).sum()) / 301))
