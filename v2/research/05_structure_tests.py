"""Do "structural" ideas carry information? Fibonacci levels, round numbers, panic/FOMO asymmetry, wave ratios.

1. Deviation from the trend in sigma: do swing pivots cluster at Fibonacci multiples (0.382, 0.618, 1, 1.618, 2.618)
   or at round multiples (0.5, 1, 1.5, 2, 3) more often than at random levels?
2. Round prices (1, 1.5, 2, 2.5, 3 .. 9 x 10^k): do swing highs and lows sit near them?
3. Asymmetry of daily moves and of swing legs (what the candle simulation uses).
4. Elliott-style ratio: how often is the second down leg (C) >= 1.21 / 1.618 of the first (A)?
"""
import datetime as dt
import math

import numpy as np

import btcmodel as bm

data, args = bm.cli(__doc__)
d = data
p = bm.fit(d, d.N - 1)
Z = p['z']
Y = d.Y


def zigzag(y, th):
    """Swing pivots (index, value): a pivot is confirmed after a reversal of at least th."""
    piv = [(0, y[0])]
    dirn, ext = 0, 0
    for k in range(1, len(y)):
        if dirn >= 0 and y[k] > y[ext]:
            ext = k
        if dirn <= 0 and y[k] < y[ext]:
            ext = k
        if dirn == 0:
            if y[k] >= piv[0][1] + th:
                dirn, ext = 1, k
            elif y[k] <= piv[0][1] - th:
                dirn, ext = -1, k
        elif dirn == 1 and y[k] <= y[ext] - th:
            piv.append((ext, y[ext]))
            dirn, ext = -1, k
        elif dirn == -1 and y[k] >= y[ext] + th:
            piv.append((ext, y[ext]))
            dirn, ext = 1, k
    return piv


rng = np.random.default_rng(5)
sym = lambda L: np.array([0.0] + L + [-x for x in L])
FIB, RND = sym([0.382, 0.618, 1.0, 1.618, 2.618]), sym([0.5, 1.0, 1.5, 2.0, 3.0])
i15 = d.idx(dt.date(2015, 1, 1))
print('1. Pivots of the deviation z (since 2015), share within +-0.06 sigma of a level')
for th in (0.25, 0.4, 0.6):
    pv = np.array([v for _, v in zigzag(Z[i15:], th)[1:]])
    near = lambda L: np.mean([np.min(np.abs(v - L)) < 0.06 for v in pv])
    null = np.array([near(rng.uniform(pv.min(), pv.max(), 11)) for _ in range(1000)])
    print('   swing >= %.2f sigma: %3d pivots | Fibonacci %.0f%% (p=%.2f) | round %.0f%% (p=%.2f) | random levels %.0f%%'
          % (th, len(pv), 100 * near(FIB), np.mean(null >= near(FIB)), 100 * near(RND), np.mean(null >= near(RND)), 100 * null.mean()))
print('   cycle lows in sigma:', ', '.join('%s %+.2f' % (s, Z[d.idx(dt.date.fromisoformat(s))])
                                           for s in ('2015-01-14', '2018-12-15', '2022-11-21')))
print('   cycle highs in sigma:', ', '.join('%s %+.2f' % (s, Z[d.idx(dt.date.fromisoformat(s))])
                                            for s in ('2013-12-04', '2017-12-16', '2021-11-08', '2025-10-06')))

i17 = d.idx(dt.date(2017, 1, 1))
print('\n2. Round prices (since 2017): share of swing pivots within 2% of a round level vs the same levels shifted by 1-5%')
for pct in (10, 15, 25):
    y = np.array([v for _, v in zigzag(Y[i17:], math.log10(1 + pct / 100))[1:]])
    L = np.array([k + math.log10(m) for k in range(int(y.min()) - 1, int(y.max()) + 2) for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)])
    near = lambda sh: np.mean([np.min(np.abs(v - (L + sh))) < math.log10(1.02) for v in y])
    null = np.array([near(s) for s in rng.uniform(0.01, 0.05, 500) * rng.choice([-1, 1], 500)])
    print('   swing >= %d%%: %3d pivots | round %.0f%% | shifted %.0f%% (p=%.2f)' % (pct, len(y), 100 * near(0.0), 100 * null.mean(), np.mean(null >= near(0.0))))

r = np.diff(Y[i17:])
nxt, prev = np.abs(r[1:]), r[:-1]
big = np.percentile(np.abs(prev), 90)
print('\n3. Asymmetry (since 2017)')
print('   daily returns: skew %.2f, kurtosis %.1f' % (((r - r.mean()) ** 3).mean() / r.std() ** 3, ((r - r.mean()) ** 4).mean() / r.std() ** 4))
print('   mean |next move| after a down day / after an up day: %.2f; after a big (top 10%%) down day / big up day: %.2f'
      % (nxt[prev < 0].mean() / nxt[prev > 0].mean(), nxt[prev < -big].mean() / nxt[prev > big].mean()))
for pct in (25, 40):
    pv = zigzag(Y[i17:], math.log10(1 + pct / 100))
    up = np.array([(yb - ya, b - a) for (a, ya), (b, yb) in zip(pv[:-1], pv[1:]) if yb > ya and b > a])
    dn = np.array([(ya - yb, b - a) for (a, ya), (b, yb) in zip(pv[:-1], pv[1:]) if yb < ya and b > a])
    print('   swings >= %d%%: up legs n=%d, median %.0f days | down legs n=%d, median %.0f days | down/up speed %.2f'
          % (pct, len(up), np.median(up[:, 1]), len(dn), np.median(dn[:, 1]),
             np.median(dn[:, 0] / dn[:, 1]) / np.median(up[:, 0] / up[:, 1])))

print('\n4. Second down leg C relative to the first down leg A (log scale, full history)')
for pct in (15, 25, 40):
    pv = zigzag(Y, math.log10(1 + pct / 100))
    legs = [pv[k + 1][1] - pv[k][1] for k in range(len(pv) - 1)]
    ca = np.array([abs(legs[k + 2] / legs[k]) for k in range(len(legs) - 2) if legs[k] < 0 and legs[k + 2] < 0])
    bigc = ca[ca >= 1.21]
    print('   swings >= %d%%: n=%d | C/A >= 1.21 in %.0f%% | of those, C/A >= 1.618 in %.0f%% (n=%d)'
          % (pct, len(ca), 100 * np.mean(ca >= 1.21), 100 * np.mean(bigc >= 1.618) if len(bigc) else 0, len(bigc)))

yrs = np.array([bm.date(t).year for t in d.D[1:]])
rr = np.diff(Y)
vols = [(y, 100 * (10 ** rr[yrs == y].std() - 1)) for y in range(2012, bm.date(d.D[-1]).year + 1)]
sl = np.polyfit([y for y, _ in vols], np.log([v for _, v in vols]), 1)[0]
print('\n5. Daily volatility by year, %:', ' '.join('%d:%.1f' % v for v in vols))
print('   log-linear trend: %+.1f%% per year' % (100 * (math.exp(sl) - 1)))
