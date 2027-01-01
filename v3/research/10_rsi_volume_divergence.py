"""What RSI, volume and divergences say about the next 7, 28 and 91 days, 2014-2026, daily closes.

Divergences as in TradingView's built-in indicator: pivots of the oscillator with 5 bars on each side, compared with the
previous pivot 5 to 60 bars back, known only 5 bars after the pivot. Control: the same pivots without the disagreement.
p = share of 5000 random shifts of all event dates in time that give an average move at least as far in the promised direction.
"""
import importlib

import numpy as np

w = importlib.import_module('09_what_works')
P, N, yr, g = w.P, w.N, w.yr, np.random.default_rng(3)
lp, R = np.log(P), w.rsi(14)
V = w.fill(w.col('volume_reported_spot_usd_1d'))
vlast = np.flatnonzero(~np.isnan(w.col('volume_reported_spot_usd_1d')))[-1]
ok = (yr >= 2014) & (np.arange(N) < N - 1)


def table(name, x, cuts, mask):
    print('\n' + name)
    for a, b in zip(cuts, cuts[1:]):
        q = np.flatnonzero(mask & (x >= a) & (x < b))
        print('   %4.0f - %-5s' % (a, '%.0f' % b if b < 1e6 else '') + row(q))
    print('   %-12s' % 'all days' + row(np.flatnonzero(mask)))


def row(q):
    o = '%5d days ' % len(q)
    for h in (7, 28, 91):
        k = q[q + h < N]
        m = P[k + h] / P[k] - 1
        o += '  %2dd: %+5.1f%%, up %2.0f%%' % (h, 100 * m.mean(), 100 * (m > 0).mean())
    return o


def pivots(x, low, k=5):
    s = -1 if low else 1
    return [i for i in range(k, len(x) - k) if s * x[i] == max(s * x[i - k:i + k + 1]) and s * x[i] > s * x[i - 1]]


def events(price, osc, low, k=5):
    """Days on which a divergence, and a pivot pair without one, become known."""
    s, yes, no, pv = (-1 if low else 1), [], [], pivots(osc, low)
    for a, b in zip(pv, pv[1:]):
        if 5 <= b - a <= 60 and s * price[b] > s * price[a]:      # lower low or higher high in price
            (yes if s * osc[b] < s * osc[a] else no).append(b + k)
    return np.array(yes), np.array(no)


if __name__ == '__main__':
    table('RSI 14', R, (0, 30, 40, 50, 60, 70, 101), ok)
    c = np.r_[0, np.cumsum(V)]
    mean = lambda n: np.r_[np.full(n - 1, np.nan), (c[n:] - c[:-n]) / n]
    rv = 100 * mean(7) / mean(90)
    table('Volume of 7 days in % of its 90-day average', rv, (0, 60, 80, 100, 130, 180, 1e9), ok & (np.arange(N) <= vlast))
    wk = np.r_[np.zeros(7), lp[7:] - lp[:-7]]
    print('\nWeek and volume together')
    for n, q in (('up 3%+, volume above 130%', (wk > .03) & (rv > 130)), ('up 3%+, volume below 100%', (wk > .03) & (rv < 100)),
                 ('down 3%+, volume above 130%', (wk < -.03) & (rv > 130)), ('down 3%+, volume below 100%', (wk < -.03) & (rv < 100))):
        print('   %-28s' % n + row(np.flatnonzero(q & ok & (np.arange(N) <= vlast))))
    d50 = lp - np.log(w.sma(P, 50))
    print('\nCorrelation of RSI with the distance to the 50-day average: %.2f' % np.corrcoef(R[ok], d50[ok])[0, 1])

    macd = (w.ema(P, 12) - w.ema(P, 26)) / P
    obv = np.cumsum(np.r_[0, np.sign(np.diff(P))] * np.where(np.arange(N) <= vlast, V, 0))
    wi = np.arange(N - 1, 0, -7)[::-1]                             # weekly closes
    wrsi = np.zeros(len(wi))
    a = b = 0.
    for i in range(1, len(wi)):
        x = P[wi[i]] - P[wi[i - 1]]
        a, b = (a * 13 + max(x, 0)) / 14, (b * 13 + max(-x, 0)) / 14
        wrsi[i] = 100 * a / (a + b + 1e-12)
    print('\nDivergences: average move after the signal, share of moves up, p')
    F = {h: np.r_[P[h:] / P[:-h] - 1, np.full(h, np.nan)] for h in (7, 28, 91)}
    span = np.flatnonzero(ok)
    for n, price, osc, day in (('RSI, daily', P, R, None), ('MACD, daily', P, macd, None), ('volume (OBV), daily', P, obv, None), ('RSI, weekly', P[wi], wrsi, wi)):
        for low in (True, False):
            for lab, q in zip(('divergence', 'no divergence'), events(price, osc, low)):
                q = day[q[q < len(day)]] if day is not None else q
                q = q[(q < N) & np.isin(q, span) & ((q <= vlast) if 'OBV' in n else True)]
                o = '   %-20s %-22s %3d' % (n, ('bullish ' if low else 'bearish ') + lab, len(q))
                for h in (7, 28, 91):
                    f = F[h][span]
                    f = f[np.isfinite(f)]
                    k = q - span[0]
                    k = k[k < len(f)]
                    m = f[k].mean()
                    z = np.array([f[(k + s) % len(f)].mean() for s in g.integers(0, len(f), 5000)])
                    o += '   %2dd: %+5.1f%% %3.0f%% p=%.2f' % (h, 100 * m, 100 * (f[k] > 0).mean(), (z >= m).mean() if low else (z <= m).mean())
                print(o)
