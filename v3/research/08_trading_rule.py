"""The trade signal: long after a weekly close above the 20-week average while the price is below +1 sigma of the trend.

Compared with holding, RSI, volume, shorting and leverage; sensitivity to both parameters; and a check on shuffled histories:
weekly changes reordered in 2-week blocks inside five eras, so that trends and cycles disappear.
Weekly closes, 0.1 % cost per trade, no interest on cash, no funding on shorts or leverage.
"""
import csv
import datetime as dt
from multiprocessing import Pool

import numpy as np

from model import Model, default_csv, load_weekly

COST = .001
d, y0 = load_weekly()
N = len(y0)
yr = np.array([x.year for x in d])


def sma(P, w):
    c = np.r_[0, np.cumsum(P)]
    return np.r_[np.full(w - 1, np.inf), (c[w:] - c[:-w]) / w]


def stats(pos, P, ix):
    """CAGR, worst drawdown, Sharpe of a position held from each weekly close to the next."""
    p = pos[ix].astype(float)
    g = p * (P[ix + 1] / P[ix] - 1) - COST * np.abs(np.diff(np.r_[0, p]))
    e = np.cumprod(1 + g)
    return e[-1] ** (52 / len(ix)) - 1, (np.r_[1, e] / np.maximum.accumulate(np.r_[1, e]) - 1).min(), g.mean() / (g.std() + 1e-12) * 52 ** .5


def swing(buy, sell):
    o, p = np.zeros(N), 0
    for i in range(N):
        p = 1 if p == 0 and buy[i] else 0 if p == 1 and sell[i] else p
        o[i] = p
    return o


def rsi(y, n=14):
    dl = np.diff(y, prepend=y[0])
    a = b = 0.
    o = np.full(N, 50.)
    for i in range(1, N):
        a, b = (a * (n - 1) + max(dl[i], 0)) / n, (b * (n - 1) + max(-dl[i], 0)) / n
        o[i] = 100 * a / (a + b + 1e-12)
    return o


def family(y):
    """Sharpe, drawdown and CAGR of holding and of 16 versions of the rule on one history."""
    m = Model(d, y)
    z, P, ix = m.cheapness(), 10 ** y, np.arange(m.first, N - 1)
    return np.array([stats(np.ones(N), P, ix)] + [stats((P > sma(P, w)) & (z < l), P, ix) for w in (10, 20, 30, 50) for l in (.5, 1., 1.5, 99)])


def shuffled(seed):
    g = np.random.default_rng(seed)
    x = np.concatenate([np.concatenate([e[i:i + 2] for i in g.permutation(range(0, len(e), 2))]) for e in np.array_split(np.diff(y0), 5)])
    return family(np.r_[y0[0], y0[0] + np.cumsum(x)])


if __name__ == '__main__':
    m = Model(d, y0)
    z, P = m.cheapness(), 10 ** y0
    ma, R = sma(P, 20), rsi(y0)
    rule = (P > ma) & (z < 1)
    vol = {}
    try:
        for r in csv.DictReader(open(default_csv().replace('btc.csv', 'btc_coinmetrics.csv'))):
            if r.get('volume_reported_spot_usd_1d'):
                vol[r['time'][:10]] = float(r['volume_reported_spot_usd_1d'])
    except FileNotFoundError:
        pass
    V = np.array([sum(vol.get(str(x - dt.timedelta(days=k)), 0) for k in range(7)) for x in d])
    lv = np.log10(np.where(V > 0, V, np.nan))
    busy = np.array([i > 30 and lv[i] > np.mean(lv[i - 26:i]) for i in range(N)])
    seg = [np.array([i for i in range(m.first, N - 1) if a <= yr[i] <= b]) for a, b in ((2014, 2019), (2020, 2026), (2014, 2026))]
    fmt = lambda p: '   '.join('%+4.0f%% %4.0f%% %5.2f' % (100 * s[0], 100 * s[1], s[2]) for s in (stats(p, P, ix) for ix in seg))
    print('%-44s %s' % ('per year, worst fall, Sharpe', '   '.join('%-17s' % x for x in ('2014-2019', '2020-2026', '2014-2026'))))
    for n, p in (('hold', np.ones(N)), ('RULE: above 20-week average, below +1 sigma', rule), ('above 20-week average', P > ma),
                 ('the same, entry only on above-usual volume', swing((P > ma) & busy, P < ma)), ('below +1 sigma', z < 1),
                 ('RSI 14: buy under 30, sell over 70', swing(R < 30, R > 70)), ('RSI 14 above 50', R > 50),
                 ('short below the average', -1. * (P < ma)), ('short below the average unless cheap', -1. * ((P < ma) & (z > 0))),
                 ('rule with 2x leverage', 2. * rule), ('rule with 3x leverage', 3. * rule)):
        print('%-44s %s' % (n, fmt(np.asarray(p, float))))
    print('\nSensitivity, 2014-2026: per year, worst fall, Sharpe')
    print('%-12s %s' % ('average', '   '.join('%-17s' % ('below %+.1f sigma' % l if l < 9 else 'any price') for l in (.5, 1., 1.5, 99))))
    for w in (10, 15, 20, 25, 30, 40, 50):
        print('%2d weeks     %s' % (w, '   '.join('%+4.0f%% %4.0f%% %5.2f' % ((100 * s[0], 100 * s[1], s[2])) for s in (stats((P > sma(P, w)) & (z < l), P, seg[2]) for l in (.5, 1., 1.5, 99)))))
    T, a = [], None
    for i in range(m.first, N):
        if a is None and rule[i]:
            a = i
        elif a is not None and not rule[i]:
            T.append((a, i))
            a = None
    g = np.array([P[b] / P[a] - 1 for a, b in T])
    print('\nClosed trades %d, won %.0f%%, average win %+.0f%%, average loss %+.0f%%, longest losing run %d' % (len(T), 100 * (g > 0).mean(), 100 * g[g > 0].mean(), 100 * g[g <= 0].mean(),
          max(len(s) for s in ''.join('x' if v <= 0 else ' ' for v in g).split(' '))))
    print('Year: rule / hold  ' + '  '.join('%d %+.0f/%+.0f' % (q, 100 * (np.prod([1 + rule[i] * (P[i + 1] / P[i] - 1) for i in range(m.first, N - 1) if yr[i + 1] == q]) - 1),
                                                                100 * (np.prod([P[i + 1] / P[i] for i in range(m.first, N - 1) if yr[i + 1] == q]) - 1)) for q in range(2014, 2027)))
    real = family(y0)
    with Pool() as pool:
        S = np.array(pool.map(shuffled, range(400)))
    e, one, best = real[6, 2] - real[0, 2], S[:, 6, 2] - S[:, 0, 2], S[:, 1:, 2].max(1) - S[:, 0, 2]
    print('\nShuffled histories (400): Sharpe of the rule minus Sharpe of holding')
    print('   real %+.2f   shuffled median %+.2f, 95th percentile %+.2f, p = %.3f' % (e, np.median(one), np.quantile(one, .95), (1 + (one >= e).sum()) / 401))
    print('   against the best of 16 versions on every shuffled history: median %+.2f, 95th percentile %+.2f, p = %.3f' % (np.median(best), np.quantile(best, .95), (1 + (best >= e).sum()) / 401))
