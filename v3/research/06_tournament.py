"""Tournament: can other kinds of mathematics beat v3, or help it? Needs scikit-learn.

Seven more forecasters, each refitted at every origin on earlier weeks only: momentum, separate reversion speeds above and
below the trend, nearest historical analogues, a damped local trend (Kalman form), log-periodic waves, a Gaussian
process and gradient boosting. Every fourth week is an origin. Each is scored alone, added to v3, and all together.
"""
import warnings
from multiprocessing import Pool

import numpy as np

from model import HMAX, KNOTS, NAMES, SHOWN, Model, days, load_weekly, rmse

warnings.filterwarnings('ignore')
d, y = load_weekly()
m = Model(d, y)
N, r = m.n, np.diff(y)
KK = [list(KNOTS).index(h) for h in SHOWN]
yr = np.array([x.year for x in d])
WARM = 60                                            # first weeks are never used as training targets
mom = np.zeros((N, 4))
for c, w in enumerate((4, 13, 26, 52)):
    mom[w:, c] = y[w:] - y[:-w]
vol = lambda i, w: r[max(0, i - w):i].std()
LOGT = np.log(days(d[0]) + 7.0 * np.arange(N + HMAX))


def forecasts(i):
    fS, fL = np.polyfit(m.S[:i + 1], y[:i + 1], 1), np.polyfit(m.L[:i + 1], y[:i + 1], 1)
    dS, dL = y[:i + 1] - np.polyval(fS, m.S[:i + 1]), y[:i + 1] - np.polyval(fL, m.L[:i + 1])
    dev = (dS + dL) / 2
    v0 = vol(i, 104)

    def momentum(h):
        k = np.arange(WARM, i - h + 1)
        s = mom[k].std(0) + 1e-9
        X = mom[k] / s
        return y[i] + (mom[i] / s) @ np.linalg.solve(X.T @ X + 3 * np.eye(4), X.T @ (y[k + h] - y[k]))

    def asymmetric(h):
        k = np.arange(WARM, i - h + 1)
        X = np.c_[np.maximum(dev[k], 0), np.minimum(dev[k], 0)]
        b = np.clip(np.linalg.solve(X.T @ X + .5 * np.eye(2), X.T @ dev[k + h]), 0, 1.2)
        trend = (np.polyval(fS, m.S[i + h]) + np.polyval(fL, m.L[i + h])) / 2
        return trend + max(dev[i], 0) * b[0] + min(dev[i], 0) * b[1]

    def analogues(h, W=52, count=12):
        k = np.arange(WARM, i - max(h, W) + 1)
        s = np.array([vol(j, 104) for j in k])
        D = ((np.array([y[j - W:j + 1] - y[j] for j in k]) / s[:, None] - (y[i - W:i + 1] - y[i]) / v0) ** 2).mean(1)
        pick = []
        while len(pick) < count and np.isfinite(D).any():
            a = D.argmin()
            pick.append(a)
            D[abs(k - k[a]) < 4] = np.inf
        return y[i] + v0 * np.mean((y[k[pick] + h] - y[k[pick]]) / s[pick])

    def local_trend(h):
        best = (np.inf, 0)
        for al in (.3, .6, .9):
            for be in (.01, .03, .1):
                for ph in (.9, .97, .99):
                    lev, slope, L, B = y[0], 0., [], []
                    for t in range(1, i + 1):
                        e = y[t] - lev - ph * slope
                        lev, slope = lev + ph * slope + al * e, ph * slope + al * be * e
                        L.append(lev)
                        B.append(slope)
                    f = np.array(L) + ph * (1 - ph ** h) / (1 - ph) * np.array(B)
                    k = np.arange(WARM, i - h + 1)
                    best = min(best, (np.mean((y[k + h] - f[k - 1]) ** 2), f[-1]))
        return best[1]

    def log_periodic(h):
        best = (np.inf, None)
        for w in np.arange(4, 16, .5):
            X = np.c_[np.ones(len(LOGT)), m.L, np.cos(w * LOGT), np.sin(w * LOGT), np.cos(2 * w * LOGT), np.sin(2 * w * LOGT)]
            c = np.linalg.lstsq(X[:i + 1], y[:i + 1], rcond=None)[0]
            e = ((y[:i + 1] - X[:i + 1] @ c) ** 2).sum()
            if e < best[0]:
                best = (e, X @ c)
        return best[1][i + h] + (y[i] - best[1][i]) * .5 ** (h / 52)

    from sklearn.ensemble import HistGradientBoostingRegressor
    ath = np.maximum.accumulate(y)
    F = np.c_[mom[:i + 1], [vol(j, 13) if j > 5 else .1 for j in range(i + 1)], [vol(j, 52) if j > 5 else .1 for j in range(i + 1)],
              (y - ath)[:i + 1], np.cos(2 * np.pi * m.PH[:i + 1]), np.sin(2 * np.pi * m.PH[:i + 1]), dS, dL]

    def boosting(h):
        k = np.arange(WARM, i - h + 1)
        s = np.array([vol(j, 104) for j in k])
        g = HistGradientBoostingRegressor(max_iter=60, max_depth=3, learning_rate=.05, min_samples_leaf=25, l2_regularization=5.)
        return y[i] + v0 * g.fit(F[k], (y[k + h] - y[k]) / s).predict(F[i:i + 1])[0]

    out = {n: [f(h) if i - h - WARM >= 52 else np.nan for h in SHOWN] for n, f in (
        ('momentum', momentum), ('asymmetric reversion', asymmetric), ('analogues', analogues), ('damped local trend', local_trend),
        ('log-periodic waves', log_periodic), ('gradient boosting', boosting))}
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, ExpSineSquared, Matern, WhiteKernel
    t, line = np.arange(N + HMAX) / 52., np.polyval(fL, m.L)
    tr = np.arange(i % 2, i + 1, 2)
    kernel = (ConstantKernel(.1) * Matern(1.5, nu=1.5) + WhiteKernel(1e-4, (1e-6, 1e-2))
              + ConstantKernel(.1) * ExpSineSquared(1., 3.9, periodicity_bounds=(3, 5)) * RBF(8.))
    g = GaussianProcessRegressor(kernel).fit(t[tr][:, None], y[tr] - line[tr])
    H = np.array(SHOWN)
    out['Gaussian process'] = list(line[i + H] + g.predict(t[i + H][:, None]))
    return out


def combine(E, ix, h):
    """Inverse-MSE weights and learned shrinkage on the sampled origins, as in the model."""
    act = np.where(ix + h < N, y[np.minimum(ix + h, N - 1)], np.nan)
    err, raw, out = (E - act) ** 2, np.full(len(ix), np.nan), np.full(len(ix), np.nan)
    for a, i in enumerate(ix):
        kn = ix <= i - h
        mse = np.nanmean(err[:, kn], 1) if kn.sum() >= 8 else np.ones(len(E))
        w = 1 / np.where(np.isfinite(mse), mse, np.inf)
        raw[a] = w @ np.where(np.isfinite(E[:, a]), E[:, a], y[i]) / w.sum()
        p, q = (raw - y[ix])[kn], (act - y[ix])[kn]
        lam = 1. if len(p) < 14 else min(1., max(0., p @ q / (p @ p)))
        out[a] = y[i] + lam * (raw[a] - y[i])
    return out


def score(P, ix, h):
    return [rmse((y[np.minimum(ix + h, N - 1)] - P)[(ix + h < N) & (yr[ix] >= a) & (yr[ix] <= b) & np.isfinite(P)]) for a, b in ((2014, 2019), (2020, 2026))]


if __name__ == '__main__':
    ix = np.arange(m.start, N, 4)
    with Pool() as p:
        res = p.map(forecasts, ix, chunksize=4)
    names = list(res[0])
    base = [m.E[:, k][:, ix] for k in KK]
    new = [np.array([[o[n][q] for o in res] for n in names]) for q in range(len(SHOWN))]
    line = lambda lab, s: print('%-34s %s  |  %s' % (lab, ' '.join('%.3f' % x[0] for x in s), ' '.join('%.3f' % x[1] for x in s)))
    print('%-34s %-29s  |  made from 2020' % ('RMSE log10 at ' + '/'.join(map(str, SHOWN)) + ' weeks', 'made 2014-2019'))
    line('v3', [score(combine(base[q], ix, h), ix, h) for q, h in enumerate(SHOWN)])
    print('Alone')
    for a, n in enumerate(names):
        line('   ' + n, [score(new[q][a], ix, h) for q, h in enumerate(SHOWN)])
    print('Added to v3')
    for a, n in enumerate(names):
        line('   + ' + n, [score(combine(np.vstack([base[q], new[q][a]]), ix, h), ix, h) for q, h in enumerate(SHOWN)])
    line('   + all seven', [score(combine(np.vstack([base[q], new[q]]), ix, h), ix, h) for q, h in enumerate(SHOWN)])
    print('Best of all twelve, chosen in hindsight for every cell')
    al = [[score(x, ix, h) for x in np.vstack([base[q], new[q]])] for q, h in enumerate(SHOWN)]
    line('   best single forecaster', [[min(s[c] for s in A) for c in (0, 1)] for A in al])
    nn = NAMES + names
    for c, lab in ((0, 'made 2014-2019'), (1, 'made from 2020')):
        print('   winners, %s: %s' % (lab, ', '.join(nn[int(np.argmin([s[c] for s in A]))] for A in al)))
