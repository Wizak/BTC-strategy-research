"""The signal at three scales (1D, 1W, 1M charts), on bars of 15 minutes to one day, and Elliott waves counted by rule.

Run fetch_4h.py first. Costs 0.1 % per trade. Waves are counted on 4-hour closes without hindsight: a swing point exists from the
close that confirms it. Rules: wave 2 holds above the start, wave 3 passes wave 1 and is not the shortest, wave 4 does not enter
wave 1, wave 5 passes wave 3; then A-B-C. `python 15_timeframes_and_waves.py URL_OR_FOLDER/` also repeats the signal on other bars.
"""
import importlib.util
import os
import sys

import numpy as np

import fetch_4h
from model import SCALES, breakout_signal, count_waves, swings, wave_plan

spec = importlib.util.spec_from_file_location('s13', os.path.join(os.path.dirname(os.path.abspath(__file__)), '13_breakout_signal.py'))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
SWING = {'1D': .12, '1W': .25, '1M': .5}
X = np.log(S.C)
Y13 = np.searchsorted(S.T, np.datetime64('2013-01-01'))


def row(name, p):
    print(S.line(name, np.asarray(p, float)))


def forecasts(x, th, y0=0):
    """(wave, reached its target before its limit, chance of that for a random walk) for every count"""
    P, R = swings(x, th), []
    for k, (wave, s) in enumerate(count_waves(P)):
        c = P[k][3]
        if not wave or c < y0:
            continue
        goal, stop, d = wave_plan([p[2] for p in P], k, wave, s)
        if (goal - x[c]) * d <= 0 or (x[c] - stop) * d <= 0:
            continue
        z = x[c + 1:]
        a, b = np.flatnonzero((z - goal) * d >= 0), np.flatnonzero((z - stop) * d <= 0)
        if len(a) or len(b):
            R.append((wave, (a[0] if len(a) else 1e9) < (b[0] if len(b) else 1e9), abs(x[c] - stop) / abs(goal - stop)))
    return R


def waves_now(x, th):
    """number of the wave that runs at every bar, with the sign of its impulse"""
    P = swings(x, th)
    o = np.zeros(len(x), int)
    for k, (wave, s) in enumerate(count_waves(P)):
        o[P[k][3]:] = s * (wave if isinstance(wave, int) else 0)
    return o


def follow(b, ok):
    """the signal, entered only where ok"""
    o, p = np.zeros(len(b)), 0
    for i in range(1, len(b)):
        p = 0 if not b[i] else int(ok[i]) if not b[i - 1] else p
        o[i] = p
    return o


if __name__ == '__main__':
    print('Per year, worst fall, Sharpe                 2014-2019           2020-2026           2014-2026         trades won  profit factor')
    row('hold', np.ones(len(X)))
    B = {}
    U = {}
    for n, w in SCALES.items():
        B[n], _, U[n] = breakout_signal(S.MODEL, S.C, S.T, windows=w)
        row('%s chart: channels of %d-%d days' % (n, w[0], w[-1]), B[n])
        row('     with SHORT', 1. * B[n] - U[n])
    print('\nBear markets, top to bottom (%s)' % ', '.join(b[0] for b in S.BEAR))
    t = np.arange(len(X)) < len(X) - 1
    bears = lambda p: '   '.join('%+4.0f%%' % (100 * S.stats(np.asarray(p, float), S.C, np.flatnonzero((S.T >= np.datetime64(a)) & (S.T < np.datetime64(e)) & t))[3]) for _, a, e in S.BEAR)
    print('   %-25s%s' % ('hold', bears(np.ones(len(X)))))
    for n in SCALES:
        print('   %-25s%s' % (n + ' BUY and SELL', bears(B[n])))
        print('   %-25s%s' % (n + ' with SHORT', bears(1. * B[n] - U[n])))
    print('\nSHORT alone: trades, won, average')
    for n in SCALES:
        a, z = np.flatnonzero(np.diff(np.r_[0, U[n].astype(int)]) == 1), np.flatnonzero(np.diff(np.r_[0, U[n].astype(int)]) == -1)
        g = np.array([1 - S.C[j] / S.C[i] - .002 for i, j in zip(a, z) if S.YR[i] >= 2014])
        print('   %s  %3d  %3.0f%%  %+.1f%%   average win %+.0f%%, loss %+.0f%%' % (n, len(g), 100 * (g > 0).mean(), 100 * g.mean(), 100 * g[g > 0].mean(), 100 * g[g <= 0].mean()))
    print('\nNeighbours')
    for w in ((3, 5, 7, 9, 12, 15), (5, 10, 15, 20, 25, 30), (20, 40, 60, 80, 100, 120), (60, 96, 132, 168, 204, 240), (120, 168, 216, 264, 312, 360),
              (150, 210, 270, 330, 390, 450), (240, 336, 432, 528, 624, 720)):
        row('   channels of %d-%d days' % (w[0], w[-1]), breakout_signal(S.MODEL, S.C, S.T, windows=w)[0])

    print('\nElliott waves: share of five swings in a row that obey the rules, real and shuffled prices (blocks of one day)')
    g, r = np.random.default_rng(0), np.diff(X)
    for n, th in SWING.items():
        f = lambda z: np.mean([w == 5 for w, s in count_waves(swings(z, th))[5:]] or [0])
        sh = [f(np.r_[0, np.cumsum(np.concatenate([r[i:i + 6] for i in 6 * g.permutation(len(r) // 6)]))]) for _ in range(100)]
        print('   %s, swings of %2.0f%%+: real %4.1f%%   shuffled %4.1f%% (5-95%%: %.1f-%.1f)' % (n, 100 * (np.exp(th) - 1), 100 * f(X), 100 * np.mean(sh), 100 * np.quantile(sh, .05), 100 * np.quantile(sh, .95)))
    print('\nTarget reached before the count fails, against the chance of a random walk')
    for n, th in SWING.items():
        R = forecasts(X, th, Y13)
        q, c = np.array([x[1] for x in R], float), np.array([x[2] for x in R])
        d = '   '.join('%s: %d, %.0f/%.0f%%' % ('wave %s' % {2: 3, 3: 4, 4: 5, 5: 'A'}.get(w, w), sum(x[0] == w for x in R), 100 * np.mean([x[1] for x in R if x[0] == w]), 100 * np.mean([x[2] for x in R if x[0] == w]))
                       for w in (2, 3, 4, 5, 'B', 'C') if any(x[0] == w for x in R))
        print('   %s  all %3d: %.0f%% against %.0f%% (%.1f standard errors)   %s' % (n, len(R), 100 * q.mean(), 100 * c.mean(), (q - c).sum() / np.sqrt((c * (1 - c)).sum()), d))
    print('\nWaves inside the signal')
    for n in ('1D', '1W'):
        row(n + ' signal', B[n])
        for th in (.08, .12, .18, .25):
            w, t = waves_now(X, th), '   swings of %2.0f%%+: ' % (100 * (np.exp(th) - 1))
            row(t + 'no BUY after five up', follow(B[n], w != 5))
            row(t + 'BUY in wave 3, 5 only', follow(B[n], (w == 2) | (w == 4)))
            row(t + 'no BUY in 3, 5 down', follow(B[n], (w != -2) & (w != -4)))

    if len(sys.argv) > 1:
        print('\nThe 1W signal on other bars, average of several starting times: per year, worst fall, Sharpe, trades won')
        for size in (900, 3600, 14400, 21600, 86400):
            Q = []
            for off in sorted({int(i * size / 4) // 900 * 900 for i in range(4)}):
                b = fetch_4h.build(off / 3600, sys.argv[1], size)
                t, c = np.array([int(z[0]) for z in b]).astype('datetime64[s]').astype('datetime64[m]'), np.array([z[1] for z in b])
                p = breakout_signal(S.MODEL, c, t, bars=86400 // size)[0].astype(float)
                i0 = np.searchsorted(t, np.datetime64('2014-01-01'))
                h = p[i0:-1] * (c[i0 + 1:] / c[i0:-1] - 1) - .001 * np.abs(np.diff(np.r_[0, p[i0:-1]]))
                e, j = np.cumprod(1 + h), np.diff(np.r_[0, p[i0:], 0])
                a, z = np.flatnonzero(j > 0) + i0, np.minimum(np.flatnonzero(j < 0) + i0, len(c) - 1)
                y = 365.25 * 86400 / size
                Q.append((100 * (e[-1] ** (y / len(h)) - 1), 100 * (e / np.maximum.accumulate(e) - 1).min(), h.mean() / h.std() * y ** .5, 100 * np.mean(c[z] / c[a] - 1 > .002)))
            print('   %5.2f hours   %+4.0f%% %4.0f%% %5.2f  %3.0f%%' % ((size / 3600,) + tuple(np.mean(Q, 0))))
