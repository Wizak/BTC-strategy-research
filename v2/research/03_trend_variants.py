"""Which trend line extrapolates best? Nominal vs inflation-adjusted, with and without an extra growth term.

The lines are tested on their own (no anchoring to the current price), walk-forward from 2014.
Also estimates g: real growth not explained by supply, which is what the "coins leaving the float"
input of the indicator stands for.
"""
import math

import numpy as np

import btcmodel as bm

data, args = bm.cli(__doc__)
d = data
N = d.N
cpi = lambda t: np.interp(t, d.cpi_days, d.cpi_vals)
LC = d.LCPI - d.LCPI[-1]
Yr = d.Y - LC
TY = (d.Dall - bm.GENESIS) / 365.25


def report(name, X, y):
    w = bm.ols(X, y)
    res = y - (w[0] + sum(w[k + 1] * X[k] for k in range(len(X))))
    print('%-26s coef %s  sigma %.4f  R2 %.4f' % (name, np.round(w, 5), res.std(), 1 - res.var() / y.var()))
    return w


print('Full-sample fits')
report('nominal ~ S', [d.S], d.Y)
report('real ~ S', [d.S], Yr)
w2 = report('real ~ S + g*years', [d.S, TY[:N]], Yr)
print('g = %.4f log10/yr = %+.1f%% real growth per year beyond supply (equals %.1f%%/yr of coins leaving the float at unit elasticity)'
      % (w2[2], 100 * (10 ** w2[2] - 1), 100 * (1 - 10 ** (-w2[2]))))

HZ = [365, 730, 1460]
NAMES = ['nominal S', 'real S', 'real S + g*t', 'real S + g*t (g>=0, halved)', 'power law']
err = {h: {n: [] for n in NAMES} for h in HZ}
gs = []
for i in d.origins(min_ahead=365):
    a, b = bm.ols([d.S[:i + 1]], d.Y[:i + 1])
    a1, b1 = bm.ols([d.S[:i + 1]], Yr[:i + 1])
    w = bm.ols([d.S[:i + 1], TY[:i + 1]], Yr[:i + 1])
    c, e = bm.ols([d.LT[:i + 1]], d.Y[:i + 1])
    gs.append(w[2])
    gh = max(0.0, w[2]) * 0.5
    ws = bm.ols([d.S[:i + 1]], Yr[:i + 1] - gh * TY[:i + 1])
    infl = (cpi(d.D[i]) / cpi(d.D[i] - 1826)) ** (1 / 5) - 1      # trailing 5-year inflation, known at the origin
    for h in HZ:
        t = i + h
        if t >= N:
            continue
        lcf = LC[i] + math.log10(1 + infl) * h / 365.25
        pr = {'nominal S': a + b * d.Sall[t], 'real S': a1 + b1 * d.Sall[t] + lcf,
              'real S + g*t': w[0] + w[1] * d.Sall[t] + w[2] * TY[t] + lcf,
              'real S + g*t (g>=0, halved)': ws[0] + ws[1] * d.Sall[t] + gh * TY[t] + lcf,
              'power law': c + e * d.LT[t]}
        for n in NAMES:
            err[h][n].append(pr[n] - d.Y[t])

print('\nWalk-forward RMSE of the bare trend line (log10)')
print('%-30s' % 'horizon, days', *['%6d' % h for h in HZ], ' bias@1460')
for n in NAMES:
    print('%-30s' % n, *['%6.3f' % bm.rmse(err[h][n]) for h in HZ], '  %+.2f' % np.mean(err[1460][n]))
k = len(gs)
print('g estimated at the first origin %.3f, one third in %.3f, two thirds in %.3f, last %.3f (log10/yr)'
      % (gs[0], gs[k // 3], gs[2 * k // 3], gs[-1]))
