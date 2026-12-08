"""How fast do the constants go stale, and a true holdout.

Ageing: at every origin the forecast is made twice, with fresh parameters and with parameters fitted
1, 2 and 4 years earlier (the anchor is always today's price; only the constants are old).
Holdout: constants frozen on --holdout-origin, forecast for the last day of the data.
"""
import datetime as dt
import sys

import numpy as np

import btcmodel as bm

origin_date = dt.date(2026, 5, 22)
if '--holdout-origin' in sys.argv:
    k = sys.argv.index('--holdout-origin')
    origin_date = dt.date.fromisoformat(sys.argv[k + 1])
    del sys.argv[k:k + 2]
data, args = bm.cli(__doc__)
d = data
HZ = [90, 180, 365, 730]
AGES = [0, 365, 730, 1460]
start = d.idx(dt.date(2018, 1, 1))          # so that 4-year-old parameters exist (fitted from 2014)
cache = {}


def params(i):
    if i not in cache:
        cache[i] = bm.fit(d, i)
    return cache[i]


err = {h: {a: [] for a in AGES} for h in HZ}
for i in range(start, d.N - 90, 28):
    for h in HZ:
        if i + h >= d.N:
            continue
        for a in AGES:
            err[h][a].append(bm.forecast(d, i, h, params(i - a))['v2'] - d.Y[i + h])
print('Ageing of constants: RMSE (log10) of forecasts made from 2018, by age of the parameters')
print('%-24s' % 'horizon, days', *['%6d' % h for h in HZ])
for a in AGES:
    print('%-24s' % ('fresh' if a == 0 else 'fitted %d year(s) ago' % (a // 365)), *['%6.3f' % bm.rmse(err[h][a]) for h in HZ])

i = d.idx(origin_date)
h = d.N - 1 - i
p = bm.fit(d, i)
f = bm.forecast(d, i, h, p)
act = d.Y[-1]
print('\nHoldout: constants and anchor of %s (close %.0f) -> %s, %d days ahead, actual close %.0f'
      % (bm.date(d.D[i]), 10 ** d.Y[i], bm.date(d.D[-1]), h, 10 ** act))
names = {'v2': 'v2 (final)', 'no_change': 'no change', 'supply_revert': 'supply line + reversion',
         'power_revert': 'power law + reversion', 'supply_line': 'supply line', 'power_line': 'power-law line'}
for k, v in sorted(f.items(), key=lambda kv: abs(kv[1] - act)):
    print('   %-26s forecast %7.0f   off by x%.2f (%+.3f log10)' % (names[k], 10 ** v, 10 ** abs(v - act), v - act))
