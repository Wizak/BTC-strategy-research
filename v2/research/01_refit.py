"""Refit every constant of the indicator on the full history and print the current state.

Output: constants to paste into the Pine script inputs and arrays, written to results/constants.json.
"""
import json
import os

import numpy as np

import btcmodel as bm

data, args = bm.cli(__doc__)
i = data.N - 1
p = bm.fit(data, i)
z = p['z']

# The published profile uses the three completed cycles and holds the last grid point flat.
P = p['P'].copy()
P[-1] = P[-2]

print('data: %s .. %s, %d days, last close %.0f' % (bm.date(data.D[0]), bm.date(data.D[-1]), data.N, 10 ** data.Y[-1]))
print('trend     log10(real price) = a + b*S     a = %.5f  b = %.5f  sigma = %.4f   (dollars of %s)'
      % (p['a'], p['b'], p['sd'], bm.date(data.D[-1])))
print('power law log10(price) = c + d*log10(days) c = %.5f  d = %.5f  sigma = %.4f' % (p['c'], p['d'], p['sd_pl']))
line = p['a'] + p['b'] * data.S[i]
pl = p['c'] + p['d'] * data.LT[i]
print('now: z = %+.2f sigma | trend %.0f | -1 sigma %.0f | +1 sigma %.0f | power law %.0f (price is %+.2f sigma from it)'
      % (z[-1], 10 ** line, 10 ** (line - p['sd']), 10 ** (line + p['sd']), 10 ** pl, (data.Y[i] - pl) / p['sd_pl']))
print('cycle phase now: %.3f' % data.PH[i])
print('PROF = ' + ','.join('%.2f' % x for x in P))

for name, when in (('2015-01-14', None), ('2018-12-15', None), ('2022-11-21', None)):
    k = data.idx(bm.dt.date.fromisoformat(name))
    print('cycle low %s: z = %+.2f' % (name, z[k]))

r = np.diff(data.Y)
print('daily volatility: last 250 d %.2f%%, last 90 d %.2f%%' % (100 * (10 ** r[-250:].std() - 1), 100 * (10 ** r[-90:].std() - 1)))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'constants.json')
json.dump(dict(data_end=str(bm.date(data.D[-1])), a=p['a'], b=p['b'], sigma=p['sd'], c=p['c'], d=p['d'],
               sigma_pl=p['sd_pl'], profile=[round(float(x), 2) for x in P]), open(out, 'w'), indent=1)
print('written', os.path.normpath(out))
