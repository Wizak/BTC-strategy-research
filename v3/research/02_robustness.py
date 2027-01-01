"""Is the result an accident of the design? Sensitivity, ablation, placebo clocks and a lookahead test."""
import numpy as np

from model import GENESIS, HALVINGS, KNOTS, Model, days, load_weekly, rmse

d, y = load_weekly()
H = (26, 52, 104)
yr = np.array([x.year for x in d])


def row(name, m):
    out = []
    for a in (2014, 2020):
        for h in H:
            j = np.arange(m.first, m.n - h)
            j = j[yr[j] >= a]
            out.append(rmse(y[j + h] - m.F[list(KNOTS).index(h), j]))
    print('%-44s %.3f %.3f %.3f   %.3f %.3f %.3f' % (name, *out))


print('%-44s %-19s %s' % ('RMSE log10 at 26 / 52 / 104 weeks', 'origins 2014+', 'origins 2020+'))
base = Model(d, y)
row('v3', base)
print('Half-life of a deviation (not estimated, must not matter)')
for hl in (26, 39, 78, 104):
    row('   %d weeks' % hl, Model(d, y, half_life=hl))
print('Leave one forecaster out')
for q, nm in enumerate(('no change', 'supply', 'supply + cycle', 'power law', 'power law + cycle')):
    row('   without ' + nm, Model(d, y, use=[x for x in range(5) if x != q]))
row('   without both cycle forecasters', Model(d, y, use=[0, 1, 3]))
print('Placebo: the halving clock replaced with a fixed period from 2012-11-28')
x1 = days(HALVINGS[1])
for L in (2, 2.5, 3, 3.5, 4, 4.5, 5, 6):
    row('   %.1f years' % L, Model(d, y, phase_fn=lambda x, L=L: 10 + (x - x1) / (L * 365.25)))

print('\nFirst week of price history (the indicator always starts from July 2010, whatever the symbol has)')
for first in ('2010-10-03', '2011-01-02', '2011-04-03', '2011-08-07'):
    q = next(i for i, x in enumerate(d) if str(x) >= first)
    d0, y0, yr0 = d, y, yr
    d, y, yr = d[q:], y[q:], yr[q:]
    m = Model(d, y)
    row('   from %s, 2-year forecast %.0fk' % (first, 10 ** m.F[-1, -1] / 1000), m)
    d, y, yr = d0, y0, yr0

print('\nLookahead test: prices after a week are replaced with noise; outputs up to that week must not move')
for c in (300, 500, 700):
    z = y.copy()
    z[c + 1:] += np.random.default_rng(c).normal(0, 0.5, len(y) - c - 1)
    m2 = Model(d, z)
    print('   %s  largest change %.1e' % (d[c], np.nanmax(np.abs(base.F[:, :c + 1] - m2.F[:, :c + 1]))))
