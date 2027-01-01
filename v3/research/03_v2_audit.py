"""Were the published v2 accuracy figures inflated by tuning? v2 has four hand-set parameters.

All 72 combinations of a coarse grid are backtested and ranked on forecasts that were made and resolved by 2019,
then on forecasts made from 2020. Needs ../../v2/data (run v2/research/fetch_data.py first).
"""
import csv
import itertools
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'v2', 'research'))
import btcmodel as bm  # noqa: E402

from model import KNOTS, Model, default_csv, load_weekly, rmse  # noqa: E402

d, y = load_weekly()
m = Model(d, y)
H = (26, 52, 104)
with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as f:
    f.write('time,PriceUSD\n' + ''.join('%s,%s\n' % (r['time'], r['PriceUSD']) for r in csv.DictReader(open(default_csv()))))
D = bm.Data(f.name, os.path.join(HERE, '..', '..', 'v2', 'data', 'cpiai.csv'))
os.unlink(f.name)
grid = list(itertools.product((0., .3, .6, 1.), (145, 290, 580), (0., .5, 1.), (.7, 1.)))   # w_pl, half-life, w_cycle, damping
pub = (.3, 290, .5, .7)
F = {g: np.full((3, m.n), np.nan) for g in grid}
for i in range(m.first, m.n - H[0]):
    j = D.idx(d[i])
    p = bm.fit(D, j)
    for q, h in enumerate(H):
        if i + h < m.n:
            for g in grid:
                F[g][q, i] = bm.forecast(D, j, 7 * h, p, w_pl=g[0], hl=g[1], w_cyc=g[2], damp=g[3])['v2']
yr = np.array([x.year for x in d])


def score(f, early):
    out = []
    for q, h in enumerate(H):
        j = np.arange(m.first, m.n - h)
        j = j[yr[j + h] <= 2019] if early else j[yr[j] >= 2020]
        out.append(rmse(y[j + h] - f[q, j]))
    return out


a = {g: score(F[g], True) for g in grid}
b = {g: score(F[g], False) for g in grid}
ra = sorted(grid, key=lambda g: np.mean(a[g]))
rb = sorted(grid, key=lambda g: np.mean(b[g]))
fmt = lambda v: ' '.join('%.3f' % x for x in v)
print('RMSE log10 at 26 / 52 / 104 weeks         resolved by 2019       made from 2020')
print('v2 as published %-22s   %s (rank %d)   %s (rank %d of %d)' % (pub, fmt(a[pub]), ra.index(pub) + 1, fmt(b[pub]), rb.index(pub) + 1, len(grid)))
print('v2, best on data to 2019 %-15s %s (rank 1)   %s (rank %d)' % (ra[0], fmt(a[ra[0]]), fmt(b[ra[0]]), rb.index(ra[0]) + 1))
va, vb = np.array([np.mean(a[g]) for g in grid]), np.array([np.mean(b[g]) for g in grid])
rk = lambda v: np.argsort(np.argsort(v))
print('rank correlation between the two periods: %.2f' % np.corrcoef(rk(va), rk(vb))[0, 1])
v3 = np.array([m.F[list(KNOTS).index(h)] for h in H])
print('v3, nothing tuned                         %s            %s' % (fmt(score(v3, True)), fmt(score(v3, False))))
