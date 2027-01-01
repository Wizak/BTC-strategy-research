"""Walk-forward scores of the v3 forecast: accuracy, significance, direction, bands, chances.

Every forecast is made on a Sunday close with data up to that close. Scored forecasts start in 2014.
Neighbouring weekly forecasts overlap, so intervals come from a moving-block bootstrap with blocks of one horizon.
"""
import datetime as dt

import numpy as np

from model import KNOTS, MIN_BAND, SHOWN, Model, load_weekly, rmse

d, y = load_weekly()
m = Model(d, y)
k_of = {h: list(KNOTS).index(h) for h in SHOWN}
year = np.array([x.year for x in d])
print('weekly closes %s .. %s (%d)' % (d[0], d[-1], m.n))

print('\n1. RMSE, log10 units (0.30 = a factor of 2)')
print('%-26s' % 'weeks ahead', *['%6d' % h for h in SHOWN])


def origins(h, a, b):
    j = np.arange(m.first, m.n - h)
    return j[(year[j] >= a) & (year[j] <= b)]


def drift(j, h):
    return np.array([(y[i] - y[max(0, i - 208)]) / min(i, 208) * h for i in j])


for lab, a, b in (('2014-2026', 2014, 2026), ('2014-2019', 2014, 2019), ('2020-2026', 2020, 2026)):
    js = {h: origins(h, a, b) for h in SHOWN}
    print('%-26s' % ('v3, origins ' + lab), *['%6.3f' % rmse(y[js[h] + h] - m.F[k_of[h], js[h]]) for h in SHOWN])
    print('%-26s' % '   no change', *['%6.3f' % rmse(y[js[h] + h] - y[js[h]]) for h in SHOWN])
    print('%-26s' % '   4-year drift', *['%6.3f' % rmse(y[js[h] + h] - y[js[h]] - drift(js[h], h)) for h in SHOWN])

print('\n2. Skill = 1 - MSE / MSE of the naive forecast, with a 90% block-bootstrap interval')
rng = np.random.default_rng(0)
for h in SHOWN:
    for lab, a in (('2014+', 2014), ('2020+', 2020)):
        j = origins(h, a, 2026)
        e2 = (y[j + h] - m.F[k_of[h], j]) ** 2
        out = []
        for base in (np.zeros(len(j)), drift(j, h)):
            b2 = (y[j + h] - y[j] - base) ** 2
            n, B = len(j), max(h, 8)
            bs = []
            for _ in range(4000):
                s = rng.integers(0, max(1, n - B + 1), int(np.ceil(n / B)))
                q = (s[:, None] + np.arange(B)).ravel()
                q = q[q < n][:n]
                bs.append(1 - e2[q].sum() / b2[q].sum())
            out += [1 - e2.sum() / b2.sum(), *np.quantile(bs, [.05, .95])]
        up = y[j + h] > y[j]
        ok = (m.F[k_of[h], j] > y[j]) == up
        print('%3d w %s  vs no change %+.2f [%+.2f, %+.2f]  vs drift %+.2f [%+.2f, %+.2f]  direction %.0f%% (always up %.0f%%)  non-overlapping %d'
              % (h, lab, *out, 100 * ok.mean(), 100 * up.mean(), len(j) // h))

print('\n3. Bands given in advance: share of outcomes inside (ideal 50 / 80 / 90)')
for h in SHOWN:
    row = []
    for i in range(m.first, m.n - h):
        if i - h - m.start + 1 < MIN_BAND:
            continue
        q = m.quantiles(i, h, [.05, .1, .25, .75, .9, .95])
        t = y[i + h]
        row.append((q[2] <= t <= q[3], q[1] <= t <= q[4], q[0] <= t <= q[5], year[i] >= 2020))
    r = np.array(row, float)
    print('%3d w  all %.0f / %.0f / %.0f   2020+ %.0f / %.0f / %.0f   n=%d'
          % (h, *(100 * r[:, :3].mean(0)), *(100 * r[r[:, 3] == 1][:, :3].mean(0)), len(r)))

print('\n4. Chances: some weekly close within h weeks beyond a level (-15/-30/-45 %, +20/+50/+100 %)')
P, O, C = [], [], []
for h in (13, 26, 52, 104):
    for fr in (-.15, -.30, -.45, .20, .50, 1.0):
        lv = np.log10(1 + fr)
        for i in range(m.first + 104, m.n - h, 2):
            seg = y[i + 1:i + h + 1]
            P.append(m.chance(i, h, y[i] + lv, fr < 0))
            O.append(seg.min() <= y[i] + lv if fr < 0 else seg.max() >= y[i] + lv)
            past = np.arange(m.start, i - h + 1)
            ext = np.array([(y[q + 1:q + h + 1].min() if fr < 0 else y[q + 1:q + h + 1].max()) - y[q] for q in past[::2]])
            C.append(np.mean(ext <= lv if fr < 0 else ext >= lv))
P, O, C = np.array(P), np.array(O, float), np.array(C)
print('Brier score: model %.3f, past frequency of the same move %.3f, always 50%% 0.250   n=%d' % (np.mean((P - O) ** 2), np.mean((C - O) ** 2), len(P)))
b = np.digitize(P, [.05, .15, .3, .5, .7, .85, .95])
for q in range(8):
    if (b == q).any():
        print('   said %3.0f%%  happened %3.0f%%   n=%d' % (100 * P[b == q].mean(), 100 * O[b == q].mean(), (b == q).sum()))

print('\n5. Forecasts made in each year, 52 weeks ahead: RMSE of v3 / no change, mean error (+ = price ended higher)')
for yr in range(2014, 2026):
    j = origins(52, yr, yr)
    e = y[j + 52] - m.F[k_of[52], j]
    print('   %d  %.3f / %.3f  %+.3f' % (yr, rmse(e), rmse(y[j + 52] - y[j]), e.mean()))
