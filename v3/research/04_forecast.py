"""Print the current forecast and append it to ../results/forecast_log.csv (one line per origin and horizon).

The log is the only test nobody can tune: forecasts are written down before the outcome exists.
"""
import csv
import os

import numpy as np

from model import KNOTS, NAMES, SHOWN, Model, load_weekly

d, y = load_weekly()
m = Model(d, y)
i = m.n - 1
log = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'forecast_log.csv')
have = {(r['origin'], r['weeks']) for r in csv.DictReader(open(log))} if os.path.exists(log) else set()
new = not os.path.exists(log)
print('origin %s, close %.0f, weekly volatility %.1f%%' % (d[i], 10 ** y[i], 100 * (10 ** m.vol[i] - 1)))
with open(log, 'a', newline='') as f:
    w = csv.writer(f)
    if new:
        w.writerow(['origin', 'close', 'weeks', 'forecast', 'q10', 'q25', 'q75', 'q90'])
    for h in SHOWN:
        k = list(KNOTS).index(h)
        v = [round(10 ** x) for x in (m.F[k, i], *m.quantiles(i, h, [.1, .25, .75, .9]))]
        print('%3d w  %7d   50%% %d-%d   80%% %d-%d   shrinkage %.2f   weights %s'
              % (h, v[0], v[2], v[3], v[1], v[4], m.lam[k, i], ' '.join('%s %.2f' % z for z in zip(NAMES, m.W[:, k, i]))))
        if (str(d[i]), str(h)) not in have:
            w.writerow([d[i], round(10 ** y[i], 1), h, *v])
for lv, below in ((46353, True), (41000, True), (32000, True), (28300, True), (64600, False), (123524, False)):
    print('weekly close %s %d: %s' % ('below' if below else 'above', lv, '  '.join('%d w %.0f%%' % (h, 100 * m.chance(i, h, np.log10(lv), below)) for h in (26, 52, 104))))
print('52 w chances rest on about %d non-overlapping past windows: read 0%% as "under %d%%"' % ((m.n - 52 - m.start) // 52, 100 * 52 / (m.n - 52 - m.start)))
