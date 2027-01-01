"""Do the plain-language numbers of the indicator hold up? Chance of a rise, target levels, 'the low is in', cheapness.

Every statement is made with data up to its week (origins from 2016, every second week) and compared with what followed.
"""
import numpy as np

from model import Model, load_weekly

d, y = load_weekly()
m = Model(d, y)
H = (4, 13, 26, 52, 104)
yr = np.array([x.year for x in d])
first = m.first + 104


def table(p, o, edges):
    b = np.digitize(p, edges)
    return '  '.join('%.0f->%.0f (%d)' % (100 * p[b == q].mean(), 100 * o[b == q].mean(), (b == q).sum()) for q in range(len(edges) + 1) if (b == q).sum() > 9)


print('1. Chance that the price is higher after h weeks.  said -> happened (statements), %')
allp, allo = [], []
for h in H:
    P, O, C = [], [], []
    for i in range(first, m.n - h, 2):
        P.append(m.chance_up(i, h))
        O.append(y[i + h] > y[i])
        j = np.arange(m.start, i - h + 1)
        C.append(np.mean(y[j + h] > y[j]))
    P, O, C = np.array(P), np.array(O, float), np.array(C)
    allp.append(P)
    allo.append(O)
    print('%4d w  Brier %.3f, past frequency %.3f   %s' % (h, np.mean((P - O) ** 2), np.mean((C - O) ** 2), table(P, O, [.3, .5, .7, .85])))
P, O = np.concatenate(allp), np.concatenate(allo)
print(' all    %s' % table(P, O, [.15, .3, .5, .7, .85, .95]))

print('\n2. Target levels: lowest / highest weekly close within h weeks.  stated chance -> share that got there, %')
for h in (26, 52, 104):
    q = np.array([.1, .25, .5, .75])
    L, U = [], []
    for i in range(first, m.n - h, 2):
        down, up = m.targets(i, h, q)
        seg = y[i + 1:i + h + 1]
        L.append(seg.min() <= down)
        U.append(seg.max() >= up)
    print('%4d w  down %s    up %s    n=%d' % (h, '  '.join('%.0f->%.0f' % z for z in zip(100 * q, 100 * np.mean(L, 0))),
                                              '  '.join('%.0f->%.0f' % z for z in zip(100 * q, 100 * np.mean(U, 0))), len(L)))

print('\n3. "The low is in": no weekly close below the 52-week low for the next h weeks, asked 30 % or more below the record')
ath = np.maximum.accumulate(y)
for h in (26, 52):
    P, O = [], []
    for i in range(first, m.n - h, 2):
        if y[i] < ath[i] + np.log10(.7):
            low = y[i - 51:i + 1].min()
            P.append(1 - m.chance(i, h, low))
            O.append(y[i + 1:i + h + 1].min() > low)
    P, O = np.array(P), np.array(O, float)
    print('%4d w  Brier %.3f, always the average %.3f   %s' % (h, np.mean((P - O) ** 2), O.var(), table(P, O, [.3, .5, .7, .85])))

print('\n4. Cheapness: deviation from the trend in sigma of its own past, and the change one year later')
z = m.cheapness()
for a, b in ((-9, -1), (-1, 0), (0, 1), (1, 9)):
    j = np.array([i for i in range(m.first, m.n - 52) if a <= z[i] < b])
    c = y[j + 52] - y[j]
    runs = 1 + int(np.sum(np.diff(j) > 26))
    print('   %+d..%+d sigma  weeks %3d in %d separate periods  median change %+.0f%%  higher in %.0f%%'
          % (a, b, len(j), runs, 100 * (10 ** np.median(c) - 1), 100 * np.mean(c > 0)))
i = m.n - 1
rank = np.mean(z[m.start + 52:i] < z[i])
print('   now %+.2f sigma; cheaper in %.0f%% of past weeks' % (z[i], 100 * rank))
