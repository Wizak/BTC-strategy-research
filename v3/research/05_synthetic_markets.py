"""Does the method find skill where there is none? v3 is run on synthetic histories without reversion or cycles.

Each history reorders the real weekly changes, so drift, volatility and fat tails stay but any link to trend level or
halving phase is destroyed.
  era blocks    8-week blocks shuffled inside five eras of about 3.3 years: the decline of growth over time is kept
  free blocks   8-week blocks shuffled over the whole history
The share of synthetic histories that score at least as well as the real one is a p-value for the whole procedure.
"""
import sys
from multiprocessing import Pool

import numpy as np

from model import KNOTS, Model, load_weekly

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
H = (26, 52, 104)
d, y = load_weekly()
r = np.diff(y)


def skill(m):
    out = []
    for h in H:
        k = list(KNOTS).index(h)
        j = np.arange(m.first, m.n - h)
        e, b = m.y[j + h] - m.F[k, j], m.y[j + h] - m.y[j]
        out += [1 - np.sum(e ** 2) / np.sum(b ** 2), np.mean((m.F[k, j] > m.y[j]) == (b > 0)) - max(np.mean(b > 0), np.mean(b < 0))]
    return out


def shuffle(x, rng, block=8):
    parts = [x[i:i + block] for i in range(0, len(x), block)]
    return np.concatenate([parts[i] for i in rng.permutation(len(parts))])


def one(arg):
    kind, seed = arg
    rng = np.random.default_rng(seed)
    x = np.concatenate([shuffle(e, rng) for e in np.array_split(r, 5)]) if kind == 'era blocks' else shuffle(r, rng)
    return skill(Model(d, np.r_[y[0], y[0] + np.cumsum(x)]))


if __name__ == '__main__':
    real = np.array(skill(Model(d, y)))
    print('%d synthetic histories of each kind. Skill = 1 - MSE / MSE of "no change"; direction = hit rate minus the better constant guess' % N)
    print('%-14s %s' % ('', '   '.join('%3d w skill  direction' % h for h in H)))
    print('%-14s %s' % ('real history', '   '.join('%+11.2f %+10.2f' % tuple(real[2 * i:2 * i + 2]) for i in range(3))))
    with Pool() as p:
        for kind in ('era blocks', 'free blocks'):
            s = np.array(p.map(one, [(kind, i) for i in range(N)]))
            for lab, v in (('median', np.median(s, 0)), ('95th pct', np.quantile(s, .95, 0)), ('p-value', (1 + (s >= real).sum(0)) / (N + 1))):
                print('%-14s %s' % (kind if lab == 'median' else '', '   '.join('%+11.2f %+10.2f' % tuple(v[2 * i:2 * i + 2]) for i in range(3))), ' ', lab)
