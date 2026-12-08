"""Reference implementation of the v2 model (the same maths as the Pine script).

Everything is in log10 of the daily USD close. Time is an integer day number
(days since 1970-01-01), and array index == day offset because the price series
is required to be gap-free.

Model
-----
trend     log10(real price) = a + b * S(t)            S = smoothed circulating supply, M BTC
          nominal = real * CPI(t) / CPI(base)         forward: fixed inflation assumption
                         * scarcity(t)                forward: coins leaving the float, %/yr
power law log10(price) = c + d * log10(days since 2009-01-03)
cycle     mean deviation from the trend (in sigma) by halving-to-halving phase,
          averaged over completed cycles
forecast  (1 - w_pl) * (trend + anchored deviation decaying with half-life hl)
          + w_pl * (power law + anchored deviation decaying with the same half-life)
          + w_cyc * amp^(cycles elapsed) * cycle profile
"""
import csv
import datetime as dt
import math

import numpy as np

EPOCH = dt.date(1970, 1, 1)


def day(d):
    return (d - EPOCH).days


def date(n):
    return EPOCH + dt.timedelta(days=int(n))


GENESIS = day(dt.date(2009, 1, 3))

# Supply anchors: genesis, first price day, then halvings (future ones at 144 blocks/day).
ANCHOR_DATES = [dt.date(2009, 1, 3), dt.date(2010, 7, 18), dt.date(2012, 11, 28), dt.date(2016, 7, 9),
                dt.date(2020, 5, 11), dt.date(2024, 4, 20), dt.date(2028, 4, 12), dt.date(2032, 4, 9),
                dt.date(2036, 4, 7), dt.date(2040, 4, 5), dt.date(2044, 4, 2), dt.date(2048, 3, 31)]
ANCHOR_SUPPLY = [0.0, 3.4478, 10.5, 15.75, 18.375, 19.6875, 20.34375, 20.671875,
                 20.8359375, 20.91796875, 20.958984375, 20.9794921875]
ANCHOR_DAYS = [day(d) for d in ANCHOR_DATES]
HALVINGS = ANCHOR_DAYS[2:]
EPOCH_DAYS = 1458.33  # 210,000 blocks at 144 blocks/day

# Defaults of the published indicator.
HALF_LIFE = 290      # days, decay of the anchored deviation
W_PL = 0.3           # weight of the power-law leg
W_CYCLE = 0.5        # weight of the cycle profile
CYCLE_DAMP = 0.7     # amplitude multiplier per elapsed cycle
INFLATION = 0.027    # forward USD inflation per year (assumption)
LOST = 0.015         # forward share of coins leaving the float per year (assumption)
GRID = np.linspace(0, 1, 147)


def supply_raw(t):
    """Piecewise-linear supply (M BTC) through the anchors, analytic halving schedule after them."""
    if t < ANCHOR_DAYS[0]:
        return 0.0
    if t >= ANCHOR_DAYS[-1]:
        e = (t - ANCHOR_DAYS[-1]) / EPOCH_DAYS
        rem = (21.0 - ANCHOR_SUPPLY[-1]) * 0.5 ** math.floor(e)
        return 21.0 - rem + rem * 0.5 * (e - math.floor(e))
    return float(np.interp(t, ANCHOR_DAYS, ANCHOR_SUPPLY))


def supply(t, half_width=730, n=17):
    """Centred triangular-kernel average of supply_raw: removes the kinks at halvings, no lag."""
    if half_width <= 0:
        return supply_raw(t)
    u = np.linspace(-1, 1, n)
    w = 1 - np.abs(u) + 1e-4
    return float(sum(w[k] * supply_raw(t + half_width * u[k]) for k in range(n)) / w.sum())


def phase(t):
    """Position inside the halving-to-halving cycle, 0..1."""
    for k in range(len(HALVINGS) - 1):
        if HALVINGS[k] <= t < HALVINGS[k + 1]:
            return (t - HALVINGS[k]) / (HALVINGS[k + 1] - HALVINGS[k])
    return 0.0


def ols(X, y, lam=0.0):
    """Least squares with intercept; optional ridge penalty on the slopes."""
    A = np.column_stack([np.ones(len(y))] + list(X))
    R = lam * np.eye(A.shape[1])
    R[0, 0] = 0
    return np.linalg.solve(A.T @ A + R, A.T @ y) if lam else np.linalg.lstsq(A, y, rcond=None)[0]


def rmse(v):
    return math.sqrt(np.mean(np.square(v)))


class Data:
    """Daily price history plus every deterministic series the model needs."""

    def __init__(self, price_csv, cpi_csv, end=None, ahead=1600):
        rows = [(dt.date.fromisoformat(r['time'][:10]), float(r['PriceUSD']))
                for r in csv.DictReader(open(price_csv)) if r.get('PriceUSD')]
        if end:
            rows = [r for r in rows if r[0] <= end]
        self.D = np.array([day(d) for d, _ in rows])
        assert np.all(np.diff(self.D) == 1), 'price series must be daily without gaps'
        self.Y = np.log10([p for _, p in rows])
        self.N = len(self.D)
        self.Dall = np.arange(self.D[0], self.D[-1] + ahead)
        self.Sall = np.array([supply(t) for t in self.Dall])
        self.S = self.Sall[:self.N]
        self.LT = np.log10(self.Dall - GENESIS)
        self.PH = np.array([phase(t) for t in self.Dall])
        cpi = [(day(dt.date.fromisoformat(r['Date'])), float(r['Index']))
               for r in csv.DictReader(open(cpi_csv)) if r['Index']]
        self.cpi_days = np.array([c[0] for c in cpi])
        self.cpi_vals = np.array([c[1] for c in cpi])
        # log10 CPI on price days; flat after the last published month
        self.LCPI = np.log10(np.interp(self.D, self.cpi_days, self.cpi_vals))

    def idx(self, d):
        return int(np.searchsorted(self.D, day(d)))

    def origins(self, start=dt.date(2014, 1, 1), step=14, min_ahead=30):
        return list(range(self.idx(start), self.N - min_ahead, step))


def cycle_profile(data, z, i):
    """Mean z by cycle phase over cycles completed by index i (None if there is none yet)."""
    profs = []
    for k in range(len(HALVINGS) - 1):
        m = (data.D[:i + 1] >= HALVINGS[k]) & (data.D[:i + 1] < HALVINGS[k + 1])
        if m.sum() > 200 and data.D[i] >= HALVINGS[k + 1]:
            profs.append(np.interp(GRID, data.PH[:i + 1][m], z[m]))
    return np.mean(profs, axis=0) if profs else None


def prof_at(P, p):
    """Profile value at phase p; the first 10% of a cycle is stitched to the end of the previous one."""
    if p < 0.1:
        return float(np.interp(1.0, GRID, P) + (np.interp(0.1, GRID, P) - np.interp(1.0, GRID, P)) * p / 0.1)
    return float(np.interp(p, GRID, P))


def fit(data, i):
    """Fit every parameter using only data up to and including index i."""
    d = data
    real = d.Y[:i + 1] - (d.LCPI[:i + 1] - d.LCPI[i])      # prices in dollars of day i
    a, b = ols([d.S[:i + 1]], real)
    sd = (real - (a + b * d.S[:i + 1])).std()
    c, e = ols([d.LT[:i + 1]], d.Y[:i + 1])
    z = (real - (a + b * d.S[:i + 1])) / sd
    return dict(a=a, b=b, sd=sd, c=c, d=e, sd_pl=(d.Y[:i + 1] - (c + e * d.LT[:i + 1])).std(),
                P=cycle_profile(d, z, i), cpi0=d.LCPI[i], z=z)


def forecast(data, i, h, p, w_pl=W_PL, hl=HALF_LIFE, w_cyc=W_CYCLE, damp=CYCLE_DAMP,
             infl=INFLATION, lost=LOST):
    """Mean forecast of log10 price h days after index i with parameters p.

    p may be older than i: the deviation is always measured from today's price,
    and CPI published between the fit date and i is applied to the trend.
    Returns a dict with the final blend and its building blocks.
    """
    d = data
    t = i + h
    yrs = h / 365.25
    dec = 0.5 ** (h / hl)
    shift = d.LCPI[i] - p['cpi0']
    fwd = (math.log10(1 + infl) - math.log10(1 - lost)) * yrs
    line0 = p['a'] + p['b'] * d.Sall[i] + shift
    line = p['a'] + p['b'] * d.Sall[t] + shift + fwd
    pl0 = p['c'] + p['d'] * d.LT[i]
    pl = p['c'] + p['d'] * d.LT[t]
    z0 = (d.Y[i] - line0) / p['sd']
    zp0 = d.Y[i] - pl0
    cy0 = cy = 0.0
    if p['P'] is not None:
        n_halv = sum(1 for hv in HALVINGS if d.D[i] < hv <= d.Dall[t])
        cy0 = w_cyc * prof_at(p['P'], d.PH[i])
        cy = w_cyc * damp ** max(0.0, n_halv + d.PH[t] - d.PH[i]) * prof_at(p['P'], d.PH[t])
    leg_s = line + (z0 - cy0) * dec * p['sd'] + cy * p['sd']
    leg_p = pl + (zp0 - cy0 * p['sd']) * dec + cy * p['sd']
    return dict(v2=(1 - w_pl) * leg_s + w_pl * leg_p,
                supply_line=line, power_line=pl,
                supply_revert=line + z0 * dec * p['sd'], power_revert=pl + zp0 * dec,
                no_change=d.Y[i])


def default_paths():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, '..', 'data', 'btc.csv'), os.path.join(here, '..', 'data', 'cpiai.csv')


def cli(description):
    """Common command line: --price, --cpi, --end YYYY-MM-DD."""
    import argparse
    price, cpi = default_paths()
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--price', default=price, help='CSV with columns time, PriceUSD (Coin Metrics format)')
    ap.add_argument('--cpi', default=cpi, help='CSV with columns Date, Index (US CPI, monthly)')
    ap.add_argument('--end', default=None, help='ignore data after this date (YYYY-MM-DD)')
    a = ap.parse_args()
    end = dt.date.fromisoformat(a.end) if a.end else None
    return Data(a.price, a.cpi, end=end), a
