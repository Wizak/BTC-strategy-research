"""Reference implementation of the v3 forecast (the same maths as the Pine indicator).

Weekly closes, log10 prices. Every number produced at week i uses weeks <= i only.

Five forecasters
    RW   no change
    S0   trend on smoothed supply, today's deviation fades with a one-year half-life
    Sc   S0 plus the average price path of completed halving cycles
    P0   trend on log10(days since genesis), same fade            (power law)
    Pc   P0 plus the average cycle path
Combination
    weights   inverse mean squared error of each forecaster's own past forecasts, per horizon
    shrinkage slope of realised on predicted change so far, clipped to 0..1, per horizon
Uncertainty
    past forecast errors divided by the volatility of their time, rescaled by today's volatility
"""
import csv
import datetime as dt
import os

import numpy as np

GENESIS = dt.date(2009, 1, 3)
HALVINGS = [GENESIS, dt.date(2012, 11, 28), dt.date(2016, 7, 9), dt.date(2020, 5, 11), dt.date(2024, 4, 20),
            dt.date(2028, 4, 12), dt.date(2032, 4, 9), dt.date(2036, 4, 7), dt.date(2040, 4, 5)]   # 2028+ estimated
SUPPLY = {GENESIS: 0.0, dt.date(2010, 7, 18): 3.4478, HALVINGS[1]: 10.5, HALVINGS[2]: 15.75, HALVINGS[3]: 18.375,
          HALVINGS[4]: 19.6875, HALVINGS[5]: 20.34375, HALVINGS[6]: 20.671875, HALVINGS[7]: 20.8359375,
          HALVINGS[8]: 20.91796875}
KNOTS = np.array([1, 2, 4, 6, 8, 10, 13, 16, 20, 26, 32, 39, 46, 52, 60, 69, 78, 91, 104])   # weeks ahead
SHOWN = [4, 13, 26, 52, 104]
NAMES = ['RW', 'S0', 'Sc', 'P0', 'Pc']
HMAX, BINS = 104, 104
HALF_LIFE = 52        # weeks
MIN_WEIGHT = 26       # scored forecasts needed before weights are learned
MIN_SHRINK = 52       # ... before shrinkage is learned
MIN_BAND = 40         # ... before a band is shown
VOL_WIN = 104
FIRST_ORIGIN = dt.date(2012, 1, 1)
FIRST_SCORED = dt.date(2014, 1, 1)
K = len(KNOTS)
GRID = (np.arange(BINS) + 0.5) / BINS


def days(d):
    return (d - GENESIS).days


_hd = np.array([days(d) for d in HALVINGS], float)
_sd = np.array([days(d) for d in SUPPLY], float)
_sv = np.array(list(SUPPLY.values()))


def phase(x):
    """Halvings passed plus the elapsed share of the current halving cycle."""
    return np.interp(x, _hd, np.arange(len(_hd)))


def supply(x):
    """Circulating supply, M BTC, smoothed with a centred triangular kernel of +-730 days."""
    u = np.linspace(-1, 1, 17)
    w = 1 - np.abs(u) + 1e-4
    return sum(w[k] * np.interp(x + 730 * u[k], _sd, _sv) for k in range(17)) / w.sum()


def default_csv():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'btc.csv')


def load_weekly(path=None, end=None):
    """Sunday closes (UTC) from a daily CSV with columns time, PriceUSD. Incomplete last week is dropped."""
    rows = [(dt.date.fromisoformat(r['time'][:10]), float(r['PriceUSD'])) for r in csv.DictReader(open(path or default_csv()))]
    rows = [r for r in rows if r[0].weekday() == 6 and (end is None or r[0] <= end)]
    d = [r[0] for r in rows]
    assert all((b - a).days == 7 for a, b in zip(d, d[1:])), 'weekly series has gaps'
    return d, np.log10([r[1] for r in rows])


class Model:
    def __init__(self, dates, y, half_life=HALF_LIFE, use=range(5), phase_fn=phase):
        self.dates, self.y, self.n = dates, np.asarray(y, float), len(y)
        self.hl, self.use = half_life, list(use)
        x = days(dates[0]) + 7.0 * np.arange(self.n + HMAX)
        self.S, self.L, self.PH = supply(x), np.log10(x), phase_fn(x)
        self.start = next(i for i, d in enumerate(dates) if d >= FIRST_ORIGIN)
        self.first = next(i for i, d in enumerate(dates) if d >= FIRST_SCORED)
        self._cycles()
        self._run()

    def _cycles(self):
        self.cyc = []
        ph = self.PH[:self.n]
        for k in range(int(np.ceil(ph[0])), int(ph[-1])):
            ix = np.where((ph >= k) & (ph < k + 1))[0]
            f = ph[ix] - k
            self.cyc.append((ix[-1] + 1, {'y': np.interp(GRID, f, self.y[ix]), 'S': np.interp(GRID, f, self.S[ix]),
                                          'L': np.interp(GRID, f, self.L[ix])}))

    @staticmethod
    def _at(p, ph):
        f = ph - np.floor(ph)
        return np.interp(f, np.r_[GRID[-1] - 1, GRID, 1 + GRID[0]], np.r_[p[-1], p, p[0]])

    def experts(self, i, h):
        """Forecasts of the five forecasters made at week i for horizons h (weeks)."""
        y, out = self.y, [np.full(len(h), self.y[i])]
        dec = 0.5 ** (h / self.hl)
        done = [c for c in self.cyc if c[0] <= i]
        fits = []
        for n, X in (('S', self.S), ('L', self.L)):
            x = X[:i + 1]
            b = ((x - x.mean()) * (y[:i + 1] - y[:i + 1].mean())).sum() / ((x - x.mean()) ** 2).sum()
            a = y[:i + 1].mean() - b * x.mean()
            dev, tr = y[i] - a - b * X[i], a + b * X[i + h]
            out.append(tr + dev * dec)
            if done:
                p = np.mean([c[1]['y'] - a - b * c[1][n] for c in done], axis=0)
                out.append(tr + (dev - self._at(p, self.PH[i])) * dec + self._at(p, self.PH[i + h]))
            else:
                out.append(out[-1])
            fits.append((a, b))
        return np.array(out), fits

    def _run(self):
        n, y, st = self.n, self.y, self.start
        self.E = np.full((5, K, n), np.nan)
        self.trend = np.full(n, np.nan)
        for i in range(st, n):
            self.E[:, :, i], f = self.experts(i, KNOTS)
            self.trend[i] = 0.5 * (f[0][0] + f[0][1] * self.S[i] + f[1][0] + f[1][1] * self.L[i])
        r = np.diff(y)
        self.vol = np.array([r[max(0, i - VOL_WIN):i].std() if i >= 52 else np.nan for i in range(n)])
        self.W = np.full((len(self.use), K, n), np.nan)
        self.lam = np.ones((K, n))
        self.F = np.full((K, n), np.nan)
        E = self.E[self.use]
        for k, h in enumerate(KNOTS):
            m = n - h - st                                       # forecasts already scored at the last week
            act = y[st + h:]
            sse = np.cumsum((E[:, k, st:n - h] - act) ** 2, axis=1)
            raw = np.full(n, np.nan)
            for i in range(st, n):
                c = i - h - st + 1
                w = np.ones(len(self.use)) if c < MIN_WEIGHT else c / sse[:, c - 1]
                self.W[:, k, i] = w / w.sum()
                raw[i] = self.W[:, k, i] @ E[:, k, i]
            p = raw[st:n - h] - y[st:n - h]
            xy, xx = np.cumsum(p * (act - y[st:n - h])), np.cumsum(p * p)
            for i in range(st, n):
                c = i - h - st + 1
                if c >= MIN_SHRINK:
                    self.lam[k, i] = min(1.0, max(0.0, xy[c - 1] / xx[c - 1]))
                self.F[k, i] = y[i] + self.lam[k, i] * (raw[i] - y[i])

    # ---- distribution -------------------------------------------------------------------------
    def path(self, i):
        """Forecast for weeks 1..104 after week i (linear between knots)."""
        return np.interp(np.arange(1, HMAX + 1), np.r_[0, KNOTS], np.r_[self.y[i], self.F[:, i]])

    def errors(self, h, upto=None):
        """Errors of horizon h known at week `upto`, in units of weekly volatility at the origin."""
        k = list(KNOTS).index(h)
        last = (self.n - 1 if upto is None else upto) - h
        j = np.arange(self.start, last + 1)
        return (self.y[j + h] - self.F[k, j]) / self.vol[j]

    def quantiles(self, i, h, q):
        """Price quantiles (log10) for h weeks after week i, from errors known at week i."""
        e = self.errors(h, i)
        return self.F[list(KNOTS).index(h), i] + np.quantile(e, q) * self.vol[i] if len(e) >= MIN_BAND else np.full(len(q), np.nan)

    def extremes(self):
        """Lowest / highest scaled error inside every knot interval, for every origin."""
        if not hasattr(self, '_ext'):
            lo, hi = np.full((self.n, K), np.nan), np.full((self.n, K), np.nan)
            edge = np.r_[0, KNOTS]
            for j in range(self.start, self.n - 1):
                m = min(HMAX, self.n - 1 - j)
                e = (self.y[j + 1:j + 1 + m] - self.path(j)[:m]) / self.vol[j]
                for k in range(K):
                    if edge[k + 1] <= m:
                        s = e[edge[k]:edge[k + 1]]
                        lo[j, k], hi[j, k] = s.min(), s.max()
            self._ext = lo, hi
        return self._ext

    def chance(self, i, h, level, below=True):
        """Chance that some weekly close within h weeks of week i is below (above) `level` (log10)."""
        k = list(KNOTS).index(h) + 1
        ext = self.extremes()[0 if below else 1][self.start:i - h + 1, :k]
        f = np.r_[self.y[i], self.F[:k, i]]
        sim = 0.5 * (f[1:] + f[:-1]) + ext * self.vol[i]
        return float(np.mean((sim <= level).any(1) if below else (sim >= level).any(1)))

    def chance_up(self, i, h):
        """Chance that the close h weeks after week i is higher than at week i."""
        return float(np.mean(self.F[list(KNOTS).index(h), i] + self.errors(h, i) * self.vol[i] > self.y[i]))

    def targets(self, i, h, q):
        """Levels (log10) that the lowest / highest weekly close within h weeks reaches with chance q."""
        k = list(KNOTS).index(h) + 1
        f = np.r_[self.y[i], self.F[:k, i]]
        mid, past = 0.5 * (f[1:] + f[:-1]), slice(self.start, i - h + 1)
        lo, hi = self.extremes()
        mn, mx = (mid + lo[past, :k] * self.vol[i]).min(1), (mid + hi[past, :k] * self.vol[i]).max(1)
        return np.quantile(mn, q), np.quantile(mx, 1 - np.asarray(q))

    def cheapness(self):
        """Deviation from the trend known at each week, in sigma of its own past."""
        z, dev = np.full(self.n, np.nan), self.y - self.trend
        for i in range(self.start + 52, self.n):
            z[i] = dev[i] / dev[self.start:i + 1].std()
        return z


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


LENGTHS = (4, 7, 10, 15, 20, 30, 50)


def averages(y):
    """Price above each average, the average of the length with the best Sharpe ratio so far, and that length, at every week."""
    P, n = 10 ** np.asarray(y), len(y)
    c = np.r_[0, np.cumsum(P)]
    M = np.array([np.r_[np.full(k - 1, np.inf), (c[k:] - c[:-k]) / k] for k in LENGTHS])
    up = (P > M).astype(float)
    g = up[:, :-1] * (P[1:] / P[:-1] - 1) - .001 * np.abs(np.diff(np.c_[np.zeros(len(LENGTHS)), up[:, :-1]], axis=1))
    a, b, pick = np.cumsum(g, 1), np.cumsum(g * g, 1), np.full(n, 2)
    for i in range(60, n):                                   # g[:, i - 1] is the result of week i, known at its close
        u = a[:, i - 1] / i
        pick[i] = np.argmax(u / np.sqrt(np.maximum(b[:, i - 1] / i - u * u, 1e-12)))
    j = np.arange(n)
    return up.astype(bool), M[pick, j], np.array(LENGTHS)[pick]


def signal(m, h=26, limit=1.0):
    """BUY: price above its own best average, the h-week forecast points up, price below +1 sigma of the trend.
    SHORT (optional in the indicator): below that average and the forecast points down."""
    P, (_, ma, _) = 10 ** m.y, averages(m.y)
    f = np.nan_to_num(m.F[list(KNOTS).index(h)] - m.y)
    return (P > ma) & (f > 0) & (m.cheapness() < limit), (P <= ma) & (f < 0)


BAND = 0.5                                                   # of the weekly volatility: how far a daily close must pass the average


def daily_signal(m, dates, close, h=26, band_in=BAND, band_out=BAND, short=False):
    """The signal checked at every daily close: 1 BUY, 0 cash, -1 SHORT (only if asked for).

    Inside a week everything except the price is known from the last weekly close: the average, the forecast, the trend, the volatility.
    The weekly close itself is judged by `signal`, without the band; an open position is not closed because the forecast
    moved by less than the band.
    """
    P, (_, average, L) = 10 ** m.y, averages(m.y)
    c = np.r_[0, np.cumsum(P)]
    i = np.arange(m.n)
    level = np.log10((c[i + 1] - c[np.maximum(0, i + 2 - L)]) / (L - 1))   # the close that equals next week's average
    f = np.nan_to_num(m.F[list(KNOTS).index(h)] - m.y)
    dev, top = m.y - m.trend, np.full(m.n, np.nan)
    for k in i[m.start + 52:]:
        top[k] = m.trend[k] + np.nanstd(dev[:k + 1])
    buy, sell = signal(m, h)
    week = np.searchsorted([x.toordinal() for x in m.dates], [x.toordinal() for x in dates], side='right') - 1
    x, out, p = np.log10(close), np.zeros(len(close)), 0
    for t, k in enumerate(week):
        if k < m.first:
            continue
        if m.dates[k] == dates[t]:
            up, slack = P[k] > average[k], band_out * m.vol[k]
            p = 1 if buy[k] or (p == 1 and up and f[k] > -slack and x[t] < top[k]) else \
                -1 if short and (sell[k] or (p == -1 and not up and f[k] < slack)) else 0
        else:
            hi, lo = level[k] + band_in * m.vol[k], level[k] - band_out * m.vol[k]
            if x[t] < top[k] and (x[t] >= lo if p == 1 else x[t] > hi and f[k] > 0):
                p = 1
            else:
                p = -1 if short and (x[t] <= hi if p == -1 else x[t] < lo and f[k] < 0) else 0
        out[t] = p
    return out


WINDOWS = (10, 20, 30, 40, 50, 60)                           # days
SCALES = {'1D': (5, 8, 11, 14, 17, 20), '1W': WINDOWS, '1M': (180, 252, 324, 396, 468, 540)}      # channels of the signal per chart


def channel(c, n, on, off):
    """1 from a close at the highest of n bars while `on`, until a close below the stop or `off`.

    The stop is the middle of the n-bar channel of closes and never moves down."""
    out, p, s = np.zeros(len(c)), 0, 0.
    for i in range(n, len(c)):
        if p == 0 and not on[i]:
            continue
        w = c[i - n + 1:i + 1]
        high = w.max()
        mid = (high + w.min()) / 2
        if p == 0:
            if c[i] >= high:
                p, s = 1, min(mid, c[i] * .999)
        elif c[i] < s or off[i]:
            p = 0
        else:
            s = max(s, mid)
        out[i] = p
    return out


def breakout_signal(m, close, times, h=26, windows=WINDOWS, limit=1.0, slack=BAND, bars=6, gate=True):
    """The signal of v3.4 at every 4-hour close: (BUY, strong, SHORT).

    BUY while at least half of the six channels are long. A channel opens only when the h-week forecast of the last weekly close
    points up and the price is below `limit` sigma of the trend, and closes at its stop, above the limit, or when the forecast has
    turned down by more than `slack` of the weekly volatility. Strong: volatility of 30 days at least 14 % below that of 180 days.
    SHORT: the mirror image on the three fastest channels. They open at the lowest close while the market is bearish (price below
    its 200-day average, or a forecast that points down) and not very cheap, and close at their stop or below -`limit` sigma.
    """
    c = np.asarray(close, float)
    end = np.array([np.datetime64(d) for d in m.dates]) + np.timedelta64(1, 'D')
    k = np.searchsorted(end, np.asarray(times, 'datetime64[m]'), side='right') - 1
    dev, sd = m.y - m.trend, np.full(m.n, np.nan)
    for i in range(m.start + 52, m.n):
        sd[i] = np.nanstd(dev[:i + 1])
    f = np.nan_to_num(m.F[list(KNOTS).index(h)] - m.y) if gate else np.ones(m.n)
    at = lambda x: np.where(k >= 0, np.nan_to_num(x)[np.maximum(k, 0)], 0.)
    f, vol, sd = at(f), at(m.vol), at(sd)
    z = np.where(sd > 0, (np.log10(c) - at(m.trend)) / np.where(sd > 0, sd, 1), 0.)
    buy = np.mean([channel(c, n * bars, (f > 0) & (z < limit), (z >= limit) | (f <= -slack * vol)) for n in windows], 0) >= .5
    total = np.cumsum(np.r_[0, c])
    mean = np.r_[np.full(200 * bars - 1, np.nan), (total[200 * bars:] - total[:-200 * bars]) / (200 * bars)][:len(c)]
    bear = (f < 0) | (c < mean)
    down = np.mean([channel(1 / c, n * bars, bear & (z > -limit), z <= -limit) for n in windows[:3]], 0) >= .5
    r = np.diff(np.log(c), prepend=np.nan)
    sq, one = np.cumsum(np.nan_to_num(r) ** 2), np.cumsum(np.nan_to_num(r))

    def sigma(n):
        o = np.full(len(c), np.nan)
        o[n:] = np.sqrt((sq[n:] - sq[:-n] - (one[n:] - one[:-n]) ** 2 / n) / (n - 1))
        return o
    with np.errstate(all='ignore'):
        strong = np.log(sigma(30 * bars) / sigma(180 * bars)) < -.15
    return buy, strong, down & ~buy


def swings(x, th):
    """Swing points of log closes, each known from the close that reverses by th: (+1 high or -1 low, bar, value, bar that confirms it)."""
    P, hi, lo, d = [], 0, 0, 0
    for i in range(1, len(x)):
        if d >= 0 and x[i] > x[hi]:
            hi = i
        if d <= 0 and x[i] < x[lo]:
            lo = i
        if d >= 0 and x[hi] - x[i] >= th:
            P.append((1, hi, x[hi], i))
            d, lo = -1, i
        elif d <= 0 and x[i] - x[lo] >= th:
            P.append((-1, lo, x[lo], i))
            d, hi = 1, i
    return P


# the wave that runs after a swing point, by code, and the patterns
RUNS = {0: '-', 2: '3', 3: '4', 4: '5', 5: 'A', 6: 'B', 7: 'C', 8: 'X', 9: 'Y', 10: 'X', 11: 'Z', 12: 'D', 13: 'E', 14: 'thrust'}
KINDS = ('-', 'impulse', 'diagonal', 'correction', 'zigzag', 'flat', 'expanded flat', 'running flat', 'triangle', 'double three', 'triple three', 'expanding triangle')


def motive(w):
    """Pattern of waves 1 to n = len(w) - 1 that go up: 1 impulse, 2 diagonal (wave 4 enters wave 1; shrinking or growing waves), 0 none."""
    n, d = len(w) - 1, np.abs(np.diff(w))
    if w[2] <= w[0] or (n > 2 and w[3] <= w[1]) or (n > 3 and w[4] <= w[2]) or (n > 4 and w[5] <= w[3]):
        return 0
    if n < 4 or w[4] > w[1]:
        return int(n < 5 or d[2] >= min(d[0], d[4]))
    shrink = d[2] < d[0] and d[3] < d[1] and (n < 5 or d[4] < d[2])
    grow = d[2] > d[0] and d[3] > d[1] and (n < 5 or d[4] > d[2])
    return 2 if shrink or grow else 0


def corrective(c):
    """The correction after an upward motive wave that ended at c[0]: (code of the running wave, pattern, strength). Strength 2: kept even
    if the last swings also count as five waves; 1: gives way to five; 0: gives way to any motive count. (0, 0, 0): it is over or broken."""
    n, a, no = len(c) - 1, c[0] - c[1], (0, 0, 0)
    if n == 1:
        return 6, 3, 2
    b = (c[2] - c[1]) / a                                            # how much of A wave B takes back
    if n == 2:
        return no if b > 1.382 else (7, 4 if b < .9 else 5 if b <= 1.05 else 6, 2)
    if c[3] >= c[1]:                                                 # C stays inside A: a triangle, or a running flat
        if n == 3:
            return 12, 7 if b > 1.05 else 8, 2
        if n == 4:
            return (13, 8, 2) if c[4] < c[2] and (c[4] <= c[0] or b > 1.05) else no
        return (14, 8, 2) if n == 5 and c[4] < c[2] and c[5] > c[3] else no
    if n == 3:
        return 8, 4 if b < .9 else 5 if b <= 1.05 else 6, 1
    if c[4] > c[0]:                                                  # a new extreme ends it, except in the rare expanding triangle
        return ((13, 11, 0) if n == 4 else (14, 11, 0) if n == 5 and c[5] < c[3] else no) if b > 1 and c[4] > c[2] else no
    if n == 4:
        return 9, 9, 1
    if c[5] >= c[3]:
        return no
    if n == 5:
        return 10, 9, 1
    return (11, 10, 1) if n == 6 and c[6] <= c[0] else no


def count_waves(P):
    """Elliott count at every swing point: (code, s, kind, m). Codes 2..5: waves 1 to n of a motive wave in direction s are complete;
    6..14: that wave of the correction runs (see RUNS), which began at swing point m. 0: no valid count. The longest count wins."""
    v, o = np.array([p[2] for p in P]), []
    for k in range(len(P)):
        best = (0, 0, 0, 0)
        for n in (5, 4, 3, 2):
            s = P[k][0] if n % 2 else -P[k][0]
            kind = motive(s * v[k - n:k + 1]) if k >= n else 0
            if kind:
                best = (n, s, kind, k)
                break
        if k and 5 <= o[-1][0] <= 13:
            s, m = o[-1][1], o[-1][3]
            code, kind, hold = corrective(s * v[m:k + 1])
            if code and (hold == 2 or (hold == 1 and best[0] != 5) or not best[0]):
                best = (code, s, kind, m)
        o.append(best)
    return o


def wave_plan(v, k, n, s, kind, m):
    """Target, level that cancels the count, and direction of the wave that runs. Usual Fibonacci lengths, in log price."""
    x, d = v[k], s if n in (2, 4, 6, 8, 10, 12, 14) else -s
    if n == 2:                                                       # wave 3 is 1.618 of wave 1
        return x + 1.618 * (v[k - 1] - v[k - 2]), v[k - 2], d
    if n == 3:                                                       # wave 4 takes back 0.382 of wave 3
        return x - .382 * (x - v[k - 1]), x, d
    if n == 4 and kind == 1:                                         # wave 5 equals wave 1
        return x + v[k - 3] - v[k - 4], v[k - 3], d
    if n == 4:                                                       # in a diagonal it is 0.786 or 1.272 of wave 3
        w = v[k - 1] - v[k - 2]
        return x + (.786 if abs(w) < abs(v[k - 3] - v[k - 4]) else 1.272) * w, v[k - 2], d
    if n == 5:                                                       # the correction takes back 0.382 of the five waves
        return x - .382 * (x - v[k - 5]), x, d
    c = v[m:k + 1]
    if n in (6, 8):                                                  # B and X take back half
        return x + .5 * (c[0] - x), x, d
    if n == 7:                                                       # C equals A, 1.618 of it in an expanded flat
        return x - (1.618 if kind == 6 else 1) * (c[0] - c[1]), c[0] if kind == 4 else x, d
    if n == 9:                                                       # Y equals W
        return x - (c[0] - c[3]), c[0], d
    if n == 10:
        return x + .5 * (c[4] - x), x, d
    if n == 11:                                                      # Z equals Y
        return x - (c[4] - c[5]), c[0], d
    if n == 12:                                                      # waves of a triangle are 0.786 of the one before
        return x + .786 * (c[2] - x), c[1], d
    if n == 13:
        return x - (1.272 if kind == 11 else .786) * (x - c[3]), x, d
    return x + c[0] - c[1], x if kind == 11 else c[3], d             # out of a triangle by the length of its wave A
