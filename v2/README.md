# v2: supply regression, anchored forecast, walk-forward validation

> **Superseded by [v3](../v3).** Two corrections to this page, explained in [`v3/README.md`](../v3/README.md), section 4:
> the errors quoted for forecasts since 2020 are flattered by parameter tuning, and the last data row (2026-12-08, 46,348)
> is an intraday price; that day closed near 47,298. The text and results below are left as published.

v2 replaces the v1 power-law trend with a regression of price on **circulating supply**, turns the
trend into a **forecast that starts from the current price**, and validates everything
**walk-forward** (each forecast uses only data that existed on the day it was made).

Constants in this folder were fitted on daily closes from 2010-07-18 to **2026-12-08**.

| Path | What it is |
|---|---|
| [`pine/btc_supply_regression_v2.pine`](./pine/btc_supply_regression_v2.pine) | TradingView indicator (Pine v5): trend, sigma levels, forecast, scenario candles |
| [`research/btcmodel.py`](./research/btcmodel.py) | Python reference implementation of the same model |
| [`research/0*.py`](./research) | Reproducible experiments, one script per question |
| [`results/`](./results) | Output of every script on the 2026-12-08 data |
| [`data/`](./data) | Download target; only the 2026 price tail is committed |

## 1. The model

All prices are log10 of the daily USD close.

**Trend.** Price is regressed on smoothed circulating supply `S(t)` in millions of BTC, in constant
dollars:

```
log10(real price) = a + b * S(t)              a = -1.72225   b = 0.32778   sigma = 0.3162
nominal price     = real price * CPI(t)/CPI(Oct 2026) * scarcity(t)
```

- `S(t)` is piecewise linear between halvings and smoothed with a centred triangular kernel of
  ±730 days. The kernel removes the kinks at halvings without adding lag.
- Fitting in real dollars makes the line slightly better out of sample than the nominal fit
  (`results/03_trend_variants.txt`).
- Supply saturates, so a line in `S` alone goes flat around 2030. Two forward terms keep it
  rising, and both are **assumptions, not estimates**: USD inflation (2.7 %/yr) and coins leaving
  the float for good (1.5 %/yr, counted from October 2026). An unconstrained growth term fitted
  from history is unstable and extrapolates badly (RMSE 1.67 at 4 years against 0.38 without it).

**Sigma levels.** Bands are `trend * 10^(k * sigma)`. The three completed cycle lows sat at
-1.04, -1.12 and -1.02 sigma; cycle highs are falling: +3.26, +2.11, +1.42, +0.96.

**Forecast.** The mean path from an anchor (date, price) is

```
forecast(t) = 0.7 * [ trend(t) + (z0 - cy0) * sigma * decay ]
            + 0.3 * [ powerlaw(t) + (zp0 - cy0 * sigma) * decay ]
            + cy(t) * sigma

decay    = 0.5 ^ (days / 290)
cy(t)    = 0.5 * 0.7^(cycles elapsed) * profile(phase(t))
powerlaw = -16.30121 + 5.62616 * log10(days since 2009-01-03)
```

`z0` and `zp0` are the anchor's deviations from the trend and from the power law, `profile` is the
mean deviation by phase of the halving-to-halving cycle over the 2012-16, 2016-20 and 2020-24
cycles, and `cy0` is the cycle term at the anchor. The anchored deviation dies out with a 290-day
half-life; the cycle shape persists with an amplitude that shrinks by 0.7 per cycle.

**Probability fan.** The 50 % and 90 % bands are empirical quantiles of the model's own
walk-forward errors (forecasts made from 2018), not a Gaussian assumption.

**Scenario candles.** The indicator draws one simulated path around the mean as weekly or monthly
candles: 6-hour steps, date-hashed noise (no repainting), volatility clustering, momentum, rare
jumps, higher volatility after drops, volatility decaying about 6 % per year. They illustrate what
a path with realistic texture looks like. They are **one random draw, not a prediction**; the
information is in the mean path and the fan.

## 2. How good is it

RMSE in log10 units, walk-forward, origins every 14 days from 2014 (`results/02_walkforward.txt`).
0.30 is a factor of 2.

| Horizon, days | 30 | 90 | 180 | 365 | 730 | 1460 |
|---|---|---|---|---|---|---|
| no change | 0.092 | 0.169 | 0.264 | 0.421 | 0.629 | 0.966 |
| power-law line (v1 trend) | 0.284 | 0.298 | 0.320 | 0.356 | 0.347 | 0.339 |
| power law + reversion | 0.094 | 0.171 | 0.253 | 0.353 | 0.356 | 0.335 |
| v1-style harmonics, anchored | 0.094 | 0.171 | 0.251 | 0.345 | **0.311** | 0.330 |
| **v2** | 0.104 | 0.179 | **0.241** | **0.325** | 0.362 | **0.306** |

Origins from 2020 only:

| Horizon, days | 30 | 90 | 180 | 365 | 730 | 1460 |
|---|---|---|---|---|---|---|
| no change | 0.083 | 0.152 | 0.230 | 0.366 | 0.408 | 0.568 |
| v1-style harmonics, anchored | 0.083 | 0.147 | 0.210 | 0.268 | 0.228 | 0.257 |
| **v2** | 0.087 | 0.145 | **0.184** | **0.171** | **0.123** | **0.177** |

Reading:

- **Under about 3 months nothing beats "no change".** v2 is slightly worse than it at 30 days.
- From 6 months the model has real skill. Over the whole sample a one-year forecast is off by a
  factor of about 2.1 (RMSE 0.325); since 2020 by about 1.5 (0.171).
- Both the power-law leg and the cycle profile earn their place: removing either makes the
  one-year error worse (0.337 and 0.366).
- v2 is not best everywhere. Over all origins the anchored harmonic model wins at two years; it
  loses clearly after 2020. Average bias of v2 is +0.05 to +0.07 (forecasts run a little high).
- Fan calibration, bands built only from errors known at each origin: the 90 % band covered
  89 / 87 / 78 / 83 / 93 % at 30 / 90 / 180 / 365 / 730 days. The 180-day band is too narrow.

**True holdout** (`results/06_ageing_holdout.txt`). Constants and anchor of 2026-05-22 (close
75,568), target 2026-12-08, actual close 46,348:

| Model | Forecast | Off by |
|---|---|---|
| **v2** | 59,221 | x1.28 |
| no change | 75,568 | x1.63 |
| supply line + reversion | 80,031 | x1.73 |
| power law + reversion | 111,218 | x2.40 |
| power-law line | 156,786 | x3.38 |

**Ageing of constants.** Parameters fitted one year earlier lose almost nothing (one-year RMSE
0.175 against 0.173 fresh); two years 0.191; four years 0.296. Refit once a year. The anchor
(start date and price) is what goes stale fast: re-anchor whenever price has moved.

## 3. What was tried and did not help

`results/04_alternatives.txt`, `results/03_trend_variants.txt`, `results/05_structure_tests.txt`.

| Idea | Result |
|---|---|
| Ridge regression on deviations, momentum, volatility, drawdown, time since ATH, phase | Worse than v2 from 180 days (0.440 at one year) |
| kNN on similar past states | Worse (0.429 at one year) |
| Realized price x mean MVRV as the anchor | Much worse at long horizons (0.641 at one year) |
| Metcalfe-style fit on active addresses | Worse (0.523 at one year) |
| Averages and medians of v2 with the above | No gain over v2 |
| Free growth term in the trend | Unstable, RMSE 1.67 at four years |
| Round price levels as support/resistance | Pivots are no closer to round prices than to shifted levels (18-20 % against 20-21 %) |
| Fibonacci multiples of sigma as levels | 36-50 % of pivots within 0.06 sigma against 29 % for random levels; p = 0.17, 0.06, 0.04 on 86, 42 and 18 pivots. Suggestive, small sample, three thresholds tested. Kept as the default level set because the levels cost nothing; not evidence of a law |
| Elliott-style C/A leg ratios | A second down leg >= 1.21 x the first occurs in 30-40 % of cases; no usable rule |

Used in the candle simulation because the data supports them: larger moves after down days
(ratio 1.08, 1.20 after large ones), fat tails (kurtosis 15), down legs faster than up legs,
daily volatility falling about 5 % per year.

## 4. Errata for v1

Found while testing v1 against the same data.

1. **The cycle forecast missed.** The M13 table gave a median of about 94k and a 5-95 % range of
   54k-172k for the end of 2026. The close on 2026-12-08 was 46.3k, below the 5 % bound.
2. **The spectral peaks are bin artefacts.** With N = 5760 daily points, the reported periods
   1440, 720, 960 and 2880 days are exactly N/4, N/8, N/6 and N/2. They are DFT bin centres, not
   evidence of a 1440-day cycle.
3. **Doubling time.** With exponent 5.68 at day 6321 the power law doubles in about 820 days
   (2.25 years), not 4 years. The four-year growth factor is about x3.3.
4. **Validation was in-sample.** R² of a trend fitted on the full history says little about
   forecasting. The walk-forward numbers in section 2 are the comparable ones.
5. **The strategy is very aggressive right now by construction.** On 2026-12-08 the price is
   -1.76 sigma from the v1 power law (fair value about 158k), where the v1 multiplier formula
   gives about 2.9x the base amount. v2's supply trend puts the same price at -0.65 sigma.

The harmonic idea itself is sound as a long-horizon component (section 2), which is why v2 keeps a
cycle term, built from the observed cycle profile instead of fitted sinusoids.

## 5. Using the indicator

1. TradingView, chart `INDEX:BTCUSD` (or any BTC/USD symbol with long history), timeframe 1W or 1M.
2. Pine Editor, paste `pine/btc_supply_regression_v2.pine`, *Add to chart*.
3. Settings:
   - **Model**: constants, forward inflation, coins leaving the float, smoothing.
   - **Levels**: eight slots of sigma multiples (default 0.236 ... 2.618), each can be turned off.
   - **Forecast**: start point (date and price), end date, scenario A / B / weighted, fan, candles.

Notes:

- An untouched start slider means "current week or month"; an untouched end means "next
  halving". The start is never placed in the past.
- The start **price** is an input. Pine cannot read the latest close on historical bars, so
  update it when the table shows "Start price is stale".
- Scenario B (one more leg down to a chosen bottom, then the same reversion) and its 45 %
  weight are judgement inputs, not fitted.
- Candles are drawn only on 1W and 1M, at most 490 weekly or 185 monthly bars ahead (TradingView
  limits). Candle spacing cannot match native candles exactly: Pine has no future candle plot.
- The script uses all 64 plot slots, so alerts were removed.
- The English labels in this file were translated from the working copy and have not been
  recompiled in TradingView after translation; only strings and comments changed.

## 6. Reproducing and refitting

Python 3.9+ and numpy.

```bash
cd v2/research
python fetch_data.py            # Coin Metrics daily data + US CPI into ../data
python 01_refit.py              # constants for the Pine inputs and arrays
python 02_walkforward.py        # backtest tables, fan quantiles, calibration
python 03_trend_variants.py     # nominal / real / growth-term trend lines
python 04_alternatives.py --price ../data/btc_coinmetrics.csv   # needs on-chain columns
python 05_structure_tests.py    # Fibonacci, round numbers, asymmetry, wave ratios
python 06_ageing_holdout.py     # stale constants, holdout
```

Every script accepts `--end YYYY-MM-DD` to cut the data and `--price` / `--cpi` to point at other
files. To refit: run `01_refit.py`, copy `a`, `b`, `sigma` into the *Model* inputs, the power-law
pair into `plLine`, `PROF` into the profile array, and the quantiles printed by
`02_walkforward.py` into `Q05 ... Q95` (the script uses a running maximum of their absolute values
over horizons so the fan never narrows).

Data: [Coin Metrics community data](https://github.com/coinmetrics/data) (price and on-chain) and
[US CPI](https://github.com/datasets/cpi-us). When this was written the Coin Metrics file ended on
2026-05-23, so `data/btc_tail_2026.csv` carries the daily closes of the TradingView BTC index up
to 2026-12-08; the two sources agree within 0.15 % where they overlap.

## 7. Limits

- Three completed cycles is a tiny sample. The cycle profile and the falling cycle highs are
  patterns, not laws; the current cycle peaked lower (+0.96 sigma) than the profile implied.
- The long-run slope after 2030 rests on two assumed rates. Change them and the 2040 level
  changes by multiples.
- Errors are large: a factor of 2 at one year over the full sample. The fan is the honest output.
- The model has no macro, liquidity or regulatory inputs.

Research and tooling only; nothing here is financial advice.
