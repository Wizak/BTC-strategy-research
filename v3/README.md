# v3: a self-fitting forecast and trade signal with their backtest on the chart

v3 replaces hand-set numbers with quantities that the indicator estimates itself, week by week, from the weeks before.
There are no random candles, no manual scenario and no start price to type in.

| Path | What it is |
|---|---|
| [`pine/btc_forecast_v3.pine`](./pine/btc_forecast_v3.pine) | TradingView indicator (Pine v6, 1W chart) |
| [`research/model.py`](./research/model.py) | Python reference, same maths; the two agree within 0.02 % (rounding of the built-in early prices) |
| [`research/0*.py`](./research) | Backtest, robustness, audit of v2, forecast log |
| [`results/`](./results) | Output of every script, data to 2026-12-27 |
| [`results/forecast_log.csv`](./results/forecast_log.csv) | Forecasts written down before the outcome exists |

![v3.3 on 1 January 2027](./preview.png)

*Version 3.3: the BUY and SELL signal with the result of every past trade, the forecast cloud, and how far the price can go within 12
months. Drawn from the indicator's own output outside TradingView.*

![v3 rewound to November 2025](./preview_rewind.png)

*Version 3.0 rewound to the week that closed on 2 November 2025, drawn from its own output outside TradingView. Everything in blue uses data up to that date.*

## 1. Method

Weekly closes, log10 prices. At every week:

1. Two trends are fitted by least squares on all weeks so far: price on smoothed circulating supply, and price on log
   time (power law).
2. Five forecasters are formed: no change; each trend with today's deviation fading at a one-year half-life; each
   trend plus the average price path of completed halving cycles.
3. They are averaged with weights proportional to 1 / MSE of each forecaster's own past forecasts at that horizon.
4. The predicted change is multiplied by the slope of realised on predicted change so far, clipped to 0..1. Where past
   forecasts carried no information, the forecast collapses to "no change".
5. Bands are quantiles of the model's own past errors, divided by the volatility of their time and rescaled by the
   volatility of the last 104 weeks. Chances of reaching a level come from the same errors along the whole path.

Built-in facts: halving dates (2028 and later at 144 blocks a day), the supply schedule, and weekly closes from July 2010 to
December 2011, so that every symbol gives the same result. Fixed design choices: the
five forecasters, the one-year half-life and the 104-week volatility window. Section 3 shows how little the first two matter.

## 2. Accuracy

Forecasts made every week since 2014, each with data up to that week (`results/01_backtest.txt`).

| Weeks ahead | 4 | 13 | 26 | 52 | 104 |
|---|---|---|---|---|---|
| RMSE, log10 | 0.089 | 0.172 | 0.233 | 0.317 | 0.339 |
| no change | 0.088 | 0.174 | 0.265 | 0.421 | 0.628 |
| 4-year drift | 0.092 | 0.190 | 0.302 | 0.496 | 0.724 |
| Typical (RMS) miss against no change | +2 % | -1 % | -12 % | -25 % | -46 % |
| Squared error against no change | +3 % | -2 % | -22 % | -43 % | -71 % |
| 90 % interval of the squared error | -1..+6 | -16..+13 | -45..+10 | -73..-13 | -89..-67 |
| Direction right (price simply rose) | 52 (54) % | 65 (56) % | 77 (61) % | 80 (67) % | 89 (80) % |
| Outcome inside the 80 % band | 75 % | 80 % | 78 % | 82 % | 79 % |
| Non-overlapping tests | 168 | 51 | 25 | 12 | 5 |

- **Up to three months there is no skill.** The table on the chart says so.
- **From one year v3 beats both naive forecasts**, and it beat "no change" in every origin year but 2014. At six months the
  interval still includes zero. Part of the gain is not foresight; see the synthetic markets in section 3.
- An error of 0.317 is a factor of 2.1 at one year over the whole sample; 0.196 (a factor of 1.6) since 2020.

Chances of reaching a level, 6306 past statements: Brier score 0.152, against 0.203 for the past frequency of the same move.

| Said | 1 % | 10 % | 23 % | 40 % | 59 % | 77 % | 89 % |
|---|---|---|---|---|---|---|---|
| Happened | 3 % | 10 % | 23 % | 38 % | 59 % | 90 % | 100 % |

Plain-language numbers of the table (`results/07_signals.txt`), stated from 2016 on and compared with what followed:

- *Chance to rise*: all horizons together, 25 % -> 18 % rose; 43 % -> 42 %; 57 % -> 66 %; 77 % -> 87 %; 90 % -> 95 %.
- *Within 12 months it can go*: levels given a 50 / 25 / 10 % chance were reached in 50 / 24 / 3 % of cases below and 42 / 21 / 10 % above.
- *Cheap or expensive*: below -1 sigma the price was higher a year later in all 75 weeks, but these are only two separate periods. Above
  +1 sigma it was higher in 16 % of 61 weeks, three periods.

### Trade signal

BUY when trend and forecast agree: the price above its average, the 6-month forecast above the price, and the price below +1 sigma of the
trend. Otherwise SELL, which means cash. Checked at every daily close, 0.1 % per trade (`results/12_daily_entry.txt`).

- Six months is the shortest horizon at which the forecast has skill.
- The length of the average is not set: every week it is the one of 4, 7, 10, 15, 20, 30 and 50 weeks with the best Sharpe ratio on all earlier
  weeks (10 until 2020, 7 since 2021).
- Inside a week the average, the forecast and the trend are those of the last weekly close, so the levels are known in advance. A daily close
  has to pass the average by half of the weekly volatility. At the weekly close the average itself decides.
- An open position is not closed because the forecast moved by less than the same half of the weekly volatility.

| Per year, worst fall, Sharpe | 2014-2019 | 2020-2026 | 2014-2026 |
|---|---|---|---|
| Holding | +46 %, -84 %, 0.88 | +32 %, -77 %, 0.77 | +38 %, -84 %, 0.82 |
| Same rule, weekly closes only (`11_signal.txt`) | +71 %, -41 %, 1.44 | +44 %, -36 %, 1.32 | +56 %, -41 %, 1.36 |
| **Signal** | +58 %, -41 %, 1.24 | +58 %, -30 %, 1.62 | +58 %, -41 %, 1.39 |
| Signal with SHORT (option) | +55 %, -56 %, 1.09 | +66 %, -48 %, 1.45 | +61 %, -56 %, 1.25 |

| Bear markets, top to bottom | 2014 | 2018 | 2022 | 2025-26 |
|---|---|---|---|---|
| Holding | -78 % | -83 % | -74 % | -60 % |
| **Signal** | -6 % | 0 % | -11 % | +18 % |
| Signal with SHORT | -6 % | +5 % | +12 % | +58 % |

- 45 closed trades, 53 % won, average win +43 %, average loss -7 %. CRYPTO:BTCUSD on TradingView shows 50 trades, +61 % a year, worst fall -44 %.
- On price feeds 1 % apart: +57 % a year (80 % of cases +50 to +61 %), +61 % since 2020 (+56 to +68 %).
- On 300 shuffled histories the advantage over holding has p = 0.003. The advantage of daily over weekly closes is not proven (p = 0.38): it is
  clear since 2020 and absent before. Daily closes were chosen because they put the entry inside the impulse candle.
- SHORT (below the average and the forecast points down) is off by default: a deeper worst fall for about the same return.
- **An impulse cannot be seen before it starts.** After quiet weeks the price rose as often as after any other (54 % against 55 %) and moved no
  further. With the forecast up but the price still under the level, the next 28 days brought +2.8 %; after BUY, +9.2 %.
- How it got here: the first rule (always 20 weeks, no forecast, `08_trading_rule.txt`) bought bear-market rallies while the model itself was
  forecasting a fall: -34 % in 2025-26.

### What else has worked in Bitcoin

Twenty-odd textbook rules with textbook settings on daily closes, 2014-2026 (`results/09_what_works.txt`). Holding: +38 % a year, worst fall
-84 %, Sharpe 0.82.

| Family | Sharpe | Verdict |
|---|---|---|
| Trend: averages, breakouts, momentum, MACD | 0.77 - 1.28 | The only family that works as a whole |
| Buying weakness: RSI, Bollinger bands, buying falls | 0.03 - 0.50 | Worse than holding |
| Plain shorts: under the 200-day or 20-week average, also only when expensive | -0.11 - -0.06 | Lose money |
| MVRV, hash rate, out from May to September | 0.72 - 0.91 | About the same as holding |
| 500 days before to 500 days after a halving | 1.29 | Three cycles, and a rule found afterwards |

- The timing of most trend rules is unlikely to be luck on its own (p < 0.03 against the same positions shifted in time). Against the best
  of all rules only the 50-day average stays under 5 %. The first rule of v3 is inside this family, not the best of it: p = 0.003 and 0.117.
- **Fibonacci levels are not special.** Pullbacks end near 0.236 / 0.382 / 0.5 / 0.618 / 0.786 as often as near random levels (21-35 % against
  26-27 %). Buying at them gives the same edge over chance as buying at the levels between them, +5 points.
- **RSI carries information, but the opposite of the textbook** (`results/10_rsi_volume_divergence.txt`). 28 days after RSI above 70 the price
  was 11.8 % higher on average, after RSI under 30 by 1.4 %, after any day by 4.5 %. It has a correlation of 0.87 with the distance to the
  50-day average, so it repeats the trend signal.
- **Volume** confirms moves: +11.7 % in the 28 days after a rising week on high volume, +4.1 % on low volume. Weak next to the trend.
- **Divergences** of RSI, MACD and on-balance volume do not differ from random dates (p = 0.07 to 0.93 over 24 cases).

## 3. Is it an accident of the design?

`results/02_robustness.txt`, RMSE at 52 weeks, v3 = 0.317:

- Half-life of 26, 39, 78 or 104 weeks: 0.317 to 0.324.
- Any one forecaster removed: 0.308 to 0.333. Both cycle forecasters removed: 0.362.
- Halving clock replaced by a fixed period: 0.330 (3.5 years) and 0.335 (4 years), but 0.40 to 0.41 for 2, 2.5, 3, 4.5, 5
  and 6 years.
- **Start of the history matters.** With prices from April or August 2011 instead of July 2010 the one-year squared error is only 30 % or
  27 % below "no change" (43 % with the full history), the two-year one 33 % or 11 % (71 %), and today's two-year forecast is 112k or
  95k instead of 136k. Since 2017 the gain is there for every start, but treat the two-year number as a wide guess.
- **Synthetic markets with nothing to predict** (`results/05_synthetic_markets.txt`). Real weekly changes are reordered inside
  five eras, which removes reversion and cycles but keeps the slowdown of growth. The same procedure still shows a median gain
  in squared error of 15 % at one year and 36 % at two, because its trends pick up the slowdown. The real gains (43 % and 71 %) are larger
  than in about 92 % of such histories (p = 0.08 for both); the direction hit rate is stronger evidence (p = 0.01 and 0.02).
  Read the evidence for real foresight as moderate, not strong.
- **Other kinds of mathematics do not help** (`results/06_tournament.txt`). Momentum, asymmetric reversion, historical analogues, a
  damped local trend, log-periodic waves, a Gaussian process and gradient boosting were refitted at every origin and added to
  v3. None improves the forecast consistently before and after 2020. All seven together raise the one-year error from 0.206 to 0.251 after
  2020. Log-periodic waves were the best single method before 2020 and among the worst after it; for boosting it is the other way round. Even the
  best single method picked in hindsight stays close to v3, so price history alone has little more to give.
- Lookahead: replacing all prices after a week with noise changes nothing before it.

## 4. Audit of v2

`results/03_v2_audit.txt`. v2 had four hand-set parameters. Over a grid of 72 combinations the published set ranks 27th
on forecasts resolved by 2019 and 3rd on those made from 2020, and the ranks in the two periods are unrelated
(correlation 0.02). The published post-2020 errors (0.171 and 0.123 at one and two years) therefore flatter v2. The set that was best
on early data gives 0.198 and 0.221; v3, with nothing tuned, gives 0.196 and 0.151.

Also fixed in v3:

| v2 | v3 |
|---|---|
| Scenario candles: one random path that reads as a forecast, including its "bottom" | Removed |
| Scenario B (32,000 in 91 days, 45 %) typed in by hand, outside v2's own 90 % band | Chance of any level, from past errors |
| Start price and date typed in; stale after a 5 % move | Follows the live price |
| No trade signal | Entry and exit rule with its record on the chart |
| Trend and levels fitted on the full history, so past touches look better than they were | Trend as known at each bar |
| Fan held flat after two years while the forecast ran for years | Nothing drawn beyond 104 tested weeks |
| 2.7 % inflation and 1.5 % lost coins assumed forever | Not used |
| Deviation in sigma compared the close with the trend at the bar's open | Both at the bar's close |
| Last data row (2026-12-08, 46,348) was an intraday price | Daily close, 47,298 |

## 5. Using the indicator

1. TradingView, `CRYPTO:BTCUSD`, `INDEX:BTCUSD` or `BITSTAMP:BTCUSD`, ordinary candles, timeframe 1W, log scale.
2. Pine Editor: paste the script, *Add to chart*.
3. First line of the table: the signal and the daily close that changes it. Labels on the chart: past *BUY* and *SELL* with the result of
   each trade. The average behind the signal is green after a BUY.
4. Blue: the forecast; the outlined cloud is the 80 % range. Dashed lines: levels with a 50, 25 and 10 % chance within 12 months.
   Orange: what was forecast for that week 12 months earlier. Grey, red, green: trend, +1 and -1 sigma as known at each bar.
5. *Rewind* redraws the forecast as of any past date and lists what happened next.
6. *Your level* gives the chance that a weekly close gets there within 6 and 12 months.

Past drawings do not repaint. The last, unfinished bar moves with the price.

## 6. Limits

- The history holds three completed halving cycles. Twelve non-overlapping one-year tests are few, whatever the percentages say.
- The design was chosen by people who know how 2014-2026 went. Only `forecast_log.csv` is free of that; run
  `04_forecast.py` from time to time and compare.
- Chances near 0 or 100 % are less certain than they look. The indicator prints "<7 %" instead of 0 % at one year, because about
  14 independent windows cannot support more.
- The trade signal assumes execution at the daily close and ignores funding, taxes and interest on cash. Several other rules were looked at
  before it was chosen.
- The model sees price, time and supply. It does not see rates, flows, regulation or breaks in cryptography.
- Checked on 1 January 2027: compiles and runs on TradingView (`CRYPTO:BTCUSD`, free plan, about 1.3 s per recalculation).
  Its numbers there differ from the Python reference by up to about 1 % because the price feeds differ.

## 7. Reproducing

```bash
cd v3/research            # Python 3.9+, numpy
python fetch_data.py      # Coin Metrics daily closes + ../data/btc_tail.csv
python 01_backtest.py
python 02_robustness.py
python 03_v2_audit.py     # needs v2/data: run ../../v2/research/fetch_data.py first
python 05_synthetic_markets.py
python 06_tournament.py   # also needs scikit-learn
python 07_signals.py
python 08_trading_rule.py
python 09_what_works.py
python 10_rsi_volume_divergence.py
python 11_signal.py
python 12_daily_entry.py
python 04_forecast.py     # prints the forecast and appends it to the log
```

`data/btc_tail.csv` carries closes that Coin Metrics does not have yet, with the source of each row.

Research and tooling only; nothing here is financial advice.
