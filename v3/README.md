# v3: a self-fitting forecast and trade signal with their backtest on the chart

v3 replaces hand-set numbers with quantities that the indicator estimates itself, week by week, from the weeks before.
There are no random candles, no manual scenario and no start price to type in.

| Path | What it is |
|---|---|
| [`pine/btc_forecast_v3.pine`](./pine/btc_forecast_v3.pine) | TradingView indicator (Pine v6, 1D, 1W and 1M charts) |
| [`research/model.py`](./research/model.py) | Python reference, same maths; the two agree within 0.02 % (rounding of the built-in early prices) |
| [`research/0*.py`](./research) | Backtest, robustness, audit of v2, forecast log |
| [`results/`](./results) | Output of every script, data to 2026-12-27 |
| [`results/forecast_log.csv`](./results/forecast_log.csv) | Forecasts written down before the outcome exists |

![v3.4 on 1 January 2027](./preview.png)

*Version 3.4, 1W chart, before SHORT and the waves were added: the BUY and SELL signal with the result of every past trade, the forecast cloud, and how far the price can go within 12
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

Price channels watched on 4-hour closes, with their own scale on every chart: 5 to 20 days on **1D**, 10 to 60 on **1W**, 180 to 540 on **1M**.

- **BUY** while at least three of the six channels are open. A channel opens when the price closes at its high and closes at a stop that
  follows the middle of the channel and never moves down. Channels open only while the 6-month forecast points up (the shortest horizon
  at which the forecast has skill) and the price is below +1 sigma of the trend; above it, or when the forecast turns down by more than
  half of the weekly volatility, they close.
- **SHORT** is the mirror image for bear markets, on the three fastest channels: they open at the low while the price is under its 200-day
  average or the forecast points down, and not below -1 sigma, where the price is very cheap. It can be switched off.
- **SELL** ends a BUY and **CLOSE** ends a SHORT; in between the money is in cash.

`results/15_timeframes_and_waves.txt` and `13_breakout_signal.txt`: Bitstamp prices, 0.1 % per trade, no funding on shorts.

| Per year, worst fall, Sharpe | 2014-2019 | 2020-2026 | 2014-2026 | BUY won | SHORT won |
|---|---|---|---|---|---|
| Holding | +46 %, -84 %, 0.88 | +32 %, -77 %, 0.76 | +38 %, -84 %, 0.82 | | |
| 1D, BUY only | +83 %, -33 %, 1.79 | +42 %, -29 %, 1.45 | +60 %, -34 %, 1.61 | 43 % of 125 | |
| **1D** | +96 %, -45 %, 1.53 | +42 %, -50 %, 1.09 | +65 %, -50 %, 1.31 | 43 % of 125 | 40 % of 136 |
| 1W, BUY only | +74 %, -33 %, 1.68 | +52 %, -27 %, 1.65 | +62 %, -33 %, 1.65 | 65 % of 46 | |
| **1W** | +72 %, -41 %, 1.31 | +71 %, -41 %, 1.50 | +71 %, -41 %, 1.39 | 65 % of 46 | 43 % of 61 |
| 1M, BUY only | +45 %, -39 %, 1.17 | +34 %, -33 %, 1.18 | +39 %, -44 %, 1.16 | 75 % of 8 | |
| **1M** | +39 %, -46 %, 0.98 | +51 %, -33 %, 1.30 | +45 %, -46 %, 1.14 | 75 % of 8 | 83 % of 6 |

| Bear markets, top to bottom | 2014 | 2018 | 2022 | 2025-26 |
|---|---|---|---|---|
| Holding | -82 % | -83 % | -73 % | -59 % |
| 1D, BUY only / with SHORT | +42 / +66 % | -2 / +100 % | -10 / +16 % | +20 / +73 % |
| 1W, BUY only / with SHORT | -6 / -3 % | 0 / +48 % | -4 / +78 % | +18 / +122 % |
| 1M, BUY only / with SHORT | 0 / -21 % | 0 / +60 % | 0 / +70 % | 0 / +13 % |

- **SHORT earns in bear markets and costs smoothness.** Profit per year rises a little, the worst fall deepens (1W: -33 to -41 %) and the
  Sharpe ratio drops. Averages of 100 to 300 days instead of 200 give the same picture.
- **The scales are not equal.** 1W is the steadiest. 1D has many small losses, paid by a few large wins. 1M rests on 14 trades, and scales
  between 1W and 1M (60 to 360 days) were worse than holding, so read it as a view of the cycle, not as a proven rule.
- On CRYPTO:BTCUSD at TradingView: 1D 123 BUY (44 % won) and 140 SHORT (41 %), +64 % a year, worst fall -50 %; 1W 45 (64 %) and 60 (42 %),
  +72 %, -41 %; 1M 8 (75 %) and 6 (83 %), +45 %, -46 %.
- **Why 4-hour closes on every chart.** The 1W signal decided every 15 minutes, 1, 4, 6 or 24 hours has a worst fall of -52, -49, -38, -35 and
  -39 % and a Sharpe ratio of 1.42, 1.52, 1.61, 1.64 and 1.47: shorter bars add false moves, daily ones react late.
- The 1W BUY does not sit on a peak. Bars closing 1 to 3 hours later, decisions 4 or 12 hours late, other channels, forecasts of 13 to 52
  weeks and other limits give a Sharpe ratio of 1.39 to 1.67; without the forecast 1.49. On 300 shuffled histories its advantage over
  holding has p = 0.003.
- **Star**: the 30-day volatility is at least 14 % below that of 180 days, so the breakout starts from a calm market. On 1W 28 such trades won
  75 %, the other 18 won 50 %. On the TradingView feed 68 % won. Found on this data, few trades: likely, not proven.

### Elliott waves

The indicator counts waves by rule, at the scale of the chart (swings of 13, 28 and 65 %): impulses, contracting and expanding diagonals,
zigzags, regular, expanded and running flats, triangles, double and triple threes (W-X-Y-X-Z). Swing points never move; letters can change
while a pattern grows (the C of a first three becomes W). On 1D and 1W the larger waves of the next chart are drawn too, in yellow and brackets. Targets are the usual Fibonacci lengths. The two degrees are
counted apart: whether the small waves inside a large one have the right form is not checked.

They are shown for information and **do not enter the signal**, because on history they did not improve it
(`results/15_timeframes_and_waves.txt`):

- Almost any price fits some pattern: 91, 85 and 83 % of swing points on 1D, 1W and 1M, and 88, 89 and 92 % on shuffled prices. Complete
  five-wave moves are a little more frequent than in shuffled prices on 1D (9.7 against 7.4 %, 95 % limit 9.5), less frequent on 1W and 1M.
- Targets were reached before the count failed in 58 % of 209 cases on 1D, where chance gives 55 %, in 59 against 55 % of 64 on 1W, and in 77
  against 54 % of 13 on 1M. None of these is beyond chance, and on 1D and 1W the small edge before 2020 turned negative after it.
- The signal was run without trades against the running wave, and without trades against the larger trend, at five scales on each chart. Not
  one of the 30 variants is clearly better than the signal as it is, most are worse.

What did not help (`results/14_what_did_not_help.txt`): ridge regression and gradient boosting on 40 features of 18 coins, trailing stops,
profit targets, time stops, stablecoin supply. Every one of them left the Sharpe ratio where it was or lowered it. The signal is at the limit
of what these data gave.

Earlier versions: always 20 weeks without the forecast (`08_trading_rule.txt`), a self-chosen average with the forecast (`11_signal.txt`), the
same on daily closes (`12_daily_entry.txt`). An impulse cannot be seen before it starts: after quiet weeks the price rose as often as after
any other, 54 % against 55 % (`12_daily_entry.txt`, part 5).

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

1. TradingView, `CRYPTO:BTCUSD`, `INDEX:BTCUSD` or `BITSTAMP:BTCUSD`, ordinary candles, timeframe 1D, 1W or 1M, log scale.
   The forecast is the same on all three; the signal and the waves have the scale of the chart.
2. Pine Editor: paste the script, *Add to chart*.
3. The first setting shows the full table, only its signal line, or hides it. First line of the table: the signal, the 4-hour close that changes it, and where that level will be in a week if the price makes no new
   high. Labels: past *BUY*, *SELL*, *SHORT* and *CLOSE* (on 1D the close of a short has no word, only price and result) with the price and the result; a star marks a BUY from a calm market. The stepped line is the level
   itself: the stop after BUY (green) or SHORT (purple), the breakout level while out (grey, faint while the forecast points down); on 1D it is drawn
   once a week for days older than about a year. Green background: below
   -1 sigma, very cheap; red: above +1 sigma, very expensive. Fibonacci multiples (0.618, 1.272, 1.618 sigma) as the limit gave no better signal.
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
- The trade signal assumes execution at the 4-hour close and ignores funding on shorts, taxes and interest on cash. Several other rules were looked at
  before it was chosen.
- The model sees price, time and supply. It does not see rates, flows, regulation or breaks in cryptography.
- Checked on 1 January 2027: compiles and runs on TradingView (`CRYPTO:BTCUSD`, free plan, 1D, 1W and 1M).
- TradingView stops a script of the free plan after 0.5 seconds of calculation (error RE10110, "takes too long to calculate"). On that day
  the script needed 0.30 s on 1D at the first start and 0.22 s after it, 0.23 s on 1W and 0.27 s on 1M with the table in *Signal only*
  mode, without labels and SHORT; 0.42 s on 1D with everything switched on. At a busy hour 1D may still fail: reload the page, or
  switch the table to *Signal only* and SHORT off.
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
python fetch_4h.py        # 90 MB of Bitstamp minute prices; also with 1, 2 and 3 for the shifted bars
python 13_breakout_signal.py
python 14_what_did_not_help.py   # also needs pandas and scikit-learn
python 15_timeframes_and_waves.py   # add the address in fetch_4h.py to repeat the bar sizes
python 04_forecast.py     # prints the forecast and appends it to the log
```

`data/btc_tail.csv` carries closes that Coin Metrics does not have yet, with the source of each row. The 4-hour closes come from
[ff137/bitstamp-btcusd-minute-data](https://github.com/ff137/bitstamp-btcusd-minute-data) (to January 2025 derived from Zielak (mczielinski),
Bitcoin Historical Data, Kaggle, CC BY-SA 4.0) and are downloaded, not stored here.

Research and tooling only; nothing here is financial advice.
