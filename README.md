# BTC Strategy Research

Long-term Bitcoin price models, a DCA strategy calculator and a TradingView indicator.

| Version | Idea | Start here |
|---|---|---|
| **[v3](./v3)** (January 2027) | Self-fitting weekly forecast: five simple forecasters weighted by their own past accuracy, bands and chances from past errors, backtest and rewind on the chart. | [`v3/README.md`](./v3/README.md) · [Pine script](./v3/pine/btc_forecast_v3.pine) |
| **[v2](./v2)** (December 2026) | Regression on circulating supply in real dollars, forecast anchored to the current price, cycle profile, empirical probability fan. Validated walk-forward. | [`v2/README.md`](./v2/README.md) · [Pine script](./v2/pine/btc_supply_regression_v2.pine) |
| **[v1](./v1)** (May 2026) | Power-law trend, sigma-zone DCA calculator, harmonic cycle model (M13). | [`v1/README.md`](./v1/README.md) · [live calculator](https://wizak.github.io/BTC-strategy-research/v1/btc_strategy_lab.html) |

## What changed in v3

- **Nothing typed in**: trends, cycle shape, weights, shrinkage and bands are re-estimated every week from earlier weeks.
- **BUY and SELL signal**: in above the 20-week average unless the price is very expensive, otherwise in cash. +47 % a year against +36 % for holding, worst
  fall -36 % against -83 % (2014-2026). Since 2020 it earned slightly less than holding (+28 % against +31 %)
  with less than half the fall.
- **Tested and left out**: RSI, divergences, Bollinger bands, Fibonacci levels, volume, shorts.
- **The chart shows its own backtest**: past forecasts against the price, and a rewind to any date with the outcome.
- **Accuracy**: a typical miss 25 % smaller than that of "no change" at one year and 46 % at two; no skill up to three months.
- **v2 figures corrected**: its post-2020 errors were helped by tuning. See [`v3/README.md`](./v3/README.md), section 4.

## What changed in v2

- **Trend**: `log10(real price) = a + b * supply` instead of a power law in time. The power law is
  kept as a 30 % leg of the forecast.
- **Forecast**: starts from today's price and reverts to the trend with a 290-day half-life,
  shaped by the average halving-cycle profile.
- **Validation**: every number is walk-forward. One-year RMSE 0.325 log10 over 2014-2026 (a factor
  of 2.1) and 0.171 for forecasts made since 2020 (a factor of 1.5). Under three months no model
  beats "no change".
- **Holdout**: frozen on 2026-05-22 at 75.6k, v2 forecast 59.2k for 2026-12-08; the close was
  46.3k. The v1 cycle model's 5-95 % range for the end of 2026 was 54k-172k.
- **Negative results are documented**: ML regressors, on-chain anchors, round numbers and wave
  ratios did not improve the forecast. See [`v2/README.md`](./v2/README.md), section 3.
- **v1 errata**: [`v2/README.md`](./v2/README.md), section 4.

## Layout

```
v1/   calculator (HTML), manual and research report (PDF), original README
v3/   pine/       TradingView indicator (current)
      research/   reference model, backtest, robustness, audit of v2
      results/    script outputs and the forecast log
v2/   pine/       TradingView indicator
      research/   Python reference model and experiments
      results/    script outputs on data to 2026-12-08
      data/       download target (fetch_data.py)
```

`btc_strategy_lab.html` in the root is a redirect that keeps old links to the calculator working.

## License

MIT, see [LICENSE](./LICENSE). Research and tooling only; not financial advice.
