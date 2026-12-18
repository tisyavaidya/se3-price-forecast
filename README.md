[![tests](https://github.com/tisyavaidya/se3-price-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/tisyavaidya/se3-price-forecast/actions/workflows/tests.yml)

# ⚡ SE3 electricity price forecasting with honest uncertainty

**Forecasting tomorrow's hourly electricity prices in Sweden's SE3 bidding zone (Stockholm, Uppsala, Göteborg), and producing 80% prediction intervals that actually contain the price 80% of the time.**

Electricity prices in SE3 are spiky and sometimes negative, and over the period studied they range from −€60 to over €700/MWh. A point forecast on its own isn't enough for anyone deciding when to charge a battery or run a heat pump; they need to know *how uncertain* that forecast is. This project compares models for the point forecast and then uses **conformal prediction** to calibrate the uncertainty.

📓 **Full walkthrough: [`notebooks/se3_price_forecast.ipynb`](notebooks/se3_price_forecast.ipynb)**. It covers data, exploration, features, models, conformal calibration and failure analysis, with all outputs included.

![Forecast week](reports/figures/forecast_week.png)

## Results

Held-out test period: **1 Dec 2025 – 18 Dec 2026, 9,184 hourly forecasts**. The evaluation is walk-forward: every model is refit each month using only data that existed before that month.

| Point forecast | MAE (€/MWh) | RMSE | vs. naive |
|---|---:|---:|---:|
| Naive: same hour yesterday | 32.3 | 45.6 | — |
| Naive: same hour last week | 41.1 | 56.6 | −27% |
| Ridge regression | 29.2 | 40.0 | **+10%** |
| **LightGBM** | **26.3** | **37.3** | **+19%** |

| 80% prediction interval | Coverage | Mean width | Interval score ↓ |
|---|---:|---:|---:|
| LightGBM quantile regression (raw) | **50.5%** | €41 | 142 |
| **+ adaptive conformal calibration (CQR)** | **79.2%** | €76 | **107** |

**Takeaways**
- **LightGBM cuts error by 19%** against the naive baseline over the test year, and by 24% if the record-price weeks of Nov–Dec 2026 are excluded.
- **Raw quantile regression is badly overconfident.** Its "80%" intervals contained the actual price only half of the time.
- **Conformalized quantile regression (CQR)** brings coverage to **79.2%**, close to the 80% target, and lowers the interval score by 25%. The interval score rewards narrow intervals and penalises misses.
- **The model's weakest month shows its limits.** In November 2026, prices averaged €167/MWh, the highest month in the data, and 32% of hours were above the 99th percentile of everything seen before. LightGBM can't predict beyond its training range and fell behind the naive baseline that month. The calibrated intervals still covered 76% of prices because they adapt to recent errors.

<p>
<img src="reports/figures/coverage_by_month.png" width="49%">
<img src="reports/figures/mae_by_month.png" width="49%">
</p>

## Method

**Information set.** The forecast for day *D* is made on the morning of *D−1*, before the noon day-ahead auction. Every feature uses only information available at that time, and a unit test checks this.

| Feature group | Details |
|---|---|
| Price history | price at the same hour 1, 2 and 7 days earlier, plus yesterday's mean, min, max and std |
| Wind | **day-before forecasts** of 100 m wind speed at wind-power regions in SE1–SE4, Denmark and northern Germany, converted with a simple turbine power curve (cubic between 3 and 12 m/s) |
| Demand | heating degrees from forecast temperatures in Stockholm and Göteborg |
| Solar | forecast irradiance in Stockholm and northern Germany |
| Calendar | hour, weekday, season, Swedish public holidays, plus Midsummer Eve, Christmas Eve and New Year's Eve |

**Why weather *forecasts* and not observed weather?** Measured weather for tomorrow isn't known when the forecast is made, so training on it leaks information and gives results that are too optimistic. The weather inputs come from Open-Meteo's archive of model runs issued the day before. That archive starts in March 2024, which sets the start of the dataset.

**Target transform.** Models are trained on `asinh(price / 10)`. It behaves like a log for large prices, but it is defined for negative prices (117 hours in the test period). Predictions are capped at the range seen in training before transforming back. Without that cap, a linear model's extrapolations become extreme prices.

**Models.** Two naive baselines, ridge regression (regularisation strength picked by cross-validation; price inputs on the same asinh scale as the target), LightGBM (average of 3 seeds), and LightGBM quantile regression at the 10%, 50% and 90% quantiles.

**Conformal calibration (CQR, [Romano et al. 2019](https://arxiv.org/abs/1905.03222)).** Before each day, the quantile interval is widened by the empirical (1−α) quantile of the previous 90 days' conformity scores, max(lo − y, y − hi). Because the calibration window rolls forward, the intervals widen automatically when the market becomes more volatile.

<p>
<img src="reports/figures/feature_importance.png" width="49%">
<img src="reports/figures/price_history.png" width="49%">
</p>

## Limitations

- The 80% coverage holds over the whole test year, but not in every month: monthly coverage ranges from 68% to 97%. Conformal guarantees assume exchangeable data, which a market with regime shifts doesn't fully satisfy; the rolling window only partly makes up for that.
- No data on hydro reservoir levels, nuclear outages, gas prices or interconnector capacity. These drive the price level over weeks and are the most likely explanation for the November 2026 spike.
- From October 2025 the Nordic market trades 15-minute products. These are averaged to hourly here.

## Run it

```bash
pip install -r requirements.txt
jupyter lab notebooks/se3_price_forecast.ipynb   # the walkthrough
python scripts/run.py            # or headless: download → backtest → reports/ (~10 min)
pytest
```

No API keys are needed. Outputs go to `reports/` ([results.md](reports/results.md), `metrics.json`, figures).

```
src/se3/
  data.py       SE3 prices (elprisetjustnu.se) + day-before weather forecasts (Open-Meteo)
  features.py   leakage-safe features, wind power curve, Swedish holidays
  models.py     ridge, LightGBM, quantile LightGBM, walk-forward backtest, adaptive CQR
  evaluate.py   MAE/RMSE, coverage, interval (Winkler) score, monthly breakdown
  plots.py      figures
notebooks/      step-by-step analysis (start here)
scripts/run.py  end-to-end pipeline
tests/          transform round-trip, conformal coverage, no-leakage check
```

## Data

- Day-ahead prices for SE3 from [elprisetjustnu.se](https://www.elprisetjustnu.se/elpris-api) (Nord Pool day-ahead results)
- Day-before weather forecasts from the [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api)

Built by **Tisya Vaidya** (MSc Data Science, Uppsala University) as a portfolio project around the course *Statistical Machine Learning*.
