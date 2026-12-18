"""Download data, run the walk-forward backtest and write the report.

    python scripts/run.py --end 2026-12-18
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from se3 import data, evaluate as E, features as F, models, plots  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
log = logging.getLogger("run")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, default=date(2024, 3, 25),
                    help="first day of data (day-before forecasts start mid-March 2024)")
    ap.add_argument("--end", type=date.fromisoformat, default=date.today())
    ap.add_argument("--backtest-from", default="2025-09-01",
                    help="first month predicted; the first 90 days only warm up the conformal calibration")
    ap.add_argument("--test-from", type=date.fromisoformat, default=date(2025, 12, 1))
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--reuse-backtest", action="store_true")
    a = ap.parse_args()

    if not a.skip_download:
        data.download_prices(a.start, a.end)
        data.download_weather(a.start, a.end)
    prices = data.load_prices()
    df = F.build(prices, data.load_weather())
    df = df[df["date"] <= a.end]

    bt_path = ROOT / "data" / "processed" / "backtest.parquet"
    if a.reuse_backtest and bt_path.exists():
        res = pd.read_parquet(bt_path)
    else:
        res = models.backtest(df, a.backtest_from)
        bt_path.parent.mkdir(parents=True, exist_ok=True)
        res.to_parquet(bt_path)
    test = res[res["date"] >= a.test_from]

    point, interval, monthly = E.point_metrics(test), E.interval_metrics(test), E.monthly(test)

    # Feature importance from a model fitted on everything before the test period.
    train = df.dropna(subset=F.FEATURES)
    train = train[train["date"] < a.test_from]
    m = models.fit_lgb(train, train["price"].values)
    imp = pd.Series(m.booster_.feature_importance("gain"), index=F.FEATURES)

    plots.price_history(prices[prices.index.date >= a.start], FIG, a.test_from)
    plots.coverage_by_month(monthly, FIG)
    plots.mae_by_month(monthly, FIG)
    plots.feature_importance(imp, FIG)
    # Show the week with the largest price swings in the test period.
    rng = test.groupby("date")["price"].agg(lambda s: s.max() - s.min())
    week_start = pd.Timestamp(rng.rolling(7).sum().idxmax()) - pd.Timedelta(days=6)
    plots.forecast_week(test, week_start.date(), FIG)

    metrics = {"point": point.round(3).to_dict("index"), "interval": interval.round(3).to_dict("index"),
               "test_from": str(a.test_from), "test_to": str(test["date"].max()),
               "test_hours": int(len(test)), "train_from": str(df["date"].min())}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ROOT / "reports" / "results.md").write_text(
        "# Results\n\n"
        f"Test period: {a.test_from} to {test['date'].max()} ({len(test):,} hourly forecasts), "
        "walk-forward with monthly refits.\n\n"
        "## Point forecasts (€/MWh)\n\n" + point.round(2).to_markdown() +
        "\n\n## 80% prediction intervals\n\n" + interval.round(3).to_markdown() +
        "\n\n## By month\n\n" + monthly.round(2).to_markdown() +
        "\n\n## Feature importance (share of split gain)\n\n" +
        (imp / imp.sum() * 100).sort_values(ascending=False).round(1).head(15).to_frame("%").to_markdown() + "\n")
    log.info("Report written to reports/")


if __name__ == "__main__":
    main()
