"""Figures for the README."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GREY, LIGHT = "#2a6f97", "#e07a1f", "#8d99ae", "#a9cce3"


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)


def forecast_week(res: pd.DataFrame, start, out: Path, name="forecast_week"):
    w = res[(res["date"] >= start) & (res["date"] < start + pd.Timedelta(days=7))]
    x = w.index
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(x, w["cqr_lo"], w["cqr_hi"], color=LIGHT, alpha=0.6, label="80% interval (CQR)")
    ax.plot(x, w["price"], color="black", lw=1.4, label="actual")
    ax.plot(x, w["lgbm"], color=ORANGE, lw=1.4, label="LightGBM forecast")
    ax.plot(x, w["naive_d1"], color=GREY, lw=1, ls="--", label="naive (yesterday)")
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9)
    _style(ax, f"Day-ahead forecasts, week of {start:%d %b %Y}", "", "€/MWh")
    _save(fig, out, name)


def coverage_by_month(monthly: pd.DataFrame, out: Path, target=0.8):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(monthly))
    ax.bar(x - 0.2, monthly["coverage quantile"] * 100, 0.4, color=GREY, label="quantile LightGBM")
    ax.bar(x + 0.2, monthly["coverage CQR"] * 100, 0.4, color=BLUE, label="conformalised (CQR)")
    ax.axhline(target * 100, color=ORANGE, ls="--", lw=1.5, label="target 80%")
    ax.set_xticks(x, [str(m) for m in monthly.index], rotation=45, ha="right")
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    _style(ax, "How often the actual price fell inside the 80% interval", "", "coverage (%)")
    _save(fig, out, "coverage_by_month")


def mae_by_month(monthly: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(monthly))
    ax.bar(x - 0.2, monthly["MAE naive"], 0.4, color=GREY, label="naive (yesterday)")
    ax.bar(x + 0.2, monthly["MAE LightGBM"], 0.4, color=ORANGE, label="LightGBM")
    ax2 = ax.twinx()
    ax2.plot(x, monthly["mean price"], color="black", marker="o", lw=1, label="mean price")
    ax2.set_ylabel("mean price (€/MWh)")
    ax2.spines[["top"]].set_visible(False)
    ax.set_xticks(x, [str(m) for m in monthly.index], rotation=45, ha="right")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, ncol=3, loc="upper left", fontsize=9)
    _style(ax, "Forecast error by month", "", "MAE (€/MWh)")
    _save(fig, out, "mae_by_month")


def feature_importance(imp: pd.Series, out: Path, top=15):
    s = imp.sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(s.index, s.values / s.values.sum() * 100, color=BLUE)
    _style(ax, "What drives the LightGBM forecast", "share of total split gain (%)")
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    _save(fig, out, "feature_importance")


def price_history(prices: pd.DataFrame, out: Path, test_start):
    d = prices["price"].resample("1D").mean()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(d.index, d.values, color=BLUE, lw=1)
    ax.axvspan(pd.Timestamp(test_start, tz=d.index.tz), d.index.max(), color=ORANGE, alpha=0.1, label="test period")
    ax.legend(frameon=False, loc="upper left")
    _style(ax, "SE3 day-ahead price (daily mean)", "", "€/MWh")
    _save(fig, out, "price_history")
