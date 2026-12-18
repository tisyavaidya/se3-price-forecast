"""Metrics for point forecasts and prediction intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import ALPHA

POINT_MODELS = ["naive_d1", "naive_d7", "ridge", "lgbm", "q_med"]


def point_metrics(res: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for m in POINT_MODELS:
        e = res[m] - res["price"]
        rows[m] = {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                   "MAE vs naive": 1 - e.abs().mean() / (res["naive_d1"] - res["price"]).abs().mean()}
    return pd.DataFrame(rows).T


def interval_score(lo, hi, y, alpha=ALPHA):
    """Winkler / interval score: width plus a penalty for every miss (lower is better)."""
    lo, hi, y = map(np.asarray, (lo, hi, y))
    return (hi - lo) + (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))


def interval_metrics(res: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, lo, hi in [("quantile LightGBM", "q_lo", "q_hi"), ("conformalised (CQR)", "cqr_lo", "cqr_hi")]:
        r = res.dropna(subset=[lo, hi])
        inside = (r["price"] >= r[lo]) & (r["price"] <= r[hi])
        rows[name] = {"coverage": inside.mean(), "target": 1 - ALPHA,
                      "mean width": (r[hi] - r[lo]).mean(),
                      "interval score": interval_score(r[lo], r[hi], r["price"]).mean()}
    return pd.DataFrame(rows).T


def monthly(res: pd.DataFrame) -> pd.DataFrame:
    r = res.dropna(subset=["cqr_lo"]).copy()
    r["month"] = pd.to_datetime(r["date"]).dt.to_period("M")
    g = r.groupby("month")
    return pd.DataFrame({
        "mean price": g["price"].mean(),
        "MAE naive": g.apply(lambda x: (x["naive_d1"] - x["price"]).abs().mean()),
        "MAE LightGBM": g.apply(lambda x: (x["lgbm"] - x["price"]).abs().mean()),
        "coverage quantile": g.apply(lambda x: ((x["price"] >= x["q_lo"]) & (x["price"] <= x["q_hi"])).mean()),
        "coverage CQR": g.apply(lambda x: ((x["price"] >= x["cqr_lo"]) & (x["price"] <= x["cqr_hi"])).mean()),
    })
