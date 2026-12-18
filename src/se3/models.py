"""Forecasting models and a walk-forward backtest.

Prices are spiky and can go negative, so models are trained on
asinh(price / 10) — like a log transform, but defined for negatives and
roughly linear near zero — and predictions are transformed back.
"""
from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import FEATURES

log = logging.getLogger(__name__)
SCALE = 10.0
ALPHA = 0.2  # 80% prediction intervals
CAL_DAYS = 90  # conformal calibration window


def fwd(y):
    return np.arcsinh(np.asarray(y) / SCALE)


def inv(z):
    return np.sinh(np.asarray(z)) * SCALE


CATEGORICAL = ["hour", "dow"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


PRICE_COLS = [f for f in NUMERIC if f.startswith(("price_", "d1_")) and f != "d1_std"]


def fit_ridge(X: pd.DataFrame, y: np.ndarray):
    # The target is asinh(price), so price inputs go on the same scale:
    # a linear model can then learn "today ~ yesterday".
    asinh = FunctionTransformer(fwd, feature_names_out="one-to-one")
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("price", make_pipeline(asinh, StandardScaler()), PRICE_COLS),
        ("num", StandardScaler(), [f for f in NUMERIC if f not in PRICE_COLS]),
    ])
    m = make_pipeline(pre, RidgeCV(alphas=np.logspace(-2, 3, 12)))
    return m.fit(X, fwd(y))


def fit_lgb(X, y, objective="regression", alpha=None, seed=0):
    params = dict(LGB_PARAMS, objective=objective, random_state=seed)
    if alpha is not None:
        params["alpha"] = alpha
    return lgb.LGBMRegressor(**params).fit(X[FEATURES], fwd(y))


def conformal_widen(lo, hi, y, alpha=ALPHA) -> float:
    """CQR (Romano et al., 2019): how far to widen [lo, hi] for 1-alpha coverage."""
    scores = np.maximum(lo - y, y - hi)
    n = len(scores)
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q, method="higher"))


def backtest(df: pd.DataFrame, start: str, end: str | None = None) -> pd.DataFrame:
    """Walk forward month by month: refit on all data before the month, predict it.

    Returns one row per delivery hour with every model's prediction.
    """
    df = df.dropna(subset=FEATURES).copy()
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    months = df.loc[df["date"] >= pd.Timestamp(start).date(), "month"].unique()
    if end:
        months = [m for m in months if m <= pd.Period(end, "M")]
    out = []
    for m in months:
        train, test = df[df["month"] < m], df[df["month"] == m]
        y = train["price"].values
        X = test[FEATURES]
        # Cap on the transformed scale at what was seen in training: sinh grows
        # exponentially, so an extrapolating linear model can otherwise
        # predict absurd prices.
        z_lo, z_hi = fwd(y).min(), fwd(y).max()

        def inv(z):
            return np.sinh(np.clip(z, z_lo, z_hi)) * SCALE

        pred = pd.DataFrame(index=test.index)
        pred["date"], pred["hour"], pred["price"] = test["date"], test["hour"], test["price"]
        pred["naive_d1"] = test["price_d1"]
        pred["naive_d7"] = test["price_d7"]
        pred["ridge"] = inv(fit_ridge(train[FEATURES], y).predict(X))
        pred["lgbm"] = inv(np.mean([fit_lgb(train, y, seed=s).predict(X) for s in range(3)], axis=0))
        pred["q_lo"] = inv(fit_lgb(train, y, "quantile", ALPHA / 2).predict(X))
        pred["q_hi"] = inv(fit_lgb(train, y, "quantile", 1 - ALPHA / 2).predict(X))
        pred["q_med"] = inv(fit_lgb(train, y, "quantile", 0.5).predict(X))
        out.append(pred)
        log.info("%s: trained on %d rows, predicted %d", m, len(train), len(test))
    res = pd.concat(out)
    return add_conformal(res)


def add_conformal(res: pd.DataFrame) -> pd.DataFrame:
    """Adaptive CQR: before each day, widen the quantile interval using the
    errors of the previous CAL_DAYS days, whose prices are already known."""
    res = res.sort_index().copy()
    days = sorted(res["date"].unique())
    res["cqr_lo"] = np.nan
    res["cqr_hi"] = np.nan
    for i, d in enumerate(days):
        if i < CAL_DAYS:
            continue
        cal = res[res["date"].isin(days[i - CAL_DAYS:i])]
        # Widen on the transformed scale, so intervals scale with the price level.
        w = conformal_widen(fwd(cal["q_lo"]), fwd(cal["q_hi"]), fwd(cal["price"]))
        today = res["date"] == d
        res.loc[today, "cqr_lo"] = inv(fwd(res.loc[today, "q_lo"]) - w)
        res.loc[today, "cqr_hi"] = inv(fwd(res.loc[today, "q_hi"]) + w)
    return res
