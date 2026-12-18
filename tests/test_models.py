import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from se3 import evaluate, features, models  # noqa: E402


def test_asinh_roundtrip_handles_negative_prices():
    y = np.array([-60.0, -1.0, 0.0, 5.0, 700.0])
    assert np.allclose(models.inv(models.fwd(y)), y)


def test_conformal_widening_reaches_target_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(size=5000)
    lo, hi = np.full_like(y, -0.5), np.full_like(y, 0.5)   # far too narrow on purpose
    w = models.conformal_widen(lo, hi, y, alpha=0.2)
    y_new = rng.normal(size=5000)
    cov = np.mean((y_new >= lo - w) & (y_new <= hi + w))
    assert abs(cov - 0.8) < 0.03


def test_interval_score_penalises_misses():
    s = evaluate.interval_score([0, 0], [10, 10], [5, 15], alpha=0.2)
    assert s[0] == 10 and s[1] == 10 + 10 * 5


def test_wind_power_proxy_shape():
    p = features.wind_power_proxy([0, 3, 7.5, 12, 25])
    assert p[0] == 0 and p[1] == 0 and 0 < p[2] < 1 and p[3] == 1 and p[4] == 1


def test_price_lags_use_only_past_days():
    idx = pd.date_range("2025-01-01", periods=24 * 10, freq="h", tz="Europe/Stockholm")
    prices = pd.DataFrame({"price": np.arange(len(idx), dtype=float)}, index=idx)
    cols = ["wind_speed_100m", "temperature_2m", "shortwave_radiation"]
    locs = list(features.SE_WIND) + ["dk1_wind", "de_north", "stockholm", "goteborg"]
    weather = pd.DataFrame({f"{l}_{c}": 1.0 for l in locs for c in cols}, index=idx)
    df = features.build(prices, weather)
    row = df.iloc[-1]
    assert row["price_d1"] == row["price"] - 24
    assert row["price_d7"] == row["price"] - 24 * 7
    assert row["d1_max"] < row["price"]  # yesterday's stats never include today
