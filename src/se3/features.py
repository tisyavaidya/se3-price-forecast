"""Build the modelling table: one row per delivery hour.

Information set: the forecast for day D is made on the morning of D-1,
before the noon day-ahead auction. At that time we know
  * all prices up to and including day D-1 (published at ~13:00 on D-2),
  * the weather forecast for day D issued on D-1.
Every feature below respects that cut-off.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

SE_WIND = ["se1_wind", "se2_wind_w", "se2_wind_e", "se3_wind", "se4_wind"]


def wind_power_proxy(v: pd.Series | np.ndarray) -> np.ndarray:
    """Rough turbine power curve: nothing below 3 m/s, cubic up to rated 12 m/s, flat above."""
    v = np.asarray(v, dtype=float)
    return np.clip((v - 3) / (12 - 3), 0, 1) ** 3


def swedish_holidays(years=range(2024, 2028)) -> set:
    """Public holidays plus the de facto ones (Midsummer, Christmas and New Year's Eve)."""
    days = {d for d, name in holidays.Sweden(years=years).items() if name != "Söndag" and "Sunday" not in name}
    for y in years:
        midsummer_day = next(d for d, n in holidays.Sweden(years=y).items() if "idsommar" in n.lower() or "midsummer" in n.lower())
        days |= {midsummer_day - pd.Timedelta(days=1), pd.Timestamp(y, 12, 24).date(), pd.Timestamp(y, 12, 31).date()}
    return days


def build(prices: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    df = prices.join(weather, how="inner")
    df["date"] = df.index.date
    df["hour"] = df.index.hour
    df = df[~df.duplicated(["date", "hour"])]  # the repeated hour when DST ends

    # Price lags, matched on (day, hour) so DST shifts don't misalign them.
    p = df.set_index(["date", "hour"])["price"]
    for k in (1, 2, 7):
        shifted = p.copy()
        shifted.index = pd.MultiIndex.from_arrays(
            [[d + pd.Timedelta(days=k) for d in p.index.get_level_values(0)],
             p.index.get_level_values(1)])
        df[f"price_d{k}"] = shifted.reindex(pd.MultiIndex.from_arrays([df["date"], df["hour"]])).values
    daily = p.groupby(level=0).agg(["mean", "min", "max", "std"])
    daily.index = [d + pd.Timedelta(days=1) for d in daily.index]  # yesterday's stats
    for c in daily:
        df[f"d1_{c}"] = df["date"].map(daily[c])

    # Weather forecast features.
    for loc in SE_WIND + ["dk1_wind", "de_north"]:
        df[f"{loc}_power"] = wind_power_proxy(df[f"{loc}_wind_speed_100m"])
    df["se_wind_power"] = df[[f"{l}_power" for l in SE_WIND]].mean(axis=1)
    df["neighbour_wind_power"] = df[["dk1_wind_power", "de_north_power"]].mean(axis=1)
    df["temp_mean"] = df[["stockholm_temperature_2m", "goteborg_temperature_2m"]].mean(axis=1)
    df["heating_degrees"] = (17 - df["temp_mean"]).clip(lower=0)
    df["solar_de"] = df["de_north_shortwave_radiation"]
    df["solar_se"] = df["stockholm_shortwave_radiation"]
    for c in ["se_wind_power", "neighbour_wind_power", "heating_degrees", "solar_de"]:
        df[f"{c}_daymean"] = df.groupby("date")[c].transform("mean")  # level of the whole day

    # Calendar.
    df["dow"] = pd.to_datetime(df["date"]).dt.dayofweek
    df["is_holiday"] = df["date"].map(lambda d: d in swedish_holidays()).astype(int)
    dt = pd.to_datetime(df["date"])
    df["is_offday"] = ((df["dow"] >= 5) | (df["is_holiday"] == 1)).astype(int)
    doy = dt.dt.dayofyear
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return df.dropna(subset=["price", "price_d7", "d1_mean"])


FEATURES = [
    "hour", "dow", "is_offday", "is_holiday", "doy_sin", "doy_cos",
    "price_d1", "price_d2", "price_d7", "d1_mean", "d1_min", "d1_max", "d1_std",
    "se_wind_power", "neighbour_wind_power", "heating_degrees", "solar_de", "solar_se",
    "se_wind_power_daymean", "neighbour_wind_power_daymean", "heating_degrees_daymean",
    "solar_de_daymean",
] + [f"{l}_power" for l in SE_WIND + ["dk1_wind", "de_north"]]
