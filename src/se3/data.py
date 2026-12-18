"""Download SE3 day-ahead prices and day-before weather forecasts."""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TZ = "Europe/Stockholm"
log = logging.getLogger(__name__)

PRICE_URL = "https://www.elprisetjustnu.se/api/v1/prices/{d:%Y}/{d:%m-%d}_SE3.json"
WEATHER_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

# Where the weather matters for Swedish prices: wind farms in each bidding zone,
# the neighbouring markets SE3 trades with, and the big demand centres.
LOCATIONS = {
    "se1_wind": (65.40, 20.80),    # Norrbotten (Markbygden)
    "se2_wind_w": (63.30, 14.50),  # Jämtland
    "se2_wind_e": (62.90, 17.40),  # Västernorrland
    "se3_wind": (58.30, 12.90),    # Västra Götaland
    "se4_wind": (55.80, 13.50),    # Skåne
    "dk1_wind": (56.00, 8.60),     # Jutland
    "de_north": (53.80, 9.00),     # northern Germany
    "stockholm": (59.33, 18.07),
    "goteborg": (57.71, 11.97),
}
# "_previous_day1" = the value forecast by the model run one day earlier,
# i.e. what a trader would have known before the noon auction.
WEATHER_VARS = ["wind_speed_100m_previous_day1", "temperature_2m_previous_day1",
                "shortwave_radiation_previous_day1"]


def _get_json(url: str, params: dict | None = None, tries: int = 5):
    for i in range(tries):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        time.sleep(2 ** i)
    r.raise_for_status()


def _price_day(d: date) -> Path | None:
    out = RAW / "prices" / f"{d:%Y-%m-%d}.json"
    if out.exists():
        return out
    data = _get_json(PRICE_URL.format(d=d))
    if data is None:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data))
    return out


def download_prices(start: date, end: date, workers: int = 4) -> None:
    days = [start + timedelta(i) for i in range((end - start).days + 1)]
    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(_price_day, days))
    log.info("Prices: %d/%d days", sum(g is not None for g in got), len(days))


def load_prices() -> pd.DataFrame:
    """Hourly SE3 price in EUR/MWh, indexed by local delivery hour.

    From 1 Oct 2025 the Nordic day-ahead market moved to 15-minute products;
    those are averaged to hourly so the whole series has one resolution.
    """
    rows = []
    for f in sorted((RAW / "prices").glob("*.json")):
        for r in json.loads(f.read_text()):
            rows.append((r["time_start"], r["EUR_per_kWh"] * 1000))
    df = pd.DataFrame(rows, columns=["time", "price"])
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(TZ)
    s = df.set_index("time")["price"].resample("1h").mean()
    return s.to_frame()


def download_weather(start: date, end: date, chunk_days: int = 90) -> None:
    out_dir = RAW / "weather"
    out_dir.mkdir(parents=True, exist_ok=True)
    lats = ",".join(str(v[0]) for v in LOCATIONS.values())
    lons = ",".join(str(v[1]) for v in LOCATIONS.values())
    s = start
    while s <= end:
        e = min(s + timedelta(chunk_days - 1), end)
        out = out_dir / f"{s:%Y-%m-%d}_{e:%Y-%m-%d}.json"
        if not out.exists():
            data = _get_json(WEATHER_URL, {
                "latitude": lats, "longitude": lons, "start_date": f"{s}", "end_date": f"{e}",
                "hourly": ",".join(WEATHER_VARS), "timezone": TZ, "wind_speed_unit": "ms"})
            out.write_text(json.dumps(data))
            log.info("Weather %s..%s", s, e)
        s = e + timedelta(1)


def load_weather() -> pd.DataFrame:
    frames = []
    for f in sorted((RAW / "weather").glob("*.json")):
        for name, loc in zip(LOCATIONS, json.loads(f.read_text())):
            h = loc["hourly"]
            df = pd.DataFrame({v.replace("_previous_day1", ""): h[v] for v in WEATHER_VARS})
            df["time"] = pd.to_datetime(h["time"])
            df["loc"] = name
            frames.append(df)
    w = pd.concat(frames)
    w = w.pivot_table(index="time", columns="loc",
                      values=["wind_speed_100m", "temperature_2m", "shortwave_radiation"])
    w.columns = [f"{loc}_{var}" for var, loc in w.columns]
    # Local wall-clock times: DST makes one hour ambiguous and one missing.
    w.index = w.index.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    return w[w.index.notna()].sort_index()
