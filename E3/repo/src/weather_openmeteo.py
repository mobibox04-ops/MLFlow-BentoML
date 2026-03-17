import datetime as dt
from typing import Iterable

import pandas as pd
import requests


OPEN_METEO_FEATURE_MAP = {
    "temperature_2m": "meteo_temperature_2m_c",
    "relative_humidity_2m": "meteo_relative_humidity_2m_pct",
    "precipitation": "meteo_precipitation_mm",
    "wind_speed_10m": "meteo_wind_speed_10m_ms",
}

DEFAULT_OPEN_METEO_HOURLY = list(OPEN_METEO_FEATURE_MAP.keys())
OPEN_METEO_FEATURE_COLUMNS = list(OPEN_METEO_FEATURE_MAP.values())


def _parse_hourly_json(payload: dict, hourly_vars: list[str]) -> pd.DataFrame:
    hourly = payload.get("hourly", {}) if isinstance(payload, dict) else {}
    if "time" not in hourly:
        raise RuntimeError("Open-Meteo response missing 'hourly.time'.")

    data = {"timestamp": pd.to_datetime(hourly["time"], errors="coerce")}
    for var in hourly_vars:
        mapped = OPEN_METEO_FEATURE_MAP.get(var, f"meteo_{var}")
        data[mapped] = hourly.get(var, [])

    out = pd.DataFrame(data).dropna(subset=["timestamp"]).copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.tz_localize(None)
    return out


def fetch_open_meteo_archive(
    latitude: float,
    longitude: float,
    start_date: dt.date,
    end_date: dt.date,
    hourly_vars: Iterable[str] | None = None,
    timezone: str = "UTC",
    timeout: int = 30,
) -> pd.DataFrame:
    vars_list = list(hourly_vars or DEFAULT_OPEN_METEO_HOURLY)
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(vars_list),
        "timezone": timezone,
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
    }

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return _parse_hourly_json(r.json(), vars_list)


def fetch_open_meteo_forecast(
    latitude: float,
    longitude: float,
    hourly_vars: Iterable[str] | None = None,
    timezone: str = "UTC",
    forecast_days: int = 2,
    past_days: int = 2,
    timeout: int = 20,
) -> pd.DataFrame:
    vars_list = list(hourly_vars or DEFAULT_OPEN_METEO_HOURLY)
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(vars_list),
        "timezone": timezone,
        "forecast_days": int(forecast_days),
        "past_days": int(past_days),
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
    }

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return _parse_hourly_json(r.json(), vars_list)


def fetch_open_meteo_for_timestamp(
    latitude: float,
    longitude: float,
    timestamp: dt.datetime,
    hourly_vars: Iterable[str] | None = None,
    timezone: str = "UTC",
    recent_window_days: int = 2,
    timeout: int = 30,
) -> pd.DataFrame:
    """
    Deterministic weather fetch around a specific timestamp.
    - Historical timestamps -> archive API for the exact day.
    - Near-real-time timestamps -> forecast API with past/forecast window.
    """
    ts = pd.Timestamp(timestamp).tz_localize(None).to_pydatetime()
    today = dt.datetime.now().date()
    cutoff = today - dt.timedelta(days=int(recent_window_days))

    if ts.date() < cutoff:
        return fetch_open_meteo_archive(
            latitude=latitude,
            longitude=longitude,
            start_date=ts.date(),
            end_date=ts.date(),
            hourly_vars=hourly_vars,
            timezone=timezone,
            timeout=timeout,
        )

    return fetch_open_meteo_forecast(
        latitude=latitude,
        longitude=longitude,
        hourly_vars=hourly_vars,
        timezone=timezone,
        forecast_days=max(2, int(recent_window_days)),
        past_days=max(2, int(recent_window_days)),
        timeout=timeout,
    )


def merge_hourly_weather(df: pd.DataFrame, weather_df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    base = df.copy()
    wx = weather_df.copy()

    base_ts = pd.to_datetime(base[ts_col], errors="coerce")
    base["__wx_hour"] = base_ts.dt.floor("h")
    wx["__wx_hour"] = pd.to_datetime(wx["timestamp"], errors="coerce").dt.floor("h")

    cols = [c for c in wx.columns if c != "timestamp"]
    out = base.merge(wx[cols], on="__wx_hour", how="left")
    out = out.drop(columns=["__wx_hour"])
    return out


def pick_weather_row_for_timestamp(weather_df: pd.DataFrame, timestamp: dt.datetime) -> dict:
    if weather_df.empty:
        return {}
    ts = pd.Timestamp(timestamp).tz_localize(None)
    wx = weather_df.copy()
    wx["timestamp"] = pd.to_datetime(wx["timestamp"], errors="coerce").dt.tz_localize(None)
    wx = wx.dropna(subset=["timestamp"]).sort_values("timestamp")
    if wx.empty:
        return {}

    idx = (wx["timestamp"] - ts).abs().idxmin()
    row = wx.loc[idx]
    out = {}
    for c in OPEN_METEO_FEATURE_COLUMNS:
        if c in wx.columns and pd.notna(row[c]):
            out[c] = float(row[c])
    return out


def select_relevant_weather_features(
    sup: pd.DataFrame,
    weather_cols: list[str],
    target_col: str = "y",
    min_abs_corr: float = 0.05,
    max_features: int = 6,
) -> tuple[list[str], pd.DataFrame]:
    available = [c for c in weather_cols if c in sup.columns]
    if not available:
        return [], pd.DataFrame(columns=["feature", "corr_with_target", "abs_corr_with_target", "selected"])

    corr = (
        sup[available + [target_col]]
        .corr(numeric_only=True)[target_col]
        .drop(labels=[target_col], errors="ignore")
        .dropna()
    )
    report = corr.rename("corr_with_target").reset_index().rename(columns={"index": "feature"})
    report["abs_corr_with_target"] = report["corr_with_target"].abs()
    report = report.sort_values("abs_corr_with_target", ascending=False).reset_index(drop=True)

    selected = report[report["abs_corr_with_target"] >= float(min_abs_corr)]["feature"].tolist()
    selected = selected[: int(max_features)]
    report["selected"] = report["feature"].isin(selected)
    return selected, report
