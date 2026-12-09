"""Reproducible Irish grid demand and illustrative household tariff analysis."""

from __future__ import annotations

import argparse
import calendar
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "eirgrid_2025_15min.csv"
OUTPUT_DIR = ROOT / "outputs"
POWER_BI_DIR = OUTPUT_DIR / "power_bi"
API_URL = "https://www.smartgriddashboard.com/api/chart/"
SOURCE_PAGE = "https://www.smartgriddashboard.com/all/"
SOURCE_LICENSE = "https://www.smartgriddashboard.com/all/open-data-license/"
ZONE = "Europe/Dublin"
REGION = "ALL"
START_UTC = pd.Timestamp("2025-01-01T00:00:00Z")
END_UTC = pd.Timestamp("2026-01-01T00:00:00Z")
HOLDOUT_START = "2025-11-01"
VALIDATION_START = "2025-09-01"
FEATURE_COLUMNS = [
    "local_hour",
    "day_of_week",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "demand_lag_168h_mw",
    "demand_lag_336h_mw",
]

ANNUAL_HOUSEHOLD_KWH = 3600.0
FLEXIBLE_PEAK_SHARE = 0.25
SHIFT_SCENARIOS = (0.0, 0.10, 0.20)
HOUR_WEIGHTS = np.array(
    [
        0.22, 0.16, 0.14, 0.13, 0.13, 0.15, 0.23, 0.38,
        0.55, 0.40, 0.32, 0.30, 0.35, 0.32, 0.32, 0.34,
        0.42, 0.68, 0.85, 0.75, 0.55, 0.45, 0.35, 0.25,
    ],
    dtype=float,
)

TARIFFS = {
    "flat": {
        "name": "Illustrative flat rate",
        "standing_charge_eur_day": 0.70,
        "flat_rate_eur_kwh": 0.31,
        "day_rate_eur_kwh": None,
        "night_rate_eur_kwh": None,
        "peak_rate_eur_kwh": None,
        "bands": "All hours",
    },
    "day_night": {
        "name": "Illustrative day/night",
        "standing_charge_eur_day": 0.72,
        "flat_rate_eur_kwh": None,
        "day_rate_eur_kwh": 0.34,
        "night_rate_eur_kwh": 0.16,
        "peak_rate_eur_kwh": None,
        "bands": "Day 07:00-23:00; night 23:00-07:00",
    },
    "smart_tou": {
        "name": "Illustrative smart time-of-use",
        "standing_charge_eur_day": 0.70,
        "flat_rate_eur_kwh": None,
        "day_rate_eur_kwh": 0.31,
        "night_rate_eur_kwh": 0.14,
        "peak_rate_eur_kwh": 0.50,
        "bands": "Off-peak 23:00-07:00; peak 17:00-19:00; day otherwise",
    },
}


def _month_windows() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return 30-day windows covering calendar 2025 for the wind series."""
    last_day = END_UTC.date() - pd.Timedelta(days=1)
    window_start = START_UTC
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    while window_start.date() <= last_day:
        window_end = min(
            window_start + pd.Timedelta(days=29),
            pd.Timestamp(last_day, tz="UTC"),
        )
        windows.append((window_start, window_end))
        window_start = window_end + pd.Timedelta(days=1)
    return windows


def _week_windows() -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Use one-week demand requests; the API returned empty month results intermittently."""
    last_day = END_UTC.date() - pd.Timedelta(days=1)
    window_start = START_UTC
    windows: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    while window_start.date() <= last_day:
        window_end = min(
            window_start + pd.Timedelta(days=6),
            pd.Timestamp(last_day, tz="UTC"),
        )
        date_range = "day" if window_start == window_end else "week"
        windows.append((window_start, window_end, date_range))
        window_start = window_end + pd.Timedelta(days=1)
    return windows


def _fetch_chart(
    session: requests.Session,
    chart_type: str,
    area: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    date_range: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    params = {
        "region": REGION,
        "chartType": chart_type,
        "dateRange": date_range,
        "dateFrom": window_start.strftime("%d-%b-%Y"),
        "dateTo": window_end.strftime("%d-%b-%Y"),
        "areas": area,
    }
    last_error: Exception | None = None
    empty_responses = 0
    for attempt in range(3):
        try:
            response = session.get(API_URL, params=params, timeout=60)
            response.raise_for_status()
            payload = response.json()
            if "error" in payload:
                raise RuntimeError(f"EirGrid API error: {payload['error']}")
            rows = payload.get("Rows")
            if not isinstance(rows, list) or not rows:
                empty_responses += 1
                last_error = RuntimeError(
                    f"EirGrid returned no rows for {chart_type} ending {params['dateTo']}"
                )
                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))
                continue
            frame = pd.DataFrame.from_records(rows)
            required = {"EffectiveTime", "FieldName", "Region", "Value"}
            if not required.issubset(frame.columns):
                raise RuntimeError(
                    f"Unexpected EirGrid schema; required fields: {sorted(required)}"
                )
            expected_region = REGION
            if not frame["Region"].eq(expected_region).all():
                raise RuntimeError("API response mixed or changed geographic regions")
            frame["timestamp_utc"] = pd.to_datetime(
                frame["EffectiveTime"],
                format="%d-%b-%Y %H:%M:%S",
                errors="raise",
            ).dt.tz_localize("UTC")
            frame["value_mw"] = pd.to_numeric(frame["Value"], errors="coerce")
            frame["request_end_utc"] = window_end
            result = frame[["timestamp_utc", "FieldName", "value_mw", "request_end_utc"]]
            return result, {
                "series": chart_type,
                "window_start": window_start.date().isoformat(),
                "window_end": window_end.date().isoformat(),
                "date_range": date_range,
                "status": "ok",
                "rows_returned": len(result),
            }
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
    if empty_responses == 3:
        print(
            f"WARNING: EirGrid returned an empty {chart_type} window "
            f"{window_start.date()} to {window_end.date()} after three attempts."
        )
        return (
            pd.DataFrame(
                columns=["timestamp_utc", "FieldName", "value_mw", "request_end_utc"]
            ),
            {
                "series": chart_type,
                "window_start": window_start.date().isoformat(),
                "window_end": window_end.date().isoformat(),
                "date_range": date_range,
                "status": "empty_after_retries",
                "rows_returned": 0,
            },
        )
    raise RuntimeError(
        f"Could not retrieve {chart_type} ending {window_end.date()}: {last_error}"
    ) from last_error


def _deduplicate_series(frame: pd.DataFrame, value_column: str) -> tuple[pd.DataFrame, int]:
    frame = frame.dropna(subset=["timestamp_utc"]).copy()
    duplicates = int(frame["timestamp_utc"].duplicated(keep="first").sum())
    distinct_values = frame.groupby("timestamp_utc")["value_mw"].nunique(dropna=True)
    conflicts = int((distinct_values > 1).sum())
    if conflicts:
        raise RuntimeError(
            f"Conflicting overlapping API values for {conflicts} timestamps in {value_column}"
        )
    return (
        frame.drop_duplicates("timestamp_utc", keep="last")
        .set_index("timestamp_utc")["value_mw"]
        .rename(value_column)
        .sort_index()
        .to_frame(),
        duplicates,
    )


def download_source_data() -> tuple[pd.DataFrame, dict[str, int | None], pd.DataFrame]:
    session = requests.Session()
    session.headers.update(
        {
            "Eirgrid-Content-Request": "Nextjs",
            "User-Agent": "irish-grid-demand-tariff-analysis/1.0",
        }
    )
    demand_frames: list[pd.DataFrame] = []
    wind_frames: list[pd.DataFrame] = []
    window_status: list[dict[str, object]] = []
    demand_windows = _week_windows()
    wind_windows = _month_windows()

    for number, (window_start, window_end, date_range) in enumerate(demand_windows):
        print(
            f"Downloading official demand window {window_start.date()} to "
            f"{window_end.date()} ({number + 1}/{len(demand_windows)})"
        )
        demand_frame, demand_status = _fetch_chart(
            session,
            "demand",
            "demandactual",
            window_start,
            window_end,
            date_range,
        )
        demand_frames.append(demand_frame)
        window_status.append(demand_status)
        time.sleep(2.0)

    for number, (window_start, window_end) in enumerate(wind_windows):
        print(
            f"Downloading official wind window {window_start.date()} to "
            f"{window_end.date()} ({number + 1}/{len(wind_windows)})"
        )
        wind_frame, wind_status = _fetch_chart(
            session,
            "wind",
            "windactual",
            window_start,
            window_end,
            "month",
        )
        wind_frames.append(wind_frame)
        window_status.append(wind_status)
        time.sleep(2.0)

    status_frame = pd.DataFrame(window_status)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not any(not frame.empty for frame in demand_frames):
        status_frame.to_csv(OUTPUT_DIR / "source_window_status.csv", index=False)
        raise RuntimeError("The EirGrid API returned no demand rows in any requested window.")
    if not any(not frame.empty for frame in wind_frames):
        status_frame.to_csv(OUTPUT_DIR / "source_window_status.csv", index=False)
        raise RuntimeError("The EirGrid API returned no wind rows in any requested window.")
    demand_rows = pd.concat([frame for frame in demand_frames if not frame.empty], ignore_index=True)
    wind_rows = pd.concat([frame for frame in wind_frames if not frame.empty], ignore_index=True)
    demand_rows = demand_rows.loc[
        demand_rows["FieldName"].eq("SYSTEM_DEMAND")
        & demand_rows["timestamp_utc"].between(START_UTC, END_UTC, inclusive="left")
    ]
    wind_rows = wind_rows.loc[
        wind_rows["FieldName"].eq("WIND_ACTUAL")
        & wind_rows["timestamp_utc"].between(START_UTC, END_UTC, inclusive="left")
    ]
    demand, demand_duplicates = _deduplicate_series(demand_rows, "demand_mw")
    wind, wind_duplicates = _deduplicate_series(wind_rows, "wind_mw")
    status_frame["duplicate_rows_deduplicated"] = 0
    status_frame.loc[
        status_frame["series"].eq("demand"), "duplicate_rows_deduplicated"
    ] = demand_duplicates
    status_frame.loc[
        status_frame["series"].eq("wind"), "duplicate_rows_deduplicated"
    ] = wind_duplicates
    raw = demand.join(wind, how="outer").reset_index()
    raw["timestamp_utc"] = raw["timestamp_utc"].map(lambda value: value.isoformat())
    raw.to_csv(RAW_FILE, index=False)
    status_frame.to_csv(OUTPUT_DIR / "source_window_status.csv", index=False)
    return (
        raw.assign(timestamp_utc=pd.to_datetime(raw["timestamp_utc"], utc=True)),
        {
            "demand_overlap_rows": demand_duplicates,
            "wind_overlap_rows": wind_duplicates,
        },
        status_frame,
    )


def load_raw_data(
    refresh: bool,
) -> tuple[pd.DataFrame, dict[str, int | None], pd.DataFrame]:
    if refresh or not RAW_FILE.exists():
        return download_source_data()
    frame = pd.read_csv(RAW_FILE, parse_dates=["timestamp_utc"])
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    status_file = OUTPUT_DIR / "source_window_status.csv"
    status = pd.read_csv(status_file) if status_file.exists() else pd.DataFrame()
    overlaps: dict[str, int | None] = {
        "demand_overlap_rows": None,
        "wind_overlap_rows": None,
    }
    if not status.empty and "duplicate_rows_deduplicated" in status:
        for series_name, key in (
            ("demand", "demand_overlap_rows"),
            ("wind", "wind_overlap_rows"),
        ):
            matches = status.loc[
                status["series"].eq(series_name), "duplicate_rows_deduplicated"
            ]
            if not matches.empty:
                overlaps[key] = int(matches.iloc[0])
    return frame, overlaps, status


def _hourly_mean(raw: pd.DataFrame, column: str, expected: pd.DatetimeIndex) -> pd.DataFrame:
    series = raw.set_index("timestamp_utc")[column].sort_index()
    grouped = series.resample("1h").agg(["mean", "count"])
    grouped = grouped.reindex(expected)
    grouped.loc[grouped["count"].ne(4), "mean"] = np.nan
    return grouped.rename(columns={"mean": column, "count": f"{column}_quarter_hours"})


def build_hourly_data(
    raw: pd.DataFrame,
    overlap_rows: dict[str, int | None],
    source_status: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = raw.copy()
    raw["timestamp_utc"] = pd.to_datetime(raw["timestamp_utc"], utc=True)
    raw = raw.loc[raw["timestamp_utc"].between(START_UTC, END_UTC, inclusive="left")]
    expected_15min = pd.date_range(START_UTC, END_UTC, freq="15min", inclusive="left")
    expected_hourly = pd.date_range(START_UTC, END_UTC, freq="1h", inclusive="left")
    raw = raw.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")
    demand_hourly = _hourly_mean(raw, "demand_mw", expected_hourly)
    wind_hourly = _hourly_mean(raw, "wind_mw", expected_hourly)
    hourly = demand_hourly.join(wind_hourly)
    local = hourly.index.tz_convert(ZONE)
    hourly["local_datetime"] = local
    hourly["local_date"] = local.strftime("%Y-%m-%d")
    hourly["local_hour"] = local.hour
    hourly["day_of_week"] = local.dayofweek
    hourly["day_type"] = np.where(local.dayofweek < 5, "Weekday", "Weekend")
    hourly["month"] = local.month
    hourly["season"] = pd.cut(
        local.month,
        bins=[0, 2, 5, 8, 11, 12],
        labels=["Winter", "Spring", "Summer", "Autumn", "Winter"],
        ordered=False,
    ).astype(str)

    indexed = raw.set_index("timestamp_utc")
    quality_rows: list[dict[str, object]] = []
    expected_dates = pd.date_range(
        START_UTC.normalize(), END_UTC.normalize(), freq="D", inclusive="left"
    )
    gap_frames: list[pd.DataFrame] = []
    for series_name in ("demand_mw", "wind_mw"):
        overlap_key = (
            "demand_overlap_rows" if series_name == "demand_mw" else "wind_overlap_rows"
        )
        duplicate_count: int | str | None = overlap_rows.get(overlap_key)
        if duplicate_count is None:
            duplicate_count = "not recorded in cached source metadata"
        observed = indexed[series_name].dropna().index
        missing_15min = expected_15min.difference(observed)
        incomplete_hours = int(hourly[f"{series_name}_quarter_hours"].ne(4).sum())
        missing_dates = sorted({timestamp.strftime("%Y-%m-%d") for timestamp in missing_15min})
        observed_by_date = (
            pd.Series(1, index=observed.floor("D"))
            .groupby(level=0)
            .sum()
            .reindex(expected_dates, fill_value=0)
        )
        gap_frames.append(
            pd.DataFrame(
                {
                    "utc_date": expected_dates.strftime("%Y-%m-%d"),
                    "series": series_name,
                    "expected_15min_intervals": 96,
                    "observed_15min_intervals": observed_by_date.to_numpy(),
                    "missing_15min_intervals": 96 - observed_by_date.to_numpy(),
                }
            ).loc[lambda frame: frame["missing_15min_intervals"].gt(0)]
        )
        quality_rows.extend(
            [
                {
                    "check": f"{series_name}_interval_coverage",
                    "value": len(observed),
                    "details": f"Expected {len(expected_15min)} UTC 15-minute intervals",
                },
                {
                    "check": f"{series_name}_missing_15min_intervals",
                    "value": len(missing_15min),
                    "details": "No imputation; sample missing UTC dates: "
                    + ", ".join(missing_dates[:20]),
                },
                {
                    "check": f"{series_name}_incomplete_hours",
                    "value": incomplete_hours,
                    "details": "Forecasting uses only hours containing all four 15-minute readings",
                },
                {
                    "check": f"{series_name}_duplicate_overlap_rows",
                    "value": duplicate_count,
                    "details": "Repeated timestamp rows are checked for conflicting values before de-duplication",
                },
            ]
        )

    for date_text in ("2025-03-30", "2025-10-26"):
        day_start = pd.Timestamp(date_text, tz="UTC")
        day_end = day_start + pd.Timedelta(days=1)
        day_mask = raw["timestamp_utc"].between(day_start, day_end, inclusive="left")
        demand_count = int((day_mask & raw["demand_mw"].notna()).sum())
        wind_count = int((day_mask & raw["wind_mw"].notna()).sum())
        quality_rows.append(
            {
                "check": f"source_intervals_on_{date_text}_UTC",
                "value": f"demand={demand_count}; wind={wind_count}",
                "details": "Observed record counts after interpreting the API timestamps as UTC; "
                "these counts do not establish the source timezone.",
            }
        )
    quality_rows.append(
        {
            "check": "source_time_interpretation",
            "value": "UTC",
            "details": "EffectiveTime is timezone-naive and the published chart page does not "
            "specify a timezone. UTC is an analysis assumption that requires confirmation with EirGrid.",
        }
    )
    if source_status is not None and not source_status.empty:
        for series_name in ("demand", "wind"):
            subset = source_status.loc[source_status["series"].eq(series_name)]
            empty_count = int(subset["status"].eq("empty_after_retries").sum())
            quality_rows.append(
                {
                    "check": f"{series_name}_empty_api_windows",
                    "value": empty_count,
                    "details": "See outputs/source_window_status.csv; empty responses are not imputed.",
                }
            )
    quality = pd.DataFrame(quality_rows)
    gaps = pd.concat(gap_frames, ignore_index=True)
    return hourly, quality, gaps


def build_features(demand: pd.Series) -> pd.DataFrame:
    demand = demand.sort_index()
    index = demand.index
    if index.tz is None:
        raise ValueError("Demand index must be timezone-aware UTC")
    if str(index.tz) != "UTC":
        demand = demand.tz_convert("UTC")
        index = demand.index

    local = index.tz_convert(ZONE)
    lag_168_index = index - pd.Timedelta(hours=168)
    lag_336_index = index - pd.Timedelta(hours=336)
    issue_local = local.normalize() - pd.DateOffset(days=1) + pd.Timedelta(hours=18)
    issue_utc = issue_local.tz_convert("UTC")
    if not (lag_168_index <= issue_utc).all() or not (lag_336_index <= issue_utc).all():
        raise AssertionError("A lagged demand feature is not available at forecast issuance")

    hour = local.hour.to_numpy()
    day_of_year = local.dayofyear.to_numpy()
    frame = pd.DataFrame(index=index)
    frame["actual_demand_mw"] = demand.to_numpy()
    frame["local_hour"] = hour
    frame["day_of_week"] = local.dayofweek.to_numpy()
    frame["is_weekend"] = (local.dayofweek >= 5).astype(int)
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    frame["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    frame["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    frame["demand_lag_168h_mw"] = demand.reindex(lag_168_index).to_numpy()
    frame["demand_lag_336h_mw"] = demand.reindex(lag_336_index).to_numpy()
    frame["forecast_issue_utc"] = issue_utc
    frame["local_date"] = local.strftime("%Y-%m-%d")
    return frame


def _score(actual: pd.Series, predicted: pd.Series, model_name: str, period: str) -> dict:
    return {
        "period": period,
        "model": model_name,
        "n_hours": len(actual),
        "mae_mw": float(mean_absolute_error(actual, predicted)),
        "rmse_mw": float(np.sqrt(mean_squared_error(actual, predicted))),
        "first_local_date": str(actual.index[0].tz_convert(ZONE).date()),
        "last_local_date": str(actual.index[-1].tz_convert(ZONE).date()),
    }


def fit_and_forecast(hourly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    demand = hourly["demand_mw"].dropna()
    if len(demand) < 24 * 100:
        raise RuntimeError(
            f"Only {len(demand)} complete demand hours are available; "
            "at least 2,400 are required for the planned chronological evaluation."
        )
    features = build_features(demand)
    usable = features.dropna(subset=FEATURE_COLUMNS + ["actual_demand_mw"])
    local_dates = pd.to_datetime(usable["local_date"])
    validation_mask = (local_dates >= VALIDATION_START) & (local_dates < HOLDOUT_START)
    holdout_mask = local_dates >= HOLDOUT_START
    train_mask = local_dates < VALIDATION_START
    final_train_mask = local_dates < HOLDOUT_START
    if not train_mask.any() or not validation_mask.any() or not holdout_mask.any():
        raise RuntimeError("Chronological train, validation, or holdout window is empty")

    validation_model = HistGradientBoostingRegressor(
        max_iter=160,
        max_leaf_nodes=15,
        learning_rate=0.08,
        l2_regularization=1.0,
        random_state=42,
    )
    validation_model.fit(
        usable.loc[train_mask, FEATURE_COLUMNS],
        usable.loc[train_mask, "actual_demand_mw"],
    )
    validation = usable.loc[validation_mask].copy()
    validation["baseline_forecast_mw"] = validation["demand_lag_168h_mw"]
    validation["model_forecast_mw"] = validation_model.predict(
        validation[FEATURE_COLUMNS]
    )

    final_model = HistGradientBoostingRegressor(
        max_iter=160,
        max_leaf_nodes=15,
        learning_rate=0.08,
        l2_regularization=1.0,
        random_state=42,
    )
    final_model.fit(
        usable.loc[final_train_mask, FEATURE_COLUMNS],
        usable.loc[final_train_mask, "actual_demand_mw"],
    )
    holdout = usable.loc[holdout_mask].copy()
    holdout["baseline_forecast_mw"] = holdout["demand_lag_168h_mw"]
    holdout["model_forecast_mw"] = final_model.predict(holdout[FEATURE_COLUMNS])
    holdout["baseline_abs_error_mw"] = (
        holdout["actual_demand_mw"] - holdout["baseline_forecast_mw"]
    ).abs()
    holdout["model_abs_error_mw"] = (
        holdout["actual_demand_mw"] - holdout["model_forecast_mw"]
    ).abs()
    holdout["baseline_squared_error_mw2"] = (
        holdout["actual_demand_mw"] - holdout["baseline_forecast_mw"]
    ) ** 2
    holdout["model_squared_error_mw2"] = (
        holdout["actual_demand_mw"] - holdout["model_forecast_mw"]
    ) ** 2

    metric_rows = []
    for period, frame in (("validation", validation), ("holdout", holdout)):
        actual = frame["actual_demand_mw"]
        metric_rows.append(_score(actual, frame["baseline_forecast_mw"], "previous_week_same_utc_hour", period))
        metric_rows.append(_score(actual, frame["model_forecast_mw"], "hist_gradient_boosting", period))
    metrics = pd.DataFrame(metric_rows)
    holdout_metrics = metrics.loc[metrics["period"].eq("holdout")].set_index("model")
    baseline_mae = holdout_metrics.loc["previous_week_same_utc_hour", "mae_mw"]
    model_mae = holdout_metrics.loc["hist_gradient_boosting", "mae_mw"]
    reduction = (baseline_mae - model_mae) / baseline_mae * 100

    holdout.index.name = "timestamp_utc"
    holdout["timestamp_local"] = holdout.index.tz_convert(ZONE).map(lambda value: value.isoformat())
    holdout["local_hour"] = holdout.index.tz_convert(ZONE).hour
    holdout["local_date"] = holdout.index.tz_convert(ZONE).strftime("%Y-%m-%d")
    holdout["forecast_issue_utc"] = pd.to_datetime(
        holdout["forecast_issue_utc"], utc=True
    ).map(lambda value: value.isoformat())
    by_hour = (
        holdout.groupby("local_hour", as_index=False)
        .agg(
            model_mae_mw=("model_abs_error_mw", "mean"),
            baseline_mae_mw=("baseline_abs_error_mw", "mean"),
            n_hours=("actual_demand_mw", "count"),
        )
        .sort_values("model_mae_mw", ascending=False)
    )
    daily_error = (
        holdout.groupby("local_date", as_index=False)
        .agg(
            model_mae_mw=("model_abs_error_mw", "mean"),
            baseline_mae_mw=("baseline_abs_error_mw", "mean"),
            n_hours=("actual_demand_mw", "count"),
        )
        .sort_values("model_mae_mw", ascending=False)
    )
    summary = {
        "holdout_start": str(holdout["local_date"].min()),
        "holdout_end": str(holdout["local_date"].max()),
        "validation_start": str(validation["local_date"].min()),
        "validation_end": str(validation["local_date"].max()),
        "baseline_holdout_mae_mw": float(baseline_mae),
        "baseline_holdout_rmse_mw": float(
            holdout_metrics.loc["previous_week_same_utc_hour", "rmse_mw"]
        ),
        "model_holdout_mae_mw": float(model_mae),
        "model_holdout_rmse_mw": float(
            holdout_metrics.loc["hist_gradient_boosting", "rmse_mw"]
        ),
        "mae_reduction_percent": float(reduction),
        "holdout_hours": int(len(holdout)),
        "holdout_expected_hours": len(
            pd.date_range(
                pd.Timestamp(HOLDOUT_START, tz=ZONE),
                pd.Timestamp("2026-01-01", tz=ZONE),
                freq="h",
                inclusive="left",
            )
        ),
        "validation_expected_hours": len(
            pd.date_range(
                pd.Timestamp(VALIDATION_START, tz=ZONE),
                pd.Timestamp(HOLDOUT_START, tz=ZONE),
                freq="h",
                inclusive="left",
            )
        ),
        "holdout_coverage_percent": float(
            len(holdout)
            / len(
                pd.date_range(
                    pd.Timestamp(HOLDOUT_START, tz=ZONE),
                    pd.Timestamp("2026-01-01", tz=ZONE),
                    freq="h",
                    inclusive="left",
                )
            )
            * 100
        ),
        "validation_coverage_percent": float(
            len(validation)
            / len(
                pd.date_range(
                    pd.Timestamp(VALIDATION_START, tz=ZONE),
                    pd.Timestamp(HOLDOUT_START, tz=ZONE),
                    freq="h",
                    inclusive="left",
                )
            )
            * 100
        ),
        "highest_model_error_local_hour": int(by_hour.iloc[0]["local_hour"]),
        "highest_model_error_local_date": str(daily_error.iloc[0]["local_date"]),
        "max_hourly_model_mae_mw": float(by_hour.iloc[0]["model_mae_mw"]),
    }
    export_columns = [
        "actual_demand_mw",
        "baseline_forecast_mw",
        "model_forecast_mw",
        "baseline_abs_error_mw",
        "model_abs_error_mw",
        "baseline_squared_error_mw2",
        "model_squared_error_mw2",
        "local_date",
        "local_hour",
        "timestamp_local",
        "forecast_issue_utc",
    ]
    return holdout[export_columns].reset_index(), metrics, {
        "summary": summary,
        "by_hour": by_hour,
        "daily_error": daily_error,
    }


def _hourly_tariff_rate(plan_id: str, hour: int) -> tuple[float, str]:
    plan = TARIFFS[plan_id]
    if plan_id == "flat":
        return float(plan["flat_rate_eur_kwh"]), "flat"
    if hour < 7 or hour >= 23:
        return float(plan["night_rate_eur_kwh"]), "off_peak"
    if plan_id == "smart_tou" and 17 <= hour < 19:
        return float(plan["peak_rate_eur_kwh"]), "peak"
    return float(plan["day_rate_eur_kwh"]), "day"


def calculate_tariffs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily_kwh = ANNUAL_HOUSEHOLD_KWH / 365.0
    baseline_profile = HOUR_WEIGHTS / HOUR_WEIGHTS.sum() * daily_kwh
    peak_hours = np.array([17, 18])
    off_peak_hours = np.array([hour for hour in range(24) if hour < 7 or hour >= 23])
    peak_kwh = float(baseline_profile[peak_hours].sum())
    flexible_cap_kwh = peak_kwh * FLEXIBLE_PEAK_SHARE
    scenario_rows: list[dict[str, object]] = []
    hourly_rows: list[dict[str, object]] = []

    for requested in SHIFT_SCENARIOS:
        requested_kwh = peak_kwh * requested
        shifted_kwh = min(requested_kwh, flexible_cap_kwh)
        profile = baseline_profile.copy()
        if peak_kwh:
            profile[peak_hours] *= (peak_kwh - shifted_kwh) / peak_kwh
        off_peak_total = float(baseline_profile[off_peak_hours].sum())
        if off_peak_total > 0:
            profile[off_peak_hours] += (
                baseline_profile[off_peak_hours] * shifted_kwh / off_peak_total
            )
        else:
            profile[off_peak_hours] += shifted_kwh / len(off_peak_hours)
        if not np.isclose(profile.sum(), daily_kwh, atol=1e-10):
            raise AssertionError("Household kWh changed during the shift")
        if shifted_kwh > flexible_cap_kwh + 1e-10:
            raise AssertionError("Requested shift exceeded the flexible peak-use cap")

        for plan_id, plan in TARIFFS.items():
            energy_cost_day = 0.0
            for hour, kwh in enumerate(profile):
                rate, band = _hourly_tariff_rate(plan_id, hour)
                energy_cost_day += float(kwh) * rate
                hourly_rows.append(
                    {
                        "tariff_id": plan_id,
                        "tariff_name": plan["name"],
                        "requested_shift_percent": int(requested * 100),
                        "actual_shift_percent_of_peak": (
                            shifted_kwh / peak_kwh * 100 if peak_kwh else 0
                        ),
                        "local_hour": hour,
                        "time_band": band,
                        "consumption_kwh_per_day": float(kwh),
                        "rate_eur_per_kwh": rate,
                        "energy_cost_eur_per_day": float(kwh) * rate,
                    }
                )
            annual_energy = energy_cost_day * 365
            standing = float(plan["standing_charge_eur_day"]) * 365
            annual_bill = annual_energy + standing
            scenario_rows.append(
                {
                    "tariff_id": plan_id,
                    "tariff_name": plan["name"],
                    "requested_shift_percent": int(requested * 100),
                    "actual_shift_percent_of_peak": (
                        shifted_kwh / peak_kwh * 100 if peak_kwh else 0
                    ),
                    "flexible_peak_cap_percent": FLEXIBLE_PEAK_SHARE * 100,
                    "peak_kwh_before_per_day": peak_kwh,
                    "peak_kwh_after_per_day": float(profile[peak_hours].sum()),
                    "requested_shift_kwh_per_day": requested_kwh,
                    "shifted_kwh_per_day": shifted_kwh,
                    "annual_consumption_kwh": float(profile.sum() * 365),
                    "annual_energy_cost_eur": annual_energy,
                    "annual_standing_charge_eur": standing,
                    "annual_bill_eur": annual_bill,
                }
            )

    scenarios = pd.DataFrame(scenario_rows)
    if not np.allclose(
        scenarios["annual_consumption_kwh"], ANNUAL_HOUSEHOLD_KWH, atol=1e-8
    ):
        raise AssertionError("Annual household consumption does not reconcile to 3,600 kWh")
    if not np.allclose(
        scenarios["annual_bill_eur"],
        scenarios["annual_energy_cost_eur"] + scenarios["annual_standing_charge_eur"],
        atol=1e-8,
    ):
        raise AssertionError("Annual tariff bills do not reconcile to energy plus standing charges")
    scenarios["cost_rank_for_shift"] = scenarios.groupby(
        "requested_shift_percent"
    )["annual_bill_eur"].rank(method="min").astype(int)
    scenarios["is_lowest_cost"] = scenarios["cost_rank_for_shift"].eq(1)
    best = (
        scenarios.loc[scenarios["is_lowest_cost"]]
        .sort_values("requested_shift_percent")
        .reset_index(drop=True)
    )

    tariff_assumptions = pd.DataFrame(
        [
            {
                "tariff_id": plan_id,
                "tariff_name": plan["name"],
                "time_bands_local": plan["bands"],
                "flat_rate_eur_per_kwh": plan["flat_rate_eur_kwh"],
                "day_rate_eur_per_kwh": plan["day_rate_eur_kwh"],
                "night_rate_eur_per_kwh": plan["night_rate_eur_kwh"],
                "peak_rate_eur_per_kwh": plan["peak_rate_eur_kwh"],
                "standing_charge_eur_per_day": plan["standing_charge_eur_day"],
                "tax_assumption": "Illustrative rates and standing charge are assumed all-in; no separate tax or levy is added.",
                "source_type": "Illustrative; not a current supplier offer",
            }
            for plan_id, plan in TARIFFS.items()
        ]
    )
    return scenarios, best, pd.DataFrame(hourly_rows), tariff_assumptions


def _save_profiles(hourly: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    complete = hourly.dropna(subset=["demand_mw", "wind_mw"]).copy()
    profiles = (
        complete.groupby(["day_type", "local_hour"], as_index=False)["demand_mw"]
        .mean()
        .rename(columns={"demand_mw": "mean_demand_mw"})
    )
    profiles.to_csv(OUTPUT_DIR / "weekday_weekend_profiles.csv", index=False)
    seasonal = (
        complete.groupby(["season", "month"], as_index=False)
        .agg(mean_demand_mw=("demand_mw", "mean"), mean_wind_mw=("wind_mw", "mean"))
        .sort_values("month")
    )
    seasonal.to_csv(OUTPUT_DIR / "seasonal_profiles.csv", index=False)
    correlation = float(complete["demand_mw"].corr(complete["wind_mw"]))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for day_type, subset in profiles.groupby("day_type"):
        axes[0].plot(
            subset["local_hour"],
            subset["mean_demand_mw"],
            marker="o",
            label=day_type,
        )
    axes[0].set(title="Typical demand by local hour", xlabel="Local hour (Europe/Dublin)", ylabel="Mean demand (MW)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    demand_line, = axes[1].plot(
        seasonal["month"], seasonal["mean_demand_mw"], marker="o", label="Demand"
    )
    axes[1].set(title="Monthly mean demand", xlabel="Month", ylabel="Mean demand (MW)")
    axes[1].set_xticks(range(1, 13))
    axes[1].grid(alpha=0.25)
    wind_axis = axes[1].twinx()
    wind_line, = wind_axis.plot(
        seasonal["month"], seasonal["mean_wind_mw"], color="tab:green", marker="s", label="Wind"
    )
    wind_axis.set_ylabel("Mean wind generation (MW)")
    axes[1].legend(handles=[demand_line, wind_line], loc="upper right")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.text(
        0.01,
        0.008,
        "Source: EirGrid Group Smart Grid Dashboard. Supported by EirGrid Group Data.",
        fontsize=8,
    )
    fig.savefig(OUTPUT_DIR / "demand_profiles.png", dpi=160)
    plt.close(fig)

    sample = complete.sample(min(1500, len(complete)), random_state=42)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(sample["wind_mw"], sample["demand_mw"], alpha=0.25, s=12)
    if len(sample) > 1:
        slope, intercept = np.polyfit(sample["wind_mw"], sample["demand_mw"], 1)
        x_values = np.linspace(sample["wind_mw"].min(), sample["wind_mw"].max(), 100)
        ax.plot(x_values, slope * x_values + intercept, color="tab:red")
    ax.set(
        title=f"Hourly demand and wind (descriptive; r={correlation:.3f})",
        xlabel="Mean wind generation (MW)",
        ylabel="Mean demand (MW)",
    )
    ax.grid(alpha=0.2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.text(
        0.01,
        0.008,
        "Source: EirGrid Group Smart Grid Dashboard. Supported by EirGrid Group Data.",
        fontsize=8,
    )
    fig.savefig(OUTPUT_DIR / "demand_wind_relationship.png", dpi=160)
    plt.close(fig)
    return profiles, correlation


def _save_forecast_chart(forecast: pd.DataFrame, errors: dict) -> None:
    plot = forecast.copy()
    plot["timestamp_utc"] = pd.to_datetime(plot["timestamp_utc"], utc=True)
    plot = plot.sort_values("timestamp_utc")
    plot["plot_timestamp_local"] = pd.to_datetime(
        plot["timestamp_local"], utc=True
    ).dt.tz_convert(ZONE)
    first_days = plot["local_date"].drop_duplicates().head(14).tolist()
    two_weeks = plot.loc[plot["local_date"].isin(first_days)]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(two_weeks["plot_timestamp_local"], two_weeks["actual_demand_mw"], label="Actual", linewidth=1.4)
    axes[0].plot(two_weeks["plot_timestamp_local"], two_weeks["model_forecast_mw"], label="Regression", linewidth=1.1)
    axes[0].plot(two_weeks["plot_timestamp_local"], two_weeks["baseline_forecast_mw"], label="Previous week", linewidth=1.0, alpha=0.8)
    axes[0].set(title="Holdout: actual versus day-ahead estimates (first 14 local days)", ylabel="Demand (MW)")
    axes[0].legend(ncol=3)
    axes[0].grid(alpha=0.25)
    daily_error = errors["daily_error"].sort_values("local_date")
    daily_dates = pd.to_datetime(daily_error["local_date"])
    axes[1].plot(daily_dates, daily_error["model_mae_mw"], label="Regression MAE")
    axes[1].plot(daily_dates, daily_error["baseline_mae_mw"], label="Baseline MAE")
    axes[1].set(title="Daily mean absolute error across the holdout", ylabel="MAE (MW)", xlabel="Local date")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=3))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.text(
        0.01,
        0.008,
        "Source: EirGrid Group Smart Grid Dashboard. Supported by EirGrid Group Data.",
        fontsize=8,
    )
    fig.savefig(OUTPUT_DIR / "forecast_chart.png", dpi=160)
    plt.close(fig)


def _save_tariff_chart(scenarios: pd.DataFrame) -> None:
    pivot = scenarios.pivot(
        index="requested_shift_percent", columns="tariff_name", values="annual_bill_eur"
    )
    ax = pivot.plot(kind="bar", figsize=(12, 5), rot=0)
    ax.set(
        title="Illustrative annual household bill by plan and peak-use shift",
        xlabel="Requested peak-use shift to off-peak (%)",
        ylabel="Estimated annual bill (€)",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Illustrative plan", loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.figure.tight_layout(rect=(0, 0, 0.70, 1))
    ax.figure.savefig(OUTPUT_DIR / "tariff_chart.png", dpi=160)
    plt.close(ax.figure)


def _write_research_brief(
    summary: dict,
    best: pd.DataFrame,
    correlation: float,
    quality: pd.DataFrame,
) -> None:
    missing = quality.loc[quality["check"].eq("demand_mw_missing_15min_intervals"), "value"]
    missing_count = int(missing.iloc[0]) if not missing.empty else -1
    coverage = (1 - missing_count / (365 * 24 * 4)) * 100
    best_lines = "\n".join(
        f"| {int(row.requested_shift_percent)}% | {row.tariff_name} | "
        f"€{row.annual_bill_eur:,.2f} |"
        for row in best.itertuples()
    )
    result = (
        "improved"
        if summary["mae_reduction_percent"] >= 0
        else "underperformed"
    )
    text = f"""# Research brief — Irish Grid Demand and Illustrative Tariffs

## Questions
Can one regression model improve on a previous-week same-UTC-hour demand baseline? How do demand and wind vary over time? How does shifting a separate illustrative household profile change estimated bills?

## Data provenance and coverage
System demand and estimated wind generation are from EirGrid Group's Smart Grid Dashboard, **All Island** region (`REGION=ALL`). The dashboard reports 15-minute observations in MW. Demand is queried in one-week windows and wind in 30-day windows for 1 January–31 December 2025; the source timestamps have no explicit timezone suffix. This analysis interprets them as UTC for alignment, but this has not been verified by EirGrid. Confirm the convention with the source owner before operational use. Reuse is permitted under the dashboard Open Data Licence with attribution: “Supported by EirGrid Group Data.” Raw source files are downloaded locally and excluded from version control.

The pipeline observed {missing_count:,} missing demand 15-minute intervals ({coverage:.1f}% interval coverage) across the calendar-year grid. These are reported, not imputed; incomplete UTC hours are excluded. The hourly analysis aligns demand and wind on UTC timestamps and uses Europe/Dublin for local profiles and tariff hours. Demand is production needed for national consumption including system losses, net of generators' requirements; wind is an estimate. Their association is descriptive, not causal.

## Forecast design and measured results
The fixed issuance time is 18:00 Europe/Dublin on the preceding local day. The target is each hour of the following local calendar day (23/24/25 hours around DST). Features are target calendar fields plus demand at 168 and 336 UTC hours before each target; both lags are checked against issuance time. No future generation enters the forecast. One `HistGradientBoostingRegressor` specification is evaluated on the Sep–Oct validation window and refit through 31 October for the untouched 1 November–31 December holdout. The comparator is demand exactly 168 UTC hours earlier. Both are scored on the same {summary['holdout_hours']:,} holdout timestamps ({summary['holdout_coverage_percent']:.1f}% of the expected holdout hours). The scored holdout observations run from {summary['holdout_start']} through {summary['holdout_end']}; the observed holdout coverage is incomplete. Validation used {summary['validation_coverage_percent']:.1f}% of its expected hours. These small, gappy windows make the model comparison exploratory rather than a reliable annual performance estimate.

| Holdout model | MAE (MW) | RMSE (MW) |
|---|---:|---:|
| Previous-week baseline | {summary['baseline_holdout_mae_mw']:.2f} | {summary['baseline_holdout_rmse_mw']:.2f} |
| HistGradientBoostingRegressor | {summary['model_holdout_mae_mw']:.2f} | {summary['model_holdout_rmse_mw']:.2f} |

Relative MAE reduction is **{summary['mae_reduction_percent']:.2f}%**; the regression {result} the baseline. Its largest average absolute error by local hour is at {summary['highest_model_error_local_hour']:02d}:00; its highest daily MAE is {summary['highest_model_error_local_date']}. The draft-CV 18% is not treated as verified.

## Illustrative household tariff results
The independent representative profile totals 3,600 kWh/year. The flat, day/night, and smart time-of-use prices, bands, and standing charges are explicitly illustrative and assumed all-in; no separate tax is added. Shifts are 0%, 10%, and 20% of the profile's peak-band kWh, capped at 25% of peak use. Total kWh is conserved.

| Requested peak-use shift | Lowest-cost illustrative plan | Estimated annual bill |
|---:|---|---:|
{best_lines}

These rankings apply only to this profile and these assumed prices; they are not a supplier comparison or savings guarantee.

## Limitations and next step
The dashboard's unzoned timestamps are interpreted as UTC but require source-owner confirmation. Source gaps reduce the usable sample, and the 2025 holdout is one calendar-year experiment, not evidence of performance in other years or weather regimes. The tariff exercise is synthetic and excludes real household interval data, supplier eligibility, and bill components beyond the stated rates and standing charges. Next, obtain a documented timestamp specification and several years of archived observations, then repeat rolling-origin evaluation across multiple seasonal holdouts.
"""
    (ROOT / "RESEARCH_BRIEF.md").write_text(text, encoding="utf-8")


def export_power_bi(
    hourly: pd.DataFrame,
    forecast: pd.DataFrame,
    metrics: pd.DataFrame,
    scenarios: pd.DataFrame,
    tariff_hourly: pd.DataFrame,
    assumptions: pd.DataFrame,
) -> None:
    POWER_BI_DIR.mkdir(parents=True, exist_ok=True)
    grid_export = hourly.reset_index().rename(columns={"index": "timestamp_utc"})
    grid_export["timestamp_utc"] = grid_export["timestamp_utc"].map(
        lambda value: value.isoformat()
    )
    grid_export["timestamp_local"] = grid_export["local_datetime"].map(
        lambda value: value.isoformat()
    )
    grid_export.drop(columns=["local_datetime"]).to_csv(
        POWER_BI_DIR / "grid_hourly.csv", index=False
    )
    forecast.to_csv(POWER_BI_DIR / "grid_forecast_holdout.csv", index=False)
    metrics.to_csv(POWER_BI_DIR / "forecast_metrics.csv", index=False)
    scenarios.to_csv(POWER_BI_DIR / "tariff_scenarios.csv", index=False)
    tariff_hourly.to_csv(POWER_BI_DIR / "tariff_hourly_profile.csv", index=False)
    assumptions.to_csv(POWER_BI_DIR / "tariff_assumptions.csv", index=False)
    pd.DataFrame(
        [{"tariff_id": key, "tariff_name": item["name"]} for key, item in TARIFFS.items()]
    ).to_csv(POWER_BI_DIR / "dim_tariff.csv", index=False)
    pd.DataFrame(
        [{"shift_percent": int(value * 100), "shift_label": f"{int(value * 100)}%"} for value in SHIFT_SCENARIOS]
    ).to_csv(POWER_BI_DIR / "dim_shift.csv", index=False)
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "year": dates.year,
            "month_number": dates.month,
            "month_name": dates.month_name(),
            "weekday_number": dates.dayofweek,
            "weekday_name": dates.day_name(),
        }
    ).to_csv(POWER_BI_DIR / "dim_date.csv", index=False)


def _make_summary_table(summary: dict, best: pd.DataFrame) -> None:
    rows = {
        "data_source": "EirGrid Smart Grid Dashboard — All Island (All)",
        "data_start_utc": START_UTC.isoformat(),
        "data_end_utc_exclusive": END_UTC.isoformat(),
        "forecast": summary,
        "cheapest_tariff_by_shift": [
            {
                "shift_percent": int(row.requested_shift_percent),
                "plan": row.tariff_name,
                "annual_bill_eur": round(float(row.annual_bill_eur), 2),
            }
            for row in best.itertuples()
        ],
    }
    (OUTPUT_DIR / "research_results.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )


def run(refresh: bool = False) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    POWER_BI_DIR.mkdir(parents=True, exist_ok=True)
    raw, overlap_rows, source_status = load_raw_data(refresh)
    if not source_status.empty:
        source_status.to_csv(OUTPUT_DIR / "source_window_status.csv", index=False)
    hourly, quality, gaps = build_hourly_data(raw, overlap_rows, source_status)
    quality.to_csv(OUTPUT_DIR / "data_quality.csv", index=False)
    gaps.to_csv(OUTPUT_DIR / "data_gaps.csv", index=False)
    hourly.reset_index().to_csv(OUTPUT_DIR / "hourly_demand_wind.csv", index=False)

    demand_hours = int(hourly["demand_mw"].notna().sum())
    if demand_hours < 24 * 100:
        raise RuntimeError(
            f"Insufficient source coverage: {demand_hours} complete demand hours. "
            "Inspect outputs/data_quality.csv and retry the source download."
        )
    profiles, correlation = _save_profiles(hourly)
    forecast, metrics, errors = fit_and_forecast(hourly)
    metrics.to_csv(OUTPUT_DIR / "forecast_metrics.csv", index=False)
    forecast.to_csv(OUTPUT_DIR / "forecast_holdout.csv", index=False)
    errors["by_hour"].to_csv(OUTPUT_DIR / "forecast_error_by_hour.csv", index=False)
    errors["daily_error"].to_csv(OUTPUT_DIR / "forecast_error_by_day.csv", index=False)
    _save_forecast_chart(forecast, errors)

    scenarios, best, tariff_hourly, assumptions = calculate_tariffs()
    scenarios.to_csv(OUTPUT_DIR / "tariff_scenarios.csv", index=False)
    best.to_csv(OUTPUT_DIR / "cheapest_tariff_by_shift.csv", index=False)
    tariff_hourly.to_csv(OUTPUT_DIR / "tariff_hourly_profile.csv", index=False)
    assumptions.to_csv(OUTPUT_DIR / "tariff_assumptions.csv", index=False)
    _save_tariff_chart(scenarios)
    export_power_bi(hourly, forecast, metrics, scenarios, tariff_hourly, assumptions)
    _write_research_brief(errors["summary"], best, correlation, quality)
    _make_summary_table(errors["summary"], best)

    print("\nDATA QUALITY")
    print(quality.to_string(index=False))
    print("\nFORECAST METRICS (MW)")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print("\nHOLDOUT RESULT")
    print(
        f"Baseline MAE {errors['summary']['baseline_holdout_mae_mw']:.2f}; "
        f"model MAE {errors['summary']['model_holdout_mae_mw']:.2f}; "
        f"MAE reduction {errors['summary']['mae_reduction_percent']:.2f}%; "
        f"scored {errors['summary']['holdout_hours']}/"
        f"{errors['summary']['holdout_expected_hours']} expected holdout hours"
    )
    print("\nCHEAPEST ILLUSTRATIVE PLAN BY SHIFT")
    print(
        best[["requested_shift_percent", "tariff_name", "annual_bill_eur"]]
        .to_string(index=False, formatters={"annual_bill_eur": lambda value: f"EUR {value:,.2f}"})
    )
    print(f"\nHourly demand/wind Pearson correlation (descriptive): {correlation:.3f}")
    print(
        f"Forecast errors are highest by local hour at "
        f"{errors['summary']['highest_model_error_local_hour']:02d}:00 and by day on "
        f"{errors['summary']['highest_model_error_local_date']}."
    )
    print(f"\nOutputs: {OUTPUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download EirGrid data again instead of using the local raw-data cache.",
    )
    args = parser.parse_args()
    run(refresh=args.refresh)


if __name__ == "__main__":
    main()
