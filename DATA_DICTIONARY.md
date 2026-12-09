# Data dictionary

## Source fields

| Field | Unit | Definition |
|---|---|---|
| `EffectiveTime` | Timestamp text | EirGrid chart API interval label, formatted `DD-Mon-YYYY HH:MM:SS` without a timezone suffix. The project interprets it as UTC (documented assumption). |
| `Region` | Category | EirGrid region identifier; `ALL` denotes All Island. |
| `FieldName=SYSTEM_DEMAND` | MW | Actual system demand; system production needed to meet consumption, including system losses and net of generators' requirements. |
| `FieldName=WIND_ACTUAL` | MW | Estimated actual output of all wind farms on the system. |
| `Value` | MW | Observation for the named field and interval. |

## Hourly analysis

| Field | Unit | Definition |
|---|---|---|
| `timestamp_utc` | UTC timestamp | Left label of the hourly UTC interval. |
| `local_datetime` / `timestamp_local` | Europe/Dublin timestamp | Same instant rendered in local civil time, including UTC offset. |
| `demand_mw` | MW | Mean of four 15-minute actual-demand observations in the UTC hour; missing if fewer than four exist. |
| `wind_mw` | MW | Mean of four 15-minute actual-wind observations in the UTC hour; missing if fewer than four exist. |
| `local_date` | Date | Europe/Dublin date used for grouping and day-ahead forecast horizon. |
| `local_hour` | Hour, 0–23 | Europe/Dublin clock hour. |
| `day_type` | Category | Weekday or weekend in local time. |
| `season` | Category | Meteorological season: winter (Dec–Feb), spring (Mar–May), summer (Jun–Aug), or autumn (Sep–Nov). |

## Forecast outputs

| Field | Unit | Definition |
|---|---|---|
| `actual_demand_mw` | MW | Observed holdout system demand. |
| `baseline_forecast_mw` | MW | Demand 168 UTC hours before the target hour. |
| `model_forecast_mw` | MW | `HistGradientBoostingRegressor` prediction. |
| `baseline_abs_error_mw` / `model_abs_error_mw` | MW | Absolute observed-minus-forecast error. |
| `baseline_squared_error_mw2` / `model_squared_error_mw2` | MW² | Squared observed-minus-forecast error; used for RMSE. |
| `forecast_issue_utc` | UTC timestamp | Fixed 18:00 Europe/Dublin previous-day issuance instant, converted to UTC. |
| `mae_mw` / `rmse_mw` | MW | Mean absolute error / square root of mean squared error over the listed chronological evaluation period. |

## Household tariff tables

| Field | Unit | Definition |
|---|---|---|
| `annual_consumption_kwh` | kWh/year | Independent illustrative household use; must remain 3,600 kWh in every shift scenario. |
| `requested_shift_percent` | Percent | Requested portion of total peak-band kWh moved to the off-peak band. |
| `actual_shift_percent_of_peak` | Percent | Realized shift after applying the assumed flexible-share cap. |
| `consumption_kwh_per_day` | kWh/day | Illustrative local-hour consumption after shifting. |
| `rate_eur_per_kwh` | €/kWh | Illustrative energy rate for that tariff and local hour. |
| `annual_energy_cost_eur` | €/year | Daily profile energy cost annualized over 365 days. |
| `annual_standing_charge_eur` | €/year | Daily standing charge multiplied by 365. |
| `annual_bill_eur` | €/year | Energy cost plus standing charges; no other separately modeled bill items. |
