# Irish Grid Demand Forecasting & Smart Tariff Analytics

A reproducible research portfolio project comparing one day-ahead demand regression with a previous-week baseline, describing Irish grid demand and wind generation, and estimating bills for a separate illustrative household profile.

## Research questions

1. Does a regression model forecast Irish electricity demand more accurately than a previous-week same-hour baseline?
2. How do demand and estimated wind generation vary by hour, weekday, and season?
3. How do three illustrative tariffs compare when 0%, 10%, or 20% of peak household use is shifted off-peak?

## Data provenance and terms

- **Source:** EirGrid Group [Smart Grid Dashboard](https://www.smartgriddashboard.com/all/) and its public chart API (`https://www.smartgriddashboard.com/api/chart/`).
- **Geography:** `ALL` / All Island (Republic of Ireland and Northern Ireland), not Republic-only.
- **Period requested:** 1 January–31 December 2025. Demand and wind are requested separately from the same API and geography, then joined on their source timestamps.
- **Resolution and units:** 15-minute observations in MW. The dashboard describes system demand as production required to meet national consumption, including system losses and net of generators' requirements; wind is an estimate of total wind-farm output.
- **Reuse:** the dashboard [Open Data Licence](https://www.smartgriddashboard.com/all/open-data-license/) allows copying, adapting, and redistributing covered information with the attribution **“Supported by EirGrid Group Data.”** It is provided as-is. The dashboard also warns data may change and access may be throttled. Raw downloads are therefore cached locally and are not committed; generated analysis outputs and the code include the required attribution.
- **Timestamp caveat:** the chart API returns `EffectiveTime` without a timezone suffix, and the dashboard page does not specify the timestamp timezone. The pipeline interprets timestamps as UTC for alignment, but this remains an assumption requiring confirmation from EirGrid. Observed counts on DST dates do not establish the timezone. `Europe/Dublin` is used for local calendar patterns and tariff bands.

The script queries demand in one-week windows and wind in 30-day windows, keeps the actual demand and actual wind fields, and caches the combined 15-minute data at `data/raw/eirgrid_2025_15min.csv`. This shorter demand window was selected after longer requests intermittently returned empty results. Empty windows are recorded in `outputs\source_window_status.csv`, retried, and never filled with synthetic values. Duplicate timestamps are checked for conflicting values before de-duplication; missing intervals and incomplete hours are reported in `outputs\data_quality.csv` and `outputs\data_gaps.csv`. The current cached file predates duplicate-count metadata, so its duplicate count is marked “not recorded”; a fresh `--refresh` run records it. Hourly MW is the mean of four 15-minute readings; an hour with fewer than four readings is excluded from hourly comparisons and forecasting. Demand and wind are aligned on UTC timestamps.

## Methods

- **Exploration:** weekday/weekend hourly demand profiles, monthly mean demand, and the hourly demand–wind association. The correlation is descriptive; it does not establish causation.
- **Forecast target:** each local calendar day, forecast at **18:00 Europe/Dublin on the preceding day**. The resulting horizon has 23, 24, or 25 hours when daylight-saving transitions require it.
- **Features:** local calendar/hour fields plus observed demand 168 and 336 UTC hours before each target hour. The script checks that these lags are available by issuance. No future observed generation enters the model.
- **Baseline:** actual demand exactly 168 UTC hours before each forecast hour (previous week's same UTC hour).
- **Regression:** one `HistGradientBoostingRegressor` specification. A chronological Sep–Oct validation window is reported; the model is then refit with observations available through 31 October and evaluated on the reserved **1 November–31 December 2025** holdout. Baseline and model scores use identical holdout timestamps. MAE and RMSE are in MW. Relative MAE reduction is `(baseline MAE - model MAE) / baseline MAE * 100`; a negative result means the regression underperformed.
- **Household scenario:** separate illustrative 3,600 kWh/year 24-hour profile. The 0%, 10%, and 20% scenarios refer to the share of peak-band consumption requested to shift to off-peak; the shift is capped at an assumed 25% of peak usage. Total kWh is checked for conservation. All illustrative rates and standing charges are assumed all-in, with no separate tax or levy added.

## Run on Windows PowerShell

From the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_analysis.py --refresh
.\.venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -v
```

`--refresh` downloads source data again; without it, a cached local raw file is reused. The download script spaces requests to avoid unnecessary load on the public dashboard. Power BI files, plots, metrics, and the research brief are written under `outputs\` and `RESEARCH_BRIEF.md`.

## Results

### Source coverage and forecast

- **Source/geography:** EirGrid Group Smart Grid Dashboard, `ALL` (All Island: Republic of Ireland and Northern Ireland); 1 January–31 December 2025 requested.
- **Observed coverage:** 20,155 of 35,040 demand intervals (57.5%) and 35,032 of 35,040 wind intervals (99.98%). Twenty-three demand windows returned empty after retries. Missing intervals were not imputed; this is not a complete year of demand observations.
- **Evaluation periods:** chronological validation window 1 September–31 October (168 usable hours, 11.5% of expected hours); reserved holdout window 1 November–31 December. Only 504 of 1,464 expected holdout hours (34.4%) were scoreable, from **10–30 December 2025**. The forecast comparison is exploratory and should not be presented as a reliable annual performance estimate.

| Holdout method | MAE (MW) | RMSE (MW) |
|---|---:|---:|
| Previous-week same-UTC-hour baseline | 251.41 | 387.19 |
| HistGradientBoostingRegressor | 274.94 | 348.53 |

Relative MAE reduction was **-9.36%**: the regression's MAE was higher than the baseline's. The draft CV claim of 18% is unverified and is not supported by this run. The scored observations showed the highest model MAE by local hour at 08:00 and the highest daily MAE on 25 December.

### Illustrative household tariff scenarios

The independent representative profile uses 3,600 kWh/year. Rates and standing charges are illustrative and assumed all-in; the 10% and 20% values are requested shares of peak use shifted off-peak, subject to a 25% flexibility cap.

| Peak-use shift | Cheapest illustrative plan | Estimated annual bill |
|---:|---|---:|
| 0% | Flat rate | €1,371.50 |
| 10% | Smart time-of-use | €1,369.82 |
| 20% | Smart time-of-use | €1,347.13 |

Under these assumptions the lowest-cost plan changes from flat at 0% shift to smart time-of-use at 10%; its 10% advantage is only €1.68/year. These are profile-specific estimates, not supplier comparisons or savings guarantees.

### Charts and brief

- [Forecast and holdout error chart](outputs/forecast_chart.png)
- [Illustrative tariff scenario chart](outputs/tariff_chart.png)
- [One-page research brief](RESEARCH_BRIEF.md)

The pipeline also prints the metrics, data-quality summary, and cheapest tariff table in the terminal. Power BI Desktop was not detected: no `.pbix` was built or verified; the CSVs, DAX measures, relationships, and build steps are documented in [POWER_BI.md](POWER_BI.md).

## Power BI

The Python pipeline exports CSV tables in `outputs\power_bi\`. See [POWER_BI.md](POWER_BI.md) for the two-page report layout, relationships, and DAX measures. A `.pbix` is only described as verified if Power BI Desktop is present and the report is actually built and checked there.

## Data dictionary and outputs

See [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for field definitions. Primary outputs:

- `outputs\forecast_chart.png` — actual, baseline, regression, and holdout error timeline.
- `outputs\tariff_chart.png` — estimated annual bills by tariff and shift scenario.
- `outputs\demand_profiles.png` and `outputs\demand_wind_relationship.png` — descriptive analysis.
- `outputs\forecast_metrics.csv`, `outputs\data_quality.csv`, and `outputs\tariff_scenarios.csv` — validation and tables.
- `outputs\power_bi\` — report-ready CSVs.
- `RESEARCH_BRIEF.md` — one-page summary generated from the measured run.

## Limitations

This is one calendar-year backtest on the all-island grid, not a guarantee of future forecast performance. Missing source intervals reduce the eligible sample and are not filled. The dashboard timestamp zone needs confirmation from the source owner. The household profile, flexibility cap, prices, and standing charges are illustrative; actual supplier tariffs, customer eligibility, and real smart-meter usage are outside scope.
