# Power BI report build notes

**Status:** Power BI Desktop was not detected in the workspace, so a `.pbix` has not been built or verified. The CSV exports are produced by `run_analysis.py`; the report remains unverified until the build and checklist below are completed in Power BI Desktop.

## Import and relationships

In Power BI Desktop, use **Get data → Text/CSV** to import these files from `outputs\power_bi\`:

- `grid_hourly.csv`
- `grid_forecast_holdout.csv`
- `forecast_metrics.csv`
- `dim_date.csv`
- `dim_tariff.csv`
- `dim_shift.csv`
- `tariff_scenarios.csv`
- `tariff_hourly_profile.csv`
- `tariff_assumptions.csv`

Set timestamp columns to Date/Time/Timezone only if your Power BI version supports the offset representation; otherwise retain the exported ISO text and create a local Date column from `local_date`. Set MW values to decimal number, kWh to decimal number, rates to decimal currency-compatible numbers, and date fields to Date.

Create these single-direction, one-to-many relationships:

1. `dim_date[date]` → `grid_forecast_holdout[local_date]`.
2. `dim_date[date]` → `grid_hourly[local_date]`.
3. `dim_tariff[tariff_id]` → `tariff_scenarios[tariff_id]`.
4. `dim_tariff[tariff_id]` → `tariff_hourly_profile[tariff_id]`.
5. `dim_shift[shift_percent]` → `tariff_scenarios[requested_shift_percent]`.
6. `dim_shift[shift_percent]` → `tariff_hourly_profile[requested_shift_percent]`.

Mark `dim_date` as the date table. Do not relate national grid demand to the household profile: they are different populations and units.

## Page 1 — Grid Demand & Forecast Performance

- Line chart: `timestamp_local` on the x-axis; `actual_demand_mw`, `model_forecast_mw`, and `baseline_forecast_mw` as values.
- Clustered column chart: baseline and model MAE by local hour using the exported forecast rows (or `outputs\forecast_error_by_hour.csv`).
- Card measures: model MAE, baseline MAE, model RMSE, baseline RMSE, and relative MAE reduction.
- Slicer: `dim_date[date]`, filtered to the holdout dates.

## Page 2 — Household Tariff Scenarios

- Clustered column chart: annual bill by `tariff_name`, with `shift_label` as the legend (or use `tariff_scenarios.csv`).
- Line chart: hourly consumption profile by local hour and tariff/shift scenario.
- Slicers: `dim_tariff[tariff_name]` and `dim_shift[shift_label]`.
- Add a note: profile and rates are illustrative; the shift is peak-band kWh and is capped at 25% of that use.

## DAX measures

Create these measures after importing `grid_forecast_holdout.csv` and `tariff_scenarios.csv`:

```DAX
Model MAE (MW) =
AVERAGE ( grid_forecast_holdout[model_abs_error_mw] )

Baseline MAE (MW) =
AVERAGE ( grid_forecast_holdout[baseline_abs_error_mw] )

Model RMSE (MW) =
SQRT ( AVERAGE ( grid_forecast_holdout[model_squared_error_mw2] ) )

Baseline RMSE (MW) =
SQRT ( AVERAGE ( grid_forecast_holdout[baseline_squared_error_mw2] ) )

Relative MAE Reduction (%) =
DIVIDE ( [Baseline MAE (MW)] - [Model MAE (MW)], [Baseline MAE (MW)] )

Estimated Annual Bill (€) =
SUM ( tariff_scenarios[annual_bill_eur] )
```

Format `Relative MAE Reduction (%)` as a percentage. A negative measure means the regression's MAE is higher than the baseline's. Use a single selected tariff and shift for a household bill card; otherwise a sum of several plan rows is not a meaningful bill.

## Verification checklist

- Verify both page names and chart fields.
- Confirm the date slicer filters forecast timestamps and the tariff/shift slicers filter household costs.
- Check the DAX measures against `outputs\forecast_metrics.csv` and `outputs\cheapest_tariff_by_shift.csv`.
- Confirm 3,600 kWh annual household consumption in all scenarios.
- Save the report as `Irish_Grid_Demand_Tariff_Analysis.pbix` in the project root only after this manual verification.
