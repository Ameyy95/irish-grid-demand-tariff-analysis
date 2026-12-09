# Research brief — Irish Grid Demand and Illustrative Tariffs

## Questions
Can one regression model improve on a previous-week same-UTC-hour demand baseline? How do demand and wind vary over time? How does shifting a separate illustrative household profile change estimated bills?

## Data provenance and coverage
System demand and estimated wind generation are from EirGrid Group's Smart Grid Dashboard, **All Island** region (`REGION=ALL`). The dashboard reports 15-minute observations in MW. Demand is queried in one-week windows and wind in 30-day windows for 1 January–31 December 2025; the source timestamps have no explicit timezone suffix. This analysis interprets them as UTC for alignment, but this has not been verified by EirGrid. Confirm the convention with the source owner before operational use. Reuse is permitted under the dashboard Open Data Licence with attribution: “Supported by EirGrid Group Data.” Raw source files are downloaded locally and excluded from version control.

The pipeline observed 14,885 missing demand 15-minute intervals (57.5% interval coverage) across the calendar-year grid. These are reported, not imputed; incomplete UTC hours are excluded. The hourly analysis aligns demand and wind on UTC timestamps and uses Europe/Dublin for local profiles and tariff hours. Demand is production needed for national consumption including system losses, net of generators' requirements; wind is an estimate. Their association is descriptive, not causal.

## Forecast design and measured results
The fixed issuance time is 18:00 Europe/Dublin on the preceding local day. The target is each hour of the following local calendar day (23/24/25 hours around DST). Features are target calendar fields plus demand at 168 and 336 UTC hours before each target; both lags are checked against issuance time. No future generation enters the forecast. One `HistGradientBoostingRegressor` specification is evaluated on the Sep–Oct validation window and refit through 31 October for the untouched 1 November–31 December holdout. The comparator is demand exactly 168 UTC hours earlier. Both are scored on the same 504 holdout timestamps (34.4% of the expected holdout hours). The scored holdout observations run from 2025-12-10 through 2025-12-30; the observed holdout coverage is incomplete. Validation used 11.5% of its expected hours. These small, gappy windows make the model comparison exploratory rather than a reliable annual performance estimate.

| Holdout model | MAE (MW) | RMSE (MW) |
|---|---:|---:|
| Previous-week baseline | 251.41 | 387.19 |
| HistGradientBoostingRegressor | 274.94 | 348.53 |

Relative MAE reduction is **-9.36%**; the regression underperformed the baseline. Its largest average absolute error by local hour is at 08:00; its highest daily MAE is 2025-12-25. The draft-CV 18% is not treated as verified.

## Illustrative household tariff results
The independent representative profile totals 3,600 kWh/year. The flat, day/night, and smart time-of-use prices, bands, and standing charges are explicitly illustrative and assumed all-in; no separate tax is added. Shifts are 0%, 10%, and 20% of the profile's peak-band kWh, capped at 25% of peak use. Total kWh is conserved.

| Requested peak-use shift | Lowest-cost illustrative plan | Estimated annual bill |
|---:|---|---:|
| 0% | Illustrative flat rate | €1,371.50 |
| 10% | Illustrative smart time-of-use | €1,369.82 |
| 20% | Illustrative smart time-of-use | €1,347.13 |

These rankings apply only to this profile and these assumed prices; they are not a supplier comparison or savings guarantee.

## Limitations and next step
The dashboard's unzoned timestamps are interpreted as UTC but require source-owner confirmation. Source gaps reduce the usable sample, and the 2025 holdout is one calendar-year experiment, not evidence of performance in other years or weather regimes. The tariff exercise is synthetic and excludes real household interval data, supplier eligibility, and bill components beyond the stated rates and standing charges. Next, obtain a documented timestamp specification and several years of archived observations, then repeat rolling-origin evaluation across multiple seasonal holdouts.
