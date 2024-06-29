# Findings

Measured results from this pipeline. All sales, branches and promotions are simulated with a fixed seed; the results describe the
method, not a real retailer.

## Which model forecasts daily demand best?

**How it was tested.** Daily demand per branch and category was forecast from data at least a week old plus the promotion
calendar, and scored on four held-out weeks (the split is by date, not random). Forecast accuracy is 1 − WAPE. The baseline repeats
the same weekday of the previous week.

| Model | R² | RMSE (units) | Forecast accuracy |
|---|---|---|---|
| Random Forest | 0.9591 | 19.28 | 0.9005 |
| Linear Regression | 0.9066 | 29.13 | 0.8591 |
| Same weekday last week | 0.7847 | 44.22 | 0.7837 |

**Decision.** The Random Forest is the forecast used for reordering. A test (`test_features_never_see_the_target_day_or_the_six_days_before_it`)
checks that no feature can see the target day or the six days before it, so the held-out score is not inflated by leakage.

**Source.** `exports/model_metrics.csv` (written by `models/forecast_models.py`), `tests/test_forecast_models.py`.

**Skills shown.** scikit-learn (RandomForestRegressor, LinearRegression), pandas, time-based train/test split, pytest.

## Does reordering from the forecast beat reordering from last week's sales?

**How it was tested.** A weekly reorder was simulated over the held-out weeks: stock is topped up each week to the Random Forest
forecast plus 10%, or to last week's sales plus 10%, and each day's demand is drawn from that stock.

| Reorder policy | Stock-out days | Units short | Fill rate | Unsold units per branch-category week |
|---|---|---|---|---|
| Last week's sales | 51 | 7038.2 | 92.1% | 105.4 |
| Random Forest forecast | 20 | 419.1 | 99.5% | 57.5 |

**Decision.** Reordering from the forecast cut stock-out days by 60.8% and unsold stock from 105.4 to 57.5 units per branch-category week. The gain comes from
promotion weeks, which last week's sales cannot anticipate but the published promotion calendar can.

**Source.** `exports/reorder_policy_comparison.csv` (written by `models/forecast_models.py`); fill rates as percentages and the 60.8%
reduction from `README.md`.

**Skills shown.** pandas, inventory simulation in Python, scikit-learn forecasts, pytest (`test_stockout_simulation_counts_days_demand_exceeds_stock`).

## Can extra stock make up for a weaker forecast?

**Test.** `models/safety_sweep.py` reruns the same weekly top-up simulation on the same test weeks with the safety factor (how far
above its demand estimate each policy orders) moved from 1.00 to 1.30, for both policies.

| Safety factor | Last week's sales: stock-out days | Fill rate | Unsold per branch-category week | Forecast: stock-out days | Fill rate | Unsold per branch-category week |
|---|---|---|---|---|---|---|
| 1.00 | 87 | 88.5% | 53.0 | 67 | 95.3% | 9.2 |
| 1.10 (current) | 51 | 92.1% | 105.4 | 20 | 99.5% | 57.5 |
| 1.15 | 44 | 93.2% | 137.5 | 1 | 100% | 96.2 |
| 1.20 | 37 | 94.2% | 170.6 | 0 | 100% | 139.1 |
| 1.30 | 27 | 96.2% | 237.1 | 0 | 100% | 224.9 |

**What it shows.** Ordering 30% above last week's sales still leaves 27 stock-out days and a 96.2% fill rate, while holding 237 unsold
units per branch-category week. The forecast at the current 10% buffer already does better on every count: 20 stock-out days, 99.5%
filled and 57.5 units left over. Extra stock cannot buy back what the weaker estimate misses; it mostly adds units nobody buys.

**Decision.** The forecast policy keeps the 1.10 factor. Moving it to 1.15 removes 19 of the 20 stock-out days for 38.7 more unsold
units per week, a trade a store manager can choose by category; the last-week rule has no setting that reaches the forecast's fill rate.

**Source.** `exports/safety_factor_sweep.csv` (all seven factors for both policies), `models/safety_sweep.py`, `tests/test_safety_sweep.py`.
