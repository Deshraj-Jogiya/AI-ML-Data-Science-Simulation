import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
from safety_sweep import sweep  # noqa: E402


def week(demand, forecast):
    return pd.DataFrame({"branch_id": 1, "category": "A", "sale_date": pd.date_range("2024-06-01", periods=7),
                         "units_sold": demand, "naive_forecast": forecast, "rf_forecast": demand})


def test_more_safety_means_fewer_stockouts_and_more_left_over():
    table = sweep(week([10] * 7, [9] * 7), factors=[1.0, 1.2])
    naive = table[table.policy == "Last week's sales"].set_index("safety_factor")
    assert naive.loc[1.0, "stockout_days"] == 1 and naive.loc[1.2, "stockout_days"] == 0
    assert naive.loc[1.2, "unsold_per_week"] > naive.loc[1.0, "unsold_per_week"]
    exact = table[table.policy == "Random Forest forecast"].set_index("safety_factor")
    assert exact.loc[1.0, "stockout_days"] == 0 and exact.loc[1.0, "unsold_per_week"] == 0
