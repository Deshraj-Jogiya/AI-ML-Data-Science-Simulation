"""How much extra stock does each reorder policy need? Trains the same models as forecast_models.py on the same split, then runs
the same weekly top-up simulation with the safety factor moved from 1.00 to 1.30 for both policies (last week's sales and the Random
Forest forecast). Writes exports/safety_factor_sweep.csv with stock-out days, fill rate and unsold units for each."""
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forecast_models import engineer_features, load_data, simulate_stockouts, train_and_evaluate  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports", "safety_factor_sweep.csv")
FACTORS = [1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30]
POLICIES = {"Last week's sales": "naive_forecast", "Random Forest forecast": "rf_forecast"}


def sweep(test: pd.DataFrame, factors=FACTORS) -> pd.DataFrame:
    rows = []
    for label, col in POLICIES.items():
        for f in factors:
            r = simulate_stockouts(test, col, safety=f)
            rows.append({"policy": label, "safety_factor": f, "stockout_days": r["stockout_days"],
                         "fill_rate": round(r["fill_rate"], 4), "unsold_per_week": r["avg_unsold_per_week"]})
    return pd.DataFrame(rows)


def main():
    logging.disable(logging.INFO)
    test = train_and_evaluate(engineer_features(load_data()))["_test"]
    table = sweep(test)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
