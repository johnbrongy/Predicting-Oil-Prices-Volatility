import os
import numpy as np
import pandas as pd
from arch import arch_model

DATA = "/content/drive/MyDrive/oil-volatility-project/data/processed"
RESULTS = "/content/drive/MyDrive/oil-volatility-project/results/predictions"

TRAIN_END = "2021-12-31"
DAYS = 5

def select_predictions(market, data, split):
    matching_dates = market["date"].isin(data["date"])
    rows = market[matching_dates]

    result = rows[["date"]].copy()
    result["set"] = split
    result["actual"] = rows["rv_next5"]
    result["predicted"] = rows["predicted"]

    return result

def main():
    market = pd.read_csv(os.path.join(DATA, "market.csv"))
    val = pd.read_csv(os.path.join(DATA, "val.csv"))
    test = pd.read_csv(os.path.join(DATA, "test.csv"))

    returns = market["brent_ret"] * 100

    training_data = market[market["date"] <= TRAIN_END]
    training_size = len(training_data)

    model = arch_model(returns, vol="GARCH", p=1, q=1, dist="t",)

    fitted = model.fit(last_obs=training_size, disp="off")
    print("Fitted parameters:")
    print(fitted.params)

    forecast = fitted.forecast(horizon=DAYS)
    daily_variance = forecast.variance
    total_variance = daily_variance.sum(axis=1)

    average_variance = total_variance / DAYS
    annual_variance = average_variance * 252
    market["predicted"] = np.sqrt(annual_variance)

    val_predictions = select_predictions(market, val, "val")
    test_predictions = select_predictions(market, test, "test")

    predictions = pd.concat([val_predictions, test_predictions], ignore_index=True,)

    os.makedirs(RESULTS, exist_ok=True)
    output_path = os.path.join(RESULTS, "garch.csv")
    predictions.to_csv(output_path, index=False)
    print("Saved", len(predictions), "predictions to", output_path)

if __name__ == "__main__":
    main()