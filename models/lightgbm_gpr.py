import os
import pandas as pd
import lightgbm as lgb

DATA = "/content/drive/MyDrive/oil-volatility-project/data/processed"
RESULTS = "/content/drive/MyDrive/oil-volatility-project/results/predictions"

FEATURES = [
    "rv_d", "rv_w", "rv_m", "brent_ret",
    "ovx", "spread", "usd_ret", "inv_change",
    "gpr", "gpr_act", "gpr_threat"
]

TARGET = "rv_next5"

def predict(model, data, split):
    result = data[["date"]].copy()
    result["set"] = split
    result["actual"] = data[TARGET]
    result["predicted"] = model.predict(data[FEATURES])

    return result

def main():
    train = pd.read_csv(os.path.join(DATA, "train.csv"))
    val = pd.read_csv(os.path.join(DATA, "val.csv"))
    test = pd.read_csv(os.path.join(DATA, "test.csv"))

    x_train = train[FEATURES]
    y_train = train[TARGET]

    x_val = val[FEATURES]
    y_val = val[TARGET]

    model = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.02, num_leaves=15, random_state=42, verbose=-1)

    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], callbacks=[lgb.early_stopping(50)])

    importance = pd.Series(model.feature_importances_, index=FEATURES)
    importance = importance.sort_values(ascending=False)

    print("Feature importance:")
    print(importance)

    val_results = predict(model, val, "val")
    test_results = predict(model, test, "test")

    results = pd.concat([val_results, test_results], ignore_index=True)

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "lightgbm_gpr.csv")
    results.to_csv(path, index=False)

    print("Saved", len(results), "predictions to", path)

if __name__ == "__main__":
    main()