import os
import pandas as pd
import lightgbm as lgb

DATA = "/content/drive/MyDrive/oil-volatility-project/data/processed"
RESULTS = "/content/drive/MyDrive/oil-volatility-project/results/predictions"

MARKET_FEATURES = [
    "rv_d", "rv_w", "rv_m", "brent_ret",
    "ovx", "spread", "usd_ret", "inv_change",
    "gpr", "gpr_act", "gpr_threat"
]

GDELT_FEATURES = [
    "events", "goldstein", "tone",
    "mentions", "conflict", "cooperation"
]

TARGET = "rv_next5"

def prepare_gdelt(nodes):
    gdelt = nodes.pivot(index="date", columns="country", values=GDELT_FEATURES)

    columns = []
    for feature, country in gdelt.columns:
        columns.append(country + "_" + feature)

    gdelt.columns = columns
    gdelt = gdelt.reset_index()

    return gdelt, columns

def add_gdelt(data, gdelt):
    data = data.merge(gdelt, on="date", how="left")
    return data.fillna(0)

def predict(model, data, split, features):
    result = data[["date"]].copy()
    result["set"] = split
    result["actual"] = data[TARGET]
    result["predicted"] = model.predict(data[features])

    return result

def main():
    train = pd.read_csv(os.path.join(DATA, "train.csv"))
    val = pd.read_csv(os.path.join(DATA, "val.csv"))
    test = pd.read_csv(os.path.join(DATA, "test.csv"))
    nodes = pd.read_csv(os.path.join(DATA, "nodes.csv"))

    gdelt, country_features = prepare_gdelt(nodes)

    train = add_gdelt(train, gdelt)
    val = add_gdelt(val, gdelt)
    test = add_gdelt(test, gdelt)

    features = MARKET_FEATURES + country_features
    print("Number of features:", len(features))

    x_train = train[features]
    y_train = train[TARGET]

    x_val = val[features]
    y_val = val[TARGET]

    model = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.02, num_leaves=15, random_state=42, verbose=-1)
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], callbacks=[lgb.early_stopping(50)])

    importance = pd.Series(model.feature_importances_, index=features)
    importance = importance.sort_values(ascending=False)

    print("Top 20 features:")
    print(importance.head(20))

    val_results = predict(model, val, "val", features)
    test_results = predict(model, test, "test", features)

    results = pd.concat([val_results, test_results], ignore_index=True)

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "lightgbm_flat.csv")
    results.to_csv(path, index=False)

    print("Saved", len(results), "predictions to", path)

if __name__ == "__main__":
    main()