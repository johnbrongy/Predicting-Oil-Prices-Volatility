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

TARGET = "rv_next5"

def add_embeddings(data, embeddings):
    data = data.merge(embeddings, on="date", how="left")
    return data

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
    embeddings = pd.read_csv(os.path.join(DATA, "embeddings.csv"))

    train = add_embeddings(train, embeddings)
    val = add_embeddings(val, embeddings)
    test = add_embeddings(test, embeddings)

    gnn_features = list(embeddings.columns)
    gnn_features.remove("date")

    features = MARKET_FEATURES + gnn_features
    print("Number of features:", len(features))

    x_train = train[features]
    y_train = train[TARGET]

    x_val = val[features]
    y_val = val[TARGET]

    model = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.02, num_leaves=15, random_state=42, verbose=-1)
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], callbacks=[lgb.early_stopping(50)])

    importance = pd.Series(model.feature_importances_, index=features)
    importance = importance.sort_values(ascending=False)

    print("Feature importance:")
    print(importance)

    val_results = predict(model, val, "val", features)
    test_results = predict(model, test, "test", features)

    results = pd.concat([val_results, test_results], ignore_index=True)

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "lightgbm_gnn.csv")
    results.to_csv(path, index=False)

    print("Saved", len(results), "predictions to", path)

if __name__ == "__main__":
    main()
