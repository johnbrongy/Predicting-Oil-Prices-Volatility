import os
import pandas as pd
from sklearn.linear_model import LinearRegression

DATA = "/content/drive/MyDrive/oil-volatility-project/data/processed"
RESULTS = "/content/drive/MyDrive/oil-volatility-project/results/predictions"

FEATURES = ["rv_d", "rv_w", "rv_m"]
TARGET = "rv_next5"

def make_predictions(model, data, split):
    x = data[FEATURES]
    predicted = model.predict(x)

    result = data[["date"]].copy()
    result["set"] = split
    result["actual"] = data[TARGET]
    result["predicted"] = predicted

    return result

def main():
    train = pd.read_csv(os.path.join(DATA, "train.csv"))
    val = pd.read_csv(os.path.join(DATA, "val.csv"))
    test = pd.read_csv(os.path.join(DATA, "test.csv"))

    x_train = train[FEATURES]
    y_train = train[TARGET]

    model = LinearRegression()
    model.fit(x_train, y_train)

    print("Intercept:", model.intercept_)
    for feature, coefficient in zip(FEATURES, model.coef_):
        print(f"{feature}: {coefficient}")

    val_predictions = make_predictions(model, val, "val")
    test_predictions = make_predictions(model, test, "test")

    predictions = pd.concat([val_predictions, test_predictions], ignore_index=True,)

    os.makedirs(RESULTS, exist_ok=True)
    output_path = os.path.join(RESULTS, "har.csv")
    predictions.to_csv(output_path, index=False)

    print("Saved", len(predictions), "predictions to", output_path)


if __name__ == "__main__":
    main()