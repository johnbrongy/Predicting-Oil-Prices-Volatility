from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate import mse, qlike
from gnn import GNN, get_stats, prepare_data, read_data, train_model
from lightgbm_gpr import FEATURES, TARGET


PROJECT = Path("/content/drive/MyDrive/oil-volatility-project")
DATA = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"

RUNS = 20
SEED = 42
MIN_SHIFT = 250


def make_embeddings(features, adjacency, dates):
    date_index = {date: i for i, date in enumerate(dates)}

    train = read_data("train.csv")
    val = read_data("val.csv")
    mean, std = get_stats(train)

    train_data = prepare_data(train, date_index, features, adjacency, mean, std)
    val_data = prepare_data(val, date_index, features, adjacency, mean, std)

    model = GNN(features.shape[2])
    train_model(model, train_data, val_data)

    model.eval()
    with torch.no_grad():
        embeddings = model.embed(features, adjacency)

    table = pd.DataFrame(embeddings.numpy())
    table.columns = [f"gnn_{i}" for i in table.columns]
    table["date"] = dates
    return table


def score_lightgbm(embeddings, train, val, test):
    train = train.merge(embeddings, on="date")
    val = val.merge(embeddings, on="date")
    test = test.merge(embeddings, on="date")

    gnn_columns = [col for col in embeddings.columns if col != "date"]
    features = FEATURES + gnn_columns

    model = lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.02,
        num_leaves=15,
        random_state=42,
        verbose=-1
    )

    model.fit(
        train[features],
        train[TARGET],
        eval_set=[(val[features], val[TARGET])],
        callbacks=[lgb.early_stopping(50)]
    )

    actual = test[TARGET]
    predicted = model.predict(test[features])
    return qlike(actual, predicted), mse(actual, predicted)


def run_all(features, adjacency, dates):
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")
    rows = []

    for run in range(RUNS):
        seed = SEED + run

        for label in ["real", "wrong dates"]:
            torch.manual_seed(seed)
            np.random.seed(seed)

            shift = 0
            if label == "wrong dates":
                shift = np.random.randint(MIN_SHIFT, len(dates) - MIN_SHIFT)

            shifted_features = torch.roll(features, shift, dims=0)
            shifted_adjacency = torch.roll(adjacency, shift, dims=0)
            embeddings = make_embeddings(shifted_features, shifted_adjacency, dates)

            test_qlike, test_mse = score_lightgbm(embeddings, train, val, test)
            print(f"Run {run + 1} of {RUNS} {label} QLIKE: {test_qlike:.4f}")

            rows.append({
                "run": run + 1,
                "graphs": label,
                "shift": shift,
                "qlike": test_qlike,
                "mse": test_mse
            })

        results = pd.DataFrame(rows)
        results.to_csv(RESULTS / "shuffle_test.csv", index=False)

    return results


def count_wins(results, metric):
    real = results[results["graphs"] == "real"]
    shifted = results[results["graphs"] == "wrong dates"]
    real_mean = real[metric].mean()
    return (shifted[metric] > real_mean).sum()


def plot_results(results):
    real = results[results["graphs"] == "real"]
    wins = count_wins(results, "qlike")

    plt.figure(figsize=(9, 3))
    plt.scatter(results["qlike"], results["graphs"], color="#257de0", alpha=0.5)
    plt.axvline(real["qlike"].mean(), color="gray", linestyle="--")
    plt.margins(y=0.5)
    plt.xlabel("Test QLIKE (lower is better). Dashed line shows the mean for real graphs.")
    plt.title(f"Mean QLIKE for real graphs was lower than {wins} of {RUNS} shifted runs")
    plt.tight_layout()
    plt.savefig(RESULTS / "shuffle_test.png", dpi=150)
    plt.close()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    with np.load(DATA / "graphs.npz") as graphs:
        dates = graphs["dates"]
        features = torch.tensor(graphs["features"], dtype=torch.float32)
        adjacency = torch.tensor(graphs["adjacency"], dtype=torch.float32)

    results = run_all(features, adjacency, dates)
    plot_results(results)

    scores = results.groupby("graphs")[["qlike", "mse"]]
    summary = scores.agg(["mean", "min", "max"])
    print(summary.round(4).to_string())

    for metric in ["qlike", "mse"]:
        wins = count_wins(results, metric)
        print(f"Mean {metric.upper()} for real graphs beat {wins} of {RUNS} shifted runs")


if __name__ == "__main__":
    main()
