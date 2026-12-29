import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS = "/content/drive/MyDrive/oil-volatility-project/results"

MODELS = {
    "har": "HAR",
    "garch": "GARCH",
    "lightgbm_gpr": "LightGBM (GPR)",
    "lightgbm_flat": "LightGBM (flat)",
    "lightgbm_gnn": "LightGBM (GNN)"
}

COLOR = "#257de0"

def qlike(actual, predicted):
    ratio = actual ** 2 / predicted ** 2
    loss = ratio - np.log(ratio) - 1
    return loss.mean()

def mse(actual, predicted):
    error = actual ** 2 - predicted ** 2
    return (error ** 2).mean()

def score_models():
    scores = []

    for filename, model in MODELS.items():
        path = os.path.join(RESULTS, "predictions", filename + ".csv")
        if not os.path.exists(path):
            print("No predictions for", model, "yet, skipping")
            continue

        predictions = pd.read_csv(path)

        for split in ["val", "test"]:
            data = predictions[predictions["set"] == split]

            actual = data["actual"]
            predicted = data["predicted"]

            scores.append({
                "model": model,
                "set": split,
                "qlike": qlike(actual, predicted),
                "mse": mse(actual, predicted)
            })

    return pd.DataFrame(scores)

def plot_scores(data, metric, title):
    values = data[metric]

    plt.barh(data["model"], values, color=COLOR, height=0.5)

    for i, value in enumerate(values):
        if metric == "qlike":
            label = round(value, 3)
        else:
            label = round(value)

        plt.text(value, i, " " + str(label), va="center")

    plt.xlim(0, values.max() * 1.2)
    plt.xticks([])
    plt.title(title)

def plot_results(results):
    test = results[results["set"] == "test"]

    test = test.sort_values("qlike", ascending=False)
    best_model = test["model"].iloc[-1]

    plt.figure(figsize=(12, 3.5))

    plt.subplot(1, 2, 1)
    plot_scores(test, "qlike", "QLIKE (lower is better)")

    plt.subplot(1, 2, 2)
    plot_scores(test, "mse", "MSE on variance (lower is better)")

    plt.suptitle(best_model + " has the lowest QLIKE on the 2024-2025 test set")
    plt.tight_layout()

    path = os.path.join(RESULTS, "baselines.png")
    plt.savefig(path, dpi=150)
    plt.close()

def main():
    results = score_models()
    print(results)

    path = os.path.join(RESULTS, "results.csv")
    results.to_csv(path, index=False)

    plot_results(results)

    print("Saved results.csv and baselines.png")

if __name__ == "__main__":
    main()