from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm


RESULTS = Path("/content/drive/MyDrive/oil-volatility-project/results")
HORIZON = 5

BASELINES = {
    "har": "HAR",
    "garch": "GARCH",
    "lightgbm_gpr": "LightGBM (GPR)",
    "lightgbm_flat": "LightGBM (flat)"
}

def read_losses(model):
    predictions = pd.read_csv(RESULTS / "predictions" / f"{model}.csv")
    test = predictions[predictions["set"] == "test"].reset_index(drop=True)

    actual_var = test["actual"] ** 2
    predicted_var = test["predicted"] ** 2

    ratio = actual_var / predicted_var

    return {"qlike": ratio - np.log(ratio) - 1, "mse": (actual_var - predicted_var) ** 2}

def dm_test(gnn_loss, baseline_loss):
    diff = gnn_loss - baseline_loss
    n = len(diff)

    mean_diff = diff.mean()
    centered = (diff - mean_diff).to_numpy()
    variance = (centered ** 2).sum() / n

    for lag in range(1, HORIZON):
        covariance = (centered[lag:] * centered[:-lag]).sum() / n
        weight = 1 - lag / HORIZON
        variance += 2 * weight * covariance

    se = np.sqrt(variance / n)
    statistic = mean_diff / se
    p_value = 2 * (1 - norm.cdf(abs(statistic)))

    return mean_diff, se, statistic, p_value

def run_tests():
    gnn = read_losses("lightgbm_gnn")
    rows = []

    for model, label in BASELINES.items():
        baseline = read_losses(model)

        for metric in ("qlike", "mse"):
            diff, se, statistic, p_value = dm_test(gnn[metric], baseline[metric])

            rows.append({
                "baseline": label,
                "metric": metric,
                "difference": diff,
                "error": se,
                "statistic": statistic,
                "p_value": p_value
            })

    return pd.DataFrame(rows)


def plot_results(results):
    qlike = results[results["metric"] == "qlike"]
    wins = (qlike["difference"] < 0) & (qlike["p_value"] < 0.05)

    plt.figure(figsize=(9, 3.5))

    plt.errorbar(
        qlike["difference"],
        qlike["baseline"],
        xerr=1.96 * qlike["error"],
        fmt="o",
        color="#257de0",
        capsize=4
    )

    plt.axvline(0, color="gray", linestyle="--")
    plt.xlabel("GNN loss minus baseline loss (QLIKE, 95% interval)")
    plt.title(f"The GNN model is significantly better than {wins.sum()} of {len(qlike)} baselines")

    plt.tight_layout()
    plt.savefig(RESULTS / "dm_test.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    results = run_tests()
    print(results.round(4).to_string(index=False))
    results.to_csv(RESULTS / "dm_test.csv", index=False)
    plot_results(results)
    print("Saved dm_test.csv and dm_test.png")