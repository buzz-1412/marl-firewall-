import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# If you already have compute_epsilon in replay_buffer.py, use it
from replay_buffer import compute_epsilon


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # ✅ Change input file if needed
    DATA_FILE = os.path.join(BASE_DIR, "data", "cic_iot_diad_step3_with_anomaly.csv")

    OUT_DIR = os.path.join(BASE_DIR, "plots")
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load only anomaly_score for speed (and label for grouping)
    df = pd.read_csv(DATA_FILE, usecols=["anomaly_score", "Label"], nrows=300_000)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    # Compute epsilon from anomaly score
    df["epsilon"] = df["anomaly_score"].apply(lambda z: compute_epsilon(z, eps_min=0.05, eps_max=0.90))

    # --------- Table Output (bins) ----------
    # Bin anomaly scores into ranges and compute mean epsilon
    df["anomaly_bin"] = pd.cut(df["anomaly_score"], bins=10)

    table = df.groupby("anomaly_bin").agg(
        count=("anomaly_score", "count"),
        anomaly_mean=("anomaly_score", "mean"),
        anomaly_min=("anomaly_score", "min"),
        anomaly_max=("anomaly_score", "max"),
        epsilon_mean=("epsilon", "mean"),
        epsilon_min=("epsilon", "min"),
        epsilon_max=("epsilon", "max"),
    ).reset_index()

    table_path = os.path.join(OUT_DIR, "anomaly_epsilon_table.csv")
    table.to_csv(table_path, index=False)

    print("\n✅ Saved table:", table_path)
    print(table.head(10))

    # --------- Plot 1: Anomaly vs Epsilon scatter ----------
    # sample for readable plot
    sample = df.sample(n=min(50_000, len(df)), random_state=42)

    plt.figure(figsize=(10, 6))
    plt.scatter(sample["anomaly_score"], sample["epsilon"], s=3, alpha=0.35)
    plt.title("Anomaly Score vs State-Aware Epsilon")
    plt.xlabel("Anomaly Score")
    plt.ylabel("Epsilon (Exploration Rate)")
    plt.tight_layout()

    plot1 = os.path.join(OUT_DIR, "anomaly_vs_epsilon.png")
    plt.savefig(plot1, dpi=200)
    plt.close()
    print("✅ Saved plot:", plot1)

    # --------- Plot 2: Epsilon histogram ----------
    plt.figure(figsize=(9, 5))
    plt.hist(df["epsilon"], bins=30)
    plt.title("Epsilon Distribution")
    plt.xlabel("Epsilon")
    plt.ylabel("Count")
    plt.tight_layout()

    plot2 = os.path.join(OUT_DIR, "epsilon_hist.png")
    plt.savefig(plot2, dpi=200)
    plt.close()
    print("✅ Saved plot:", plot2)

    # --------- Optional: separate mean epsilon by label ----------
    label_table = df.groupby("Label")["epsilon"].agg(["count", "mean", "min", "max"]).reset_index()
    label_path = os.path.join(OUT_DIR, "epsilon_by_label.csv")
    label_table.to_csv(label_path, index=False)

    print("\n✅ Saved label epsilon table:", label_path)
    print(label_table)


if __name__ == "__main__":
    main()