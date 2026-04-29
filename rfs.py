import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


# ---------------- CONFIG ----------------
TARGET_PER_CLASS = 50_000     # 50k benign + 50k attack = 100k rows total
CHUNKSIZE = 200_000           # adjust based on RAM
RANDOM_STATE = 42
N_ESTIMATORS = 200            # fewer= faster, more=stable (start 100-200)
MAX_DEPTH = None              # set e.g. 18 for speed
# ---------------------------------------


def balanced_sample_from_big_csv(csv_path, target_per_class, chunksize=200_000, random_state=42):
    rng = np.random.default_rng(random_state)

    keep_cols = None
    benign_parts = []
    attack_parts = []
    benign_count = 0
    attack_count = 0

    # first pass: get header columns only (fast)
    header = pd.read_csv(csv_path, nrows=0)
    header.columns = header.columns.str.strip()
    if "Label" not in header.columns:
        raise ValueError("Label column not found in dataset!")

    # We'll read all columns but keep numeric later. If you know exact feature cols, you can restrict usecols.
    keep_cols = header.columns.tolist()

    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False, usecols=keep_cols):
        chunk.columns = chunk.columns.str.strip()
        if "Label" not in chunk.columns:
            continue

        # basic cleanup
        chunk = chunk.replace([np.inf, -np.inf], np.nan).fillna(0)

        # split by label
        b = chunk[chunk["Label"] == 0]
        a = chunk[chunk["Label"] == 1]

        # sample from each chunk to avoid bias
        if benign_count < target_per_class and len(b) > 0:
            need = target_per_class - benign_count
            take = min(need, len(b))
            b_s = b.sample(n=take, random_state=int(rng.integers(0, 1_000_000_000)))
            benign_parts.append(b_s)
            benign_count += take

        if attack_count < target_per_class and len(a) > 0:
            need = target_per_class - attack_count
            take = min(need, len(a))
            a_s = a.sample(n=take, random_state=int(rng.integers(0, 1_000_000_000)))
            attack_parts.append(a_s)
            attack_count += take

        print(f"[INFO] sampled benign={benign_count}/{target_per_class}, attack={attack_count}/{target_per_class}")

        if benign_count >= target_per_class and attack_count >= target_per_class:
            break

    if benign_count == 0 or attack_count == 0:
        raise RuntimeError(
            f"Sampling failed. benign_count={benign_count}, attack_count={attack_count}. "
            "Maybe labels are missing/incorrect or file is not mixed."
        )

    df_small = pd.concat(benign_parts + attack_parts, ignore_index=True)
    df_small = df_small.sample(frac=1.0, random_state=random_state).reset_index(drop=True)  # shuffle
    return df_small


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_FILE = os.path.join(BASE_DIR, "data", "cic_iot_diad_allparams_merged.csv")

    OUTPUT_DIR = os.path.join(BASE_DIR, "feature_results")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1) Build balanced small dataset (fast, no full load)
    print("[INFO] Creating balanced sample from large CSV...")
    df = balanced_sample_from_big_csv(DATA_FILE, TARGET_PER_CLASS, CHUNKSIZE, RANDOM_STATE)
    print("[OK] Sample shape:", df.shape)
    print("[OK] Label distribution:", df["Label"].value_counts().to_dict())

    # Optional: Save the small dataset for reuse
    small_path = os.path.join(OUTPUT_DIR, f"mini_balanced_{2*TARGET_PER_CLASS}.csv")
    df.to_csv(small_path, index=False)
    print("[OK] Saved mini dataset ->", small_path)

    # 2) Prepare X/y
    df.columns = df.columns.str.strip()
    X = df.drop(columns=["Label"], errors="ignore")
    y = df["Label"].astype(int)

    # keep only numeric features
    X = X.select_dtypes(include=["number"])

    # 3) Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )

    # 4) Train RF (faster settings)
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        max_depth=MAX_DEPTH
    )
    print("[INFO] Training RandomForest...")
    rf.fit(X_train, y_train)

    # 5) Importance + save
    importances = rf.feature_importances_
    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    csv_path = os.path.join(OUTPUT_DIR, "feature_importance.csv")
    xlsx_path = os.path.join(OUTPUT_DIR, "feature_importance.xlsx")
    txt_path = os.path.join(OUTPUT_DIR, "feature_importance.txt")

    feature_importance.to_csv(csv_path, index=False)
    feature_importance.to_excel(xlsx_path, index=False)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Random Forest Feature Importance Ranking\n")
        f.write("=" * 50 + "\n")
        for _, row in feature_importance.iterrows():
            f.write(f"{row['Feature']:<40} {row['Importance']:.6f}\n")

    print("\n✅ Files saved successfully:")
    print("Mini dataset:", small_path)
    print("CSV :", csv_path)
    print("XLSX:", xlsx_path)
    print("TXT :", txt_path)


if __name__ == "__main__":
    main()