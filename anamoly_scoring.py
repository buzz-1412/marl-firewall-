import os
import numpy as np
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(BASE_DIR, "data", "cic_iot_diad_step2_features.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "data", "cic_iot_diad_step3_with_anomaly.csv")

MODEL_FILE = os.path.join(BASE_DIR, "models", "isolation_forest_model.pkl")
SCALER_FILE = os.path.join(BASE_DIR, "models", "scaler.pkl")

FEATURES = [
    "Flow Duration",
    "Total Fwd Packet",
    "Total Bwd packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "SYN Flag Count",
    "ACK Flag Count",
]

iso_forest = joblib.load(MODEL_FILE)
scaler = joblib.load(SCALER_FILE)

def clean_chunk(chunk):
    chunk.columns = [c.strip() for c in chunk.columns]
    chunk = chunk.replace([np.inf, -np.inf], 0).fillna(0)
    return chunk

print("[INFO] Pass-1: finding global min/max decision_function scores...")
global_min = float("inf")
global_max = float("-inf")

for chunk in pd.read_csv(INPUT_FILE, chunksize=200_000):
    chunk = clean_chunk(chunk)
    X = scaler.transform(chunk[FEATURES])
    scores = iso_forest.decision_function(X)

    smin = float(np.min(scores))
    smax = float(np.max(scores))
    global_min = min(global_min, smin)
    global_max = max(global_max, smax)

print("[INFO] global_min=", global_min, "global_max=", global_max)

den = (global_max - global_min) if (global_max - global_min) != 0 else 1.0

print("[INFO] Pass-2: writing anomaly_score with global normalization...")
first_write = True

for chunk in pd.read_csv(INPUT_FILE, chunksize=200_000):
    chunk = clean_chunk(chunk)
    X = scaler.transform(chunk[FEATURES])
    scores = iso_forest.decision_function(X)

    # Normalize globally into [0,1] then invert so higher = more anomalous
    norm = (scores - global_min) / den
    anomaly_score = 1.0 - norm
    anomaly_score = np.clip(anomaly_score, 0.0, 1.0)

    chunk["anomaly_score"] = anomaly_score

    chunk.to_csv(
        OUTPUT_FILE,
        mode="a",
        header=first_write,
        index=False
    )
    first_write = False

print("[OK] Saved:", OUTPUT_FILE)
