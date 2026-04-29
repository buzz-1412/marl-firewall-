import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "cic_iot_diad_step3_with_anomaly.csv")
OUT_FILE = os.path.join(BASE_DIR, "models", "rl_state_scaler.pkl")

STATE_COLS = [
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
    "anomaly_score",
]

os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

samples = []
target_n = 300_000
seen = 0

for chunk in pd.read_csv(DATA_FILE, usecols=STATE_COLS, chunksize=200_000):
    chunk.columns = [c.strip() for c in chunk.columns]
    chunk = chunk.replace([float("inf"), float("-inf")], 0).fillna(0)

    samples.append(chunk)
    seen += len(chunk)
    if seen >= target_n:
        break

df = pd.concat(samples, ignore_index=True)
df = df.sample(n=min(target_n, len(df)), random_state=42)

scaler = StandardScaler()
scaler.fit(df.values)

joblib.dump(scaler, OUT_FILE)
print(f"[OK] Saved RL scaler -> {OUT_FILE}")
