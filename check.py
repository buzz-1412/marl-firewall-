import pandas as pd

df = pd.read_csv("data/cic_iot_diad_step3_with_anomaly.csv", usecols=["Label"])
print(df["Label"].value_counts())
