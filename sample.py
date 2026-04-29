'''import pandas as pd

file = "cic_iot_diad_step1_labelled_merged_cleaned.csv"
rows = 0
for chunk in pd.read_csv(file, chunksize=500_000, low_memory=False):
    rows += len(chunk)

print("Total rows:", rows)'''

'''import pandas as pd

file = "cic_iot_diad_step1_labelled_merged_cleaned.csv"

label_counts = {}

for chunk in pd.read_csv(file, usecols=["Label"], chunksize=500_000):
    counts = chunk["Label"].value_counts()
    for k, v in counts.items():
        label_counts[k] = label_counts.get(k, 0) + v

print("Label distribution:", label_counts)
'''
import pandas as pd

file = "cic_iot_diad_step1_labelled_merged_cleaned.csv"

category_counts = {}

for chunk in pd.read_csv(file, usecols=["attack_category"], chunksize=500_000):
    counts = chunk["attack_category"].value_counts()
    for k, v in counts.items():
        category_counts[k] = category_counts.get(k, 0) + v

print("Attack category distribution:")
for k, v in category_counts.items():
    print(k, ":", v)

