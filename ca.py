import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load reduced dataset (step-2 output)
df = pd.read_csv("cic_iot_diad_step2_features.csv")

# Remove Label for correlation analysis
features_only = df.drop(columns=["Label"])

# Compute correlation matrix
corr_matrix = features_only.corr()

# Plot heatmap
plt.figure(figsize=(10,8))
sns.heatmap(corr_matrix, cmap="coolwarm", annot=False)
plt.title("Feature Correlation Heatmap")
plt.show()

# Identify highly correlated pairs
threshold = 0.9
high_corr = []

for i in range(len(corr_matrix.columns)):
    for j in range(i):
        if abs(corr_matrix.iloc[i, j]) > threshold:
            high_corr.append((corr_matrix.columns[i],
                              corr_matrix.columns[j],
                              corr_matrix.iloc[i, j]))

print("Highly correlated feature pairs (>0.9):")
for pair in high_corr:
    print(pair)