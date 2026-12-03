import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load Dataset
if os.path.exists("ENB2012_data.xlsx"):
    df = pd.read_excel("ENB2012_data.xlsx")
elif os.path.exists("energy_efficiency.csv"):
    df = pd.read_csv("energy_efficiency.csv")
else:
    raise FileNotFoundError("Dataset file not found in this folder!")

df = df.dropna(axis=1, how="all").dropna()

readable_names = [
    "Relative Compactness",
    "Surface Area",
    "Wall Area",
    "Roof Area",
    "Overall Height",
    "Orientation",
    "Glazing Area",
    "Glazing Area Distribution",
    "Heating Load",
    "Cooling Load"
]
if len(df.columns) >= 10:
    df = df.iloc[:, :10]
    df.columns = readable_names

feature_cols = readable_names[:8]
target_cols = ["Heating Load", "Cooling Load"]

# 2. Generate 3 Required EDA Visualizations
sns.set_style("whitegrid")

plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Building Geometry vs. Heating & Cooling Load Correlation")
plt.tight_layout()
plt.savefig("eda_1_correlation.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 5))
sns.scatterplot(x="Surface Area", y="Cooling Load", hue="Overall Height", data=df, palette="viridis", s=60)
plt.title("Building Surface Area vs. Cooling Load (kWh/m²)")
plt.tight_layout()
plt.savefig("eda_2_surface_vs_cooling.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 5))
sns.boxplot(x="Glazing Area", y="Cooling Load", data=df, palette="Set2")
plt.title("Cooling Load Distribution by Window Glazing Area Ratio")
plt.tight_layout()
plt.savefig("eda_3_glazing_boxplot.png", dpi=150)
plt.close()

# 3. Train RandomForestRegressor
X = df[feature_cols]
y = df[target_cols]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# 4. Print Accuracy & Save Model
y_pred = model.predict(X_test)
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")
print(f"Heating MAE: {mean_absolute_error(y_test.iloc[:, 0], y_pred[:, 0]):.2f}")
print(f"Cooling MAE: {mean_absolute_error(y_test.iloc[:, 1], y_pred[:, 1]):.2f}")

metadata = {
    "feature_cols": feature_cols,
    "stats": {
        col: {"min": float(X[col].min()), "max": float(X[col].max()), "median": float(X[col].median())}
        for col in feature_cols
    },
    "median_heating": float(y["Heating Load"].median()),
    "median_cooling": float(y["Cooling Load"].median()),
    "median_total": float((y["Heating Load"] + y["Cooling Load"]).median())
}

joblib.dump(model, "building_energy_model.pkl")
joblib.dump(metadata, "building_metadata.pkl")
print("Done! All charts and model files saved.")