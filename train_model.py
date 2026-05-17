import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# ---------------- LOAD DATA ----------------
df = pd.read_csv("lab_data.csv")

print("Dataset loaded successfully\n")
print(df.head())

# ---------------- SELECT FEATURES ----------------
X = df[["cpu", "ram", "disk", "network"]]

# ---------------- SCALE DATA ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nData scaling done")


# ---------------- TRAIN MODEL ----------------
model = IsolationForest(
    n_estimators=100,
    contamination=0.05,   # 5% anomalies
    random_state=42
)

model.fit(X_scaled)

print("\nModel trained successfully")

# ---------------- PREDICT ----------------
df["anomaly"] = model.predict(X_scaled)

# ---------------- CONVERT RESULT ----------------
df["status"] = df["anomaly"].apply(lambda x: "Normal" if x == 1 else "Anomaly")

# ---------------- OPTIONAL STATE ----------------
def get_state(row):
    if row["cpu"] < 10 and row["network"] < 5000:
        return "idle"
    elif row["cpu"] < 40:
        return "normal"
    else:
        return "heavy"

df["state"] = df.apply(get_state, axis=1)

# ---------------- SAVE OUTPUT ----------------
df.to_csv("final_output.csv", index=False)

print("\nFinal output saved as final_output.csv")

# ---------------- SHOW RESULT ----------------
print("\nSample Results:\n")
print(df[["instance", "cpu", "ram", "network", "status", "state"]].head(20))