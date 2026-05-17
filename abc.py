import requests
import pandas as pd
from datetime import datetime, timedelta, UTC

# ---------------- PROMETHEUS API ----------------
PROM_URL = "http://localhost:9090/api/v1/query_range"

# ---------------- TIME RANGE ----------------
end = datetime.now(UTC)
start = end - timedelta(hours=2)   # change to 3 if needed

params_base = {
    "start": start.isoformat(),
    "end": end.isoformat(),
    "step": "15s"
}

# ---------------- PROMETHEUS QUERIES ----------------
queries = {
    # CPU usage %
    "cpu": '100 * (1 - avg(rate(windows_cpu_time_total{mode="idle"}[5m])) by (instance))',

    # RAM usage %
    "ram": '100*(1-(windows_memory_available_bytes/windows_memory_physical_total_bytes))',

    # Disk usage %
    "disk": '100*(1-(windows_logical_disk_free_bytes/windows_logical_disk_size_bytes))',

    # Network usage (bytes/sec)
    "network": 'rate(windows_net_bytes_total[5m])'
}

data = []

print("Fetching data from Prometheus...\n")

# ---------------- FETCH LOOP ----------------
for feature, query in queries.items():
    print(f"Fetching {feature}...")

    params = params_base.copy()
    params["query"] = query

    response = requests.get(PROM_URL, params=params)
    result_json = response.json()

    if result_json["status"] != "success":
        print(f"Error fetching {feature}")
        continue

    for result in result_json['data']['result']:
        instance = result['metric'].get('instance', 'unknown')

        for value in result['values']:
            timestamp = datetime.fromtimestamp(value[0])
            val = float(value[1])

            data.append({
                "instance": instance,
                "timestamp": timestamp,
                "feature": feature,
                "value": val
            })

# ---------------- DATAFRAME ----------------
df = pd.DataFrame(data)

# Convert to ML format (pivot)
df_final = df.pivot_table(
    index=["timestamp", "instance"],
    columns="feature",
    values="value"
).reset_index()

# ---------------- CLEANING ----------------
df_final = df_final.dropna()

# Round values (clean look)
df_final["cpu"] = df_final["cpu"].round(2)
df_final["ram"] = df_final["ram"].round(2)
df_final["disk"] = df_final["disk"].round(2)
df_final["network"] = df_final["network"].round(2)

# ---------------- SAVE ----------------
df_final.to_csv("lab_data22.csv", index=False)

print("\nDataset created successfully!")
print(df_final.head())

print("\nSaved as lab_data.csv")