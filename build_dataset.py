import csv
import math
from pathlib import Path

SESSIONS_DIR = Path("sessions")
OUTPUT_FILE = "features_dataset.csv"

def mean(values):
    return sum(values) / len(values) if values else 0.0

def std(values):
    if not values:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((x - mu) ** 2 for x in values) / len(values))

def slope(time_vals, signal_vals):
    if len(time_vals) < 2:
        return 0.0
    dt = (time_vals[-1] - time_vals[0]) / 1000.0
    if dt <= 0:
        return 0.0
    return (signal_vals[-1] - signal_vals[0]) / dt

def smooth_exp(values, alpha=0.90):
    if not values:
        return []
    out = [values[0]]
    for i in range(1, len(values)):
        out.append(alpha * out[-1] + (1 - alpha) * values[i])
    return out

def infer_label(filename):
    name = filename.lower()
    if name.startswith("calm_"):
        return "calm"
    if name.startswith("stress_"):
        return "stress"
    if name.startswith("recovery_"):
        return "recovery"
    return "unknown"

def extract_features(csv_path):
    time_ms, gsr, ir = [], [], []

    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        print(f"Reading {csv_path.name} | header={header}")

        for row in reader:
            if len(row) != 3:
                continue
            try:
                time_ms.append(int(row[0]))
                gsr.append(int(row[1]))
                ir.append(int(row[2]))
            except ValueError:
                continue

    print(f"Parsed rows: {len(time_ms)}")

    if not time_ms:
        return None

    gsr_smooth = smooth_exp(gsr)

    return {
        "mean_gsr": mean(gsr),
        "std_gsr": std(gsr),
        "range_gsr": max(gsr) - min(gsr),
        "slope_gsr": slope(time_ms, gsr_smooth),
        "mean_ir": mean(ir),
        "std_ir": std(ir),
        "range_ir": max(ir) - min(ir),
    }

if not SESSIONS_DIR.exists():
    print("sessions folder not found")
    raise SystemExit

rows = []
files = sorted(SESSIONS_DIR.glob("*.csv"))
print("Found files:", [f.name for f in files])

for file in files:
    label = infer_label(file.name)
    print(f"{file.name} -> {label}")

    if label == "unknown":
        print("Skipping unknown label")
        continue

    feats = extract_features(file)
    if feats is None:
        print("Skipping empty file")
        continue

    row = {"file": file.name, "label": label}
    row.update(feats)
    rows.append(row)

print("Usable rows:", len(rows))

if not rows:
    print("No usable labeled CSV files found.")
    raise SystemExit

fieldnames = [
    "file", "label",
    "mean_gsr", "std_gsr", "range_gsr", "slope_gsr",
    "mean_ir", "std_ir", "range_ir"
]

with open(OUTPUT_FILE, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved dataset to {OUTPUT_FILE}")