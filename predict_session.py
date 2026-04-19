import csv
import math
import sys
import joblib
import pandas as pd

MODEL_FILE = "stress_model.joblib"

def mean(values):
    return sum(values) / len(values) if values else 0.0

def std(values):
    if not values:
        return 0.0
    mu = mean(values)
    variance = sum((x - mu) ** 2 for x in values) / len(values)
    return math.sqrt(variance)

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

def estimate_bpm(time_ms, ir):
    ir_smooth = smooth_exp(ir, alpha=0.90)
    baseline = mean(ir_smooth)

    peak_times = []
    min_peak_distance_ms = 400
    last_peak_time = -10**9

    for i in range(1, len(ir_smooth) - 1):
        is_peak = (
            ir_smooth[i] > ir_smooth[i - 1]
            and ir_smooth[i] > ir_smooth[i + 1]
            and ir_smooth[i] > baseline
        )
        if is_peak and (time_ms[i] - last_peak_time >= min_peak_distance_ms):
            peak_times.append(time_ms[i])
            last_peak_time = time_ms[i]

    bpm_values = []
    for i in range(1, len(peak_times)):
        dt = peak_times[i] - peak_times[i - 1]
        if dt > 0:
            bpm = 60000.0 / dt
            if 40 <= bpm <= 180:
                bpm_values.append(bpm)
    return bpm_values

def extract_features(csv_path):
    time_ms = []
    gsr = []
    ir = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) != 3:
                continue
            try:
                time_ms.append(int(row[0]))
                gsr.append(int(row[1]))
                ir.append(int(row[2]))
            except ValueError:
                continue

    gsr_smooth = smooth_exp(gsr, alpha=0.90)
    ir_smooth = smooth_exp(ir, alpha=0.90)
    bpm_values = estimate_bpm(time_ms, ir)

    return {
        "mean_gsr": mean(gsr),
        "std_gsr": std(gsr),
        "range_gsr": max(gsr) - min(gsr) if gsr else 0.0,
        "slope_gsr": slope(time_ms, gsr_smooth),
        "mean_ir": mean(ir),
        "std_ir": std(ir),
        "range_ir": max(ir) - min(ir) if ir else 0.0,
        "slope_ir": slope(time_ms, ir_smooth),
        "mean_bpm": mean(bpm_values),
        "std_bpm": std(bpm_values),
        "num_bpm_values": len(bpm_values),
    }

if len(sys.argv) < 2:
    print("Usage: python predict_session.py <csv_file>")
    raise SystemExit

csv_file = sys.argv[1]

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
label_encoder = bundle["label_encoder"]
feature_cols = bundle["feature_cols"]

features = extract_features(csv_file)
X_new = pd.DataFrame([features])[feature_cols]

pred_encoded = model.predict(X_new)[0]
pred_label = label_encoder.inverse_transform([pred_encoded])[0]

print("Predicted state:", pred_label)
print("Features:")
for k, v in features.items():
    print(f"{k}: {v}")