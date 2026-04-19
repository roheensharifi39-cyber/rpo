import serial
import time
import math
from collections import deque

import joblib
import pandas as pd

PORT = "COM6"
BAUD = 115200
MODEL_FILE = "stress_model.joblib"

# About 20 samples/sec if your ESP32 prints every 50 ms.
# 300 samples is about 15 seconds of data.
WINDOW_SIZE = 300
PREDICT_EVERY_N_SAMPLES = 40  # update prediction every ~2 seconds once window is filled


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


def estimate_bpm(time_ms, ir):
    """
    BPM comes from beat period.
    If T is the time between beats in seconds, then:
        BPM = 60 / T
    If delta_t is in milliseconds, then T = delta_t / 1000, so:
        BPM = 60000 / delta_t
    """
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


def extract_features(time_ms, gsr, ir):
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


def main():
    bundle = joblib.load(MODEL_FILE)
    model = bundle["model"]
    label_encoder = bundle["label_encoder"]
    feature_cols = bundle["feature_cols"]

    print("Loaded model.")
    print("Model features:", feature_cols)
    print(f"Opening serial on {PORT} ...")

    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)
    print("Serial opened. Close PlatformIO Serial Monitor if you get COM errors.")
    print("Waiting for enough live data to predict...\n")

    t_buf = deque(maxlen=WINDOW_SIZE)
    gsr_buf = deque(maxlen=WINDOW_SIZE)
    ir_buf = deque(maxlen=WINDOW_SIZE)

    sample_counter = 0
    last_state = None

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            if line.startswith("Starting") or line.startswith("time_ms"):
                continue

            parts = line.split(",")
            if len(parts) != 3:
                continue

            try:
                t_ms = int(parts[0])
                gsr = int(parts[1])
                ir = int(parts[2])
            except ValueError:
                continue

            t_buf.append(t_ms)
            gsr_buf.append(gsr)
            ir_buf.append(ir)
            sample_counter += 1

            if len(t_buf) < WINDOW_SIZE:
                if len(t_buf) % 50 == 0:
                    print(f"Buffering... {len(t_buf)}/{WINDOW_SIZE} samples")
                continue

            if sample_counter % PREDICT_EVERY_N_SAMPLES != 0:
                continue

            features = extract_features(list(t_buf), list(gsr_buf), list(ir_buf))
            X_live = pd.DataFrame([features])[feature_cols]

            pred_encoded = model.predict(X_live)[0]
            pred_label = label_encoder.inverse_transform([pred_encoded])[0]

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_live)[0]
                classes = label_encoder.inverse_transform(range(len(probs)))
                confidence_text = " | ".join(
                    f"{cls}: {prob:.2f}" for cls, prob in zip(classes, probs)
                )
            else:
                confidence_text = "No probability output for this model."

            mean_bpm = features.get("mean_bpm", 0.0)
            slope_gsr = features.get("slope_gsr", 0.0)
            range_gsr = features.get("range_gsr", 0.0)

            print("-" * 60)
            print(f"Predicted state: {pred_label}")
            print(f"Avg BPM: {mean_bpm:.2f}")
            print(f"GSR slope: {slope_gsr:.4f} units/sec")
            print(f"GSR range: {range_gsr:.2f}")
            print(confidence_text)

            if last_state != pred_label:
                print(f"State changed: {last_state} -> {pred_label}")
                last_state = pred_label

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()