import csv
import math
import matplotlib.pyplot as plt

CSV_FILE = "stress_data.csv"

time_ms = []
gsr = []
ir = []

# -------------------------
# Load CSV
# -------------------------
with open(CSV_FILE, "r") as f:
    reader = csv.reader(f)
    next(reader)  # skip header

    for row in reader:
        if len(row) != 3:
            continue
        time_ms.append(int(row[0]))
        gsr.append(int(row[1]))
        ir.append(int(row[2]))

if not time_ms:
    print("No data found in CSV.")
    raise SystemExit

# -------------------------
# Exponential smoothing
# S_n = alpha*S_(n-1) + (1-alpha)*x_n
# -------------------------
alpha = 0.90

gsr_smooth = [gsr[0]]
for i in range(1, len(gsr)):
    smoothed = alpha * gsr_smooth[-1] + (1 - alpha) * gsr[i]
    gsr_smooth.append(smoothed)

ir_smooth = [ir[0]]
for i in range(1, len(ir)):
    smoothed = alpha * ir_smooth[-1] + (1 - alpha) * ir[i]
    ir_smooth.append(smoothed)

# -------------------------
# Basic statistics
# mean = sum(x)/n
# std = sqrt(sum((x-mu)^2)/n)
# slope = (y_end - y_start)/(t_end - t_start)
# -------------------------
def mean(values):
    return sum(values) / len(values) if values else 0

def std(values):
    if not values:
        return 0
    mu = mean(values)
    variance = sum((x - mu) ** 2 for x in values) / len(values)
    return math.sqrt(variance)

def slope(time_vals, signal_vals):
    if len(time_vals) < 2:
        return 0
    dt = (time_vals[-1] - time_vals[0]) / 1000.0
    if dt <= 0:
        return 0
    return (signal_vals[-1] - signal_vals[0]) / dt

mean_gsr = mean(gsr)
std_gsr = std(gsr)
slope_gsr = slope(time_ms, gsr_smooth)
range_gsr = max(gsr) - min(gsr)

mean_ir = mean(ir)
std_ir = std(ir)
slope_ir = slope(time_ms, ir_smooth)

# -------------------------
# Simple BPM estimate from IR peaks
# BPM = 60000 / delta_t_ms
# -------------------------
peak_times = []
peak_values = []

baseline_ir = mean(ir_smooth)
min_peak_distance_ms = 400
last_peak_time = -10**9

for i in range(1, len(ir_smooth) - 1):
    is_peak = (
        ir_smooth[i] > ir_smooth[i - 1]
        and ir_smooth[i] > ir_smooth[i + 1]
        and ir_smooth[i] > baseline_ir
    )
    if is_peak and (time_ms[i] - last_peak_time >= min_peak_distance_ms):
        peak_times.append(time_ms[i])
        peak_values.append(ir_smooth[i])
        last_peak_time = time_ms[i]

bpm_values = []
bpm_times = []

for i in range(1, len(peak_times)):
    delta_t = peak_times[i] - peak_times[i - 1]
    if delta_t > 0:
        bpm = 60000 / delta_t
        if 40 <= bpm <= 180:
            bpm_values.append(bpm)
            bpm_times.append(peak_times[i])

mean_bpm = mean(bpm_values)
std_bpm = std(bpm_values)
slope_bpm = slope(bpm_times, bpm_values) if len(bpm_values) >= 2 else 0

# -------------------------
# Rule-based AI interpretation
# -------------------------
score = 0
reasons = []

# GSR interpretation
if slope_gsr > 0.5:
    score += 2
    reasons.append("GSR is trending upward")
elif slope_gsr < -0.5:
    score -= 1
    reasons.append("GSR is trending downward")

if std_gsr > 18:
    score += 1
    reasons.append("GSR variability is elevated")

if range_gsr > 90:
    score += 1
    reasons.append("GSR range is wide")

# BPM interpretation
if mean_bpm > 95:
    score += 2
    reasons.append("Average BPM is elevated")
elif mean_bpm > 80:
    score += 1
    reasons.append("Average BPM is mildly elevated")
elif mean_bpm > 0 and mean_bpm < 65:
    score -= 1
    reasons.append("Average BPM is relatively low")

if slope_bpm > 0.05:
    score += 1
    reasons.append("BPM is trending upward")
elif slope_bpm < -0.05:
    score -= 1
    reasons.append("BPM is trending downward")

# Final label
if score <= -1:
    state = "recovery / low arousal"
elif score <= 1:
    state = "stable / mild arousal"
elif score <= 3:
    state = "moderate activation"
else:
    state = "elevated arousal / stress-like activation"

# -------------------------
# Print results
# -------------------------
print("----- AI INTERPRETATION REPORT -----")
print(f"Mean GSR: {mean_gsr:.2f}")
print(f"Std GSR: {std_gsr:.2f}")
print(f"GSR range: {range_gsr}")
print(f"GSR slope (units/sec): {slope_gsr:.4f}")
print()
print(f"Detected BPM values: {len(bpm_values)}")
print(f"Average BPM: {mean_bpm:.2f}")
print(f"BPM std: {std_bpm:.2f}")
print(f"BPM slope (bpm/sec): {slope_bpm:.4f}")
print()
print(f"AI Score: {score}")
print(f"Predicted State: {state}")

if reasons:
    print("\nWhy:")
    for r in reasons:
        print(f"- {r}")
else:
    print("\nWhy:")
    print("- Signals were mostly stable")

# -------------------------
# Plots
# -------------------------
plt.figure()
plt.plot(time_ms, gsr, label="Raw GSR")
plt.plot(time_ms, gsr_smooth, label="Smoothed GSR")
plt.xlabel("Time (ms)")
plt.ylabel("GSR")
plt.title("GSR Analysis")
plt.legend()

plt.figure()
plt.plot(time_ms, ir, label="Raw IR")
plt.plot(time_ms, ir_smooth, label="Smoothed IR")
if peak_times:
    plt.scatter(peak_times, peak_values, label="Detected Peaks")
plt.xlabel("Time (ms)")
plt.ylabel("IR")
plt.title("IR Analysis")
plt.legend()

if bpm_values:
    plt.figure()
    plt.plot(bpm_times, bpm_values, marker="o")
    plt.xlabel("Time (ms)")
    plt.ylabel("BPM")
    plt.title("Estimated BPM Over Time")

plt.show()