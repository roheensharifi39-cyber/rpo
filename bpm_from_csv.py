import csv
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

# -------------------------
# Smooth IR with moving average
# -------------------------
window = 5
ir_smooth = []

for i in range(len(ir)):
    start = max(0, i - window + 1)
    avg = sum(ir[start:i+1]) / (i - start + 1)
    ir_smooth.append(avg)

# -------------------------
# Peak detection
# A peak is:
# - higher than neighbors
# - above a threshold
# - far enough from last peak
# -------------------------
threshold = sum(ir_smooth) / len(ir_smooth)   # simple baseline threshold
min_peak_distance_ms = 400                    # don't allow impossible heart rates

peak_times = []
peak_values = []
last_peak_time = -10**9

for i in range(1, len(ir_smooth) - 1):
    if (
        ir_smooth[i] > ir_smooth[i - 1]
        and ir_smooth[i] > ir_smooth[i + 1]
        and ir_smooth[i] > threshold
    ):
        if time_ms[i] - last_peak_time >= min_peak_distance_ms:
            peak_times.append(time_ms[i])
            peak_values.append(ir_smooth[i])
            last_peak_time = time_ms[i]

# -------------------------
# BPM from peak spacing
# BPM = 60000 / delta_t_ms
# -------------------------
bpm_times = []
bpm_values = []

for i in range(1, len(peak_times)):
    delta_t = peak_times[i] - peak_times[i - 1]
    if delta_t > 0:
        bpm = 60000 / delta_t
        if 40 <= bpm <= 180:
            bpm_times.append(peak_times[i])
            bpm_values.append(bpm)

# -------------------------
# Plot IR + detected peaks
# -------------------------
plt.figure()
plt.plot(time_ms, ir, label="Raw IR")
plt.plot(time_ms, ir_smooth, label="Smoothed IR")
plt.scatter(peak_times, peak_values, label="Detected Peaks")
plt.xlabel("Time (ms)")
plt.ylabel("IR")
plt.title("IR Signal with Detected Peaks")
plt.legend()

# -------------------------
# Plot BPM over time
# -------------------------
plt.figure()
plt.plot(bpm_times, bpm_values, marker="o")
plt.xlabel("Time (ms)")
plt.ylabel("BPM")
plt.title("Estimated BPM Over Time")

print("Detected peaks:", len(peak_times))
print("Computed BPM values:", len(bpm_values))
if bpm_values:
    print("Average BPM:", sum(bpm_values) / len(bpm_values))
else:
    print("No valid BPM values found.")

plt.show()