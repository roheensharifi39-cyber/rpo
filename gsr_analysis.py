import csv
import math
import matplotlib.pyplot as plt

CSV_FILE = "stress_data.csv"

time_ms = []
gsr = []

# Load CSV
with open(CSV_FILE, "r") as f:
    reader = csv.reader(f)
    next(reader)  # skip header

    for row in reader:
        if len(row) != 3:
            continue
        time_ms.append(int(row[0]))
        gsr.append(int(row[1]))

# Exponential smoothing
alpha = 0.90
gsr_smooth = []

if gsr:
    gsr_smooth.append(gsr[0])
    for i in range(1, len(gsr)):
        smoothed = alpha * gsr_smooth[-1] + (1 - alpha) * gsr[i]
        gsr_smooth.append(smoothed)

# Mean
mean_gsr = sum(gsr) / len(gsr) if gsr else 0

# Standard deviation
if gsr:
    variance = sum((x - mean_gsr) ** 2 for x in gsr) / len(gsr)
    std_gsr = math.sqrt(variance)
else:
    std_gsr = 0

# Min / Max
min_gsr = min(gsr) if gsr else 0
max_gsr = max(gsr) if gsr else 0

# Slope using endpoints
if len(gsr_smooth) >= 2:
    dt = (time_ms[-1] - time_ms[0]) / 1000.0
    slope = (gsr_smooth[-1] - gsr_smooth[0]) / dt if dt > 0 else 0
else:
    slope = 0

print(f"Mean GSR: {mean_gsr:.2f}")
print(f"Std GSR: {std_gsr:.2f}")
print(f"Min GSR: {min_gsr}")
print(f"Max GSR: {max_gsr}")
print(f"GSR slope (units/sec): {slope:.4f}")

plt.figure()
plt.plot(time_ms, gsr, label="Raw GSR")
plt.plot(time_ms, gsr_smooth, label="Smoothed GSR")
plt.xlabel("Time (ms)")
plt.ylabel("GSR")
plt.title("GSR Signal Analysis")
plt.legend()
plt.show()