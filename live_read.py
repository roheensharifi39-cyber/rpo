import serial
import csv
import time
import matplotlib.pyplot as plt
from collections import deque

PORT = "COM6"
BAUD = 115200
CSV_FILE = "stress_data.csv"

print("Opening serial...")
ser = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(2)
print("Serial opened.")

t_data = deque(maxlen=300)
gsr_data = deque(maxlen=300)
ir_data = deque(maxlen=300)

plt.ion()
fig, ax = plt.subplots()
line_gsr, = ax.plot([], [], label="GSR")
line_ir, = ax.plot([], [], label="IR")
ax.set_title("Live Sensor Data")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Value")
ax.legend()

with open(CSV_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["time_ms", "gsr", "ir"])

    print("Reading data... Press Ctrl+C to stop.")

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()

            if not line:
                plt.pause(0.01)
                continue

            print(line)

            if line.startswith("Starting") or line.startswith("time_ms"):
                plt.pause(0.01)
                continue

            parts = line.split(",")
            if len(parts) != 3:
                plt.pause(0.01)
                continue

            t_ms = int(parts[0])
            gsr = int(parts[1])
            ir = int(parts[2])

            writer.writerow([t_ms, gsr, ir])
            f.flush()

            t_data.append(t_ms)
            gsr_data.append(gsr)
            ir_data.append(ir)

            line_gsr.set_data(t_data, gsr_data)
            line_ir.set_data(t_data, ir_data)

            ax.relim()
            ax.autoscale_view()
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.01)

    except KeyboardInterrupt:
        print("Stopped.")

ser.close()
