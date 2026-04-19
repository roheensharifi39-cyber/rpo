# ESP32 Stress and Physiological Arousal Detection System

## Overview
This project is a prototype biomedical sensing and machine learning system that uses an **ESP32**, a **MAX30102 pulse sensor**, and a **GSR (galvanic skin response) sensor** to detect changes in physiological arousal. The ESP32 collects raw biometric data and streams it to Python, where the signals are logged, processed, converted into features, and classified using a machine learning model.

This is a **proof-of-concept stress / arousal detection pipeline**, not a medical device.

---

## Hardware
- ESP32
- MAX30102 pulse / IR sensor
- GSR sensor
- Breadboard and jumper wires
- USB connection to laptop

---

## Software
- PlatformIO / Arduino C++
- Python 3
- pyserial
- matplotlib
- pandas
- scikit-learn
- joblib

---

## What the Project Does
The system collects:
- **GSR data** for physiological arousal / skin conductance changes
- **IR pulse data** from the MAX30102 for heart-related signal analysis

The Python pipeline then:
- logs live sensor data
- analyzes GSR trends
- estimates BPM from IR peaks
- extracts signal features
- trains a machine learning model on labeled recordings
- predicts whether a session looks more like **calm** or **stress-like activation**

---

## Project Pipeline

### 1. Embedded Data Collection
The ESP32 runs `src/main.cpp` and prints serial data in CSV form:

```text
time_ms,gsr,ir
