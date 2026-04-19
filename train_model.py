import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

DATA_FILE = "features_dataset.csv"
MODEL_FILE = "stress_model.joblib"

df = pd.read_csv(DATA_FILE)

feature_cols = [
    "mean_gsr",
    "std_gsr",
    "range_gsr",
    "slope_gsr",
    "mean_ir",
    "std_ir",
    "range_ir",
]

X = df[feature_cols].copy()
y = df["label"].copy()

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("Samples:", len(df))
print("Labels:", list(df["label"]))

if len(df) < 4:
    print("Warning: very small dataset, so training on all rows and skipping test split.")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y_encoded)

joblib.dump({
    "model": model,
    "label_encoder": label_encoder,
    "feature_cols": feature_cols
}, MODEL_FILE)

print(f"Saved model to {MODEL_FILE}")