# backend/predict_cli.py
import sys, json, os, pickle
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'xgboost_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')       # optional but recommended
META_PATH = os.path.join(BASE_DIR, 'xgb_meta.json')     # optional but recommended

# load artifacts
if not os.path.exists(MODEL_PATH):
    print(json.dumps({"error": f"Model not found at {MODEL_PATH}"}))
    sys.exit(1)

model = pickle.load(open(MODEL_PATH, 'rb'))

scaler = None
if os.path.exists(SCALER_PATH):
    scaler = pickle.load(open(SCALER_PATH, 'rb'))

meta = {}
if os.path.exists(META_PATH):
    with open(META_PATH, 'r') as f:
        meta = json.load(f)

feature_columns = meta.get('feature_columns', None)
median_values = meta.get('median_values', {})
dummy_columns = meta.get('dummy_columns', [])

def preprocess(payload):
    # payload: dict with raw feature names (same as training CSV)
    df = pd.DataFrame([payload])

    # Replace zeros with NaN and fill with median for numeric fields (if they exist)
    for col in ['BMI', 'HbA1C_level', 'blood_glucose_level']:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
        else:
            df[col] = np.nan
        df[col].fillna(median_values.get(col, 0), inplace=True)

    # One-hot encode categorical features same as training
    df = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=True)

    # Ensure dummy columns exist
    for dc in dummy_columns:
        if dc not in df.columns:
            df[dc] = 0

    # If feature_columns saved, ensure we keep that order and all columns present
    if feature_columns:
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
        X = df[feature_columns].astype(float)
    else:
        # fallback: use all columns except Outcome if present
        if 'Outcome' in df.columns:
            df = df.drop(columns=['Outcome'])
        X = df.astype(float)

    # Scale if scaler exists
    if scaler is not None:
        X_scaled = scaler.transform(X)
    else:
        X_scaled = X.values

    return X_scaled

def main():
    try:
        raw = sys.stdin.read()
        if not raw:
            print(json.dumps({"error":"No input provided"}))
            sys.exit(1)
        payload = json.loads(raw)
        X = preprocess(payload)
        pred = int(model.predict(X)[0])
        prob = None
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(X)[0][1])
        output = {"prediction": pred, "probability": prob}
        print(json.dumps(output))
    except Exception as e:
        # print error JSON and exit non-zero
        err = {"error": str(e)}
        print(json.dumps(err))
        sys.exit(1)

if __name__ == "__main__":
    main()
