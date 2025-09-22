import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
from sklearn.utils import shuffle
import sys
import os

def train_xgboost(file_path, sample_size=None):
    try:
        print(f"Loading dataset from: {file_path}", file=sys.stderr)
        df = pd.read_csv(file_path)
        print(f"Dataset loaded with {len(df)} rows", file=sys.stderr)

        # If sample_size is specified, take a random sample
        if sample_size and sample_size < len(df):
            df = shuffle(df, random_state=42).iloc[:sample_size]
            print(f"Using sample of {sample_size} rows for training", file=sys.stderr)

        # Preprocessing
        print("Starting preprocessing...", file=sys.stderr)
        df[['BMI', 'HbA1C_level', 'blood_glucose_level']] = df[['BMI', 'HbA1C_level', 'blood_glucose_level']].replace(0, np.NaN)
        for col in ['BMI', 'HbA1C_level', 'blood_glucose_level']:
            df[col].fillna(df[col].median(), inplace=True)

        df = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=True)
        print("Preprocessing done.", file=sys.stderr)

        # Features and target
        X = df.drop('Outcome', axis=1)
        y = df['Outcome']

        # Scaling
        scaler = RobustScaler()
        X = scaler.fit_transform(X)
        X = pd.DataFrame(X, columns=df.columns[:-1])

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Train size: {len(X_train)}, Test size: {len(X_test)}", file=sys.stderr)

        # Train XGBoost
        print("Training XGBoost model...", file=sys.stderr)
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        xgb_model.fit(X_train, y_train)
        print("XGBoost training completed.", file=sys.stderr)

        # Predictions
        y_pred = xgb_model.predict(X_test)

        # Metrics
        results = {
            'accuracy': round(accuracy_score(y_test, y_pred), 3),
            'precision': round(precision_score(y_test, y_pred), 3),
            'recall': round(recall_score(y_test, y_pred), 3),
            'f1_score': round(f1_score(y_test, y_pred), 3),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }

        print("Model evaluation metrics:", file=sys.stderr)
        print(results, file=sys.stderr)

        # Save model
        model_path = os.path.join(os.path.dirname(file_path), 'xgboost_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(xgb_model, f)
        print(f"XGBoost model saved to {model_path}", file=sys.stderr)

        return results

    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        raise

if __name__ == '__main__':
    try:
        # Adjust the path to your dataset
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(script_dir, 'diabetes_prediction_dataset.csv')

        # For initial testing, can use a smaller sample
        train_xgboost(dataset_path, sample_size=10000)
    except Exception as e:
        print(f"Fatal Error: {str(e)}", file=sys.stderr)
        sys.exit(1)
