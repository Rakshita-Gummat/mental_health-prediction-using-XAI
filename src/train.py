import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from preprocessing import load_and_clean_data
from feature_engineering import select_features, encode_features


# Project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "survey.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def train_models():

    # Ensure models directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load dataset
    df = load_and_clean_data(DATA_PATH)

    # Feature selection
    X, y = select_features(df)

    # Encode categorical variables
    X, encoders = encode_features(X)

    print("\nAfter encoding:")
    print(X.dtypes)

    print("\nTarget values:")
    print(y.unique())

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        class_weight="balanced",
        random_state=42
    )

    rf.fit(X_train, y_train)

    # XGBoost
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss"
    )

    xgb.fit(X_train, y_train)

    # Save models
    rf_path = os.path.join(MODEL_DIR, "random_forest.pkl")
    xgb_path = os.path.join(MODEL_DIR, "xgboost.pkl")
    enc_path = os.path.join(MODEL_DIR, "encoders.pkl")

    joblib.dump(rf, rf_path)
    joblib.dump(xgb, xgb_path)
    joblib.dump(encoders, enc_path)

    print("\nModels saved successfully")
    print("Random Forest:", rf_path)
    print("XGBoost:", xgb_path)
    print("Encoders:", enc_path)


if __name__ == "__main__":
    train_models()