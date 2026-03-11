import joblib
import os
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from preprocessing import load_and_clean_data
from feature_engineering import select_features, encode_features
from train import BASE_DIR

DATA_PATH = os.path.join(BASE_DIR, "data", "survey.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgboost.pkl")


def evaluate():

    df = load_and_clean_data(DATA_PATH)

    X, y = select_features(df)

    X, encoders = encode_features(X)

    model = joblib.load(MODEL_PATH)

    preds = model.predict(X)

    probs = model.predict_proba(X)[:,1]

    accuracy = accuracy_score(y, preds)
    roc = roc_auc_score(y, probs)

    return accuracy, roc