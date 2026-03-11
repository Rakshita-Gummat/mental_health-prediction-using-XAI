import shap
import joblib
import os
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import load_and_clean_data
from feature_engineering import select_features, encode_features
from train import BASE_DIR


DATA_PATH = os.path.join(BASE_DIR, "data", "survey.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgboost.pkl")

FIGURE_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(FIGURE_DIR, exist_ok=True)


def explain():

    # Load dataset
    df = load_and_clean_data(DATA_PATH)

    # Feature selection
    X, y = select_features(df)

    # Encode categorical features
    X, encoders = encode_features(X)

    # Load model
    model = joblib.load(MODEL_PATH)

    # SHAP explainer
    explainer = shap.Explainer(model)

    shap_values = explainer(X)

    # ---------- Global Importance Plot ----------
    shap.summary_plot(shap_values, X, show=False)

    summary_path = os.path.join(FIGURE_DIR, "shap_summary.png")
    plt.savefig(summary_path, bbox_inches="tight")
    plt.close()

    # ---------- Waterfall Plot ----------
    shap.plots.waterfall(shap_values[0], show=False)

    waterfall_path = os.path.join(FIGURE_DIR, "shap_waterfall.png")
    plt.savefig(waterfall_path, bbox_inches="tight")
    plt.close()

    print("SHAP plots saved to:", FIGURE_DIR)


if __name__ == "__main__":
    explain()