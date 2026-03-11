import pandas as pd


def normalize_gender(g):

    g = str(g).lower()

    if g in ["male", "m", "man"]:
        return "Male"

    elif g in ["female", "f", "woman"]:
        return "Female"

    else:
        return "Other"


def load_and_clean_data(path):

    df = pd.read_csv(path)

    # Age filtering
    if "Age" in df.columns:
        df = df[(df["Age"] >= 18) & (df["Age"] <= 75)]

    # Normalize gender
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].apply(normalize_gender)

    # Missing value handling
    if "self_employed" in df.columns:
        df["self_employed"] = df["self_employed"].fillna("Unknown")

    if "work_interfere" in df.columns:
        df["work_interfere"] = df["work_interfere"].fillna("Unknown")

    return df