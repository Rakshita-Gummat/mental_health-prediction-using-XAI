from sklearn.preprocessing import LabelEncoder


def select_features(df):

    features = [
        "Age",
        "Gender",
        "family_history",
        "work_interfere",
        "no_employees",
        "benefits",
        "care_options",
        "leave",
        "supervisor",
        "phys_health_interview"
    ]

    features = [f for f in features if f in df.columns]

    X = df[features]

    # Encode target variable
    y = df["treatment"].map({"No": 0, "Yes": 1})

    return X, y


def encode_features(X):

    encoders = {}

    categorical_cols = X.select_dtypes(include=["object"]).columns

    for col in categorical_cols:

        le = LabelEncoder()

        X[col] = le.fit_transform(X[col].astype(str))

        encoders[col] = le

    return X, encoders