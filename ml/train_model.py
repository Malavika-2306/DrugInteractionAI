import pandas as pd
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")

def train_model():

    X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).squeeze()

    X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze()

    print("Training Data:", X_train.shape)
    print("Testing Data:", X_test.shape)

    X_train = X_train.astype(str)
    X_test = X_test.astype(str)

    X_train = X_train.apply(lambda row: sorted(row), axis=1, result_type="expand")
    X_test = X_test.apply(lambda row: sorted(row), axis=1, result_type="expand")

    preprocessor = ColumnTransformer(
        transformers=[
            ("drugs", OneHotEncoder(handle_unknown="ignore"), [0, 1])
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    print("\nTraining Random Forest Model...")

    model.fit(X_train, y_train)

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(
        model,
        os.path.join(MODEL_DIR, "drug_interaction_model.pkl")
    )

    print("\nModel Training Completed!")

    print("Model saved successfully.")


if __name__ == "__main__":
    train_model()