import pandas as pd
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def evaluate_model():

    model = joblib.load(
        os.path.join(MODEL_DIR, "drug_interaction_model.pkl")
    )

    level_encoder = joblib.load(
        os.path.join(MODEL_DIR, "level_encoder.pkl")
    )

    X_test = pd.read_csv(
        os.path.join(DATA_DIR, "X_test.csv")
    )

    y_test = pd.read_csv(
        os.path.join(DATA_DIR, "y_test.csv")
    ).squeeze()

    X_test = X_test.astype(str)

    X_test = X_test.apply(
        lambda row: sorted(row),
        axis=1,
        result_type="expand"
    )

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nMODEL EVALUATION RESULTS")
    print("------------------------")

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=range(len(level_encoder.classes_)),
            target_names=level_encoder.classes_,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    evaluate_model()