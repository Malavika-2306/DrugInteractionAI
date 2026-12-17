import pandas as pd
import joblib
import os

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "dataset", "clean_drug_interactions.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def preprocess_data():

    data = pd.read_csv(DATA_PATH)

    print("Original Dataset Shape:", data.shape)

    drug_encoder = LabelEncoder()
    level_encoder = LabelEncoder()

    all_drugs = pd.concat([data["Drug_1"], data["Drug_2"]])

    drug_encoder.fit(all_drugs)

    data["Drug_1"] = drug_encoder.transform(data["Drug_1"])
    data["Drug_2"] = drug_encoder.transform(data["Drug_2"])

    data["Level"] = level_encoder.fit_transform(data["Level"])

    X = data[["Drug_1", "Drug_2"]]
    y = data["Level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(drug_encoder, os.path.join(MODEL_DIR, "drug_encoder.pkl"))
    joblib.dump(level_encoder, os.path.join(MODEL_DIR, "level_encoder.pkl"))

    X_train.to_csv(os.path.join(BASE_DIR, "dataset", "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(BASE_DIR, "dataset", "X_test.csv"), index=False)

    y_train.to_csv(os.path.join(BASE_DIR, "dataset", "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(BASE_DIR, "dataset", "y_test.csv"), index=False)

    print("\nPreprocessing Completed!")
    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))
    print("Drug Classes:", len(drug_encoder.classes_))
    print("Severity Classes:", level_encoder.classes_)


if __name__ == "__main__":
    preprocess_data()