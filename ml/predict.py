import joblib
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")


def predict_interaction(drug1, drug2):

    model = joblib.load(
        os.path.join(MODEL_DIR, "drug_interaction_model.pkl")
    )

    drug_encoder = joblib.load(
        os.path.join(MODEL_DIR, "drug_encoder.pkl")
    )

    level_encoder = joblib.load(
        os.path.join(MODEL_DIR, "level_encoder.pkl")
    )

    if drug1 not in drug_encoder.classes_:
        print("Drug 1 not found in dataset.")
        return

    if drug2 not in drug_encoder.classes_:
        print("Drug 2 not found in dataset.")
        return

    drug1_encoded = drug_encoder.transform([drug1])[0]
    drug2_encoded = drug_encoder.transform([drug2])[0]

    input_data = pd.DataFrame(
        [[str(drug1_encoded), str(drug2_encoded)]]
    )

    input_data = input_data.apply(
        lambda row: sorted(row),
        axis=1,
        result_type="expand"
    )

    prediction = model.predict(input_data)

    severity = level_encoder.inverse_transform(prediction)

    print("\nDrug Interaction Prediction")
    print("---------------------------")
    print("Drug 1:", drug1)
    print("Drug 2:", drug2)
    print("Predicted Severity:", severity[0])


if __name__ == "__main__":

    drug1 = input("Enter first drug ID: ")
    drug2 = input("Enter second drug ID: ")

    predict_interaction(drug1, drug2)