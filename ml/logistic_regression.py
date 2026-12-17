import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load training and testing data
X_train = pd.read_csv(r"C:\DrugInteractionAI\dataset\X_train.csv")
X_test = pd.read_csv(r"C:\DrugInteractionAI\dataset\X_test.csv")

y_train = pd.read_csv(r"C:\DrugInteractionAI\dataset\y_train.csv").values.ravel()
y_test = pd.read_csv(r"C:\DrugInteractionAI\dataset\y_test.csv").values.ravel()

# Convert drug IDs to strings
X_train = X_train.astype(str)
X_test = X_test.astype(str)

# Sort drug pairs
X_train = pd.DataFrame(
    [sorted(row) for row in X_train.values]
)

X_test = pd.DataFrame(
    [sorted(row) for row in X_test.values]
)

# Encode drug IDs
preprocessor = ColumnTransformer(
    transformers=[
        ("drug", OneHotEncoder(handle_unknown="ignore"), [0, 1])
    ]
)

# Create Logistic Regression model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train model
print("Training Logistic Regression...")
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("\nLOGISTIC REGRESSION RESULTS")
print("---------------------------")

print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nClassification Report:")


level_encoder = joblib.load(
    r"C:\DrugInteractionAI\models\level_encoder.pkl"
)

print(classification_report(
    y_test,
    y_pred,
    target_names=level_encoder.classes_
))