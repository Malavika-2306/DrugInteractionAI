import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_sample_weight


# Load training and testing data
X_train = pd.read_csv(r"C:\DrugInteractionAI\dataset\X_train.csv")
X_test = pd.read_csv(r"C:\DrugInteractionAI\dataset\X_test.csv")

y_train = pd.read_csv(
    r"C:\DrugInteractionAI\dataset\y_train.csv"
).values.ravel()

y_test = pd.read_csv(
    r"C:\DrugInteractionAI\dataset\y_test.csv"
).values.ravel()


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


# One-hot encoding
encoder = OneHotEncoder(handle_unknown="ignore")

X_train_encoded = encoder.fit_transform(X_train)
X_test_encoded = encoder.transform(X_test)


# Calculate balanced sample weights
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

print("\nClass Distribution:")
print(pd.Series(y_train).value_counts())

print("\nBalanced Sample Weights:")
print(pd.Series(sample_weights).describe())


# Train XGBoost
print("\nTraining Balanced XGBoost...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

model.fit(
    X_train_encoded,
    y_train,
    sample_weight=sample_weights
)


# Predictions
y_pred = model.predict(X_test_encoded)


# Load severity encoder
level_encoder = joblib.load(
    r"C:\DrugInteractionAI\models\level_encoder.pkl"
)


# Evaluation
print("\nBALANCED XGBOOST RESULTS")
print("---------------------------")

print(
    "Accuracy:",
    round(accuracy_score(y_test, y_pred) * 100, 2),
    "%"
)

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=range(len(level_encoder.classes_)),
    target_names=level_encoder.classes_,
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    y_pred
))


# Save model and encoder
joblib.dump(
    model,
    r"C:\DrugInteractionAI\models\xgboost_model.pkl"
)

joblib.dump(
    encoder,
    r"C:\DrugInteractionAI\models\xgboost_encoder.pkl"
)

print("\nBalanced XGBoost model and encoder saved successfully!")