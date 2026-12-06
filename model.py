"""
Pokemon type classification - model.py

Trains and compares four multiclass classification models using G2.csv:
Logistic Regression, KNN, Decision Tree, and Random Forest.

Run:
    python model.py

The script saves:
    best_pokemon_model.joblib
    model_metrics.csv

For prediction from another Python file:
    import joblib
    artifacts = joblib.load("best_pokemon_model.joblib")
    model = artifacts["model"]
    label_encoder = artifacts["label_encoder"]

    sample = {
        "height_dm": 7,
        "weight_hg": 69,
        "base_experience": 64,
        "hp": 45,
        "attack": 49,
        "defense": 49
    }
    predicted_encoded = model.predict(pd.DataFrame([sample]))[0]
    predicted_type = label_encoder.inverse_transform([predicted_encoded])[0]
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ---------------------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "G2.csv"
MODEL_PATH = BASE_DIR / "best_pokemon_model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_PATH}. Keep G2.csv in the same folder as model.py."
    )

battle = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully")
print("Dataset shape:", battle.shape)


# ---------------------------------------------------------------------
# 2. Prepare features and target
# ---------------------------------------------------------------------

TARGET = "type_1"

# id and name identify each Pokemon; they are not useful numeric
# measurements for this classification task.
# type_2 is excluded to follow the notebook's preprocessing decision.
drop_columns = ["id", "name", "type_2"]
battle = battle.drop(columns=drop_columns, errors="ignore")

# Remove rows with a missing target, if any.
battle = battle.dropna(subset=[TARGET]).copy()

# Keep only numeric predictor columns.
X = battle.drop(columns=[TARGET]).select_dtypes(include=np.number).copy()
y_text = battle[TARGET].astype(str)

feature_columns = X.columns.tolist()


# ---------------------------------------------------------------------
# 3. Encode target and split data
# ---------------------------------------------------------------------

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_text)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)


# ---------------------------------------------------------------------
# 4. Define preprocessing and models
# ---------------------------------------------------------------------

def build_model_pipeline(classifier):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_columns,
            )
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


models = {
    "Logistic Regression": build_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=42)
    ),
    "KNN": build_model_pipeline(KNeighborsClassifier()),
    "Decision Tree": build_model_pipeline(DecisionTreeClassifier(random_state=42)),
    "Random Forest": build_model_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=42)
    ),
}


# ---------------------------------------------------------------------
# 5. Train and evaluate models
# ---------------------------------------------------------------------

results = []
trained_models = {}

for model_name, model in models.items():
    print("\n" + "=" * 60)
    print("Training:", model_name)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    f1_weighted = f1_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    f1_macro = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Weighted Precision:{precision:.4f}")
    print(f"Weighted Recall:   {recall:.4f}")
    print(f"Weighted F1:       {f1_weighted:.4f}")
    print(f"Macro F1:          {f1_macro:.4f}")

    results.append(
        {
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision_weighted": precision,
            "Recall_weighted": recall,
            "F1_weighted": f1_weighted,
            "F1_macro": f1_macro,
        }
    )
    trained_models[model_name] = model


# ---------------------------------------------------------------------
# 6. Compare models and select the best weighted-F1 model
# ---------------------------------------------------------------------

metrics_df = pd.DataFrame(results).sort_values(
    by="F1_weighted", ascending=False
)

print("\n\nMODEL COMPARISON")
print(metrics_df.to_string(index=False))

best_model_name = metrics_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBest model based on weighted F1:", best_model_name)

best_predictions = best_model.predict(X_test)

print("\nClassification report for best model:")
print(
    classification_report(
        y_test,
        best_predictions,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0,
    )
)

print("Confusion matrix for best model:")
print(
    confusion_matrix(
        y_test,
        best_predictions,
        labels=np.arange(len(label_encoder.classes_)),
    )
)


# ---------------------------------------------------------------------
# 7. Save model and supporting information
# ---------------------------------------------------------------------

artifacts = {
    "model": best_model,
    "label_encoder": label_encoder,
    "feature_columns": feature_columns,
    "best_model_name": best_model_name,
    "target_name": TARGET,
}

joblib.dump(artifacts, MODEL_PATH)
metrics_df.to_csv(METRICS_PATH, index=False)

print("\nSaved model:", MODEL_PATH)
print("Saved model comparison:", METRICS_PATH)
print("\nTraining completed successfully.")
