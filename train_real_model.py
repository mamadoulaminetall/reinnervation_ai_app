import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report

# -----------------------------
# CHECK FILE
# -----------------------------
if not os.path.exists("dataset.csv"):
    raise FileNotFoundError("❌ dataset.csv introuvable")

# -----------------------------
# LOAD DATA
# -----------------------------
data = pd.read_csv("dataset.csv")

expected_cols = ['rmssd','pnn50','lf_hf','freq','temps','crp','dose','age','sexe','target']
if list(data.columns) != expected_cols:
    raise ValueError(f"❌ Colonnes incorrectes : {data.columns}")

X = data.drop("target", axis=1)
y = data["target"]

print("\n📊 Distribution des classes :")
print(y.value_counts())

# -----------------------------
# SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# TRAIN (ADAPTATIF)
# -----------------------------
if len(X_train) < 10:
    print("\n⚠️ Dataset trop petit → entraînement simple sans GridSearch")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

else:
    print("\n🔍 Entraînement avec GridSearch...")

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        RandomForestClassifier(
            random_state=42,
            class_weight="balanced"
        ),
        param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    print("\n✅ Meilleurs paramètres :", grid.best_params_)

# -----------------------------
# EVALUATION
# -----------------------------
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print("\n📊 Accuracy :", round(acc,3))
print("📊 ROC AUC :", round(auc,3))

print("\n📊 Confusion Matrix :")
print(confusion_matrix(y_test, y_pred))

print("\n📊 Classification Report :")
print(classification_report(y_test, y_pred, zero_division=0))

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------
importances = model.feature_importances_
features = X.columns

feat_df = pd.DataFrame({
    "feature": features,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\n📈 Importance des variables :")
print(feat_df)

# -----------------------------
# SAVE
# -----------------------------
joblib.dump(model, "model.pkl")
joblib.dump(feat_df, "feature_importance.pkl")

metrics = {
    "accuracy": float(acc),
    "roc_auc": float(auc)
}

joblib.dump(metrics, "metrics.pkl")

print("\n💾 Modèle + métriques sauvegardés avec succès")