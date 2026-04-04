"""
Entraînement du pipeline ML multiclasse (4 profils de réinnervation).
Modèles : Random Forest (principal), XGBoost, SVM.
"""

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except (ImportError, Exception):
    HAS_XGB = False
    print("⚠️  XGBoost non disponible (libomp manquant ?) — ignoré")

BASE_DIR = Path(__file__).parent.parent
DATA_DIR  = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# Ajouter le dossier parent au path pour les imports locaux
sys.path.insert(0, str(BASE_DIR))
from core.profiles import FEATURES
from data.generate_dataset import generate_full_dataset


def train_all():
    # ── 1. Données ─────────────────────────────────────────────────────────
    csv_path = DATA_DIR / "dataset_synthetique.csv"
    if not csv_path.exists():
        print("Génération du dataset…")
        df = generate_full_dataset(2000)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)

    X = df[FEATURES].values
    y = df["profil"].values   # labels : 1, 2, 3, 4

    # LabelEncoder → 0-indexé pour XGBoost
    le = LabelEncoder()
    y_enc = le.fit_transform(y)   # {1→0, 2→1, 3→2, 4→3}

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    metrics_all = {}

    # ── 2. Random Forest ────────────────────────────────────────────────────
    print("\n── Random Forest ──")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    cv_rf = cross_validate(
        rf, X, y,
        cv=cv,
        scoring=["accuracy", "f1_macro"],
        return_train_score=False,
    )
    rf.fit(X, y)
    y_pred_rf  = rf.predict(X)
    y_proba_rf = rf.predict_proba(X)
    auc_rf = roc_auc_score(
        y_enc,
        rf.predict_proba(X),
        multi_class="ovr", average="macro"
    )
    metrics_all["random_forest"] = {
        "accuracy_cv":    float(cv_rf["test_accuracy"].mean()),
        "f1_macro_cv":    float(cv_rf["test_f1_macro"].mean()),
        "auc_macro":      float(auc_rf),
        "confusion_matrix": confusion_matrix(y, y_pred_rf).tolist(),
        "report":         classification_report(y, y_pred_rf, output_dict=True),
    }
    print(f"  Accuracy CV : {cv_rf['test_accuracy'].mean():.3f} ± {cv_rf['test_accuracy'].std():.3f}")
    print(f"  AUC macro   : {auc_rf:.3f}")
    joblib.dump(rf, MODEL_DIR / "model_rf.pkl")
    print("  ✓ model_rf.pkl sauvegardé")

    # ── 3. XGBoost ──────────────────────────────────────────────────────────
    if HAS_XGB:
        print("\n── XGBoost ──")
        xgb = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        )
        cv_xgb = cross_validate(
            xgb, X, y_enc,
            cv=cv,
            scoring=["accuracy", "f1_macro"],
        )
        xgb.fit(X, y_enc)
        y_pred_xgb = le.inverse_transform(xgb.predict(X))
        auc_xgb = roc_auc_score(
            y_enc, xgb.predict_proba(X),
            multi_class="ovr", average="macro"
        )
        metrics_all["xgboost"] = {
            "accuracy_cv": float(cv_xgb["test_accuracy"].mean()),
            "f1_macro_cv": float(cv_xgb["test_f1_macro"].mean()),
            "auc_macro":   float(auc_xgb),
            "confusion_matrix": confusion_matrix(y, y_pred_xgb).tolist(),
        }
        print(f"  Accuracy CV : {cv_xgb['test_accuracy'].mean():.3f}")
        print(f"  AUC macro   : {auc_xgb:.3f}")
        joblib.dump(xgb, MODEL_DIR / "model_xgb.pkl")
        print("  ✓ model_xgb.pkl sauvegardé")

    # ── 4. SVM ──────────────────────────────────────────────────────────────
    print("\n── SVM ──")
    svm = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42,
    )
    cv_svm = cross_validate(
        svm, X_scaled, y,
        cv=cv,
        scoring=["accuracy", "f1_macro"],
    )
    svm.fit(X_scaled, y)
    y_pred_svm = svm.predict(X_scaled)
    auc_svm = roc_auc_score(
        y_enc, svm.predict_proba(X_scaled),
        multi_class="ovr", average="macro"
    )
    metrics_all["svm"] = {
        "accuracy_cv": float(cv_svm["test_accuracy"].mean()),
        "f1_macro_cv": float(cv_svm["test_f1_macro"].mean()),
        "auc_macro":   float(auc_svm),
        "confusion_matrix": confusion_matrix(y, y_pred_svm).tolist(),
    }
    print(f"  Accuracy CV : {cv_svm['test_accuracy'].mean():.3f}")
    print(f"  AUC macro   : {auc_svm:.3f}")
    joblib.dump(svm, MODEL_DIR / "model_svm.pkl")
    print("  ✓ model_svm.pkl sauvegardé")

    # ── 5. Sauvegarde accessoires ────────────────────────────────────────────
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    joblib.dump(le,     MODEL_DIR / "label_encoder.pkl")
    print("  ✓ scaler.pkl / label_encoder.pkl sauvegardés")

    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics_all, f, indent=2)
    print("  ✓ metrics.json sauvegardé")

    print("\n✅ Entraînement terminé.")
    return metrics_all


if __name__ == "__main__":
    train_all()
