"""
Logique de prédiction unifiée — sans API externe.
Chargement des modèles en cache simple.
"""

from pathlib import Path
import joblib
import numpy as np

MODEL_DIR = Path(__file__).parent.parent / "models"

# ── Cache ──────────────────────────────────────────────────────────────────
_cache: dict = {}


def _load(name: str):
    if name not in _cache:
        path = MODEL_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"Modèle introuvable : {path}")
        _cache[name] = joblib.load(path)
    return _cache[name]


def get_model(choice: str = "random_forest"):
    """Charge le modèle demandé. Fallback sur RF si XGBoost non disponible."""
    choices = {
        "random_forest": "model_rf.pkl",
        "xgboost":       "model_xgb.pkl",
        "svm":           "model_svm.pkl",
    }
    fname = choices.get(choice, "model_rf.pkl")
    # Fallback si xgb non disponible
    try:
        return _load(fname)
    except FileNotFoundError:
        if choice == "xgboost":
            return _load("model_rf.pkl")
        raise


def get_scaler():
    return _load("scaler.pkl")


def get_label_encoder():
    return _load("label_encoder.pkl")


# ── Prédiction individuelle ────────────────────────────────────────────────

def predict_patient(
    sdnn: float,
    rmssd: float,
    pnn50: float,
    lf_hf: float,
    fc_repos: float,
    delai_post_greffe: float,
    age_receveur: float,
    nb_rejets: int,
    fevg: float,
    model_choice: str = "random_forest",
) -> dict:
    """
    Retourne un dict avec profil, probabilités, scores et données brutes.
    """
    from core.profiles import PROFILES, score_autonome, proba_reinnervation

    X = np.array([[sdnn, rmssd, pnn50, lf_hf,
                   fc_repos, delai_post_greffe,
                   age_receveur, nb_rejets, fevg]], dtype=float)

    model = get_model(model_choice)

    if model_choice == "svm":
        X_input = get_scaler().transform(X)
    else:
        X_input = X

    if model_choice == "xgboost" and (MODEL_DIR / "label_encoder.pkl").exists():
        le = get_label_encoder()
        raw_pred = model.predict(X_input)[0]
        profil = int(le.inverse_transform([raw_pred])[0])
        probas_raw = model.predict_proba(X_input)[0]
        classes = [int(c) for c in le.inverse_transform(model.classes_)]
    else:
        profil = int(model.predict(X_input)[0])
        probas_raw = model.predict_proba(X_input)[0]
        classes = [int(c) for c in model.classes_]

    probas = {int(cls): float(p) for cls, p in zip(classes, probas_raw)}

    sc_auto = score_autonome(sdnn, rmssd, pnn50, lf_hf)
    p_reinn = proba_reinnervation(profil, probas)

    return {
        "profil":              profil,
        "profil_label":        PROFILES[profil]["label"],
        "profil_icon":         PROFILES[profil]["icon"],
        "profil_couleur":      PROFILES[profil]["couleur"],
        "probabilites":        probas,
        "proba_reinnervation": p_reinn,
        "score_autonome":      sc_auto,
        "X_input":             X_input,
        "X_raw":               X,
        "classes":             classes,
    }


# ── Prédiction en lot ─────────────────────────────────────────────────────

def predict_batch(df_input, model_choice: str = "random_forest"):
    """Prédictions en lot pour l'analyse de population."""
    from core.profiles import FEATURES, score_autonome, PROFILES

    X = df_input[FEATURES].values.astype(float)
    model = get_model(model_choice)

    if model_choice == "svm":
        X_proc = get_scaler().transform(X)
    else:
        X_proc = X

    if model_choice == "xgboost" and (MODEL_DIR / "label_encoder.pkl").exists():
        le = get_label_encoder()
        raw_preds = model.predict(X_proc)
        profils = le.inverse_transform(raw_preds).astype(int)
        probas_arr = model.predict_proba(X_proc)
        classes = [int(c) for c in le.inverse_transform(model.classes_)]
    else:
        profils = model.predict(X_proc).astype(int)
        probas_arr = model.predict_proba(X_proc)
        classes = [int(c) for c in model.classes_]

    df_out = df_input.copy()
    df_out["profil"]       = profils
    df_out["profil_label"] = [PROFILES[int(p)]["label"] for p in profils]
    df_out["score_autonome"] = [
        score_autonome(row["sdnn"], row["rmssd"], row["pnn50"], row["lf_hf"])
        for _, row in df_input.iterrows()
    ]

    # Probabilité de réinnervation (profils 3 + 4)
    idx3 = classes.index(3) if 3 in classes else min(2, len(classes) - 1)
    idx4 = classes.index(4) if 4 in classes else min(3, len(classes) - 1)
    df_out["proba_reinnervation"] = (
        probas_arr[:, idx3] * 0.5 + probas_arr[:, idx4]
    ) * 100

    return df_out
