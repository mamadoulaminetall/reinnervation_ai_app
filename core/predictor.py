"""
Logique de prédiction unifiée — sans API externe.
Chargement des modèles en cache Streamlit.
"""

from pathlib import Path
import joblib
import numpy as np

MODEL_DIR = Path(__file__).parent.parent / "models"

# ── Cache ──────────────────────────────────────────────────────────────────
_cache: dict = {}


def _load(name: str):
    if name not in _cache:
        _cache[name] = joblib.load(MODEL_DIR / name)
    return _cache[name]


def get_model(choice: str = "random_forest"):
    choices = {
        "random_forest": "model_rf.pkl",
        "xgboost":       "model_xgb.pkl",
        "svm":           "model_svm.pkl",
    }
    fname = choices.get(choice, "model_rf.pkl")
    return _load(fname)


def get_scaler():
    return _load("scaler.pkl")


def get_label_encoder():
    return _load("label_encoder.pkl")


# ── Prédiction ─────────────────────────────────────────────────────────────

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
    Retourne :
      profil          : int (1–4)
      profil_label    : str
      probabilites    : dict {1: p, 2: p, 3: p, 4: p}
      proba_reinnervation : float (0–100 %)
      score_autonome  : float (0–100)
      X_input         : np.ndarray (pour SHAP)
    """
    from core.profiles import PROFILES, score_autonome, proba_reinnervation

    X = np.array([[sdnn, rmssd, pnn50, lf_hf,
                   fc_repos, delai_post_greffe,
                   age_receveur, nb_rejets, fevg]])

    model = get_model(model_choice)

    # SVM nécessite le scaler
    if model_choice == "svm":
        scaler = get_scaler()
        X_input = scaler.transform(X)
    else:
        X_input = X

    # LabelEncoder inverse pour XGBoost
    if model_choice == "xgboost":
        le = get_label_encoder()
        raw_pred = model.predict(X_input)[0]
        profil = int(le.inverse_transform([raw_pred])[0])
        probas_raw = model.predict_proba(X_input)[0]
        classes = le.inverse_transform(model.classes_).tolist()
    else:
        profil = int(model.predict(X_input)[0])
        probas_raw = model.predict_proba(X_input)[0]
        classes = [int(c) for c in model.classes_]

    probas = {int(cls): float(p) for cls, p in zip(classes, probas_raw)}

    # Scores dérivés
    sc_auto = score_autonome(sdnn, rmssd, pnn50, lf_hf)
    p_reinn = proba_reinnervation(profil, probas)

    return {
        "profil":               profil,
        "profil_label":         PROFILES[profil]["label"],
        "profil_icon":          PROFILES[profil]["icon"],
        "profil_couleur":       PROFILES[profil]["couleur"],
        "probabilites":         probas,
        "proba_reinnervation":  p_reinn,
        "score_autonome":       sc_auto,
        "X_input":              X_input,
        "X_raw":                X,
    }


def predict_batch(df_input, model_choice: str = "random_forest"):
    """Prédictions en lot pour l'analyse de population."""
    from core.profiles import FEATURES, score_autonome, proba_reinnervation, PROFILES

    X = df_input[FEATURES].values
    model = get_model(model_choice)

    if model_choice == "svm":
        X_proc = get_scaler().transform(X)
    else:
        X_proc = X

    if model_choice == "xgboost":
        le = get_label_encoder()
        raw_preds = model.predict(X_proc)
        profils = le.inverse_transform(raw_preds).astype(int)
        probas_arr = model.predict_proba(X_proc)
        classes = le.inverse_transform(model.classes_).tolist()
    else:
        profils = model.predict(X_proc).astype(int)
        probas_arr = model.predict_proba(X_proc)
        classes = [int(c) for c in model.classes_]

    results = []
    for i, row in df_input.iterrows():
        p_dict = {int(cls): float(probas_arr[results.__len__()][j])
                  for j, cls in enumerate(classes)}
        sc = score_autonome(row["sdnn"], row["rmssd"], row["pnn50"], row["lf_hf"])
        pr = proba_reinnervation(profils[results.__len__()], p_dict)
        results.append({
            "profil":              profils[len(results)],
            "profil_label":        PROFILES[profils[len(results) - 1 + 1]]["label"],
            "score_autonome":      sc,
            "proba_reinnervation": pr,
        })

    df_out = df_input.copy()
    df_out["profil"]              = profils
    df_out["profil_label"]        = [PROFILES[p]["label"] for p in profils]
    df_out["score_autonome"]      = [
        score_autonome(r["sdnn"], r["rmssd"], r["pnn50"], r["lf_hf"])
        for _, r in df_input.iterrows()
    ]
    proba_p3 = probas_arr[:, classes.index(3) if 3 in classes else 2]
    proba_p4 = probas_arr[:, classes.index(4) if 4 in classes else 3]
    df_out["proba_reinnervation"] = (proba_p3 * 0.5 + proba_p4) * 100
    return df_out
