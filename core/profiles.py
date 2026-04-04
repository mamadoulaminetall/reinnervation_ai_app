"""
Source de vérité des 4 profils physiopathologiques de réinnervation.
Basé sur la méta-analyse (23 études, 1247 patients).
"""

PROFILES = {
    1: {
        "label": "Sain (référence)",
        "label_court": "Sain",
        "description": "Contrôle autonome normal. Pas de transplantation.",
        "couleur": "#22c55e",
        "couleur_hex": "#22c55e",
        "icon": "✅",
        "prevalence": None,
        "fc":    (60,  75),
        "sdnn":  (100, 150),
        "rmssd": (30,  50),
        "pnn50": (15,  25),
        "lf_hf": (1.5, 2.5),
    },
    2: {
        "label": "Dénervation persistante",
        "label_court": "Dénervation",
        "description": (
            "Absence de réinnervation autonome détectable. "
            "Fréquent dans les 6–18 premiers mois post-transplantation."
        ),
        "couleur": "#ef4444",
        "couleur_hex": "#ef4444",
        "icon": "🔴",
        "prevalence": 0.35,
        "fc":    (90,  110),
        "sdnn":  (20,  50),
        "rmssd": (5,   15),
        "pnn50": (0,   3),
        "lf_hf": (3.5, 5.0),
    },
    3: {
        "label": "Réinnervation partielle",
        "label_court": "Partielle",
        "description": (
            "Réinnervation sympathique dominante, récupération parasympathique limitée. "
            "Profil le plus fréquent (42 % des transplantés)."
        ),
        "couleur": "#f97316",
        "couleur_hex": "#f97316",
        "icon": "🟠",
        "prevalence": 0.42,
        "fc":    (80,  95),
        "sdnn":  (50,  90),
        "rmssd": (15,  30),
        "pnn50": (3,   8),
        "lf_hf": (2.5, 4.0),
    },
    4: {
        "label": "Réinnervation avancée",
        "label_court": "Avancée",
        "description": (
            "Réinnervation mixte sympathique et parasympathique, proche des valeurs normales. "
            "Associée à un meilleur pronostic fonctionnel à long terme."
        ),
        "couleur": "#3b82f6",
        "couleur_hex": "#3b82f6",
        "icon": "🔵",
        "prevalence": 0.23,
        "fc":    (70,  85),
        "sdnn":  (80,  120),
        "rmssd": (25,  45),
        "pnn50": (8,   18),
        "lf_hf": (2.0, 3.0),
    },
}

FEATURES = [
    "sdnn", "rmssd", "pnn50", "lf_hf",
    "fc_repos", "delai_post_greffe",
    "age_receveur", "nb_rejets", "fevg"
]

FEATURE_LABELS = {
    "sdnn":              "SDNN (ms)",
    "rmssd":             "rMSSD (ms)",
    "pnn50":             "pNN50 (%)",
    "lf_hf":             "LF/HF",
    "fc_repos":          "FC repos (bpm)",
    "delai_post_greffe": "Délai post-greffe (mois)",
    "age_receveur":      "Âge receveur (ans)",
    "nb_rejets":         "Épisodes de rejet (n)",
    "fevg":              "FEVG (%)",
}

FEATURE_UNITS = {
    "sdnn":              "ms",
    "rmssd":             "ms",
    "pnn50":             "%",
    "lf_hf":             "",
    "fc_repos":          "bpm",
    "delai_post_greffe": "mois",
    "age_receveur":      "ans",
    "nb_rejets":         "",
    "fevg":              "%",
}

FEATURE_RANGES = {
    "sdnn":              (10.0,  200.0),
    "rmssd":             (2.0,   80.0),
    "pnn50":             (0.0,   35.0),
    "lf_hf":             (0.5,   6.0),
    "fc_repos":          (50,    130),
    "delai_post_greffe": (0,     240),
    "age_receveur":      (18,    80),
    "nb_rejets":         (0,     10),
    "fevg":              (20,  80),
}

FEATURE_DEFAULTS = {
    "sdnn":              55.0,
    "rmssd":             18.0,
    "pnn50":             5.0,
    "lf_hf":             3.2,
    "fc_repos":          88.0,
    "delai_post_greffe": 18.0,
    "age_receveur":      50.0,
    "nb_rejets":         1,
    "fevg":              60.0,
}


def score_autonome(sdnn: float, rmssd: float, pnn50: float, lf_hf: float) -> float:
    """Score autonome composite normalisé 0–100."""
    sdnn_norm  = min(sdnn  / 150.0, 1.0)
    rmssd_norm = min(rmssd / 50.0,  1.0)
    pnn50_norm = min(pnn50 / 25.0,  1.0)
    lf_hf_inv  = max(0.0, 1.0 - (lf_hf - 1.5) / 4.5)
    score = (sdnn_norm * 0.35 + rmssd_norm * 0.30 +
             pnn50_norm * 0.20 + lf_hf_inv * 0.15) * 100
    return round(score, 1)


def proba_reinnervation(profil: int, probas: dict) -> float:
    """
    Probabilité de réinnervation (0–100%).
    Combinaison pondérée des probabilités de profils 3 et 4.
    """
    return round((probas.get(3, 0) * 0.5 + probas.get(4, 0)) * 100, 1)
