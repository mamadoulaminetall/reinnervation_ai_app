"""
Calcul et rendu des valeurs SHAP pour les 3 modèles.
Compatible Streamlit (rendu Matplotlib).
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

from core.profiles import FEATURE_LABELS, FEATURES


def get_shap_figure(
    model,
    X_input: np.ndarray,
    predicted_class_index: int,
    model_type: str = "random_forest",
) -> Optional[plt.Figure]:
    """
    Retourne une figure Matplotlib du waterfall SHAP pour la classe prédite.
    Fonctionne en mode dégradé (barres simples) si SHAP non installé.
    """
    feature_names = [FEATURE_LABELS[f] for f in FEATURES]

    if HAS_SHAP and model_type in ("random_forest", "xgboost"):
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_input)

            # multiclasse → liste de matrices
            if isinstance(shap_values, list):
                sv = shap_values[predicted_class_index][0]
            else:
                sv = shap_values[0]

            fig, ax = plt.subplots(figsize=(8, 5))
            fig.patch.set_facecolor("#1e293b")
            ax.set_facecolor("#1e293b")

            # Tri par importance absolue
            order = np.argsort(np.abs(sv))
            sv_sorted = sv[order]
            names_sorted = [feature_names[i] for i in order]

            colors = ["#ef4444" if v < 0 else "#22c55e" for v in sv_sorted]
            bars = ax.barh(names_sorted, sv_sorted, color=colors, edgecolor="none", height=0.6)

            ax.axvline(0, color="#94a3b8", linewidth=1, linestyle="--")
            ax.set_xlabel("Valeur SHAP (impact sur la prédiction)", color="#f8fafc", fontsize=10)
            ax.set_title("Facteurs explicatifs de la prédiction (SHAP)", color="#f8fafc", fontsize=11, fontweight="bold")
            ax.tick_params(colors="#f8fafc")
            for spine in ax.spines.values():
                spine.set_edgecolor("#475569")

            # Annotations
            for bar, v in zip(bars, sv_sorted):
                ax.text(
                    v + (0.001 if v >= 0 else -0.001),
                    bar.get_y() + bar.get_height() / 2,
                    f"{v:+.3f}",
                    va="center",
                    ha="left" if v >= 0 else "right",
                    color="#f8fafc",
                    fontsize=8,
                )

            legend = [
                mpatches.Patch(color="#22c55e", label="↑ Favorise ce profil"),
                mpatches.Patch(color="#ef4444", label="↓ Défavorise ce profil"),
            ]
            ax.legend(handles=legend, facecolor="#1e293b", edgecolor="#475569",
                      labelcolor="#f8fafc", fontsize=9)

            plt.tight_layout()
            return fig

        except Exception as e:
            print(f"SHAP TreeExplainer error: {e}")

    # ── Mode dégradé : importance des features du RF ────────────────────────
    return _fallback_importance(model, feature_names, model_type)


def _fallback_importance(model, feature_names: list, model_type: str) -> Optional[plt.Figure]:
    """Graphique de remplacement basé sur l'importance des features."""
    try:
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            return None

        order = np.argsort(importances)
        imp_sorted = importances[order]
        names_sorted = [feature_names[i] for i in order]

        fig, ax = plt.subplots(figsize=(8, 5))
        fig.patch.set_facecolor("#1e293b")
        ax.set_facecolor("#1e293b")

        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(imp_sorted)))
        ax.barh(names_sorted, imp_sorted, color=colors, edgecolor="none", height=0.6)
        ax.set_xlabel("Importance relative", color="#f8fafc", fontsize=10)
        ax.set_title("Importance des variables (modèle)", color="#f8fafc",
                     fontsize=11, fontweight="bold")
        ax.tick_params(colors="#f8fafc")
        for spine in ax.spines.values():
            spine.set_edgecolor("#475569")

        plt.tight_layout()
        return fig
    except Exception:
        return None
