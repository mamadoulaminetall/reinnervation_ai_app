"""
Recommandations cliniques personnalisées par profil de réinnervation.
Basées sur les guidelines ESC et les données de la méta-analyse.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class Recommandation:
    titre: str
    texte: str
    niveau: str   # "info" | "warning" | "danger" | "success"
    icon:  str


def get_recommendations(
    profil: int,
    delai_post_greffe: float,
    nb_rejets: int,
    fevg: float,
    score_autonome: float,
) -> List[Recommandation]:
    """Retourne la liste des recommandations cliniques contextualisées."""

    recs: List[Recommandation] = []

    # ── Recommandations universelles post-transplantation ──────────────────
    recs.append(Recommandation(
        titre="Surveillance de la VFC",
        texte=(
            "Réaliser un enregistrement Holter ECG 24h tous les 6 mois "
            "pour le suivi longitudinal de la réinnervation autonome. "
            "Toute diminution aiguë du SDNN > 20 % doit faire rechercher un épisode de rejet."
        ),
        niveau="info",
        icon="📋",
    ))

    # ── Profil 2 — Dénervation persistante ────────────────────────────────
    if profil == 2:
        recs.append(Recommandation(
            titre="Dénervation persistante détectée",
            texte=(
                "L'absence de réinnervation autonome détectable est cohérente avec "
                f"un délai post-greffe de {delai_post_greffe:.0f} mois. "
                "Ce profil est associé à une élévation persistante de la FC de repos "
                "et une réponse chronotrope à l'effort limitée."
            ),
            niveau="danger",
            icon="🔴",
        ))
        recs.append(Recommandation(
            titre="Précautions pharmacologiques",
            texte=(
                "En cas de choc ou d'hypotension : privilégier les catécholamines "
                "à action DIRECTE (adrénaline, noradrénaline, dobutamine). "
                "ÉVITER les agents à action indirecte (éphédrine) : inefficaces "
                "par absence d'innervation sympathique. "
                "L'atropine est sans effet sur la FC."
            ),
            niveau="warning",
            icon="💊",
        ))
        if delai_post_greffe < 12:
            recs.append(Recommandation(
                titre="Phase précoce — suivi renforcé",
                texte=(
                    "Délai post-greffe < 12 mois. "
                    "Surveillance mensuelle clinique et échographique recommandée. "
                    "La réinnervation peut encore survenir dans les 12–24 premiers mois."
                ),
                niveau="warning",
                icon="📅",
            ))
        recs.append(Recommandation(
            titre="Activité physique adaptée",
            texte=(
                "Programme d'exercice aérobie supervisé à faible intensité (50–60 % FCmax). "
                "Allongement du temps d'échauffement (≥ 15 min) et de récupération (≥ 20 min) "
                "recommandé pour compenser l'absence de réponse chronotrope rapide."
            ),
            niveau="info",
            icon="🏃",
        ))

    # ── Profil 3 — Réinnervation partielle ────────────────────────────────
    elif profil == 3:
        recs.append(Recommandation(
            titre="Réinnervation sympathique partielle",
            texte=(
                "Réinnervation sympathique en cours, récupération parasympathique (rMSSD, HF) "
                "encore limitée. Ce profil est associé à une amélioration progressive de "
                "la capacité d'exercice sur 2–5 ans."
            ),
            niveau="warning",
            icon="🟠",
        ))
        recs.append(Recommandation(
            titre="Programme d'entraînement",
            texte=(
                "Encourager un programme d'entraînement aérobie structuré (60–75 % VO₂ max). "
                "L'activité physique régulière accélère la réinnervation sympathique et améliore "
                "la réponse chronotrope à l'effort. Réévaluation à 6 mois."
            ),
            niveau="info",
            icon="🏋️",
        ))
        recs.append(Recommandation(
            titre="Suivi semestriel",
            texte="Contrôle Holter ECG 24h et consultation cardiologique tous les 6 mois.",
            niveau="info",
            icon="📅",
        ))

    # ── Profil 4 — Réinnervation avancée ──────────────────────────────────
    elif profil == 4:
        recs.append(Recommandation(
            titre="Réinnervation avancée — Pronostic favorable",
            texte=(
                "Profil de réinnervation mixte sympathique et parasympathique, "
                "proche des valeurs normales. Associé à un meilleur pronostic fonctionnel "
                "à 5 ans et une qualité de vie significativement améliorée."
            ),
            niveau="success",
            icon="🔵",
        ))
        recs.append(Recommandation(
            titre="Activité physique sans restriction majeure",
            texte=(
                "La réponse chronotrope à l'effort est partiellement restaurée. "
                "L'intensité d'exercice peut être progressivement augmentée "
                "(jusqu'à 80 % VO₂ max) sous supervision médicale."
            ),
            niveau="success",
            icon="🏆",
        ))
        recs.append(Recommandation(
            titre="Suivi annuel suffisant",
            texte="Contrôle Holter ECG 24h et consultation cardiologique annuels.",
            niveau="info",
            icon="📅",
        ))

    # ── Profil 1 — Sain ────────────────────────────────────────────────────
    elif profil == 1:
        recs.append(Recommandation(
            titre="Profil autonome normal",
            texte="Les paramètres de VFC sont dans les valeurs de référence normales.",
            niveau="success",
            icon="✅",
        ))

    # ── Alertes contextuelle transversales ────────────────────────────────
    if nb_rejets >= 3:
        recs.append(Recommandation(
            titre="Historique de rejet élevé — Attention",
            texte=(
                f"{nb_rejets} épisodes de rejet documentés. "
                "Le rejet répété est associé à une altération de la réinnervation "
                "(OR = 2,8 ; IC 95 % : 1,6–4,9). Bilan immunologique et "
                "adaptation de l'immunosuppression à discuter en RCP."
            ),
            niveau="danger",
            icon="⚠️",
        ))
    elif nb_rejets >= 1:
        recs.append(Recommandation(
            titre="Antécédent de rejet",
            texte=(
                f"{nb_rejets} épisode(s) de rejet documenté(s). "
                "Surveillance rapprochée de la VFC comme marqueur précoce de rejet subclinique."
            ),
            niveau="warning",
            icon="⚠️",
        ))

    if fevg < 50:
        recs.append(Recommandation(
            titre="FEVG abaissée",
            texte=(
                f"FEVG = {fevg:.0f} % — en dessous du seuil de 50 %. "
                "Échocardiographie de suivi à réaliser dans les 3 mois. "
                "Rechercher une vasculopathie du greffon ou un rejet chronique."
            ),
            niveau="danger",
            icon="❤️",
        ))

    if score_autonome < 25:
        recs.append(Recommandation(
            titre="Score autonome très abaissé",
            texte=(
                f"Score autonome composite = {score_autonome:.0f}/100. "
                "Altération sévère du contrôle neurovégétatif. "
                "Consultation neurologique cardiaque à envisager."
            ),
            niveau="warning",
            icon="📉",
        ))

    return recs
