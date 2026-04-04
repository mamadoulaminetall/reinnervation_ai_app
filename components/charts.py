"""
Composants graphiques Plotly réutilisables — thème médical sombre.
"""

import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
from core.profiles import PROFILES


DARK_BG     = "#0f172a"
CARD_BG     = "#1e293b"
BORDER      = "#334155"
TEXT_MAIN   = "#f8fafc"
TEXT_MUTED  = "#94a3b8"
GRID_COLOR  = "#1e3a5f"


def gauge_reinnervation(proba: float, profil: int) -> go.Figure:
    """Jauge circulaire de probabilité de réinnervation (0–100 %)."""
    couleur = PROFILES[profil]["couleur"]

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=proba,
        number={"suffix": " %", "font": {"size": 36, "color": TEXT_MAIN}},
        delta={"reference": 50, "increasing": {"color": "#22c55e"},
               "decreasing": {"color": "#ef4444"}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": TEXT_MUTED,
                "tickfont": {"color": TEXT_MUTED},
            },
            "bar": {"color": couleur, "thickness": 0.35},
            "bgcolor": CARD_BG,
            "borderwidth": 2,
            "bordercolor": BORDER,
            "steps": [
                {"range": [0,  30],  "color": "#1e293b"},
                {"range": [30, 60],  "color": "#1e3a5f"},
                {"range": [60, 100], "color": "#1e3055"},
            ],
            "threshold": {
                "line": {"color": "#f8fafc", "width": 2},
                "thickness": 0.75,
                "value": 50,
            },
        },
        title={"text": "Probabilité de réinnervation", "font": {"color": TEXT_MUTED, "size": 13}},
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor=CARD_BG,
        font={"color": TEXT_MAIN},
    )
    return fig


def radar_patient_vs_normal(patient: dict) -> go.Figure:
    """
    Radar chart : patient (en couleur) vs valeurs normales (blanc).
    Les valeurs sont normalisées entre 0 et 1 par rapport aux max de référence.
    """
    categories = ["SDNN", "rMSSD", "pNN50", "LF/HF inv.", "FC inv."]

    def normalize(val, lo, hi):
        return max(0, min(1, (val - lo) / (hi - lo)))

    # Patient normalisé
    pat = [
        normalize(patient["sdnn"],  10, 180),
        normalize(patient["rmssd"], 2,  80),
        normalize(patient["pnn50"], 0,  35),
        1 - normalize(patient["lf_hf"], 0.5, 6.0),   # inversé : bas LF/HF = bien
        1 - normalize(patient["fc_repos"], 50, 130),  # inversé : bas FC = bien
    ]
    # Valeurs normales
    normal = [
        normalize(125, 10, 180),
        normalize(40,  2,  80),
        normalize(20,  0,  35),
        1 - normalize(1.9, 0.5, 6.0),
        1 - normalize(67,  50, 130),
    ]

    # Fermer le radar
    cat_closed = categories + [categories[0]]
    pat_closed    = pat    + [pat[0]]
    normal_closed = normal + [normal[0]]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=normal_closed, theta=cat_closed,
        fill="toself",
        name="Valeurs normales",
        line=dict(color="#94a3b8", width=1.5, dash="dot"),
        fillcolor="rgba(148,163,184,0.08)",
    ))
    profil_couleur = PROFILES[patient.get("profil", 2)]["couleur"]
    fig.add_trace(go.Scatterpolar(
        r=pat_closed, theta=cat_closed,
        fill="toself",
        name="Patient",
        line=dict(color=profil_couleur, width=2),
        fillcolor=f"rgba{tuple(int(profil_couleur.lstrip('#')[i:i+2], 16) for i in (0,2,4)) + (0.25,)}",
    ))

    fig.update_layout(
        polar=dict(
            bgcolor=CARD_BG,
            radialaxis=dict(
                visible=True, range=[0, 1],
                tickfont=dict(color=TEXT_MUTED, size=9),
                gridcolor=GRID_COLOR,
                linecolor=BORDER,
            ),
            angularaxis=dict(tickfont=dict(color=TEXT_MAIN, size=11), gridcolor=GRID_COLOR),
        ),
        showlegend=True,
        legend=dict(font=dict(color=TEXT_MAIN), bgcolor=CARD_BG, bordercolor=BORDER),
        paper_bgcolor=CARD_BG,
        margin=dict(l=50, r=50, t=30, b=30),
        height=320,
        title=dict(text="Profil VFC vs valeurs normales", font=dict(color=TEXT_MUTED, size=12)),
    )
    return fig


def bar_probabilites(probas: dict) -> go.Figure:
    """Barres horizontales des probabilités par profil."""
    labels  = [f"{PROFILES[p]['icon']} {PROFILES[p]['label']}" for p in sorted(probas)]
    values  = [probas[p] * 100 for p in sorted(probas)]
    colors  = [PROFILES[p]["couleur"] for p in sorted(probas)]

    fig = go.Figure(go.Bar(
        x=values, y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v:.1f} %" for v in values],
        textposition="outside",
        textfont=dict(color=TEXT_MAIN, size=11),
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 115], showgrid=True, gridcolor=GRID_COLOR,
                   ticksuffix=" %", tickfont=dict(color=TEXT_MUTED)),
        yaxis=dict(tickfont=dict(color=TEXT_MAIN, size=11)),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        margin=dict(l=10, r=40, t=20, b=20),
        height=220,
        title=dict(text="Probabilités par profil", font=dict(color=TEXT_MUTED, size=12)),
    )
    return fig


def scatter_population(df: pd.DataFrame) -> go.Figure:
    """Scatter SDNN vs rMSSD coloré par profil prédit."""
    fig = go.Figure()
    for profil_id, grp in df.groupby("profil"):
        p = PROFILES[int(profil_id)]
        fig.add_trace(go.Scatter(
            x=grp["sdnn"], y=grp["rmssd"],
            mode="markers",
            name=p["label"],
            marker=dict(color=p["couleur"], size=7, opacity=0.75,
                        line=dict(width=0.5, color=DARK_BG)),
        ))
    fig.update_layout(
        xaxis=dict(title="SDNN (ms)", gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_MUTED)),
        yaxis=dict(title="rMSSD (ms)", gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_MUTED)),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=DARK_BG,
        legend=dict(font=dict(color=TEXT_MAIN), bgcolor=CARD_BG, bordercolor=BORDER),
        margin=dict(l=10, r=10, t=30, b=10),
        height=380,
        title=dict(text="Distribution SDNN vs rMSSD par profil", font=dict(color=TEXT_MUTED, size=13)),
    )
    return fig


def pie_profils(df: pd.DataFrame) -> go.Figure:
    """Camembert de distribution des profils dans la population."""
    counts = df["profil"].value_counts().sort_index()
    labels  = [PROFILES[int(p)]["label"] for p in counts.index]
    colors  = [PROFILES[int(p)]["couleur"] for p in counts.index]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=counts.values,
        marker=dict(colors=colors, line=dict(color=DARK_BG, width=2)),
        textfont=dict(color=TEXT_MAIN, size=12),
        hoverinfo="label+percent+value",
    ))
    fig.update_layout(
        paper_bgcolor=CARD_BG,
        legend=dict(font=dict(color=TEXT_MAIN), bgcolor=CARD_BG),
        margin=dict(l=10, r=10, t=30, b=10),
        height=320,
        title=dict(text="Distribution des profils", font=dict(color=TEXT_MUTED, size=13)),
    )
    return fig


def timeline_sdnn() -> go.Figure:
    """Courbe d'évolution du SDNN post-transplantation (données méta-analyse)."""
    months  = [0, 3, 6, 12, 24, 36, 60, 84, 120]
    sdnn_tx = [25, 30, 38, 48, 62, 72, 85, 93, 98]
    sdnn_lo = [15, 18, 22, 35, 48, 55, 70, 78, 83]
    sdnn_hi = [40, 45, 55, 62, 76, 88, 100, 108, 115]
    sdnn_norm = [125] * len(months)

    fig = go.Figure()

    # Bande IC 95 %
    fig.add_trace(go.Scatter(
        x=months + months[::-1],
        y=sdnn_hi + sdnn_lo[::-1],
        fill="toself",
        fillcolor="rgba(59,130,246,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="IC 95 %",
    ))
    fig.add_trace(go.Scatter(
        x=months, y=sdnn_tx,
        mode="lines+markers",
        name="SDNN transplantés (poolé)",
        line=dict(color="#3b82f6", width=2.5),
        marker=dict(size=7),
    ))
    fig.add_trace(go.Scatter(
        x=months, y=sdnn_norm,
        mode="lines",
        name="SDNN sujets sains",
        line=dict(color="#22c55e", width=1.5, dash="dash"),
    ))

    fig.update_layout(
        xaxis=dict(title="Délai post-transplantation (mois)", gridcolor=GRID_COLOR,
                   tickfont=dict(color=TEXT_MUTED)),
        yaxis=dict(title="SDNN (ms)", gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_MUTED)),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=DARK_BG,
        legend=dict(font=dict(color=TEXT_MAIN), bgcolor=CARD_BG, bordercolor=BORDER),
        margin=dict(l=10, r=10, t=30, b=10),
        height=340,
        title=dict(text="Évolution du SDNN après transplantation cardiaque (méta-analyse)",
                   font=dict(color=TEXT_MUTED, size=12)),
    )
    return fig
