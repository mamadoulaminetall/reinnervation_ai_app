"""
Composants HTML/CSS pour les cartes KPI médicales.
"""

import streamlit as st


def kpi_card(titre: str, valeur: str, sous_titre: str = "", couleur: str = "#3b82f6", icon: str = "") -> None:
    st.markdown(f"""
    <div style="
        background: #1e293b;
        border: 1px solid #334155;
        border-left: 4px solid {couleur};
        border-radius: 10px;
        padding: 18px 20px;
        text-align: center;
        min-height: 120px;
    ">
        <div style="font-size: 26px; margin-bottom: 4px;">{icon}</div>
        <div style="color: #94a3b8; font-size: 12px; text-transform: uppercase;
                    letter-spacing: 1px; margin-bottom: 6px;">{titre}</div>
        <div style="color: {couleur}; font-size: 28px; font-weight: 700;
                    line-height: 1.1;">{valeur}</div>
        <div style="color: #64748b; font-size: 11px; margin-top: 4px;">{sous_titre}</div>
    </div>
    """, unsafe_allow_html=True)


def profil_badge(profil_id: int, label: str, couleur: str, icon: str, description: str) -> None:
    st.markdown(f"""
    <div style="
        background: #1e293b;
        border: 2px solid {couleur};
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 12px;
    ">
        <div style="display:flex; align-items:center; gap: 12px; margin-bottom: 10px;">
            <span style="font-size: 30px;">{icon}</span>
            <div>
                <div style="color: {couleur}; font-size: 18px; font-weight: 700;">
                    Profil {profil_id} — {label}
                </div>
            </div>
        </div>
        <div style="color: #cbd5e1; font-size: 13px; line-height: 1.6;">
            {description}
        </div>
    </div>
    """, unsafe_allow_html=True)


def recommendation_card(titre: str, texte: str, niveau: str, icon: str) -> None:
    couleurs = {
        "success": ("#16a34a", "#14532d"),
        "info":    ("#0284c7", "#0c4a6e"),
        "warning": ("#d97706", "#451a03"),
        "danger":  ("#dc2626", "#450a0a"),
    }
    border_c, bg_c = couleurs.get(niveau, ("#3b82f6", "#1e3a5f"))

    st.markdown(f"""
    <div style="
        background: {bg_c}22;
        border: 1px solid {border_c}66;
        border-left: 4px solid {border_c};
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
    ">
        <div style="display:flex; align-items:center; gap: 8px; margin-bottom: 6px;">
            <span style="font-size: 18px;">{icon}</span>
            <span style="color: {border_c}; font-weight: 600; font-size: 14px;">{titre}</span>
        </div>
        <div style="color: #cbd5e1; font-size: 13px; line-height: 1.6;">{texte}</div>
    </div>
    """, unsafe_allow_html=True)


def section_header(titre: str, sous_titre: str = "") -> None:
    st.markdown(f"""
    <div style="margin: 28px 0 16px 0; padding-bottom: 10px;
                border-bottom: 1px solid #334155;">
        <h2 style="color: #f8fafc; font-size: 20px; font-weight: 600;
                   margin: 0 0 4px 0;">{titre}</h2>
        <p style="color: #64748b; font-size: 13px; margin: 0;">{sous_titre}</p>
    </div>
    """, unsafe_allow_html=True)


def page_header() -> None:
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-bottom: 1px solid #334155;
        padding: 20px 0 16px 0;
        margin-bottom: 24px;
    ">
        <div style="display:flex; align-items:center; gap:16px;">
            <span style="font-size: 40px;">🫀</span>
            <div>
                <h1 style="color:#f8fafc; font-size:22px; font-weight:700; margin:0 0 4px 0;">
                    Cardiac-AI — Réinnervation Cardiaque
                </h1>
                <p style="color:#64748b; font-size:13px; margin:0;">
                    Plateforme d'aide à la décision clinique · Post-transplantation cardiaque
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
