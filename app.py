"""
Point d'entrée principal — Cardiac-AI Platform.
Lance directement la page d'accueil avec redirection vers l'analyse patient.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

st.set_page_config(
    page_title="Cardiac-AI — Réinnervation Cardiaque",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "**Cardiac-AI** — Plateforme d'aide à la décision clinique\n\n"
            "Prédiction de la réinnervation autonome après transplantation cardiaque\n\n"
            "Basée sur une méta-analyse de 23 études (n=1 247 patients).\n\n"
            "*Usage réservé à des fins de recherche et d'aide à la décision. "
            "Ne remplace pas le jugement clinique.*"
        )
    },
)

st.markdown("""
<style>
    .stApp { background-color: #0f172a; }
    section[data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    [data-testid="stSidebarNav"] a {
        color: #94a3b8 !important;
        font-size: 14px;
    }
    [data-testid="stSidebarNav"] a:hover { color: #f8fafc !important; }
    h1, h2, h3 { color: #f8fafc !important; }
    .stMarkdown p { color: #cbd5e1; }
    div[data-testid="stDecoration"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ── Page d'accueil ────────────────────────────────────────────────────────────

st.markdown("""
<div style="text-align:center; padding: 40px 20px 20px 20px;">
    <div style="font-size: 72px; margin-bottom: 16px;">🫀</div>
    <h1 style="color:#f8fafc; font-size:32px; font-weight:700; margin-bottom:8px;">
        Cardiac-AI
    </h1>
    <p style="color:#94a3b8; font-size:16px; max-width:600px; margin:0 auto 24px auto;">
        Plateforme d'aide à la décision clinique pour la prédiction de la
        <strong style="color:#3b82f6;">réinnervation cardiaque autonome</strong>
        après transplantation cardiaque
    </p>
    <div style="display:flex; justify-content:center; gap:12px; flex-wrap:wrap; margin-bottom:40px;">
        <span style="background:#1d4ed822;border:1px solid #1d4ed8;color:#93c5fd;
                      padding:6px 16px;border-radius:20px;font-size:13px;">
            🌲 AUC = 0.961
        </span>
        <span style="background:#7c3aed22;border:1px solid #7c3aed;color:#c4b5fd;
                      padding:6px 16px;border-radius:20px;font-size:13px;">
            📊 23 études · 1 247 patients
        </span>
        <span style="background:#16a34a22;border:1px solid #16a34a;color:#86efac;
                      padding:6px 16px;border-radius:20px;font-size:13px;">
            🔍 Explicabilité SHAP
        </span>
        <span style="background:#dc262622;border:1px solid #dc2626;color:#fca5a5;
                      padding:6px 16px;border-radius:20px;font-size:13px;">
            🔬 PRISMA 2020
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Cartes de navigation ────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

pages = [
    ("1_Analyse_Patient", "🩺", "Analyse Patient",
     "Prédiction individuelle du profil de réinnervation avec explicabilité SHAP",
     "#3b82f6"),
    ("2_Population", "👥", "Analyse Population",
     "Import CSV multi-patients, distribution des profils, visualisations",
     "#8b5cf6"),
    ("3_Performances_IA", "📈", "Performances IA",
     "Métriques de validation, courbes ROC, matrice de confusion",
     "#f97316"),
    ("4_Methodo_Scientifique", "📚", "Base scientifique",
     "Méthodologie, 4 profils, mécanismes physiopathologiques, références",
     "#22c55e"),
]

for col, (page, icon, titre, desc, couleur) in zip([col1, col2, col3, col4], pages):
    with col:
        st.markdown(f"""
        <a href="/{page}" style="text-decoration:none;">
            <div style="
                background:#1e293b;
                border:1px solid #334155;
                border-top:3px solid {couleur};
                border-radius:12px;
                padding:24px 16px;
                text-align:center;
                cursor:pointer;
                transition:all 0.2s;
                min-height:180px;
            ">
                <div style="font-size:36px; margin-bottom:12px;">{icon}</div>
                <div style="color:#f8fafc; font-size:15px; font-weight:600;
                             margin-bottom:8px;">{titre}</div>
                <div style="color:#64748b; font-size:12px; line-height:1.5;">{desc}</div>
            </div>
        </a>
        """, unsafe_allow_html=True)

# ── Disclaimer médical ──────────────────────────────────────────────────────
st.markdown("""
<div style="
    background:#1e293b22;
    border:1px solid #334155;
    border-radius:8px;
    padding:14px 18px;
    margin-top:40px;
    text-align:center;
">
    <p style="color:#475569; font-size:12px; margin:0;">
        ⚠️ <strong style="color:#64748b;">Avertissement médical</strong> —
        Cet outil est destiné à la recherche clinique et à l'aide à la décision.
        Il ne remplace pas le jugement clinique du praticien.
        Toute décision thérapeutique doit être prise par un médecin qualifié.
        Usage réservé aux professionnels de santé.
    </p>
</div>
""", unsafe_allow_html=True)
