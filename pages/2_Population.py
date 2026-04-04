"""
Page 2 — Analyse de population (import CSV).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import io

from core.profiles import PROFILES, FEATURES, FEATURE_LABELS
from components.charts import scatter_population, pie_profils
from components.cards import section_header

st.set_page_config(page_title="Population — Cardiac-AI", page_icon="👥", layout="wide")
st.markdown("""
<style>
    .stApp { background-color: #0f172a; }
    section[data-testid="stSidebar"] { background-color: #1e293b; border-right: 1px solid #334155; }
    h1, h2, h3 { color: #f8fafc !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:linear-gradient(90deg,#1e3a5f,#0f172a);
            border-bottom:1px solid #334155; padding:16px 0 12px 0; margin-bottom:20px;">
    <h1 style="color:#f8fafc;font-size:22px;font-weight:700;margin:0;">
        👥 Analyse de Population
    </h1>
    <p style="color:#64748b;font-size:13px;margin:4px 0 0 0;">
        Importez un fichier CSV de patients pour une analyse en lot
    </p>
</div>
""", unsafe_allow_html=True)

# ── Template & Échantillon CSV ───────────────────────────────────────────────
TEMPLATE_COLS = FEATURES + ["patient_id"]
template_df = pd.DataFrame(columns=TEMPLATE_COLS)
template_csv = template_df.to_csv(index=False)

# Chargement du fichier échantillon si disponible
SAMPLE_PATH = Path(__file__).parent.parent / "data" / "test_patients_sample.csv"

col_dl, col_sample, _ = st.columns([1, 1, 2])
with col_dl:
    st.download_button(
        "📥 Template CSV vide",
        data=template_csv,
        file_name="template_cardiac_ai.csv",
        mime="text/csv",
        help="Colonnes requises sans données",
    )
with col_sample:
    if SAMPLE_PATH.exists():
        sample_csv = SAMPLE_PATH.read_text()
        st.download_button(
            "🧪 Fichier test (60 patients)",
            data=sample_csv,
            file_name="test_patients_sample.csv",
            mime="text/csv",
            help="60 patients synthétiques couvrant les 4 profils — prêt à importer",
        )

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Importez votre fichier CSV (max 500 MB)",
    type=["csv"],
    help="Colonnes requises : sdnn, rmssd, pnn50, lf_hf, fc_repos, delai_post_greffe, age_receveur, nb_rejets, fevg",
)

if uploaded:
    df = pd.read_csv(uploaded)

    # Vérification colonnes
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        st.error(f"Colonnes manquantes : {missing}")
        st.stop()

    st.success(f"✅ {len(df)} patients chargés")

    # Prédictions
    with st.spinner("Analyse en cours…"):
        from core.predictor import get_model, get_scaler, get_label_encoder
        import numpy as np
        from core.profiles import score_autonome

        try:
            model_choice = "random_forest"
            model = get_model(model_choice)
            X = df[FEATURES].values
            profils = model.predict(X).astype(int)
            probas_arr = model.predict_proba(X)
            classes = [int(c) for c in model.classes_]

            df["profil"] = profils
            df["profil_label"] = [PROFILES[p]["label"] for p in profils]
            df["score_autonome"] = [
                score_autonome(row["sdnn"], row["rmssd"], row["pnn50"], row["lf_hf"])
                for _, row in df.iterrows()
            ]
            # Proba réinnervation
            idx3 = classes.index(3) if 3 in classes else 2
            idx4 = classes.index(4) if 4 in classes else 3
            df["proba_reinnervation"] = (
                probas_arr[:, idx3] * 0.5 + probas_arr[:, idx4]
            ) * 100

        except Exception as e:
            st.error(f"Erreur de prédiction : {e}")
            st.stop()

    # ── Résultats ─────────────────────────────────────────────────────────
    section_header("Distribution des profils", "Répartition dans la population analysée")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(pie_profils(df), use_container_width=True)
    with col2:
        counts = df["profil"].value_counts().sort_index()
        for p_id, count in counts.items():
            p = PROFILES[int(p_id)]
            pct = count / len(df) * 100
            st.markdown(f"""
            <div style="background:#1e293b;border-left:4px solid {p['couleur']};
                         border-radius:6px;padding:10px 14px;margin-bottom:8px;
                         display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#f8fafc;font-size:14px;">
                    {p['icon']} <strong>Profil {p_id}</strong> — {p['label']}
                </span>
                <span style="color:{p['couleur']};font-weight:700;font-size:16px;">
                    {count} ({pct:.1f}%)
                </span>
            </div>
            """, unsafe_allow_html=True)

    section_header("Distribution SDNN vs rMSSD", "Nuage de points par profil prédit")
    st.plotly_chart(scatter_population(df), use_container_width=True)

    section_header("Tableau des résultats")
    display_cols = ["patient_id"] if "patient_id" in df.columns else []
    display_cols += ["sdnn", "rmssd", "pnn50", "lf_hf", "fc_repos",
                     "profil_label", "score_autonome", "proba_reinnervation"]
    display_cols = [c for c in display_cols if c in df.columns]

    # Coloration par profil
    def color_profil(row):
        p = PROFILES.get(int(row.get("profil", 2)), {})
        c = p.get("couleur", "#64748b")
        return [f"color: {c}" if col == "profil_label" else "" for col in display_cols]

    st.dataframe(
        df[display_cols].style.apply(color_profil, axis=1),
        use_container_width=True,
        height=380,
    )

    # Export
    st.markdown("---")
    col_e1, _ = st.columns([1, 3])
    with col_e1:
        csv_out = df[display_cols].to_csv(index=False)
        st.download_button(
            "📥 Export résultats CSV",
            data=csv_out,
            file_name="cardiac_ai_population.csv",
            mime="text/csv",
        )
