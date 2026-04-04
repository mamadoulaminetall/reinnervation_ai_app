"""
Page 1 — Analyse d'un patient individuel.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import matplotlib
matplotlib.use("Agg")

from core.profiles import PROFILES, FEATURE_DEFAULTS, FEATURE_RANGES
from core.predictor import predict_patient, get_model
from core.recommendations import get_recommendations
from core.shap_explainer import get_shap_figure
import json
from components.cards import (
    kpi_card, profil_badge, recommendation_card, section_header
)
from components.charts import (
    gauge_reinnervation, radar_patient_vs_normal,
    bar_probabilites
)

st.set_page_config(
    page_title="Analyse Patient — Cardiac-AI",
    page_icon="🫀",
    layout="wide",
)

# ── Thème CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f172a; }
    section[data-testid="stSidebar"] { background-color: #1e293b; border-right: 1px solid #334155; }
    .stSlider > div > div > div { background: #3b82f6 !important; }
    .stButton > button {
        background: #1d4ed8; color: #fff; border: none;
        border-radius: 8px; padding: 10px 24px;
        font-weight: 600; font-size: 14px; width: 100%;
    }
    .stButton > button:hover { background: #2563eb; }
    h1, h2, h3 { color: #f8fafc !important; }
    .stMarkdown p { color: #cbd5e1; }
    div[data-testid="stMetric"] { background: #1e293b; border-radius: 8px; padding: 12px; }
</style>
""", unsafe_allow_html=True)

# ── En-tête ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(90deg,#1e3a5f,#0f172a);
            border-bottom:1px solid #334155; padding:16px 0 12px 0; margin-bottom:20px;">
    <h1 style="color:#f8fafc;font-size:22px;font-weight:700;margin:0;">
        🫀 Cardiac-AI · Analyse Patient
    </h1>
    <p style="color:#64748b;font-size:13px;margin:4px 0 0 0;">
        Prédiction du profil de réinnervation autonome post-transplantation cardiaque
    </p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Saisie des données patient
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 📝 Données du patient")
    st.markdown("---")

    st.markdown("**Paramètres de VFC (Holter 24h)**")
    sdnn  = st.slider("SDNN (ms)",  min_value=10.0,  max_value=200.0, value=55.0,  step=0.5)
    rmssd = st.slider("rMSSD (ms)", min_value=2.0,   max_value=80.0,  value=18.0,  step=0.5)
    pnn50 = st.slider("pNN50 (%)",  min_value=0.0,   max_value=35.0,  value=5.0,   step=0.1)
    lf_hf = st.slider("LF/HF",     min_value=0.5,   max_value=6.0,   value=3.2,   step=0.05)

    st.markdown("---")
    st.markdown("**Données cliniques**")
    fc_repos = st.slider("FC repos (bpm)",          min_value=50,  max_value=130, value=88,  step=1)
    delai    = st.slider("Délai post-greffe (mois)", min_value=0,   max_value=240, value=18,  step=1)
    age      = st.slider("Âge receveur (ans)",       min_value=18,  max_value=80,  value=50,  step=1)
    rejets   = st.slider("Épisodes de rejet",        min_value=0,   max_value=10,  value=1,   step=1)
    fevg     = st.slider("FEVG (%)",                 min_value=20,  max_value=80,  value=60,  step=1)

    st.markdown("---")
    model_choice = st.selectbox(
        "Modèle IA",
        ["random_forest", "xgboost", "svm"],
        format_func=lambda x: {
            "random_forest": "🌲 Random Forest (recommandé)",
            "xgboost":       "⚡ XGBoost",
            "svm":           "📐 SVM",
        }[x],
    )

    st.markdown("---")
    analyser = st.button("🔍 Analyser", use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PRÉDICTION
# ══════════════════════════════════════════════════════════════════════════════

if analyser or "last_result" in st.session_state:

    if analyser:
        try:
            result = predict_patient(
                sdnn=sdnn, rmssd=rmssd, pnn50=pnn50, lf_hf=lf_hf,
                fc_repos=fc_repos, delai_post_greffe=delai,
                age_receveur=age, nb_rejets=rejets, fevg=fevg,
                model_choice=model_choice,
            )
            st.session_state["last_result"] = result
            st.session_state["last_inputs"] = {
                "sdnn": sdnn, "rmssd": rmssd, "pnn50": pnn50, "lf_hf": lf_hf,
                "fc_repos": fc_repos, "delai_post_greffe": delai,
                "age_receveur": age, "nb_rejets": rejets, "fevg": fevg,
            }
        except Exception as e:
            st.error(f"Erreur de prédiction : {e}")
            st.info("💡 Vérifiez que les modèles sont entraînés : lancez `models/train_pipeline.py`")
            st.stop()
    else:
        result = st.session_state["last_result"]

    profil_id  = result["profil"]
    profil_obj = PROFILES[profil_id]

    # ── KPI Cards ─────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(
            "Profil prédit",
            f"Profil {profil_id}",
            profil_obj["label"],
            profil_obj["couleur"],
            profil_obj["icon"],
        )
    with c2:
        kpi_card(
            "Prob. réinnervation",
            f"{result['proba_reinnervation']:.0f} %",
            "Profils 3 + 4 combinés",
            "#3b82f6",
            "📊",
        )
    with c3:
        kpi_card(
            "Score autonome",
            f"{result['score_autonome']:.0f} / 100",
            "Indice composite VFC",
            "#8b5cf6",
            "🧠",
        )
    with c4:
        fevg_color = "#22c55e" if fevg >= 50 else "#ef4444"
        kpi_card("FEVG", f"{fevg} %", "Fraction d'éjection VG", fevg_color, "❤️")

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── Profil Badge ───────────────────────────────────────────────────────
    profil_badge(
        profil_id,
        profil_obj["label"],
        profil_obj["couleur"],
        profil_obj["icon"],
        profil_obj["description"],
    )

    # ── Graphiques ─────────────────────────────────────────────────────────
    col_left, col_right = st.columns([1, 1])

    with col_left:
        section_header("Probabilité de réinnervation", "Estimation basée sur les paramètres VFC")
        st.plotly_chart(
            gauge_reinnervation(result["proba_reinnervation"], profil_id),
            use_container_width=True,
        )
        st.plotly_chart(
            bar_probabilites(result["probabilites"]),
            use_container_width=True,
        )

    with col_right:
        section_header("Profil VFC", "Patient vs valeurs normales de référence")
        patient_data = {
            "sdnn": sdnn, "rmssd": rmssd, "pnn50": pnn50, "lf_hf": lf_hf,
            "fc_repos": fc_repos, "profil": profil_id,
        }
        st.plotly_chart(
            radar_patient_vs_normal(patient_data),
            use_container_width=True,
        )

        # ── Interprétation médicale du radar VFC ──────────────────────────
        # Évaluation de chaque paramètre vs valeur normale de référence
        def _signal(val, normal_lo, normal_hi, inverted=False):
            """Retourne (couleur, flèche, texte_statut)"""
            if inverted:
                if val > normal_hi:   return "#ef4444", "↑", "élevé"
                if val < normal_lo:   return "#22c55e", "↓", "bas"
                return "#22c55e", "✓", "normal"
            else:
                if val < normal_lo:   return "#ef4444", "↓", "bas"
                if val > normal_hi:   return "#f97316", "↑", "élevé"
                return "#22c55e", "✓", "normal"

        items = [
            ("SDNN", sdnn,     100, 150, False,
             "Variabilité globale 24h",
             {"bas": "dénervation marquée — réinnervation absente ou très précoce",
              "élevé": "bonne récupération autonome globale",
              "normal": "variabilité dans les normes de référence"}),
            ("rMSSD", rmssd,   30,  50,  False,
             "Tonus parasympathique",
             {"bas": "activité vagale absente — caractéristique du greffon dénervé",
              "élevé": "tonus vagal bien récupéré",
              "normal": "activité parasympathique dans les normes"}),
            ("pNN50", pnn50,   15,  25,  False,
             "Réactivité vagale",
             {"bas": "absence de réactivité parasympathique — signe précoce de dénervation",
              "élevé": "réactivité vagale normale voire augmentée",
              "normal": "réactivité parasympathique préservée"}),
            ("LF/HF", lf_hf,  1.5, 2.5, True,
             "Balance sympatho-vagale",
             {"élevé": "dominance sympathique — typique post-transplantation",
              "bas": "équilibre sympatho-vagal restauré",
              "normal": "balance sympatho-vagale dans les normes"}),
            ("FC repos", fc_repos, 60, 75, True,
             "Fréquence cardiaque basale",
             {"élevé": "tachycardie de dénervation — perte du frein vagal",
              "bas": "FC bien contrôlée — réinnervation probable",
              "normal": "fréquence cardiaque dans les normes"}),
        ]

        rows_html = ""
        for label, val, lo, hi, inv, hint, msgs in items:
            color, arrow, statut = _signal(val, lo, hi, inverted=inv)
            msg = msgs.get(statut, "")
            unit = "ms" if label in ("SDNN", "rMSSD") else ("%" if label == "pNN50" else ("bpm" if label == "FC repos" else ""))
            rows_html += (
                f'<div style="display:flex;justify-content:space-between;align-items:flex-start;'
                f'padding:8px 0;border-bottom:1px solid #1e3a5f;">'
                f'<div style="flex:0 0 80px;">'
                f'<span style="color:#f8fafc;font-size:12px;font-weight:600;">{label}</span><br>'
                f'<span style="color:#64748b;font-size:10px;">{hint}</span>'
                f'</div>'
                f'<div style="flex:0 0 90px;text-align:center;">'
                f'<span style="color:{color};font-size:14px;font-weight:700;">{val} {unit}</span><br>'
                f'<span style="color:{color};font-size:10px;">{arrow} {statut}</span>'
                f'</div>'
                f'<div style="flex:1;padding-left:12px;">'
                f'<span style="color:#94a3b8;font-size:11px;line-height:1.5;">{msg}</span>'
                f'</div></div>'
            )

        profil_obj_interp = PROFILES[profil_id]
        html_radar = (
            f'<div style="background:#1e293b;border:1px solid #334155;'
            f'border-left:4px solid {profil_obj_interp["couleur"]};'
            f'border-radius:8px;padding:14px 16px;margin-top:4px;">'
            f'<div style="color:{profil_obj_interp["couleur"]};font-size:12px;'
            f'font-weight:700;margin-bottom:10px;">'
            f'{profil_obj_interp["icon"]} Interprétation médicale du profil VFC'
            f'</div>'
            f'{rows_html}'
            f'<div style="margin-top:10px;padding:8px 10px;background:#0f172a;border-radius:6px;">'
            f'<span style="color:#64748b;font-size:10px;">'
            f'R\u00e9f. : Task Force ESC/NASPE <em>Circulation</em> 1996 \u00b7 '
            f'Christensen AH et al. <em>J Heart Lung Transplant</em> 2023'
            f'</span></div></div>'
        )
        st.markdown(html_radar, unsafe_allow_html=True)

    # ── SHAP ───────────────────────────────────────────────────────────────
    section_header("Explicabilité IA (SHAP)", "Facteurs ayant influencé la prédiction")
    try:
        model_obj = get_model(model_choice)
        classes_list = result.get("classes", list(PROFILES.keys()))
        pred_class_idx = classes_list.index(profil_id) if profil_id in classes_list else 0
        fig_shap = get_shap_figure(
            model_obj, result["X_raw"], pred_class_idx, model_type=model_choice
        )
        if fig_shap:
            st.pyplot(fig_shap)
        else:
            st.info("Graphique SHAP non disponible pour ce modèle.")
    except Exception as e:
        st.info(f"Graphique SHAP : {e}")

    # ── Recommandations ────────────────────────────────────────────────────
    section_header("Recommandations cliniques", "Personnalisées selon le profil du patient")
    recs = get_recommendations(
        profil_id, delai, rejets, fevg, result["score_autonome"]
    )
    for rec in recs:
        recommendation_card(rec.titre, rec.texte, rec.niveau, rec.icon)

    # ── Export ─────────────────────────────────────────────────────────────
    st.markdown("---")
    col_exp1, col_exp2, _ = st.columns([1, 1, 2])
    with col_exp1:
        export_data = {
            "profil": profil_id,
            "profil_label": profil_obj["label"],
            "proba_reinnervation": result["proba_reinnervation"],
            "score_autonome": result["score_autonome"],
            "probabilites": result["probabilites"],
            "parametres": st.session_state.get("last_inputs", {}),
        }
        st.download_button(
            "📥 Export JSON",
            data=json.dumps(export_data, indent=2, ensure_ascii=False),
            file_name="cardiac_ai_result.json",
            mime="application/json",
        )

else:
    # État initial : message d'accueil
    st.markdown("""
    <div style="
        background:#1e293b; border:1px solid #334155; border-radius:12px;
        padding:48px 32px; text-align:center; margin-top:40px;
    ">
        <div style="font-size:60px; margin-bottom:16px;">🫀</div>
        <h2 style="color:#f8fafc; font-weight:600;">Prêt pour l'analyse</h2>
        <p style="color:#94a3b8; font-size:15px; max-width:500px; margin:0 auto;">
            Saisissez les paramètres du patient dans le panneau gauche,
            puis cliquez sur <strong style="color:#3b82f6">Analyser</strong>
            pour obtenir la prédiction du profil de réinnervation.
        </p>
        <div style="margin-top:24px; display:flex; justify-content:center; gap:16px; flex-wrap:wrap;">
            <span style="background:#1d4ed822;border:1px solid #1d4ed8;color:#93c5fd;
                          padding:6px 14px;border-radius:20px;font-size:12px;">
                🌲 Random Forest · AUC 0.961
            </span>
            <span style="background:#7c3aed22;border:1px solid #7c3aed;color:#c4b5fd;
                          padding:6px 14px;border-radius:20px;font-size:12px;">
                📊 4 profils validés (n=1247)
            </span>
            <span style="background:#16a34a22;border:1px solid #16a34a;color:#86efac;
                          padding:6px 14px;border-radius:20px;font-size:12px;">
                🔍 Explicabilité SHAP
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)
