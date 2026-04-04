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

    # ── Analyse descriptive de l'échantillon ──────────────────────────────
    import numpy as np
    section_header("Analyse descriptive de l'échantillon", "Caractéristiques de la cohorte avant analyse IA")

    # KPI cliniques
    n = len(df)
    age_moy = df["age_receveur"].mean()
    delai_moy = df["delai_post_greffe"].mean()
    fevg_moy = df["fevg"].mean()
    rejets_moy = df["nb_rejets"].mean()

    kpi_cols = st.columns(4)
    kpi_data = [
        ("Patients", f"{n}", "Taille de la cohorte", "#3b82f6"),
        ("Âge moyen", f"{age_moy:.1f} ans", f"Min {df['age_receveur'].min()} — Max {df['age_receveur'].max()}", "#8b5cf6"),
        ("Délai moyen", f"{delai_moy:.0f} mois", "Post-transplantation", "#f97316"),
        ("FEVG moyenne", f"{fevg_moy:.1f} %", f"Min {df['fevg'].min()} — Max {df['fevg'].max()}", "#22c55e" if fevg_moy >= 50 else "#ef4444"),
    ]
    for col, (label, val, sub, color) in zip(kpi_cols, kpi_data):
        with col:
            st.markdown(f"""
            <div style="background:#1e293b;border:1px solid #334155;border-top:3px solid {color};
                         border-radius:8px;padding:16px;text-align:center;">
                <div style="color:#94a3b8;font-size:11px;text-transform:uppercase;margin-bottom:6px;">{label}</div>
                <div style="color:{color};font-size:24px;font-weight:700;">{val}</div>
                <div style="color:#64748b;font-size:11px;margin-top:4px;">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Stats VFC
    st.markdown("""
    <div style="color:#94a3b8;font-size:12px;font-weight:600;text-transform:uppercase;
                 letter-spacing:0.05em;margin-bottom:10px;">
        Paramètres de variabilité de la fréquence cardiaque (VFC)
    </div>
    """, unsafe_allow_html=True)

    vfc_params = [
        ("SDNN (ms)", "sdnn", 100, 150, "Variabilité globale sur 24h"),
        ("rMSSD (ms)", "rmssd", 30, 50, "Activité parasympathique"),
        ("pNN50 (%)", "pnn50", 15, 25, "Proportion intervalles > 50 ms"),
        ("LF/HF", "lf_hf", 1.5, 2.5, "Balance sympatho-vagale"),
        ("FC repos (bpm)", "fc_repos", 60, 75, "Fréquence cardiaque basale"),
    ]

    vfc_cols = st.columns(5)
    for col, (label, feat, ref_lo, ref_hi, hint) in zip(vfc_cols, vfc_params):
        moy = df[feat].mean()
        med = df[feat].median()
        lo = df[feat].min()
        hi = df[feat].max()
        # Couleur selon écart à la normale
        if feat == "lf_hf":
            color = "#22c55e" if moy <= ref_hi else "#ef4444"
        elif feat == "fc_repos":
            color = "#22c55e" if moy <= ref_hi else "#ef4444"
        else:
            color = "#22c55e" if moy >= ref_lo else ("#f97316" if moy >= ref_lo * 0.5 else "#ef4444")
        with col:
            st.markdown(f"""
            <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;
                         padding:14px;text-align:center;">
                <div style="color:#94a3b8;font-size:10px;margin-bottom:6px;">{label}</div>
                <div style="color:{color};font-size:20px;font-weight:700;">{moy:.1f}</div>
                <div style="color:#64748b;font-size:10px;margin-top:2px;">Moy. cohorte</div>
                <div style="color:#475569;font-size:10px;margin-top:6px;border-top:1px solid #334155;padding-top:6px;">
                    Méd: {med:.1f} · [{lo:.1f}–{hi:.1f}]<br>
                    <span style="color:#334155;">Réf: {ref_lo}–{ref_hi}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Alertes cliniques descriptives
    n_fc_haute = int((df["fc_repos"] > 90).sum())
    n_sdnn_bas = int((df["sdnn"] < 50).sum())
    n_rejets_eleves = int((df["nb_rejets"] >= 3).sum())
    n_fevg_basse = int((df["fevg"] < 45).sum())

    alertes = []
    if n_sdnn_bas > 0:
        alertes.append(f"<strong style='color:#f8fafc;'>{n_sdnn_bas} patient(s)</strong> avec SDNN &lt; 50 ms — dénervation probable")
    if n_fc_haute > 0:
        alertes.append(f"<strong style='color:#f8fafc;'>{n_fc_haute} patient(s)</strong> avec FC repos &gt; 90 bpm — tachycardie de dénervation")
    if n_rejets_eleves > 0:
        alertes.append(f"<strong style='color:#f8fafc;'>{n_rejets_eleves} patient(s)</strong> avec ≥ 3 épisodes de rejet — facteur de risque de dénervation persistante")
    if n_fevg_basse > 0:
        alertes.append(f"<strong style='color:#f8fafc;'>{n_fevg_basse} patient(s)</strong> avec FEVG &lt; 45 % — dysfonction systolique associée")

    if alertes:
        items = "".join(f"<li style='margin-bottom:4px;color:#94a3b8;'>{a}</li>" for a in alertes)
        st.markdown(f"""
        <div style="background:#1e293b;border:1px solid #334155;border-left:4px solid #f97316;
                     border-radius:8px;padding:14px 18px;margin-top:12px;margin-bottom:4px;">
            <div style="color:#f97316;font-size:12px;font-weight:700;margin-bottom:8px;">
                ⚠️ Signaux cliniques détectés dans la cohorte
            </div>
            <ul style="margin:0;padding-left:16px;line-height:1.8;">{items}</ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # Prédictions
    with st.spinner("Analyse IA en cours…"):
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

    # ── Interprétation médicale ───────────────────────────────────────────
    section_header("Interprétation médicale de la cohorte", "Analyse clinique basée sur les profils IA prédits")

    counts_dict = df["profil"].value_counts().to_dict()
    pct_p2 = counts_dict.get(2, 0) / n * 100
    pct_p3 = counts_dict.get(3, 0) / n * 100
    pct_p4 = counts_dict.get(4, 0) / n * 100
    pct_reinn = pct_p3 + pct_p4
    score_moy = df["score_autonome"].mean() if "score_autonome" in df.columns else 0

    # Concordance avec la méta-analyse
    delta_p2 = abs(pct_p2 - 35)
    delta_p3 = abs(pct_p3 - 42)
    delta_p4 = abs(pct_p4 - 23)
    concordance = "élevée" if (delta_p2 < 10 and delta_p3 < 10 and delta_p4 < 10) else "modérée"

    # Message interprétatif principal
    if pct_reinn >= 60:
        niveau_reinn = ("favorable", "#22c55e", "La majorité des patients présente des signes de réinnervation partielle ou avancée.")
    elif pct_reinn >= 40:
        niveau_reinn = ("intermédiaire", "#f97316", "Une part significative de la cohorte reste en dénervation persistante.")
    else:
        niveau_reinn = ("préoccupant", "#ef4444", "La dénervation persistante est majoritaire dans cette cohorte.")

    niveau_label, niveau_color, niveau_msg = niveau_reinn

    # Patients à risque élevé : Profil 2 + rejets ≥ 2
    n_haut_risque = int(((df["profil"] == 2) & (df["nb_rejets"] >= 2)).sum())

    st.markdown(f"""
    <div style="background:#1e293b;border:1px solid #334155;border-left:4px solid {niveau_color};
                 border-radius:8px;padding:20px 24px;margin-bottom:16px;">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:16px;">
            <div>
                <div style="color:#f8fafc;font-size:15px;font-weight:700;margin-bottom:4px;">
                    Profil de réinnervation de la cohorte
                </div>
                <div style="color:#64748b;font-size:12px;">
                    Basé sur les prédictions Random Forest (AUC = 0,961)
                </div>
            </div>
            <div style="background:#0f172a;border-radius:8px;padding:10px 18px;text-align:center;">
                <div style="color:{niveau_color};font-size:22px;font-weight:700;">{pct_reinn:.1f} %</div>
                <div style="color:#64748b;font-size:11px;">taux de réinnervation</div>
            </div>
        </div>
        <p style="color:#cbd5e1;font-size:13px;line-height:1.8;margin:0 0 16px 0;">
            {niveau_msg}
            Le taux de réinnervation global (Profils 3 + 4) est de
            <strong style="color:{niveau_color};">{pct_reinn:.1f} %</strong>, avec un score autonome
            moyen de <strong style="color:#f8fafc;">{score_moy:.0f}/100</strong>.
            La concordance avec les prévalences de la méta-analyse (P2: 35 %, P3: 42 %, P4: 23 %) est
            <strong style="color:#f8fafc;">{concordance}</strong>.
        </p>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:10px;margin-bottom:16px;">
            <div style="background:#0f172a;border-radius:6px;padding:12px;text-align:center;">
                <div style="color:#22c55e;font-size:16px;font-weight:700;">{counts_dict.get(1, 0)}</div>
                <div style="color:#94a3b8;font-size:10px;margin-top:2px;">✅ Profil 1 · Sain</div>
                <div style="color:#475569;font-size:10px;">réf. méta: —</div>
            </div>
            <div style="background:#0f172a;border-radius:6px;padding:12px;text-align:center;">
                <div style="color:#ef4444;font-size:16px;font-weight:700;">{counts_dict.get(2, 0)}</div>
                <div style="color:#94a3b8;font-size:10px;margin-top:2px;">🔴 Profil 2 · Dénervation</div>
                <div style="color:#475569;font-size:10px;">réf. méta: 35 %</div>
            </div>
            <div style="background:#0f172a;border-radius:6px;padding:12px;text-align:center;">
                <div style="color:#f97316;font-size:16px;font-weight:700;">{counts_dict.get(3, 0)}</div>
                <div style="color:#94a3b8;font-size:10px;margin-top:2px;">🟠 Profil 3 · Partielle</div>
                <div style="color:#475569;font-size:10px;">réf. méta: 42 %</div>
            </div>
            <div style="background:#0f172a;border-radius:6px;padding:12px;text-align:center;">
                <div style="color:#3b82f6;font-size:16px;font-weight:700;">{counts_dict.get(4, 0)}</div>
                <div style="color:#94a3b8;font-size:10px;margin-top:2px;">🔵 Profil 4 · Avancée</div>
                <div style="color:#475569;font-size:10px;">réf. méta: 23 %</div>
            </div>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
            <div style="background:#0f172a;border-radius:6px;padding:12px;">
                <div style="color:#f8fafc;font-size:12px;font-weight:600;margin-bottom:6px;">
                    🩺 Recommandations collectives
                </div>
                <div style="color:#94a3b8;font-size:12px;line-height:1.7;">
                    {"• Surveillance rapprochée Holter ECG pour les Profil 2 (" + str(counts_dict.get(2,0)) + " patients)<br>" if counts_dict.get(2,0) > 0 else ""}
                    {"• Programme de réhabilitation cardiaque adapté pour Profil 3 (" + str(counts_dict.get(3,0)) + " patients)<br>" if counts_dict.get(3,0) > 0 else ""}
                    {"• Suivi standard, évaluation à 6 mois pour Profil 4 (" + str(counts_dict.get(4,0)) + " patients)<br>" if counts_dict.get(4,0) > 0 else ""}
                    • Réévaluation systématique de la VFC à 12 mois post-greffe
                </div>
            </div>
            <div style="background:#0f172a;border-radius:6px;padding:12px;">
                <div style="color:#f8fafc;font-size:12px;font-weight:600;margin-bottom:6px;">
                    ⚠️ Patients à risque élevé
                </div>
                <div style="color:#94a3b8;font-size:12px;line-height:1.7;">
                    <strong style="color:{'#ef4444' if n_haut_risque > 0 else '#22c55e'};">
                        {n_haut_risque} patient(s)
                    </strong> en Profil 2 avec ≥ 2 épisodes de rejet —
                    profil de dénervation persistante aggravé par l'inflammation chronique.<br><br>
                    Ces patients nécessitent une évaluation immunologique approfondie
                    et un ajustement du traitement immunosuppresseur.
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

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
