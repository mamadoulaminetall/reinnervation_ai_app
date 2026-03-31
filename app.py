import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import os
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, confusion_matrix

from auth.login import login
from utils.pdf_report import generate_patient_pdf, generate_global_pdf

login()

st.set_page_config(page_title="Réinnervation Cardiaque", layout="wide")

st.markdown("""
<style>
.card {
    background: linear-gradient(135deg,#111827,#1f2937);
    padding:20px;
    border-radius:15px;
    color:white;
    text-align:center;
    font-size:18px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_all():
    model = joblib.load("model.pkl")
    metrics = joblib.load("metrics.pkl") if os.path.exists("metrics.pkl") else None
    return model, metrics

model, metrics = load_all()

st.title("🫀 Dashboard médical — Réinnervation cardiaque")

# =========================
# SIDEBAR
# =========================
st.sidebar.header("📋 Paramètres patient")

rmssd = st.sidebar.slider("rMSSD", 0, 100, 20)
pnn50 = st.sidebar.slider("pNN50", 0, 100, 10)
lf_hf = st.sidebar.slider("LF/HF", 0.0, 5.0, 1.5)
freq = st.sidebar.slider("Fréquence cardiaque", 40, 120, 80)
temps = st.sidebar.slider("Temps post-greffe", 0, 36, 6)
crp = st.sidebar.slider("CRP", 0.0, 10.0, 0.0)
dose = st.sidebar.slider("Dose immunosuppresseur", 0.0, 5.0, 1.6)
age = st.sidebar.slider("Âge", 18, 90, 55)
sexe = st.sidebar.selectbox("Sexe", [0,1])

uploaded_file = st.sidebar.file_uploader("📂 Upload CSV patients", type=["csv"])

data = pd.DataFrame({
    'rmssd':[rmssd],'pnn50':[pnn50],'lf_hf':[lf_hf],
    'freq':[freq],'temps':[temps],'crp':[crp],
    'dose':[dose],'age':[age],'sexe':[sexe]
})

tab1, tab2, tab3 = st.tabs(["👤 Patient", "👥 Population", "📊 IA"])

# =====================================================
# TAB 1 — PATIENT
# =====================================================
with tab1:

    if st.button("🔍 Analyser patient"):

        proba = model.predict_proba(data)[0][1]
        pred = model.predict(data)[0]

        col1, col2, col3 = st.columns(3)

        col1.markdown(f"<div class='card'>Résultat<br><b>{'Faible réinnervation' if pred==1 else 'Réinnervation correcte'}</b></div>", unsafe_allow_html=True)
        col2.markdown(f"<div class='card'>Probabilité<br><b>{round(proba*100,1)}%</b></div>", unsafe_allow_html=True)
        col3.markdown(f"<div class='card'>Risque<br><b>{'Élevé' if proba>0.7 else 'Modéré' if proba>0.4 else 'Faible'}</b></div>", unsafe_allow_html=True)

        st.markdown("### 🧠 Interprétation clinique")

        if rmssd < 25:
            st.warning("⚠️ Activité vagale faible")

        if crp < 3:
            st.success("✔ Inflammation contrôlée")
        else:
            st.warning("⚠️ Inflammation élevée")

        if temps < 6:
            st.warning("⚠️ Phase précoce post-greffe")

        st.info("💡 Suivi cardiologique recommandé")

        # SHAP
        st.markdown("### 📊 Explication (SHAP)")
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(data)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            shap_df = pd.DataFrame({
                "Feature": data.columns,
                "Impact": shap_values[0]
            })
            st.bar_chart(shap_df.set_index("Feature"))
        except:
            st.warning("SHAP indisponible → fallback")
            st.bar_chart(pd.DataFrame({
                "Feature": data.columns,
                "Impact": model.feature_importances_
            }).set_index("Feature"))

        if st.button("📄 Export PDF patient"):
            generate_patient_pdf(proba, pred)
            with open("rapport_patient.pdf", "rb") as f:
                st.download_button("⬇️ Télécharger PDF", f)

# =====================================================
# TAB 2 — POPULATION
# =====================================================
with tab2:

    st.subheader("📂 Analyse multi-patients")

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.success("✅ Fichier chargé avec succès")

        # =========================
        # 📊 DESCRIPTIVE STATS
        # =========================
        st.markdown("### 📊 Analyse descriptive de l’échantillon")

        desc = df.describe().T
        st.dataframe(desc)

        st.bar_chart(df.mean())

        # =========================
        # ANALYSE
        # =========================
        if st.button("🚀 Lancer l'analyse population"):

            preds = model.predict(df)
            probas = model.predict_proba(df)[:,1]

            df["prediction"] = preds
            df["probabilité"] = probas

            st.markdown("### 📊 Résultats patients")
            st.dataframe(df)

            col1, col2, col3 = st.columns(3)

            col1.metric("👥 Patients", len(df))
            col2.metric("📊 Probabilité moyenne", round(df["probabilité"].mean(),2))
            col3.metric("⚠️ Risque élevé (%)", round((df["probabilité"]>0.7).mean()*100,1))

            # =========================
            # INTERPRETATION
            # =========================
            st.markdown("### 🧠 Interprétation clinique globale")

            high = (df["probabilité"] > 0.7).mean()

            st.info(f"""
- Risque élevé : {round(high*100,1)} %
- Une proportion élevée indique une réinnervation insuffisante
""")

            # =========================
            # SCORE
            # =========================
            st.markdown("### ❤️ Score global")
            score = (1 - df["probabilité"].mean()) * 100
            st.metric("Score réinnervation", round(score,1))

            # =========================
            # VISUALISATION
            # =========================
            st.markdown("### 📈 Distribution du risque")
            fig, ax = plt.subplots()
            ax.hist(df["probabilité"], bins=20)
            st.pyplot(fig)

            st.markdown("### 📊 Stratification")
            risk = pd.cut(df["probabilité"], bins=[0,0.4,0.7,1], labels=["Faible","Modéré","Élevé"])
            st.bar_chart(risk.value_counts())

            # =========================
            # SHAP GLOBAL
            # =========================
            st.markdown("### 📊 Facteurs influents")

            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(df)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]

                shap_mean = np.abs(shap_values).mean(axis=0)

                shap_df = pd.DataFrame({
                    "Feature": df.columns[:len(shap_mean)],
                    "Importance": shap_mean
                }).sort_values(by="Importance", ascending=False)

                st.bar_chart(shap_df.set_index("Feature"))

            except:
                st.warning("SHAP global indisponible")

            # =========================
            # RECOMMANDATIONS
            # =========================
            st.markdown("### 🏥 Recommandations")

            if df["crp"].mean() > 3:
                st.warning("⚠️ Inflammation élevée")

            if df["rmssd"].mean() < 25:
                st.warning("⚠️ Activité parasympathique faible")

            st.info("📌 Suivi HRV recommandé")

            # =========================
            # PDF
            # =========================
            if st.button("📄 Export PDF global"):
                generate_global_pdf(df)
                with open("rapport_global.pdf", "rb") as f:
                    st.download_button("⬇️ Télécharger PDF", f)

# =====================================================
# TAB 3 — IA
# =====================================================
with tab3:

    st.subheader("📈 Performance du modèle")

    if metrics:
        st.metric("Accuracy", round(metrics["accuracy"],2))
        st.metric("ROC AUC", round(metrics["roc_auc"],2))

    try:
        real_data = pd.read_csv("dataset.csv")
        X = real_data.drop("target", axis=1)
        y = real_data["target"]

        y_proba = model.predict_proba(X)[:,1]
        fpr, tpr, _ = roc_curve(y, y_proba)

        fig, ax = plt.subplots()
        ax.plot(fpr, tpr)
        ax.plot([0,1],[0,1],'--')
        st.pyplot(fig)

        st.write(confusion_matrix(y, model.predict(X)))

    except:
        st.warning("Données indisponibles")

# =====================================================
# SIGNIFICATION + REFERENCES
# =====================================================
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🧬 Signification des variables")
    st.markdown("""
- **rMSSD** : activité parasympathique  
- **pNN50** : variabilité RR  
- **LF/HF** : équilibre autonome  
- **Fréquence cardiaque** : stress  
- **Temps post-greffe** : récupération  
- **CRP** : inflammation  
- **Dose** : traitement  
- **Âge / Sexe** : clinique  
""")

with col2:
    st.markdown("### 📚 Références")
    st.markdown("""
- Shaffer 2017  
- Vaseghi 2008  
- Awad 2016  
- Murphy  
""")