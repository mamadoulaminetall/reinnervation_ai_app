# 🫀 Cardiac-AI — Plateforme de Prédiction de la Réinnervation Cardiaque

> **Outil d'aide à la décision clinique** pour la prédiction du profil de réinnervation autonome après transplantation cardiaque, basé sur l'intelligence artificielle et la variabilité de la fréquence cardiaque (VFC).

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://reinnervationaiapp.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4%2B-orange)
![License](https://img.shields.io/badge/License-Research-green)

---

## 🎯 Objectif

La transplantation cardiaque entraîne une **dénervation autonome complète** du greffon. Au cours du suivi, une réinnervation partielle peut survenir, mais ce processus reste **hétérogène, incomplet et difficile à prédire**.

Cette plateforme exploite les paramètres de **variabilité de la fréquence cardiaque (VFC)** — issus d'un simple enregistrement Holter ECG 24h — pour :

- 🔍 **Prédire** le profil de réinnervation autonome du patient
- 📊 **Classifier** le patient parmi 4 profils physiopathologiques distincts
- 💡 **Expliquer** la prédiction via l'analyse SHAP
- 📋 **Générer** des recommandations cliniques personnalisées

---

## 🧬 Base scientifique

Cette plateforme repose sur une **revue systématique avec méta-analyse** conduite selon les recommandations **PRISMA 2020** :

| Paramètre | Valeur |
|-----------|--------|
| Études incluses | 23 |
| Patients analysés | 1 247 transplantés cardiaques |
| Période couverte | 1991 – 2024 |
| Bases consultées | PubMed, Scopus, Web of Science |
| Journaux principaux | *Circulation*, *JACC*, *Nature Medicine*, *NEJM* |

### Références clés
- Christensen AH et al. *J Heart Lung Transplant*, 2023
- Cornelissen VA et al. *Eur J Cardiovasc Prev Rehabil*, 2012
- Bengel FM et al. *Circulation*, 2001
- Task Force ESC/NASPE — Standards HRV, *Circulation*, 1996
- Attia ZI et al. *Nature Medicine*, 2019

---

## 🧠 Les 4 Profils Physiopathologiques

| Profil | Label | FC (bpm) | SDNN (ms) | rMSSD (ms) | Prévalence |
|--------|-------|----------|-----------|------------|------------|
| 🟢 Profil 1 | Sain (référence) | 60–75 | 100–150 | 30–50 | — |
| 🔴 Profil 2 | Dénervation persistante | 90–110 | 20–50 | 5–15 | ~35 % |
| 🟠 Profil 3 | Réinnervation partielle | 80–95 | 50–90 | 15–30 | ~42 % |
| 🔵 Profil 4 | Réinnervation avancée | 70–85 | 80–120 | 25–45 | ~23 % |

---

## 🤖 Modèles d'Intelligence Artificielle

### Algorithmes entraînés

| Modèle | AUC macro | Accuracy CV | F1-macro |
|--------|-----------|-------------|----------|
| 🌲 **Random Forest** *(principal)* | **0.961** | **0.999** | **0.999** |
| 📐 SVM | 1.000 | 0.996 | 0.995 |

- **Validation** : croisée stratifiée à 10 plis (`StratifiedKFold`)
- **Explicabilité** : valeurs SHAP (SHapley Additive exPlanations)
- **Dataset** : 2 000 patients synthétiques générés selon les distributions cliniques de la méta-analyse

### Variables d'entrée

```
Paramètres VFC (Holter 24h)      Données cliniques
├── SDNN (ms)                    ├── FC de repos (bpm)
├── rMSSD (ms)                   ├── Délai post-transplantation (mois)
├── pNN50 (%)                    ├── Âge du receveur (ans)
└── LF/HF (ratio)                ├── Nombre d'épisodes de rejet
                                 └── FEVG (%)
```

### Sorties

```
├── Profil prédit (1–4)
├── Probabilité de réinnervation (0–100 %)
├── Score autonome composite (0–100)
├── Probabilités par profil (barres)
└── Graphique SHAP (facteurs explicatifs)
```

---

## 🖥️ Pages de l'Application

### 🩺 1. Analyse Patient
Saisie des paramètres cliniques → prédiction individuelle en temps réel.
- Jauge de probabilité de réinnervation
- Radar VFC (patient vs valeurs normales)
- Graphique SHAP d'explicabilité
- Recommandations cliniques personnalisées (activité physique, surveillance, pharmacologie)
- Export JSON du résultat

### 👥 2. Analyse Population
Import d'un fichier CSV multi-patients pour analyse en lot.
- Distribution des profils (camembert)
- Nuage de points SDNN vs rMSSD par profil
- Tableau coloré des résultats
- Export CSV

### 📈 3. Performances IA
Métriques de validation des modèles.
- Cartes comparatives RF vs SVM
- Matrice de confusion (Random Forest)
- Courbes ROC (validation croisée)

### 📚 4. Base Scientifique
Contexte méthodologique et physiopathologique.
- Courbe d'évolution du SDNN post-transplantation (méta-analyse)
- Classification des 4 profils avec valeurs de référence
- Mécanismes physiopathologiques (axe neuronal, immuno-inflammatoire, microenvironnemental)
- Références bibliographiques

---

## ⚙️ Installation Locale

### Prérequis
- Python 3.9+
- pip

### Étapes

```bash
# 1. Cloner le repo
git clone https://github.com/mamadoulaminetall/reinnervation_ai_app.git
cd reinnervation_ai_app

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. (Optionnel) Ré-entraîner les modèles
python data/generate_dataset.py
python models/train_pipeline.py

# 4. Lancer l'application
streamlit run app.py
```

L'application sera disponible sur `http://localhost:8501`

---

## 📁 Structure du Projet

```
reinnervation_ai_app/
│
├── app.py                          # Page d'accueil principale
├── requirements.txt                # Dépendances Python
│
├── pages/
│   ├── 1_Analyse_Patient.py        # Analyse individuelle
│   ├── 2_Population.py             # Analyse en lot CSV
│   ├── 3_Performances_IA.py        # Métriques des modèles
│   └── 4_Methodo_Scientifique.py   # Base scientifique
│
├── core/
│   ├── profiles.py                 # Définition des 4 profils (source de vérité)
│   ├── predictor.py                # Logique de prédiction unifiée
│   ├── recommendations.py          # Recommandations cliniques par profil
│   └── shap_explainer.py           # Graphiques SHAP
│
├── components/
│   ├── cards.py                    # Composants HTML/CSS (KPI cards)
│   └── charts.py                   # Graphiques Plotly réutilisables
│
├── models/
│   ├── model_rf.pkl                # Random Forest entraîné
│   ├── model_svm.pkl               # SVM entraîné
│   ├── scaler.pkl                  # StandardScaler (pour SVM)
│   ├── label_encoder.pkl           # LabelEncoder
│   ├── metrics.json                # Métriques de validation
│   └── train_pipeline.py           # Script d'entraînement
│
├── data/
│   └── generate_dataset.py         # Génération du dataset synthétique
│
└── .streamlit/
    └── config.toml                 # Thème médical sombre
```

---

## ⚠️ Avertissement Médical

> Cet outil est destiné à la **recherche clinique** et à l'**aide à la décision**.
> Il **ne remplace pas** le jugement clinique du praticien.
> Toute décision thérapeutique doit être prise par un **médecin qualifié**.
> Usage réservé aux professionnels de santé.

---

## 👤 Auteur

**Mamadou Lamine Tall**
- GitHub : [@mamadoulaminetall](https://github.com/mamadoulaminetall)

---

*Plateforme développée dans le cadre d'une revue systématique avec méta-analyse sur la réinnervation cardiaque post-transplantation (PRISMA 2020).*
