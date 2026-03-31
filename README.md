# 🫀 Cardiac Reinnervation Prediction AI

## 📌 Description
Application de prédiction de la réinnervation cardiaque post-transplantation utilisant le Machine Learning.

## 🚀 Features
- Prédiction patient individuelle
- Analyse multi-patients (CSV)
- Dashboard interactif (Streamlit)
- Explicabilité (SHAP)
- Export PDF médical
- API REST (FastAPI)

## 🧠 Modèles
- RandomForest
- Optimisation GridSearch

## 📊 Variables
- HRV (rMSSD, pNN50, LF/HF)
- CRP
- Temps post-greffe
- Données démographiques

## ▶️ Lancer l'application
```bash
pip install -r requirements.txt
streamlit run app.py