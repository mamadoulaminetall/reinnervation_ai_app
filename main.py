import pandas as pd
import numpy as np

# =========================
# 1. Génération dataset
# =========================
n = 100
np.random.seed(42)

SDNN = np.random.uniform(20, 100, n)
rMSSD = SDNN * np.random.uniform(0.2, 0.5, n)
pNN50 = SDNN * np.random.uniform(0.1, 0.4, n)
LF_HF = np.random.uniform(1, 3, n)

frequence_cardiaque = 110 - (SDNN * 0.5)
temps_post_greffe = np.random.uniform(1, 24, n)

CRP = np.random.uniform(1, 10, n)
dose_immunosuppresseur = np.random.uniform(1, 3, n)

age = np.random.randint(30, 70, n)
sexe = np.random.randint(0, 2, n)

df = pd.DataFrame({
    "SDNN": SDNN,
    "rMSSD": rMSSD,
    "pNN50": pNN50,
    "LF_HF": LF_HF,
    "frequence_cardiaque": frequence_cardiaque,
    "temps_post_greffe": temps_post_greffe,
    "CRP": CRP,
    "dose_immunosuppresseur": dose_immunosuppresseur,
    "age": age,
    "sexe": sexe
})

# =========================
# 2. Label
# =========================
def classify_sdnn(sdnn):
    if sdnn < 50:
        return 0
    elif sdnn <= 70:
        return 1
    else:
        return 2

df["classe_reinnervation"] = df["SDNN"].apply(classify_sdnn)

# =========================
# 3. X / y
# =========================
X = df.drop(["classe_reinnervation", "SDNN"], axis=1)
y = df["classe_reinnervation"]

# =========================
# 4. Train / Test
# =========================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 5. Modèle
# =========================
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# =========================
# 6. Score
# =========================
score = model.score(X_test, y_test)
print("Score du modèle :", score)

# =========================
# 7. Prédiction patient
# =========================
new_patient = pd.DataFrame([{
    "rMSSD": 25,
    "pNN50": 20,
    "LF_HF": 1.6,
    "frequence_cardiaque": 80,
    "temps_post_greffe": 6,
    "CRP": 4,
    "dose_immunosuppresseur": 2,
    "age": 58,
    "sexe": 1
}])

prediction = model.predict(new_patient)
print("Classe prédite :", prediction)

# =========================
# 8. SHAP (explicabilité)
# =========================
import shap
import matplotlib.pyplot as plt

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Importance globale
shap.summary_plot(shap_values, X_test)

# Explication d’un patient
shap.force_plot(
    explainer.expected_value[1],
    shap_values[1][0],
    X_test.iloc[0],
    matplotlib=True
)