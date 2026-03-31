import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

# -----------------------------
# VARIABLES REALISTES
# -----------------------------
rmssd = np.random.normal(30, 15, n).clip(5, 100)
pnn50 = np.random.normal(20, 10, n).clip(0, 100)
lf_hf = np.random.normal(1.5, 0.7, n).clip(0.1, 5)
freq = np.random.normal(75, 15, n).clip(40, 120)
temps = np.random.uniform(0, 24, n)
crp = np.random.normal(2, 2, n).clip(0, 10)
dose = np.random.normal(1.5, 0.7, n).clip(0, 5)
age = np.random.normal(55, 15, n).clip(18, 90)
sexe = np.random.randint(0, 2, n)

# -----------------------------
# LOGIQUE MEDICALE (IMPORTANT)
# -----------------------------
risk_score = (
    -0.04 * rmssd +
    -0.03 * pnn50 +
    0.5 * lf_hf +
    0.03 * freq +
    -0.05 * temps +
    0.4 * crp +
    0.1 * dose +
    0.01 * age
)

# bruit réaliste
noise = np.random.normal(0, 1, n)

risk_score += noise

# seuil
threshold = np.median(risk_score)

target = (risk_score > threshold).astype(int)

# -----------------------------
# DATAFRAME
# -----------------------------
df = pd.DataFrame({
    'rmssd': rmssd,
    'pnn50': pnn50,
    'lf_hf': lf_hf,
    'freq': freq,
    'temps': temps,
    'crp': crp,
    'dose': dose,
    'age': age,
    'sexe': sexe,
    'target': target
})

df.to_csv("dataset.csv", index=False)

print("✅ dataset.csv généré avec 1000 patients")