from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import joblib

# Exemple de dataset (remplace par le tien)
data = pd.DataFrame({
    'rmssd':[10,30,50,70],
    'pnn50':[5,20,40,60],
    'lf_hf':[2,1.5,1.2,0.8],
    'freq':[100,85,75,65],
    'temps':[2,6,12,18],
    'crp':[3,1,0.5,0.2],
    'dose':[2,1.5,1.2,1],
    'age':[60,55,50,45],
    'sexe':[1,0,1,0],
    'target':[0,0,1,1]
})

X = data.drop("target", axis=1)
y = data["target"]

model = RandomForestClassifier()
model.fit(X, y)

# 🔥 sauvegarde
joblib.dump(model, "model.pkl")

print("✅ modèle sauvegardé")