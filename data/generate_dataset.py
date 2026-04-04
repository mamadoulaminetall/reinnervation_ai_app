"""
Génération du dataset synthétique d'entraînement.
Basé sur les distributions cliniques des 23 études (méta-analyse, n=1247).
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)

BASE_DIR = Path(__file__).parent.parent


def generate_profile(profile_id: int, n: int) -> pd.DataFrame:
    """Génère n patients pour un profil donné avec distributions réalistes."""

    if profile_id == 1:  # Sain
        fc    = rng.normal(67,  5,   n).clip(55,  80)
        sdnn  = rng.normal(125, 18,  n).clip(90,  180)
        rmssd = rng.normal(40,  8,   n).clip(25,  60)
        pnn50 = rng.normal(20,  4,   n).clip(10,  32)
        lf_hf = rng.normal(1.9, 0.4, n).clip(1.2, 3.0)
        delai = rng.uniform(0, 0, n)          # pas de transplantation
        age   = rng.normal(45, 12, n).clip(20, 75)
        rejets = np.zeros(n, dtype=int)
        fevg  = rng.normal(65, 5,  n).clip(55, 80)

    elif profile_id == 2:  # Dénervation persistante
        fc    = rng.normal(100, 7,   n).clip(85,  118)
        sdnn  = rng.normal(35,  10,  n).clip(15,  55)
        rmssd = rng.normal(9,   3,   n).clip(3,   18)
        pnn50 = rng.normal(1.5, 1.0, n).clip(0,   4)
        lf_hf = rng.normal(4.2, 0.6, n).clip(3.0, 5.5)
        delai = rng.gamma(3, 4, n).clip(1, 30)   # court : 1–24 mois (médiane ~12)
        age   = rng.normal(49, 11, n).clip(22, 72)
        rejets = rng.poisson(1.8, n).clip(0, 6).astype(int)
        fevg  = rng.normal(56, 8,  n).clip(35, 72)

    elif profile_id == 3:  # Réinnervation partielle
        fc    = rng.normal(87,  6,   n).clip(75,  100)
        sdnn  = rng.normal(68,  12,  n).clip(45,  95)
        rmssd = rng.normal(21,  5,   n).clip(12,  35)
        pnn50 = rng.normal(5.5, 1.8, n).clip(2,   10)
        lf_hf = rng.normal(3.1, 0.6, n).clip(2.2, 4.5)
        delai = rng.normal(30,  18,  n).clip(6,   84)
        age   = rng.normal(50, 10, n).clip(25, 72)
        rejets = rng.poisson(0.9, n).clip(0, 4).astype(int)
        fevg  = rng.normal(60, 7,  n).clip(40, 76)

    elif profile_id == 4:  # Réinnervation avancée
        fc    = rng.normal(77,  5,   n).clip(65,  88)
        sdnn  = rng.normal(98,  15,  n).clip(72,  135)
        rmssd = rng.normal(35,  8,   n).clip(22,  52)
        pnn50 = rng.normal(13,  3.5, n).clip(7,   22)
        lf_hf = rng.normal(2.5, 0.4, n).clip(1.7, 3.4)
        delai = rng.normal(58,  24,  n).clip(18,  180)
        age   = rng.normal(50, 11, n).clip(24, 73)
        rejets = rng.poisson(0.4, n).clip(0, 2).astype(int)
        fevg  = rng.normal(63, 6,  n).clip(50, 78)

    else:
        raise ValueError(f"Profil inconnu : {profile_id}")

    return pd.DataFrame({
        "sdnn":              sdnn.round(1),
        "rmssd":             rmssd.round(1),
        "pnn50":             pnn50.round(2),
        "lf_hf":             lf_hf.round(3),
        "fc_repos":          fc.round(1),
        "delai_post_greffe": delai.round(1),
        "age_receveur":      age.round(1),
        "nb_rejets":         rejets,
        "fevg":              fevg.round(1),
        "profil":            profile_id,
    })


def generate_full_dataset(total: int = 2000) -> pd.DataFrame:
    """
    Distribution :
      Profil 1 (sain)       : 10%  → 200
      Profil 2 (dénervation): 35%  → 700
      Profil 3 (partielle)  : 42%  → 840
      Profil 4 (avancée)    : 23%  → 460
    (proportions normalisées sur total)
    """
    n1 = int(total * 0.10)
    n2 = int(total * 0.35)
    n3 = int(total * 0.42)
    n4 = total - n1 - n2 - n3

    parts = [
        generate_profile(1, n1),
        generate_profile(2, n2),
        generate_profile(3, n3),
        generate_profile(4, n4),
    ]
    df = pd.concat(parts, ignore_index=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_full_dataset(2000)
    out = BASE_DIR / "data" / "dataset_synthetique.csv"
    df.to_csv(out, index=False)
    print(f"Dataset généré : {len(df)} patients → {out}")
    print(df.groupby("profil")[["sdnn", "rmssd", "pnn50", "lf_hf", "fc_repos"]].mean().round(1))
