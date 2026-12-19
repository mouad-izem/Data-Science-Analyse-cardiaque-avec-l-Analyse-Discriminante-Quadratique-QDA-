"""Génère un jeu de données SYNTHÉTIQUE inspiré du dataset « Heart Disease » (UCI/Cleveland).
Utile pour tester le projet sans connexion. Les valeurs ne sont PAS de vrais patients.
Pour de vraies données, utilisez : python main.py --csv votre_fichier.csv --target target
"""
import numpy as np
import pandas as pd

def generer(n=600, seed=42):
    rng = np.random.default_rng(seed)
    n1 = n // 2; n0 = n - n1
    cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    # moyennes + covariances DIFFÉRENTES par classe (cas typique où la QDA est pertinente)
    m0 = [52, 129, 242, 158, 0.6]
    m1 = [57, 135, 252, 139, 1.6]
    s0 = np.array([[ 80,  15,  10, -35, 0.2],
                   [ 15, 280,  40, -10, 0.3],
                   [ 10,  40,1500,   5, 0.1],
                   [-35, -10,   5, 380,-1.0],
                   [0.2, 0.3, 0.1,-1.0, 0.5]])
    s1 = np.array([[ 55,  30,  25, -60, 1.5],
                   [ 30, 350,  90, -25, 1.0],
                   [ 25,  90,2600, -40, 0.8],
                   [-60, -25, -40, 550,-4.0],
                   [1.5, 1.0, 0.8,-4.0, 1.4]])
    X0 = rng.multivariate_normal(m0, s0, n0)
    X1 = rng.multivariate_normal(m1, s1, n1)
    df = pd.DataFrame(np.vstack([X0, X1]), columns=cols)
    df["oldpeak"] = df["oldpeak"].clip(lower=0)
    y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    df["sex"] = np.where(rng.random(n) < np.where(y == 1, 0.75, 0.55), 1, 0)
    df["exang"] = np.where(rng.random(n) < np.where(y == 1, 0.55, 0.15), 1, 0)
    df["fbs"] = np.where(rng.random(n) < 0.15, 1, 0)
    df["target"] = y  # 1 = maladie cardiaque, 0 = sain
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df.round({"age": 0, "trestbps": 0, "chol": 0, "thalach": 0, "oldpeak": 1})

if __name__ == "__main__":
    generer().to_csv("data/heart_synthetique.csv", index=False)
    print("Fichier créé : data/heart_synthetique.csv")
