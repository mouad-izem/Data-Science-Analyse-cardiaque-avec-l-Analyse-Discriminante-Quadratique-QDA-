"""Mini projet Data : analyse cardiaque par Analyse Discriminante Quadratique (QDA).

Usage :
    python main.py                                   # données synthétiques incluses
    python main.py --csv heart.csv --target target   # vos vraies données (UCI / Kaggle)
Résultats dans outputs/.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import (accuracy_score, recall_score, precision_score, roc_auc_score,
                             roc_curve, confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)
from qda_scratch import QDAScratch

p = argparse.ArgumentParser()
p.add_argument("--csv", default="data/heart_synthetique.csv")
p.add_argument("--target", default="target", help="nom de la colonne cible (1 = malade)")
p.add_argument("--reg", type=float, default=0.1, help="régularisation QDA")
args = p.parse_args()

OUT = "outputs"; os.makedirs(OUT, exist_ok=True); SEED = 42

# 1) Données ---------------------------------------------------------------
df = pd.read_csv(args.csv).dropna()
if args.target not in df.columns:
    raise SystemExit(f"Colonne '{args.target}' introuvable. Colonnes : {list(df.columns)}")
df = df.select_dtypes("number")           # garde les colonnes numériques
X, y = df.drop(columns=args.target), (df[args.target] > 0).astype(int)
print(f"Données : {df.shape[0]} patients, {X.shape[1]} variables")
print("Malades (1) / sains (0) :", y.value_counts().sort_index().to_dict(), "\n")
df.describe().T.round(2).to_csv(f"{OUT}/statistiques_descriptives.csv")

# Corrélations
fig, ax = plt.subplots(figsize=(6.5, 5.5))
corr = df.corr(); im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
fig.colorbar(im); ax.set_title("Corrélations"); fig.tight_layout()
fig.savefig(f"{OUT}/correlations.png", dpi=120); plt.close(fig)

# 2) Split + modèles -------------------------------------------------------
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
qda = make_pipeline(StandardScaler(), QDA(reg_param=args.reg)).fit(X_tr, y_tr)
lda = make_pipeline(StandardScaler(), LDA()).fit(X_tr, y_tr)
sc = StandardScaler().fit(X_tr)
qda_s = QDAScratch(reg=args.reg).fit(sc.transform(X_tr), y_tr)

lignes = []
for nom, m in [("QDA", qda), ("LDA", lda)]:
    pr, pb = m.predict(X_te), m.predict_proba(X_te)[:, 1]
    lignes.append({"Modèle": nom, "Précision globale": accuracy_score(y_te, pr),
                   "Sensibilité (rappel malades)": recall_score(y_te, pr),
                   "Spécificité": recall_score(y_te, pr, pos_label=0),
                   "Précision positive": precision_score(y_te, pr), "AUC": roc_auc_score(y_te, pb)})
res = pd.DataFrame(lignes).set_index("Modèle").round(3)
print("=== Jeu de test ===\n", res.to_string())
print(f"\nQDA from scratch (accuracy) : {qda_s.score(sc.transform(X_te), y_te):.3f}")

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
cvs = {n: cross_val_score(m, X, y, cv=cv, scoring="roc_auc") for n, m in [("QDA", qda), ("LDA", lda)]}
print("\n=== AUC en validation croisée (5 plis) ===")
for n, v in cvs.items():
    print(f"{n} : {v.mean():.3f} (+/- {v.std():.3f})")

pred = qda.predict(X_te)
rapport = classification_report(y_te, pred, target_names=["sain", "malade"])
print("\n", rapport)
with open(f"{OUT}/rapport.txt", "w", encoding="utf-8") as f:
    f.write("Analyse cardiaque - QDA\n\n" + res.to_string() + "\n\nAUC validation croisée:\n")
    for n, v in cvs.items(): f.write(f"{n}: {v.mean():.3f} (+/- {v.std():.3f})\n")
    f.write("\n" + rapport)

# 3) Graphiques ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=["sain", "malade"]).plot(ax=ax, cmap="Blues")
ax.set_title("Matrice de confusion - QDA"); fig.tight_layout()
fig.savefig(f"{OUT}/matrice_confusion.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 5))
for nom, m in [("QDA", qda), ("LDA", lda)]:
    fpr, tpr, _ = roc_curve(y_te, m.predict_proba(X_te)[:, 1])
    ax.plot(fpr, tpr, label=f"{nom} (AUC={res.loc[nom, 'AUC']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("1 - Spécificité"); ax.set_ylabel("Sensibilité")
ax.set_title("Courbes ROC"); ax.legend(); fig.tight_layout()
fig.savefig(f"{OUT}/courbe_roc.png", dpi=120); plt.close(fig)

if {"age", "thalach"} <= set(X.columns):
    f1, f2 = "age", "thalach"; X2 = X[[f1, f2]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (nom, clf) in zip(axes, [("LDA (linéaire)", LDA()), ("QDA (quadratique)", QDA(reg_param=args.reg))]):
        m = make_pipeline(StandardScaler(), clf).fit(X2, y)
        xx, yy = np.meshgrid(np.linspace(X2[f1].min()-3, X2[f1].max()+3, 300),
                             np.linspace(X2[f2].min()-8, X2[f2].max()+8, 300))
        Z = m.predict(pd.DataFrame({f1: xx.ravel(), f2: yy.ravel()})).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
        ax.scatter(X2[f1], X2[f2], c=y, cmap="coolwarm", edgecolor="k", s=18)
        ax.set_title(nom); ax.set_xlabel("âge"); ax.set_ylabel("fréquence cardiaque max (thalach)")
    fig.tight_layout(); fig.savefig(f"{OUT}/frontieres_decision.png", dpi=120); plt.close(fig)

print(f"\nTerminé. Résultats dans '{OUT}/'.")
print("Rappel : projet pédagogique, ne constitue pas un outil de diagnostic médical.")
