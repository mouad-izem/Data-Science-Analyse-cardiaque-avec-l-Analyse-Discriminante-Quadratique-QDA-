# Mini projet Data — Analyse cardiaque avec l'Analyse Discriminante Quadratique (QDA)

## 1. Objectif
Prédire la présence d'une **maladie cardiaque** (1 = malade, 0 = sain) à partir de mesures cliniques
(âge, tension, cholestérol, fréquence cardiaque max, oldpeak, sexe, angine d'effort, glycémie),
avec la **QDA**, comparée à la **LDA**.

> ⚠️ Projet pédagogique. Ce n'est pas un outil de diagnostic médical.

## 2. Données
- Par défaut : `data/heart_synthetique.csv`, jeu **synthétique** (600 patients fictifs) inspiré du dataset
  *Heart Disease* (UCI / Cleveland). Il permet de tester le projet sans connexion.
- **Pour utiliser de vraies données** : téléchargez le CSV « Heart Disease » (UCI ou Kaggle),
  placez-le dans `data/`, puis lancez : `python main.py --csv data/heart.csv --target target`
  (adaptez `--target` au nom de la colonne cible, par ex. `HeartDisease`). Seules les colonnes
  numériques sont utilisées ; encodez les colonnes texte en nombres avant si besoin.

## 3. Contenu
| Fichier | Rôle |
|---|---|
| `main.py` | Script principal : chargement, modèles, évaluation, graphiques |
| `qda_scratch.py` | QDA codée à la main avec NumPy (pédagogique) |
| `generer_donnees.py` | Régénère le jeu synthétique |
| `data/` | Données CSV |
| `outputs/` | Résultats générés |
| `requirements.txt` | Dépendances |

## 4. Comment exécuter
**Prérequis :** Python 3.9+ (`python --version`).

1. Dézipper, puis ouvrir un terminal dans le dossier :
   ```bash
   cd projet_cardiaque
   ```
2. (Recommandé) Environnement virtuel :
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Mac / Linux
   ```
3. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```
4. Lancer l'analyse :
   ```bash
    
   ```
   (`python3` ou `py` selon votre système.)

Options : `--csv chemin.csv`, `--target nom_colonne`, `--reg 0.1` (régularisation de la QDA).

## 5. Résultats (dossier `outputs/`)
- `rapport.txt` : métriques et rapport de classification
- `matrice_confusion.png` : vrais/faux positifs et négatifs
- `courbe_roc.png` : courbes ROC QDA vs LDA
- `frontieres_decision.png` : frontières linéaires (LDA) vs quadratiques (QDA), âge × fréquence cardiaque max
- `correlations.png` : matrice de corrélations
- `statistiques_descriptives.csv`

Résultats obtenus sur le jeu synthétique fourni : QDA ≈ 82 % de précision, AUC ≈ 0,89 ;
LDA ≈ 78 %, AUC ≈ 0,88.

## 6. Comment lire les métriques (contexte médical)
- **Sensibilité (rappel)** : part des malades correctement détectés. Cruciale : rater un malade est grave.
- **Spécificité** : part des sains correctement identifiés.
- **AUC** : capacité globale à séparer malades et sains (0,5 = hasard, 1 = parfait).
- **Validation croisée** : le modèle est testé sur 5 découpages différents pour vérifier sa stabilité.

## 7. Théorie en bref
La QDA suppose que chaque classe suit une loi normale N(μₖ, Σₖ) avec **sa propre covariance Σₖ**.
Score : δₖ(x) = −½ log|Σₖ| − ½ (x−μₖ)ᵀ Σₖ⁻¹ (x−μₖ) + log πₖ ; on choisit la classe au score maximal.
Les frontières sont courbes (quadratiques), contrairement à la LDA (droites).
Les malades et les sains ayant des dispersions différentes, la QDA peut mieux les séparer.

## 8. Problèmes fréquents
- `ModuleNotFoundError` : refaire l'étape 3 (environnement activé ?).
- `Colonne 'target' introuvable` : utiliser `--target` avec le bon nom de colonne.
- `python` introuvable : essayer `python3` ou `py`.
# Data-Science-Analyse-cardiaque-avec-l-Analyse-Discriminante-Quadratique-QDA-
