"""QDA implémentée « from scratch » avec NumPy (version pédagogique).

Règle de décision : pour chaque classe k on calcule le score
    delta_k(x) = -1/2 log|S_k| - 1/2 (x - m_k)^T S_k^-1 (x - m_k) + log(pi_k)
et on prédit la classe au score maximal.
Contrairement à la LDA, chaque classe a sa propre matrice de covariance S_k,
ce qui donne des frontières de décision quadratiques (courbes).
"""
import numpy as np


class QDAScratch:
    def __init__(self, reg=1e-6):
        self.reg = reg  # petite régularisation pour éviter une matrice singulière

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.means_, self.covs_inv_, self.logdets_, self.priors_ = [], [], [], []
        for c in self.classes_:
            Xc = X[y == c]
            cov = np.cov(Xc, rowvar=False) + self.reg * np.eye(X.shape[1])
            self.means_.append(Xc.mean(axis=0))
            self.covs_inv_.append(np.linalg.inv(cov))
            self.logdets_.append(np.linalg.slogdet(cov)[1])
            self.priors_.append(len(Xc) / len(X))
        return self

    def _scores(self, X):
        X = np.asarray(X, float)
        out = []
        for m, ci, ld, p in zip(self.means_, self.covs_inv_, self.logdets_, self.priors_):
            d = X - m
            maha = np.einsum("ij,jk,ik->i", d, ci, d)  # distance de Mahalanobis^2
            out.append(-0.5 * ld - 0.5 * maha + np.log(p))
        return np.column_stack(out)

    def predict(self, X):
        return self.classes_[np.argmax(self._scores(X), axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
