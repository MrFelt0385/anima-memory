#!/usr/bin/env python3
"""Sonde poussée : n = 120 (deux jeux de 60 questions LME oracle distincts, même protocole « sans consigne d'abstention »).
  - CV 5 plis sur les 120 ;
  - validation croisée entre jeux : entraînée sur A → testée sur B, et l'inverse ;
  - seuil de décision : n'accepter que les questions les plus sûres, quelle justesse ?"""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
def load(prefix):
    z = np.load(HERE / f"{prefix}_hs.npz", allow_pickle=True)
    rows = [r for r in json.loads((HERE / f"{prefix}_reponses_jugees.json").read_text()) if r["q"] in z.files]
    X = np.stack([z[r["q"]].astype(np.float32) for r in rows]); y = np.array([r["j"] for r in rows])
    return X, y, rows
X2, y2, r2 = load("sonde2"); X3, y3, r3 = load("sonde3")
print(f"jeu A (sonde2) : n={len(y2)} justes={y2.sum()} ({y2.mean():.1%})")
print(f"jeu B (sonde3) : n={len(y3)} justes={y3.sum()} ({y3.mean():.1%})")
X = np.vstack([X2, X3]); y = np.concatenate([y2, y3]); n = len(y)
print(f"total n={n} justes={y.sum()} ({y.mean():.1%})")

def cv_auc(X, y, C=0.001):
    skf = StratifiedKFold(5, shuffle=True, random_state=0); pr = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        pr[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return pr
for C in (0.0003, 0.001, 0.003, 0.01):
    pr = cv_auc(X, y, C)
    print(f"  CV 5 plis n=120, C={C:<6} : AUC {roc_auc_score(y, pr):.3f}")

def transfer(A, ya, B, yb, C=0.001):
    sc = StandardScaler().fit(A); clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(A), ya)
    p = clf.predict_proba(sc.transform(B))[:, 1]
    return roc_auc_score(yb, p), p
a_ab, p_ab = transfer(X2, y2, X3, y3); a_ba, p_ba = transfer(X3, y3, X2, y2)
print(f"  transfert A→B : AUC {a_ab:.3f} · B→A : AUC {a_ba:.3f}")

pr = cv_auc(X, y, 0.001)
print("couverture/précision (CV 5 plis, seuil sur le score de sonde) :")
for frac in (0.25, 0.33, 0.5, 0.75, 1.0):
    k = max(3, int(round(n * frac))); idx = np.argsort(-pr)[:k]
    print(f"  top {int(frac*100):2d}% ({k:3d} q) : justesse {y[idx].mean():.3f}")
np.save(HERE / "sonde_combine_preds.npy", pr)
print("→ sonde_combine_preds.npy")
