#!/usr/bin/env python3
"""Sonde — analyse par couche (jeu A, 60 q) : AUC en CV 5 plis pour chaque couche (dernier jeton),
et pour la moyenne des 16 derniers jetons (couches 0,4,…,40)."""
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
z = np.load(HERE / "sonde_couches.npz", allow_pickle=True)
last = z["last"].astype(np.float32); mean16 = z["mean16"].astype(np.float32); sel = z["sel"]; y = z["y"]
print("n", len(y), "justes", int(y.sum()), "· last", last.shape, "· mean16", mean16.shape)

def cv_auc(Xf, C=0.001, seed=0):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed); pr = np.zeros(len(y))
    for tr, te in skf.split(Xf, y):
        sc = StandardScaler().fit(Xf[tr]); clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(Xf[tr]), y[tr])
        pr[te] = clf.predict_proba(sc.transform(Xf[te]))[:, 1]
    return roc_auc_score(y, pr)

rows = []
for L in range(last.shape[1]):
    rows.append((cv_auc(last[:, L, :]), "last", L))
for i, L0 in enumerate(sel):
    rows.append((cv_auc(mean16[:, i, :]), "mean16", int(L0)))
rows.sort(reverse=True)
print("\n== Top 12 couches (AUC CV) ==")
for a, k, L in rows[:12]: print(f"  {k:6s} couche {L:2d} : AUC {a:.3f}")
print("\n== Dernière couche (baseline de la sonde précédente) ==")
for a, k, L in rows:
    if L in (41, 40, 39, 38, 37) and k == "last": print(f"  {k:6s} couche {L:2d} : AUC {a:.3f}")
print("\n== AUC par couche (last), de 0 à 41 ==")
print("  " + " ".join(f"{cv_auc(last[:, L, :]):.2f}" for L in range(last.shape[1])))
