#!/usr/bin/env python3
"""Sonde linéaire sur les états cachés (backbone MiniCPM5-2B, dernier jeton de prompt, 2048 dims) :
l'issue (juste/faux au juge officiel) est-elle linéairement décodable ?
CV 5 plis (repeated), régression logistique L2 sur les états standardisés, + PCA."""
import json, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
z = np.load(HERE / "sonde_hs.npz", allow_pickle=True)
rows = json.loads((HERE / "sonde_reponses_jugees.json").read_text())
rows = [r for r in rows if r["q"] in z.files]
X = np.stack([z[r["q"]].astype(np.float32) for r in rows])
y = np.array([r["j"] for r in rows])
print("n =", len(rows), "· justes =", int(y.sum()), f"({y.mean():.1%})", "· dims =", X.shape[1])

def cv_auc(Xd, seed=0):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = []
    for C in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=C, max_iter=2000)

        def run_once():
            preds = np.zeros(len(y))
            for tr, te in skf.split(Xd, y):
                sc = StandardScaler().fit(Xd[tr])
                clf.fit(sc.transform(Xd[tr]), y[tr])
                preds[te] = clf.predict_proba(sc.transform(Xd[te]))[:, 1]
            return preds
        preds = np.zeros(len(y))
        for tr, te in skf.split(Xd, y):
            sc = StandardScaler().fit(Xd[tr])
            clf.fit(sc.transform(Xd[tr]), y[tr])
            preds[te] = clf.predict_proba(sc.transform(Xd[te]))[:, 1]
        out.append((C, roc_auc_score(y, preds)))
    return out

print("\n=== Sonde linéaire (LR L2, CV 5 plis) — AUC ===")
for C, a in cv_auc(X):
    print(f"  C={C:<7} AUC {a:.3f}")

# PCA puis LR
for npc in (5, 10, 20, 30, 50):
    Xp = PCA(n_components=npc).fit_transform(X)
    aucs = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    preds = np.zeros(len(y))
    for tr, te in skf.split(Xp, y):
        clf = LogisticRegression(C=0.1, max_iter=500).fit(Xp[tr], y[tr])
        preds[te] = clf.predict_proba(Xp[te])[:, 1]
    print(f"  PCA {npc:2d} comp. puis LR → AUC {roc_auc_score(y, preds):.3f}")

# témoins : la longueur de la réponse prédit-elle ?
L = np.array([len(r["answer"]) for r in rows], dtype=float)
from sklearn.metrics import roc_auc_score as r_a
print("  témoin longueur de réponse : AUC", round(r_a(y, -L), 3))
print("  témoin hasard (attendu) : 0.50")
