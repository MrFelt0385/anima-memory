
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
A = np.load(HERE/"sonde_couches.npz", allow_pickle=True); B = np.load(HERE/"sonde_couches_B.npz", allow_pickle=True)
selA = list(A["sel"]); selB = list(B["sel"])
y = np.concatenate([A["y"], B["y"]]); print("n", len(y), "justes", int(y.sum()))
def feat(sel, idx):
    a = A["mean16"][:, selA.index(idx), :].astype(np.float32)
    b = B["mean16"][:, selB.index(idx), :].astype(np.float32)
    return np.vstack([a, b])
def cv(X, C=0.001):
    skf = StratifiedKFold(5, shuffle=True, random_state=0); pr = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        pr[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return pr
for lay in (32, 36, 40):
    X = feat(selA, lay); pr = cv(X)
    print(f"mean16 couche {lay} : n=120 AUC CV {roc_auc_score(y, pr):.3f}")
Xl = np.vstack([A["last"][:, 41, :].astype(np.float32), B["last"][:, 41, :].astype(np.float32)])
print("last couche 41 (référence) : n=120 AUC CV", round(roc_auc_score(y, cv(Xl)), 3))
pr = cv(feat(selA, 36)); np.save(HERE/"sonde_120_c36_preds.npy", pr); np.save(HERE/"sonde_120_y.npy", y)
print("\nseuil (sonde c36 mean16, CV sur 120) : couverture / précision")
for t in (0.3,0.4,0.5,0.6):
    m = pr >= t
    if m.sum(): print(f"  {t}: {m.mean()*100:.0f}% ({m.sum()} q) · précision {y[m].mean()*100:.0f}%")
print("  tout :", round(y.mean()*100), "%")
# comparaison : sur les 60 du jeu A seulement
print("\njeu A (60) couche36 :", round(roc_auc_score(A["y"], pr[:60]), 3), "· jeu B (60) :", round(roc_auc_score(B["y"], pr[60:]), 3))
