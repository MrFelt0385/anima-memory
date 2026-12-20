
import json, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
z = np.load(HERE / "sonde_couches.npz", allow_pickle=True)
last = z["last"].astype(np.float32); mean16 = z["mean16"].astype(np.float32); sel = list(z["sel"]); y = z["y"]; qs = list(z["qs"])
print("sel", sel, "y", int(y.sum()))
X = mean16[:, sel.index(36), :]
skf = StratifiedKFold(5, shuffle=True, random_state=0); pr = np.zeros(len(y))
for tr, te in skf.split(X, y):
    sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=0.001, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
    pr[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
print("AUC couche36 mean16 CV:", round(roc_auc_score(y, pr), 3))
# réponses bm25 et tout pour ces 60 questions
bm = {r["q"]: r for r in json.loads((HERE/"lme_recup_v2_resultats.json").read_text())}
tt = {r["q"]: r for r in json.loads((HERE/"lme_tout_resultats.json").read_text())}
j_bm = np.array([bm[q]["j_bm25"] for q in qs]); j_tt = np.array([tt[q]["j"] for q in qs])
print("bm25", int(j_bm.sum()), "tout", int(j_tt.sum()))
for t in (0.2,0.3,0.4,0.5,0.6,0.7):
    use_tt = pr < t
    acc = np.where(use_tt, j_tt, j_bm).mean()
    print(f"seuil {t}: relance→TOUT sur {use_tt.sum():2d} q · justesse {acc*60:.1f}/60 = {acc:.3f}")
# règle : si sonde sûre -> bm25 ; sinon -> tout ; si tout est faux tant pis (pas d'abstention comptée)
np.save(HERE/"sonde_A_c36_preds.npy", pr)
