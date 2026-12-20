
import json, re
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
p=Path("/Users/you/Projects/memoire-anima/bench-publics")
rows=json.loads((p/"sonde_reponses_jugees.json").read_text())
z=np.load(p/"sonde_hs.npz", allow_pickle=True)
rows=[r for r in rows if r["q"] in z.files]
ab=[r for r in rows if re.search(r"no information", r["answer"].lower())]
print("MiniCPM: 60 · abstentions =", len(ab), "· justes =", sum(r["j"] for r in rows))
ans=[r for r in rows if not re.search(r"no information", r["answer"].lower())]
print("non-abst:", len(ans), "justes", sum(r["j"] for r in ans))
X=np.stack([z[r["q"]].astype(np.float32) for r in rows])
y_ab=np.array([1 if re.search(r"no information", r["answer"].lower()) else 0 for r in rows])
y=np.array([r["j"] for r in rows])
def cv_auc(X,y,C=0.01):
    skf=StratifiedKFold(5,shuffle=True,random_state=0); pr=np.zeros(len(y))
    for tr,te in skf.split(X,y):
        sc=StandardScaler().fit(X[tr]); clf=LogisticRegression(C=C,max_iter=1000).fit(sc.transform(X[tr]),y[tr])
        pr[te]=clf.predict_proba(sc.transform(X[te]))[:,1]
    return roc_auc_score(y,pr)
print("AUC sonde ABSTENTION :", round(cv_auc(X,y_ab),3))
print("AUC sonde SUCCÈS :", round(cv_auc(X,y),3))
print("longueur médiane réponse: abst", np.median([len(r['answer']) for r in ab]), "non-abst", np.median([len(r['answer']) for r in ans]))
print("AUC longueur pour succès:", round(roc_auc_score(y, np.array([len(r['answer']) for r in rows])),3))
Xa=np.stack([z[r["q"]].astype(np.float32) for r in ans]); ya=np.array([r["j"] for r in ans])
print("non-abst n=",len(ya),"positifs=",int(ya.sum()), "→ AUC CV:", round(cv_auc(Xa,ya),3) if ya.sum()>=3 and (len(ya)-ya.sum())>=3 else "trop peu")
