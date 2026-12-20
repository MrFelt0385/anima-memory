
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
HERE=Path("/Users/you/Projects/memoire-anima/bench-publics")
z=np.load(HERE/"sonde2_hs.npz", allow_pickle=True)
rows=[r for r in json.loads((HERE/"sonde2_reponses_jugees.json").read_text()) if r["q"] in z.files]
X=np.stack([z[r["q"]].astype(np.float32) for r in rows]); y=np.array([r["j"] for r in rows])
skf=StratifiedKFold(5, shuffle=True, random_state=0); pr=np.zeros(len(y))
for tr,te in skf.split(X,y):
    sc=StandardScaler().fit(X[tr]); clf=LogisticRegression(C=0.001,max_iter=1000).fit(sc.transform(X[tr]),y[tr])
    pr[te]=clf.predict_proba(sc.transform(X[te]))[:,1]
print("justesse globale", round(y.mean(),3))
for frac in (0.25,0.33,0.5,0.67,0.8,1.0):
    k=max(3,int(round(len(y)*frac))); idx=np.argsort(-pr)[:k]
    print(f"  top {int(frac*100):2d}% ({k} q) : justesse {y[idx].mean():.3f}")
