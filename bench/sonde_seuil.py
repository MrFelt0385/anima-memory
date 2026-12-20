
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_curve
HERE=Path("/Users/you/Projects/memoire-anima/bench-publics")
r2=json.loads((HERE/"sonde2_reponses_jugees.json").read_text()); r3=json.loads((HERE/"sonde3_reponses_jugees.json").read_text())
y=np.array([r["j"] for r in r2]+[r["j"] for r in r3])
pr=np.load(HERE/"sonde_combine_preds.npy")
print("n",len(y),"justes",y.sum(),"· pr",pr.shape)
for thr in (0.3,0.4,0.5,0.6,0.7,0.8,0.9):
    m=pr>=thr
    if m.sum()>0: print(f"seuil {thr}: couverture {m.mean():.0%} ({m.sum()} q) · précision {y[m].mean():.0%}")
# seuil pour cibler 60 %, 70 %
prec, rec, th = precision_recall_curve(y, pr)
for target in (0.6,0.7):
    ok=prec>=target
    # le plus grand seuil tel que precision >= target sur l'échantillon
    idx=np.where(ok[:-1])[0]
    if len(idx): 
        i=idx[np.argmax(th[idx])] if False else idx[-1]
        print("cible",target,": seuil",round(float(th[i]),3),"→ couverture",round(float(rec[i]),2),"précision",round(float(prec[i]),2))
