#!/usr/bin/env python3
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, juge_prompt as JP

rows = [json.loads(l) for l in (HERE / "sonde2_reponses.jsonl").read_text().splitlines()]

def askj(p):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 5, "reasoning": {"enabled": False},
               "messages": [{"role": "user", "content": p}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return ""

def jg(r):
    o = askj(JP.prompt_for(r["type"], r["q"], r["gold"], r["answer"]))
    r["j"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
    return r

with ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(jg, rows))
(HERE / "sonde2_reponses_jugees.json").write_text(json.dumps(rows, ensure_ascii=False))

REF = re.compile(r"no information|not enough information|don't have enough|cannot determine|can't determine|unable to|i don't know|do not know", re.I)
ref = [r for r in rows if REF.search(r["answer"])]
print("MiniCPM SANS CONSIGNE D'ABSTENTION :", sum(r["j"] for r in rows), "/", len(rows), "· refus", len(ref))

z = np.load(HERE / "sonde2_hs.npz", allow_pickle=True)
rows = [r for r in rows if r["q"] in z.files]
X = np.stack([z[r["q"]].astype(np.float32) for r in rows])
y = np.array([r["j"] for r in rows])
def cv(C=0.01):
    skf = StratifiedKFold(5, shuffle=True, random_state=0); pr = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        pr[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return roc_auc_score(y, pr)
print("n =", len(y), "justes =", int(y.sum()))
for C in (0.001, 0.01, 0.1):
    print(f"  sonde LR C={C} : AUC succès = {cv(C):.3f}")
print("  témoin longueur réponse : AUC", round(roc_auc_score(y, np.array([len(r["answer"]) for r in rows])), 3))
# sonde entraînée sur la 1re passe (consigne d'abstention) puis testée sur celle-ci : transfert ?
z1 = np.load(HERE / "sonde_hs.npz", allow_pickle=True)
r1 = [r for r in json.loads((HERE / "sonde_reponses_jugees.json").read_text()) if r["q"] in z1.files]
X1 = np.stack([z1[r["q"]].astype(np.float32) for r in r1]); y1 = np.array([r["j"] for r in r1])
sc = StandardScaler().fit(X1); clf = LogisticRegression(C=0.01, max_iter=1000).fit(sc.transform(X1), y1)
pred = clf.predict_proba(sc.transform(X))[:, 1]
print("  transfert sonde (1re passe → 2e passe) : AUC", round(roc_auc_score(y, pred), 3))
