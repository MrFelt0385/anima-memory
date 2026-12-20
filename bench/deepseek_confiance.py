#!/usr/bin/env python3
"""Test sur le modèle qu'on utilise (deepseek-v4.1-flash-1214 via l'API Nous), côté API donc sans états cachés :
confiance verbalisée — le lecteur note lui-même sa réponse de 0 à 100 (post-hoc).
Question : cette confidence prédit-elle l'erreur (AUC) ?"""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V

rows = json.loads((HERE / "lme_budget_resultats.json").read_text())

def askconf(r):
    u = (f"CONTEXT:\n{r['k12']}\n\nQuestion: {r['q']}\n\nProposed answer: {r['a_k12']}\n\n"
         "Rate how likely this proposed answer is correct given the context. Reply with a single integer 0-100.")
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 5, "reasoning": {"enabled": False},
               "messages": [{"role": "user", "content": u}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            j = json.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
            out = (j["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\d{1,3}", out)
            r["conf"] = min(100, int(m.group(0))) if m else None
            return r
        except Exception:
            if a == 2: r["conf"] = None; return r

with ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(askconf, rows))

def auc(pos, neg):
    if not pos or not neg: return float("nan")
    return sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / (len(pos) * len(neg))
def mwp(a, b):
    import math
    u = sum((1.0 if x > y else 0.5 if x == y else 0.0) for x in a for y in b); n1, n2 = len(a), len(b)
    mu = n1 * n2 / 2; sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12); z = (u - mu) / sd
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))

ok = [r for r in rows if r.get("conf") is not None]
cor = [r["conf"] for r in ok if r["j_k12"] == 1]; err = [r["conf"] for r in ok if r["j_k12"] == 0]
print(f"confidence obtenue : {len(ok)}/60 · moy juste {sum(cor)/max(1,len(cor)):.1f} · faux {sum(err)/max(1,len(err)):.1f}")
print(f"  AUC confiance (deepseek verbalisée) : {auc(cor, err):.3f} · p(MW) {mwp(cor, err):.3f}")
ab = [r for r in ok if re.search(r"no information", (r["a_k12"] or "").lower())]
no = [r for r in ok if not re.search(r"no information", (r["a_k12"] or "").lower())]
print("  AUC abstention vs réponse :", round(auc([r["conf"] for r in ab], [r["conf"] for r in no]), 3), f"(abst n={len(ab)} conf moy {sum(r['conf'] for r in ab)/max(1,len(ab)):.1f} · rép n={len(no)} {sum(r['conf'] for r in no)/max(1,len(no)):.1f})")
# parmi les réponses données
c2 = [r["conf"] for r in no if r["j_k12"] == 1]; e2 = [r["conf"] for r in no if r["j_k12"] == 0]
print(f"  parmi les réponses données (n={len(no)}) : AUC {auc(c2, e2):.3f} · p {mwp(c2, e2):.3f}")
(HERE / "lme_deepseek_confiance.json").write_text(json.dumps(rows, ensure_ascii=False))
print("→ lme_deepseek_confiance.json")
