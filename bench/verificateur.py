#!/usr/bin/env python3
"""La « boucle de contrôle » de la métacognition : un VERIFICATEUR séparé (Nelson & Narens : le méta-niveau
juge la sortie du niveau-objet). Sur les 60 réponses K12 déjà jugées :
  — le vérificateur (SUPPORTED/UNSUPPORTED) prédit-il l'erreur ?
  — si on ne répond que quand SUPPORTED, quelle justesse et quelle couverture ?"""
import json, math, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V

rows = json.loads((HERE / "lme_budget_resultats.json").read_text())
SYSV = ("You are a strict verifier for a memory assistant. You receive a CONTEXT (dated lines) and an ANSWER "
        "given to a question. Check whether the ANSWER is explicitly supported by the CONTEXT: a line must state "
        "the fact. If the answer says 'No information.' it is SUPPORTED. Reply with exactly one word: SUPPORTED or UNSUPPORTED.")

def askv(r):
    u = f"CONTEXT:\n{r['k12']}\n\nQuestion: {r['q']}\n\nANSWER: {r['a_k12']}\n\nOne word:"
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 6, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": SYSV}, {"role": "user", "content": u}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            j = json.load(urllib.request.urlopen(req, timeout=120, context=V.CTX))
            out = (j["choices"][0]["message"].get("content") or "").strip()
            r["verdict"] = out
            r["sup"] = 1 if "supported" in out.lower() and "unsupported" not in out.lower() else 0
            return r
        except Exception as e:
            if a == 2: r["verdict"] = "ERR"; r["sup"] = 0; return r

with ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(askv, rows))

def auc(pos, neg):
    if not pos or not neg: return float("nan")
    return sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / (len(pos) * len(neg))
sup = [r for r in rows if r["sup"]]; uns = [r for r in rows if not r["sup"]]
print(f"vérificateur : SUPPORTED {len(sup)} · UNSUPPORTED {len(uns)}")
print(f"  parmi SUPPORTED  : justes {sum(r['j_k12'] for r in sup)}/{len(sup)} = {sum(r['j_k12'] for r in sup)/max(1,len(sup)):.1%}")
print(f"  parmi UNSUPPORTED: justes {sum(r['j_k12'] for r in uns)}/{len(uns)} = {sum(r['j_k12'] for r in uns)/max(1,len(uns)):.1%}")
print(f"  global sans filtre: {sum(r['j_k12'] for r in rows)}/60 = {sum(r['j_k12'] for r in rows)/60:.1%}")
# combien d'abstentions "No information" sont SUPPORTED
ab = [r for r in rows if re.search(r"no information|not mention|no mention|unknown", (r["a_k12"] or "").lower())]
print(f"  abstentions ({len(ab)}) marquées SUPPORTED : {sum(r['sup'] for r in ab)}")
# erreurs attrapées
ko = [r for r in rows if r["j_k12"] == 0]
print(f"  échecs (32) marqués UNSUPPORTED : {sum(1 for r in ko if not r['sup'])} · faux positifs (justes UNSUPPORTED): {sum(1 for r in rows if r['j_k12']==1 and not r['sup'])}")
# AUC en score binaire = simple: précision/rappel
tp = sum(1 for r in ko if not r["sup"]); fn = sum(1 for r in ko if r["sup"])
print(f"  rappel des échecs {tp}/{tp+fn} = {tp/(tp+fn):.2f}")
print("verdicts bruts :", {k: sum(1 for r in rows if r.get('verdict','')[:20].lower().startswith(k.lower())) for k in ('SUPPORTED','UNSUPPORTED','ERR')})
(HERE / "verificateur_resultats.json").write_text(json.dumps(rows, ensure_ascii=False))
print("→ verificateur_resultats.json")
