#!/usr/bin/env python3
"""Métacognition par la diversité sémantique (entropie sémantique de Farquhar et al.) :
on échantillonne 4 réponses à température 0,8 par question K12 (60 q), on regroupe par sens (F1 ≥ 0,5),
et on regarde (a) l'accord des échantillons prédit-il la justesse de la réponse temp-0 déjà jugée ?
(b) le vote majoritaire fait-il mieux que la réponse temp-0 ?"""
import json, math, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, pilote_lme as M, juge_prompt as JP

rows = json.loads((HERE / "lme_budget_resultats.json").read_text())
N = 4

def ask(ctx, q, temp):
    payload = {"model": V.MODEL, "temperature": temp, "max_tokens": 220, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": V.SYS_NEW},
                            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQuestion: {q}"}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            if a == 2: return "ERR " + type(e).__name__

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

def clusters(answers):
    """regroupement par sens : F1(pair) >= 0,5 (les dépendances)."""
    n = len(answers); parent = list(range(n))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if M.f1(answers[i], answers[j]) >= 0.5:
                parent[find(i)] = find(j)
    gps = {}
    for i in range(n): gps.setdefault(find(i), []).append(i)
    gps = sorted(gps.values(), key=len, reverse=True)
    return gps

def run(r):
    outs = [ask(r["k12"], r["q"], 0.8) for _ in range(N)]
    r["samples"] = outs
    gps = clusters(outs)
    r["n_clusters"] = len(gps)
    r["agree"] = len(gps[0]) / N                    # part du groupe sémantique majoritaire
    r["maj"] = outs[gps[0][0]]                      # représentant majoritaire
    return r

with ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(run, rows))
print("échantillonnage fait", flush=True)

def jg(r):
    o = askj(JP.prompt_for(r["type"], r["q"], r["gold"], r["maj"]))
    r["j_maj"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
    return r
with ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(jg, rows))

def auc(pos, neg):
    if not pos or not neg: return float("nan")
    return sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / (len(pos) * len(neg))
def mwp(a, b):
    u = sum((1.0 if x > y else 0.5 if x == y else 0.0) for x in a for y in b); n1, n2 = len(a), len(b)
    mu = n1 * n2 / 2; sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12); z = (u - mu) / sd
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))

cor = [r["agree"] for r in rows if r["j_k12"] == 1]; err = [r["agree"] for r in rows if r["j_k12"] == 0]
print(f"\n=== Accord sémantique (4 échantillons T=0,8) vs justesse de la réponse temp-0 ===")
print(f"  AUC {auc(cor, err):.3f} · p {mwp(cor, err):.3f} · accord moy juste {sum(cor)/len(cor):.2f} / faux {sum(err)/len(err):.2f}")
ans = [r for r in rows if not re.search(r"no information|not mention|no mention|unknown", (r["a_k12"] or "").lower())]
cor = [r["agree"] for r in ans if r["j_k12"] == 1]; err = [r["agree"] for r in ans if r["j_k12"] == 0]
print(f"  parmi les réponses données (n={len(ans)}, {sum(r['j_k12'] for r in ans)} justes) : AUC {auc(cor, err):.3f} · p {mwp(cor, err):.3f}")
print(f"\nvote majoritaire : {sum(r['j_maj'] for r in rows)}/60 ({sum(r['j_maj'] for r in rows)/60:.1%}) vs réponse temp-0 {sum(r['j_k12'] for r in rows)}/60")
print("clusters moyens:", round(sum(r["n_clusters"] for r in rows) / 60, 2), "· accord moyen:", round(sum(r["agree"] for r in rows) / 60, 2))
(HERE / "semantic_entropy_resultats.json").write_text(json.dumps(rows, ensure_ascii=False))
print("→ semantic_entropy_resultats.json")
