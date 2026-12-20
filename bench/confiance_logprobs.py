#!/usr/bin/env python3
"""Métacognition par la « fluence » du modèle : les log-probabilités des jetons de sa propre réponse.
Sur les 60 questions K12 déjà jugées (lme_budget_resultats.json) : on rejoue le MÊME prompt K12
(température 0, donc même réponse attendue) avec logprobs=True, top_logprobs=5.
Signaux : confiance moyenne, confiance min, entropie moyenne des top-5, et logprob du 1er jeton.
Question : un de ces signaux prédit-il l'erreur (AUC) ? et sépare-t-il réponses données / abstentions ?"""
import json, math, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V

rows = json.loads((HERE / "lme_budget_resultats.json").read_text())
ABST = __import__("re").compile(r"no information|not mention|no mention|cannot (find|determine)|don't know|do not know|unknown|wasn't mentioned|not specified|not provided", __import__("re").I)

def ask(ctx, q):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 220, "reasoning": {"enabled": False},
               "logprobs": True, "top_logprobs": 5,
               "messages": [{"role": "system", "content": V.SYS_NEW},
                            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQuestion: {q}"}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120, context=V.CTX))
            return r["choices"][0]
        except Exception as e:
            if a == 2: return {"message": {"content": "ERR " + type(e).__name__}, "logprobs": None}

def squeeze(ch):
    msg = ch["message"].get("content") or ""
    lp = ch.get("logprobs") or {}
    toks = lp.get("content") or []
    lps = [t["logprob"] for t in toks if t.get("logprob") is not None]
    ents = []
    for t in toks:
        tl = t.get("top_logprobs") or []
        ps = [math.exp(x["logprob"]) for x in tl if x.get("logprob") is not None]
        s = sum(ps)
        if s > 0:
            ps = [p / s for p in ps]
            ents.append(-sum(p * math.log(p + 1e-12) for p in ps))
    return {"content": msg, "n_tok": len(lps),
            "lp_mean": sum(lps) / len(lps) if lps else None,
            "lp_min": min(lps) if lps else None,
            "lp_first": lps[0] if lps else None,
            "ent_mean": sum(ents) / len(ents) if ents else None,
            "ent_max": max(ents) if ents else None}

def run(r):
    ch = ask(r["k12"], r["q"])
    r.update(squeeze(ch))
    r["abst"] = bool(ABST.search(r.get("content") or ""))
    return r

with ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(run, rows))
print("logprobs obtenus :", sum(1 for r in rows if r["lp_mean"] is not None), "/", len(rows), flush=True)

def auc(pos, neg):
    if not pos or not neg: return None
    return sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / (len(pos) * len(neg))
def mwp(a, b):
    import math as m
    u = sum((1.0 if x > y else 0.5 if x == y else 0.0) for x in a for y in b); n1, n2 = len(a), len(b)
    mu = n1 * n2 / 2; sd = m.sqrt(n1 * n2 * (n1 + n2 + 1) / 12); z = (u - mu) / sd
    return 2 * (1 - 0.5 * (1 + m.erf(abs(z) / m.sqrt(2))))

print("\n=== Un signal de fluence prédit-il la justesse K12 (juge) ? (n=60) ===")
for k in ("lp_mean", "lp_min", "lp_first", "ent_mean", "ent_max"):
    cor = [r[k] for r in rows if r["j_k12"] == 1 and r[k] is not None]
    err = [r[k] for r in rows if r["j_k12"] == 0 and r[k] is not None]
    if k.startswith("ent"):
        cor, err = cor, err  # sens de l'AUC : plus l'entropie est HAUTE, plus c'est incertain
    print(f"  {k:9s} AUC {auc(cor, err):.3f} · p(MW) {mwp(cor, err):.3f} · moy juste {sum(cor)/len(cor):+.2f} / faux {sum(err)/len(err):+.2f}")

ans = [r for r in rows if not r["abst"]]
print(f"\n=== Parmi les réponses données (n={len(ans)}, {sum(r['j_k12'] for r in ans)} justes) ===")
for k in ("lp_mean", "lp_min", "ent_mean"):
    cor = [r[k] for r in ans if r["j_k12"] == 1 and r[k] is not None]
    err = [r[k] for r in ans if r["j_k12"] == 0 and r[k] is not None]
    print(f"  {k:9s} AUC {auc(cor, err):.3f} · p(MW) {mwp(cor, err):.3f}")
ab = [r for r in rows if r["abst"]]; no = [r for r in rows if not r["abst"]]
print(f"\n=== Abstentions (n={len(ab)}) vs réponses (n={len(no)}) : signaux ===")
for k in ("lp_mean", "lp_min", "ent_mean"):
    a = [r[k] for r in ab if r[k] is not None]; b = [r[k] for r in no if r[k] is not None]
    print(f"  {k:9s}-AUC abst>réponse {auc(a, b):.3f} · p {mwp(a, b):.3f} · moy abst {sum(a)/len(a):+.2f} / rép {sum(b)/len(b):+.2f}")
# corrélations avec le jugé
(HERE / "logprobs_k12_resultats.json").write_text(json.dumps(rows, ensure_ascii=False))
print("\n→ logprobs_k12_resultats.json")
