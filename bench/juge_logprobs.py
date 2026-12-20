#!/usr/bin/env python3
import json, math, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, juge_prompt as JP

rows = json.loads((HERE / "logprobs_k12_resultats.json").read_text())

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
    o = askj(JP.prompt_for(r["type"], r["q"], r["gold"], r.get("content") or ""))
    r["j_ch"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
    return r

with ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(jg, rows))
ok = [r for r in rows if r["lp_mean"] is not None]
print("justesse nouvelles réponses (60) :", sum(r["j_ch"] for r in rows), "/60 · avec logprobs:", sum(r["j_ch"] for r in ok), "/", len(ok))

def auc(pos, neg):
    return sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / (len(pos) * len(neg))
def mwp(a, b):
    u = sum((1.0 if x > y else 0.5 if x == y else 0.0) for x in a for y in b); n1, n2 = len(a), len(b)
    mu = n1 * n2 / 2; sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12); z = (u - mu) / sd
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))

print("\n=== Logprobs vs jugement de LA MÊME réponse (n=%d avec logprobs) ===" % len(ok))
for k in ("lp_mean", "lp_min", "lp_first", "ent_mean", "ent_max"):
    cor = [r[k] for r in ok if r["j_ch"] == 1]; err = [r[k] for r in ok if r["j_ch"] == 0]
    print(f"  {k:9s} AUC {auc(cor, err):.3f} · p {mwp(cor, err):.3f} · moy juste {sum(cor)/len(cor):+.2f} / faux {sum(err)/len(err):+.2f}  (nJ={len(cor)}, nF={len(err)})")
ans = [r for r in ok if not r["abst"]]
print(f"\n=== Parmi les réponses données avec logprobs (n={len(ans)}, {sum(r['j_ch'] for r in ans)} justes) ===")
for k in ("lp_mean", "lp_min", "ent_mean"):
    cor = [r[k] for r in ans if r["j_ch"] == 1]; err = [r[k] for r in ans if r["j_ch"] == 0]
    if cor and err: print(f"  {k:9s} AUC {auc(cor, err):.3f} · p {mwp(cor, err):.3f}")
# accord ancien/nouveau jugement
agree = sum(1 for r in rows if r["j_ch"] == r["j_k12"])
print("\njugement identique ancien↔nouveau :", agree, "/60")
(HERE / "logprobs_k12_resultats.json").write_text(json.dumps(rows, ensure_ascii=False))
