#!/usr/bin/env python3
"""Point de veille — la latence comme indicateur de complexe (Jung 1906) :
sur les 60 questions LME oracle (contexte BM25, deepseek en streaming) on mesure le temps jusqu'au
premier jeton (TTFT) et la durée totale, puis l'AUC contre la justesse (j_bm25)."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V

def run(t):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 220, "reasoning": {"enabled": False}, "stream": True,
               "messages": [{"role": "system", "content": V.SYS_NEW},
                            {"role": "user", "content": f"CONTEXT:\n{t['bm25']}\n\nQuestion: {t['q']}"}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY, "Accept": "text/event-stream"})
    t0 = time.time(); ttft = None; out = ""
    for a in (1, 2):
        try:
            r = urllib.request.urlopen(req, timeout=120, context=V.CTX)
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"): continue
                data = line[5:].strip()
                if data == "[DONE]": break
                try: j = json.loads(data)
                except Exception: continue
                d = j.get("choices", [{}])[0].get("delta", {})
                txt = d.get("content") or ""
                if txt:
                    if ttft is None: ttft = time.time() - t0
                    out += txt
            break
        except Exception:
            if a == 2: return t
    t["ttft"] = ttft if ttft is not None else -1
    t["dur"] = time.time() - t0
    t["nchar"] = len(out)
    return t

rows = json.loads((HERE / "lme_recup_v2_resultats.json").read_text())
with ThreadPoolExecutor(max_workers=6) as ex: rows = list(ex.map(run, rows))
ok = [r for r in rows if r.get("ttft", -1) > 0]
print("écrites:", len(ok), "/60 · TTFT médian %.2fs · durée médiane %.2fs" % (
    sorted(r["ttft"] for r in ok)[len(ok)//2], sorted(r["dur"] for r in ok)[len(ok)//2]))

def auc(pos, neg):
    if not pos or not neg: return float("nan")
    return sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / (len(pos)*len(neg))
import math
def mwp(a, b):
    u = sum((1.0 if x > y else 0.5 if x == y else 0.0) for x in a for y in b); n1, n2 = len(a), len(b)
    mu = n1*n2/2; sd = math.sqrt(n1*n2*(n1+n2+1)/12); z = (u-mu)/sd
    return 2*(1-0.5*(1+math.erf(abs(z)/math.sqrt(2))))
c = [r for r in ok if r["j_bm25"] == 1]; e = [r for r in ok if r["j_bm25"] == 0]
print("justes %d · faux %d" % (len(c), len(e)))
for k in ("ttft", "dur"):
    print(f"AUC {k} (latence) : {auc([r[k] for r in c], [r[k] for r in e]):.3f} · p(MW) {mwp([r[k] for r in c], [r[k] for r in e]):.3f}")
print("moy TTFT juste %.2fs · faux %.2fs" % (sum(r["ttft"] for r in c)/len(c), sum(r["ttft"] for r in e)/len(e)))
json.dump(rows, open(HERE / "lme_latence_resultats.json", "w"), ensure_ascii=False)
