#!/usr/bin/env python3
"""Rétro-ingénierie du RAG Brut sur LoCoMo : on isole les 3 facteurs qui le séparent d'ANIMA-V3
(abstention, dates, taille du contexte). Bras (SYS_B, sans abstention) :
  T12 = lignes datées BM25 top-12 · T6 = lignes datées top-6 (les 6 premières de T12) · N12 = top-12 sans dates."""
import json, sys, re, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V

D = json.loads((HERE / "locomo_v3_resultats.json").read_text())["details"]
SYS_B = "You answer from the CONTEXT in one short sentence."

def ask(ctx, question, system=SYS_B):
    user = f"CONTEXT:\n{ctx}\n\nQuestion: {question}"
    payload = {"model": V.MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "temperature": 0, "max_tokens": 70, "reasoning": {"enabled": False}}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return "ERR"

def strip_dates(ctx):
    return "\n".join(re.sub(r"^\d{4}-\d{2}-\d{2} — ", "", l) for l in ctx.splitlines())

def run(t):
    qa = t["qa"]; lines = qa.splitlines()
    t["t12"] = ask(qa, t["q"]); t["t6"] = ask("\n".join(lines[:6]), t["q"]); t["n12"] = ask(strip_dates(qa), t["q"])
    return t

out = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, r in enumerate(ex.map(run, D), 1):
        out.append(r)
        if i % 25 == 0: print(f"… {i}/{len(D)}", flush=True)

# F1 recalculé avec le même tokenizer que v3
import unicodedata
from collections import Counter
STOP = set("a an the and or but if of to in on at for with from by is are was were be been being am do does did have has had will would can could should may might this that these those it its he she they them his her their you your i me my we our as so not no up out about into over after before what when where who whom which how why".split())
def tok(s):
    s = unicodedata.normalize("NFD", (s or "").lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP and len(w) > 1]
def f1(pred, gold):
    p, g = tok(pred), tok(gold)
    if not p or not g: return 0.0
    n = sum((Counter(p) & Counter(g)).values())
    if n == 0: return 0.0
    pr, rc = n / len(p), n / len(g); return 2 * pr * rc / (pr + rc)
from collections import defaultdict
per = defaultdict(lambda: defaultdict(list))
for t in out:
    for k in ("t12", "t6", "n12"):
        t["f" + k] = round(f1(t[k], t["gold"]), 3); per[t["cat"]][k].append(t["f" + k])
g = {k: round(sum(sum(per[c][k]) for c in per) / len(out), 3) for k in ("t12", "t6", "n12")}
v3g = round(sum(t["fa"] for t in out) / len(out), 3); ragg = round(sum(t["fb"] for t in out) / len(out), 3)
print("\n=== Rétro-ingénierie RAG brut — LoCoMo 147 q (deepseek, 3 facteurs isolés) ===")
for c in sorted(per): print(f"  cat {c} : T12 {sum(per[c]['t12'])/len(per[c]['t12']):.3f} · T6 {sum(per[c]['t6'])/len(per[c]['t6']):.3f} · N12 {sum(per[c]['n12'])/len(per[c]['n12']):.3f}")
print(f"  GLOBAL : T12(dates,12,SYS_B) {g['t12']} · T6(dates,6,SYS_B) {g['t6']} · N12(sans dates,12,SYS_B) {g['n12']}")
print(f"  rappel : ANIMA-V3 {v3g} (abstention) · RAG BRUT {ragg}")
(HERE / "locomo_ablation_resultats.json").write_text(json.dumps({"global": g, "anima_v3": v3g, "rag_brut": ragg, "details": out}, ensure_ascii=False))
