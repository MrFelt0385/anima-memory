#!/usr/bin/env python3
"""Le « second passage » de Jung, fait proprement : même question, même politique, mêmes lignes,
mais présentées dans l'ordre inverse (le seul changement = la surface).
Si la réponse change entre les deux passages, la trace est-elle moins fiable ?
Compare avec le jugement officiel déjà obtenu pour le 1er passage (lme_v3_juge.json)."""
import json, sys, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V
import pilote_lme as M
import juge_prompt as JP
import urllib.request, json as J

def ask(ctx, q):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 220, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": V.SYS_NEW},
                            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQuestion: {q}"}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=J.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = J.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            if a == 2: return "ERR " + type(e).__name__

def askj(p):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 5, "reasoning": {"enabled": False},
               "messages": [{"role": "user", "content": p}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=J.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = J.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return ""

juge = json.loads((HERE / "lme_v3_juge.json").read_text())
Jmap = {t["q"]: t for t in juge["details"]}
tasks = V.lme_tasks()
for t in tasks:
    t["ctxrev"] = "\n".join(reversed(t["qa"].split("\n")))

def run(t):
    t["rev"] = ask(t["ctxrev"], t["q"]) if t["ctxrev"] else "No information."
    return t
with ThreadPoolExecutor(max_workers=6) as ex:
    tasks = list(ex.map(run, tasks))
print("2e passage généré :", len(tasks))

def jg(t):
    jt = Jmap[t["q"]]
    t["jnew"] = jt["jnew"]; t["new"] = jt["new"]
    o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["rev"]))
    t["jrev"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
    return t
with ThreadPoolExecutor(max_workers=6) as ex:
    tasks = list(ex.map(jg, tasks))

def abst(s): return M.RE_ABS.search((s or "").lower()) is not None
def agree(a, b):
    if abst(a) and abst(b): return True
    if abst(a) != abst(b): return False
    return M.f1(a, b) >= 0.5

for t in tasks: t["change"] = 0 if agree(t["new"], t["rev"]) else 1
n = len(tasks)
st = [t for t in tasks if t["change"] == 0]; ch = [t for t in tasks if t["change"] == 1]
print(f"\n=== Deuxième passage (ordre inversé), n={n} ===")
print(f"justesse 1er passage : global {sum(t['jnew'] for t in tasks)/n:.3f} · 2e passage {sum(t['jrev'] for t in tasks)/n:.3f}")
print(f"stables n={len(st)} : justesse 1er passage {sum(t['jnew'] for t in st)/len(st):.3f}")
print(f"CHANGÉS n={len(ch)} : justesse 1er passage {sum(t['jnew'] for t in ch)/len(ch):.3f}")
# Fisher exact (2x2 : change x correct)
a=sum(t['jnew'] for t in ch); b=len(ch)-a; c=sum(t['jnew'] for t in st); d=len(st)-c
def comb(n,k): return math.comb(n,k)
p=0; N=a+b+c+d; R=a+c; C=a+b
for x in range(0, min(R,C)+1):
    y=R-x; z=C-x; w=N-R-z
    if min(y,z,w)>=0:
        pr=comb(C,x)*comb(N-C,R-x)/comb(N,R)
        if pr<=comb(C,a)*comb(N-C,R-a)/comb(N,R)+1e-12: p+=pr
print(f"table changé {a}/{a+b} vs stable {c}/{c+d} · Fisher p≈{min(1,p):.3f}")
# accord exact abstention
ab_ag = sum(1 for t in tasks if abst(t["new"]) and abst(t["rev"]))
print(f"les deux passages abstiennent : {ab_ag}/{n} · l'un seulement : {sum(1 for t in tasks if abst(t['new'])^abst(t['rev']))}/{n}")
(HERE / "deuxieme_passage_resultats.json").write_text(json.dumps(tasks, ensure_ascii=False))
print("→ deuxieme_passage_resultats.json")
