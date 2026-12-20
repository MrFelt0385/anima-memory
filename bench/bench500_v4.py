#!/usr/bin/env python3
"""ANIMA sur le benchmark public LongMemEval — oracle, les 500 questions, modèle deepseek.
Récupération BM25 top-12 (retrieval.py), politique SYS_NEW, juge officiel (juge_prompt.py)."""
import json, sys, time, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, pilote_lme as M, juge_prompt as JP, retrieval

D = M.D
print("questions:", len(D), flush=True)

def ctx_for(q):
    lines = []
    for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
        day = date[:10].replace("/", "-")
        for turn in sess:
            c = turn.get("content") or ""
            c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
            lines.append({"date": day, "role": turn.get("role", "?"), "text": c})
    top = retrieval.top_lines(lines, q["question"])
    return "\n".join(f"{l['date']} — {l['role']}: {l['text'][:240]}" for l in top)

def ask(sysmsg, user, max_tokens=220):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": max_tokens, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": user}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return "ERR"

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

t0 = time.time()
def run(q):
    r = {"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or "")}
    try:
        c = ctx_for(q); r["ctx_key"] = len(c)
        r["ans"] = ask("You answer from the CONTEXT in one short sentence.", f"CONTEXT:\n{c}\n\nQuestion: {q['question']}")
        o = askj(JP.prompt_for(r["type"], r["q"], r["gold"], r["ans"]))
        r["j"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
    except Exception as e:
        r["j"] = 0; r["err"] = type(e).__name__
    return r

out = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for k, r in enumerate(ex.map(run, D)):
        out.append(r)
        if (k + 1) % 50 == 0: print(f"… {k+1}/{len(D)} ({time.time()-t0:.0f}s)", flush=True)
per = defaultdict(list)
for r in out: per[r["type"]].append(r["j"])
print("\n=== ANIMA (BM25 top-12 + deepseek) sur LongMemEval oracle 500 ===")
for c in sorted(per): print(f"  {c:28s} : {sum(per[c])/len(per[c]):.2f} (n={len(per[c])})")
g = sum(r["j"] for r in out) / len(out)
print(f"  GLOBAL : {g:.3f} ({sum(r['j'] for r in out)}/{len(out)})")
json.dump(out, open(HERE / "lme_500_v4_resultats.json", "w"), ensure_ascii=False)
