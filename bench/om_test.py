#!/usr/bin/env python3
import json, re, sys, random, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_lme as M, pilote_v2_deepseek as V, juge_prompt as JP
def raw_ask(system, user, mt=200):
    msgs = ([{"role":"system","content":system}] if system else []) + [{"role":"user","content":user}]
    p = {"model": V.MODEL, "temperature": 0, "max_tokens": mt, "reasoning": {"enabled": False}, "messages": msgs}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(p).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=180, context=V.CTX)); return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return ""
SYS_B = ("You answer from the CONTEXT in one short sentence. Statements the user made about themselves are authoritative facts. When facts conflict, the most recent one by date/time wins.")
SYS_OBS = ("You are an observer. Read the transcript and output a compact dated observation log. One line per important fact, grouped by date, with a priority emoji: 🔴 important, 🟡 maybe important, 🟢 info only. Format: '- YYYY-MM-DD HH:MM 🔴 fact'. Keep every name, number, date and decision. Maximum 110 lines. No preamble, no conclusion.")
def judge(q, ans):
    o = raw_ask("", JP.prompt_for(q["question_type"], q["question"], str(q.get("answer") or ""), ans), 5)
    return 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
def flat(q):
    out = []
    for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
        d = date.replace("/", "-")
        for t in sess: out.append(f"{d} {t.get('role', '?')}: {(t.get('content') or '')[:300]}")
    return "\n".join(out)
D = M.D
rng = random.Random(5)
cand = [i for i, q in enumerate(D) if 8000 < len(flat(q)) < 70000]
print("candidats:", len(cand), "sur", len(D), flush=True)
idxs = rng.sample(cand, 40)
def one(i):
    q = D[i]
    obs = raw_ask(SYS_OBS, flat(q)[:100000], 2000)
    ans = raw_ask(SYS_B, f"CONTEXT (observations):\n{obs}\n\nQuestion: {q['question']}", 80)
    return {"i": i, "q": q["question"], "type": q["question_type"], "j": judge(q, ans), "n_obs": len(obs)}
res = []
with ThreadPoolExecutor(max_workers=6) as ex:
    for r in ex.map(one, idxs): res.append(r)
acc = sum(r["j"] for r in res) / len(res)
print(f"OM (observations seules) : {acc:.3f} ({sum(r['j'] for r in res)}/{len(res)}) — obs moy {sum(r['n_obs'] for r in res)/len(res):.0f} car.")
try:
    B = json.load(open(HERE / "lme_500_v14.json"))
    d = {x["q"]: x["j"] for x in B} if isinstance(B, list) else None
    if d:
        base = [d.get(r["q"], 0) for r in res]
        print(f"v14 (retrieval) mêmes 40 q : {sum(base)/len(base):.3f} ({sum(base)}/{len(base)})")
except Exception as e: print("baseline err", e)
json.dump(res, open(HERE / "om_test.json", "w"))
