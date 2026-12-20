#!/usr/bin/env python3
import json, re, sys, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
HERE = Path(__file__).resolve().parent
src = (HERE / "bench_v14.py").read_text()
pre = src.split('print("LME 500')[0]
g = {"__file__": str(HERE / "bench_v14.py"), "__name__": "v14"}
exec(compile(pre, "v14", "exec"), g)
_seg = src[src.index("D2 = json.loads"):src.index("tasks = []")]
exec(compile(_seg, "lc", "exec"), g)
raw_ask = g["raw_ask"]; ask = g["ask"]; f1 = g["f1"]; D = g["D"]; prep_lc = g["prep_lc"]; D2 = g["D2"]
assert isinstance(D2, list) and callable(prep_lc)
JP = g["JP"]
SYS_OBS = ("You are an observer. Read the transcript and output a compact dated observation log. One line per important fact, grouped by date, with a priority emoji: 🔴 important, 🟡 maybe important, 🟢 info only. Format: '- YYYY-MM-DD HH:MM 🔴 fact'. Keep every name, number, date and decision. Maximum 110 lines. No preamble, no conclusion.")
SYS_REF = "You are a reflector. Condense this observation log to its essential lines (max 120), keeping dates, numbers and every 🔴 item. Output only the lines."
def flat(q):
    out = []
    for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
        d = date.replace("/", "-")
        for t in sess: out.append(f"{d} {t.get('role', '?')}: {(t.get('content') or '')[:300]}")
    return "\n".join(out)
def compress(txt):
    chunks = [txt[i:i+60000] for i in range(0, len(txt), 60000)] or [""]
    parts = [raw_ask(SYS_OBS, c, 1800) for c in chunks]
    obs = "\n".join(p for p in parts if p)
    if len(obs) > 30000:
        obs = raw_ask(SYS_REF, obs[:60000], 2500)
    return obs
def run_lme(q):
    obs = compress(flat(q))
    ans = ask(obs, q["question"])
    o = raw_ask("", JP.prompt_for(q["question_type"], q["question"], str(q.get("answer") or ""), ans), 5)
    return {"type": q["question_type"], "j": 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0}
print("LME v15 observational…", flush=True)
out = []
with ThreadPoolExecutor(max_workers=10) as ex:
    for i, r in enumerate(ex.map(run_lme, D), 1):
        out.append(r)
        if i % 100 == 0: print(f"… LME {i}/500", flush=True)
per = defaultdict(list)
for r in out: per[r["type"]].append(r["j"])
print("=== ANIMA v15 (observational memory) — LongMemEval oracle 500 ===")
for c in sorted(per): print(f"  {c:28s} {sum(per[c])/len(per[c]):.2f} (n={len(per[c])})")
print(f"  GLOBAL : {sum(r['j'] for r in out)/len(out):.3f} ({sum(r['j'] for r in out)}/500)", flush=True)
# LoCoMo
print("LoCoMo v15 observational…", flush=True)
def run_lc(conv):
    lines = prep_lc(conv)[0]
    obs = compress("\n".join(lines))
    res = []
    for q in conv["qa"]:
        gold = str(q.get("answer") or q.get("adversarial_answer") or "")
        ans = ask(obs, q["question"])
        res.append((int(q["category"]), round(f1(ans, gold), 3)))
    return res
res = []
with ThreadPoolExecutor(max_workers=5) as ex:
    for r in ex.map(run_lc, D2):
        res += r
per = defaultdict(list)
for c, f in res: per[c].append(f)
print("=== ANIMA v15 (observational memory) — LoCoMo complet 1986 ===")
for c in sorted(per): print(f"  cat {c} (n={len(per[c])}) : {sum(per[c])/len(per[c]):.3f}")
print(f"  GLOBAL F1 : {sum(f for _, f in res)/len(res):.3f}")
