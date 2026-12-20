#!/usr/bin/env python3
"""Horodatage — sur les 10 questions temporelles : horodatage complet + consigne d'arithmétique des dates,
et variante « âge relatif » (chaque ligne préfixée du nombre de jours avant la date de la question)."""
import json, random, sys, urllib.request, re
from datetime import datetime
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, pilote_lme as M, juge_prompt as JP, retrieval

ARITH = (" Work out any date arithmetic explicitly (write the dates, the difference in days/weeks/months), "
         "then give a short final sentence.")
def parse_dt(s):
    s2 = re.sub(r"\((\w+)\)\s*", "", s).strip()   # "2023/04/10 17:50"
    return datetime.strptime(s2[:16], "%Y/%m/%d %H:%M")

def build():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    qs = list(by["temporal-reasoning"]); random.shuffle(qs); qs = qs[:10]
    out = []
    for q in qs:
        qd = parse_dt(q["question_date"])
        lines = []; lines_full = []
        for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
            day = date[:10].replace("/", "-")
            for turn in sess:
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c})
                d = parse_dt(date)
                lines_full.append({"date": f"{date} [il y a {(qd - d).days} jours]", "role": turn.get("role", "?"), "text": c})
        bm = retrieval.top_lines(lines, q["question"])
        idx = [lines.index(l) for l in bm]
        ctx_h = f"Today is {q['question_date']}.\n" + "\n".join(f"{l['date']} — {l['role']}: {l['text'][:240]}" for l in (lines_full[i] for i in idx))
        out.append({"type": "temporal-reasoning", "q": q["question"], "gold": str(q.get("answer") or ""), "ctx_h": ctx_h})
    return out

def ask(sysmsg, user, max_tokens=250):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": max_tokens, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": user}]}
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

ts = build()
def run(t):
    t["a_horo_arith"] = ask(V.SYS_NEW + ARITH, f"CONTEXT:\n{t['ctx_h']}\n\nQuestion: {t['q']}")
    t["a_horo_age"] = ask(V.SYS_NEW, f"CONTEXT:\n{t['ctx_h']}\n\nQuestion: {t['q']}")
    return t
with ThreadPoolExecutor(max_workers=5) as ex: ts = list(ex.map(run, ts))
def jg(t):
    for k in ("horo_arith", "horo_age"):
        o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["a_" + k]))
        t["j_" + k] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
    return t
with ThreadPoolExecutor(max_workers=5) as ex: ts = list(ex.map(jg, ts))
print("=== Temporal (10 q) — horodatage complet + âge relatif + consigne d'arithmétique ===")
for k in ("horo_arith", "horo_age"): print(f"  {k:12s} : {sum(t['j_'+k] for t in ts)}/10")
(HERE / "lme_temporal_horo.json").write_text(json.dumps(ts, ensure_ascii=False))
