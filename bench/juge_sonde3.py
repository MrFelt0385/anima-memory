#!/usr/bin/env python3
"""Juge les réponses MiniCPM (sonde3_reponses.jsonl) avec le juge officiel LongMemEval (deepseek-v4.1-flash)."""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, juge_prompt as JP

rows = [json.loads(l) for l in (HERE / "sonde3_reponses.jsonl").read_text().splitlines()]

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
    o = askj(JP.prompt_for(r["type"], r["q"], r["gold"], r["answer"]))
    r["j"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
    return r

with ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(jg, rows))
(HERE / "sonde3_reponses_jugees.json").write_text(json.dumps(rows, ensure_ascii=False))
print("MiniCPM sonde3 :", sum(r["j"] for r in rows), "/", len(rows))
from collections import defaultdict
per = defaultdict(list)
for r in rows: per[r["type"]].append(r["j"])
for k, v in per.items(): print(f"  {k:28s} {sum(v)}/{len(v)}")
