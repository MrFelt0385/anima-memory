#!/usr/bin/env python3
"""Point dur — et si on servait TOUT le haystack oracle (médiane 19 lignes, max 72) ?
Même politique SYS_NEW, même juge, 60 q."""
import json, random, sys, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, pilote_lme as M, juge_prompt as JP

def build():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    sample = []
    for t, qs in by.items():
        qs = list(qs); random.shuffle(qs); sample += qs[:10]
    out = []
    for q in sample:
        lines = []
        for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
            day = date[:10].replace("/", "-")
            for turn in sess:
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append((day, turn.get("role", "?"), c))
        lines.sort(key=lambda x: x[0])
        ctx = "\n".join(f"{d} — {r}: {t[:240]}" for d, r, t in lines)
        out.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""), "ctx": ctx, "n": len(lines)})
    return out

def ask(ctx, q):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 220, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": V.SYS_NEW},
                            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQuestion: {q}"}]}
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

def main():
    ts = build()
    def run(t): t["ans"] = ask(t["ctx"], t["q"]); return t
    with ThreadPoolExecutor(max_workers=6) as ex: ts = list(ex.map(run, ts))
    print("généré", len(ts), flush=True)
    def jg(t):
        o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["ans"]))
        t["j"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
        return t
    with ThreadPoolExecutor(max_workers=6) as ex: ts = list(ex.map(jg, ts))
    ref = {t["q"]: t["j_k12"] for t in json.loads((HERE / "lme_budget_resultats.json").read_text())}
    per = defaultdict(list)
    for t in ts: per[t["type"]].append(t["j"])
    print("\n=== Tout le haystack oracle (60 q) ===")
    for c in sorted(per): print(f"  {c:28s} : TOUT {sum(per[c])/len(per[c]):.2f}")
    print(f"  GLOBAL : TOUT {sum(t['j'] for t in ts)/60:.3f}  (K12-IDF 0.467 · BM25 0.517)")
    w = sum(1 for t in ts if t["j"] > ref[t["q"]]); l = sum(1 for t in ts if t["j"] < ref[t["q"]])
    print(f"  vs K12 : gagne {w} · perd {l}")
    (HERE / "lme_tout_resultats.json").write_text(json.dumps(ts, ensure_ascii=False))
    print("→ lme_tout_resultats.json")

main()
