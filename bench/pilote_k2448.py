#!/usr/bin/env python3
"""K24 et K48 : même politique SYS_NEW, même juge officiel, 60 q LongMemEval oracle.
Seul le budget de lignes change : 24 puis 48 (références : top-6 25/60 · K12 28/60)."""
import json, math, random, sys, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, pilote_lme as M, juge_prompt as JP

def fmt(l): return f"{l['date']} — {l['role']}: {l['text'][:240]}"

def build():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    sample = []
    for t, qs in by.items():
        qs = list(qs); random.shuffle(qs); sample += qs[:10]
    tasks = []
    for q in sample:
        lines = []
        for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
            day = date[:10].replace("/", "-")
            for turn in sess:
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c})
        df = Counter()
        for l in lines: df.update(set(M.tok(l["date"] + " " + l["text"])))
        n = len(lines); qt = list(dict.fromkeys(M.tok(q["question"])))
        scored = []
        for i, l in enumerate(lines):
            c = Counter(M.tok(l["date"] + " " + l["text"]))
            s = sum(min(3, c[w]) * math.log(1 + n / max(1, df[w])) for w in qt if c.get(w))
            scored.append((s, i))
        scored.sort(reverse=True)
        k24 = "\n".join(fmt(lines[i]) for s, i in scored[:24] if s > 0)
        k48 = "\n".join(fmt(lines[i]) for s, i in scored[:48] if s > 0)
        tasks.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""),
                      "k24": k24, "k48": k48})
    return tasks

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
    tasks = build()
    def run(t):
        t["a_k24"] = ask(t["k24"], t["q"]) if t["k24"] else "No information."
        t["a_k48"] = ask(t["k48"], t["q"]) if t["k48"] else "No information."
        return t
    with ThreadPoolExecutor(max_workers=6) as ex:
        tasks = list(ex.map(run, tasks))
    print("généré", len(tasks), flush=True)
    def jg(t):
        for k in ("k24", "k48"):
            o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["a_" + k]))
            t["j_" + k] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
        return t
    with ThreadPoolExecutor(max_workers=6) as ex:
        tasks = list(ex.map(jg, tasks))
    ref = {t["q"]: t["j_k12"] for t in json.loads((HERE / "lme_budget_resultats.json").read_text())}
    per = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        per[t["type"]]["k12"].append(ref[t["q"]]); per[t["type"]]["k24"].append(t["j_k24"]); per[t["type"]]["k48"].append(t["j_k48"])
    print("\n=== LongMemEval oracle (60 q), juge officiel — K12 vs K24 vs K48 ===")
    for c in sorted(per):
        m = {k: sum(per[c][k]) / len(per[c][k]) for k in ("k12", "k24", "k48")}
        print(f"  {c:28s} : K12 {m['k12']:.2f} · K24 {m['k24']:.2f} · K48 {m['k48']:.2f}")
    g = {k: sum(ref[t["q"]] if k == "k12" else t["j_" + k] for t in tasks) / len(tasks) for k in ("k12", "k24", "k48")}
    print(f"  GLOBAL : K12 {g['k12']:.3f} · K24 {g['k24']:.3f} · K48 {g['k48']:.3f}")
    for k in ("k24", "k48"):
        w = sum(1 for t in tasks if t["j_" + k] > ref[t["q"]]); l = sum(1 for t in tasks if t["j_" + k] < ref[t["q"]])
        print(f"  {k.upper()} vs K12 : gagne {w} · perd {l}")
    (HERE / "lme_k2448_resultats.json").write_text(json.dumps(tasks, ensure_ascii=False))
    print("→ lme_k2448_resultats.json")

main()
