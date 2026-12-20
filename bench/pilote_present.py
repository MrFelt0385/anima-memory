#!/usr/bin/env python3
"""Banc « présent + synchronicité » sur LongMemEval oracle (60 q : 10/type).
P : contexte ANIMA habituel (top-6 lignes datées) + la date du jour (question_date).
S : P + voisin temporel : le tour suivant de la même session pour chaque ligne retenue (max 6 ajouts).
Juge : prompt officiel LongMemEval (yes/no), deepseek-v4.1-flash-1214, reasoning off."""
import json, math, random, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V
import pilote_lme as M

SYS = V.SYS_NEW

def ask(ctx, q):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 220, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": SYS},
                            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQuestion: {q}"}]}
    import urllib.request, json as J
    req = urllib.request.Request(V.BASE + "/chat/completions", data=J.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = J.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            if a == 2: return "ERR " + type(e).__name__

import juge_prompt as JP

def askj(p):
    import urllib.request, json as J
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

def tasks():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    sample = []
    for t, qs in by.items():
        qs = list(qs); random.shuffle(qs); sample += qs[:10]
    out = []
    for q in sample:
        lines = []
        for si, (sess, date) in enumerate(zip(q["haystack_sessions"], q["haystack_dates"])):
            day = date[:10].replace("/", "-")
            for ti, turn in enumerate(sess):
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c, "s": si, "t": ti})
        df = Counter()
        for l in lines: df.update(set(M.tok(l["date"] + " " + l["text"])))
        n = len(lines); qt = list(dict.fromkeys(M.tok(q["question"])))
        scored = []
        for i, l in enumerate(lines):
            c = Counter(M.tok(l["date"] + " " + l["text"]))
            s = sum(min(3, c[w]) * math.log(1 + n / max(1, df[w])) for w in qt if c.get(w))
            scored.append((s, i))
        scored.sort(reverse=True)
        top_idx = [i for s, i in scored[:6] if s > 0]
        # voisins temporels : tour suivant/précédent dans la même session
        extra = []
        for i in top_idx:
            for d in (1, -1):
                j = i + d
                if 0 <= j < len(lines) and lines[j]["s"] == lines[i]["s"] and j not in top_idx and j not in extra:
                    extra.append(j)
        extra = extra[:6]
        today = q["question_date"][:10].replace("/", "-")
        def fmt(idx): return "\n".join(f"{lines[i]['date']} — {lines[i]['role']}: {lines[i]['text'][:240]}" for i in idx)
        out.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""),
                    "today": today,
                    "ctxP": f"Today is {today}.\n" + fmt(top_idx) if top_idx else "",
                    "ctxS": f"Today is {today}.\n" + fmt(sorted(top_idx + extra)) if top_idx else ""})
    return out

def main():
    ts = tasks()
    def run(t):
        t["P"] = ask(t["ctxP"], t["q"]) if t["ctxP"] else "No information."
        t["S"] = ask(t["ctxS"], t["q"]) if t["ctxS"] else "No information."
        return t
    done = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(run, ts), 1):
            done.append(r)
            if i % 20 == 0: print(f"… gen {i}/{len(ts)}", flush=True)
    def jg(t):
        for k in ("P", "S"):
            o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t[k]))
            t["j" + k] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
        return t
    with ThreadPoolExecutor(max_workers=6) as ex:
        done = list(ex.map(jg, done))
    per = defaultdict(lambda: defaultdict(list))
    for t in done:
        for k in ("P", "S"): per[t["type"]][k].append(t["j" + k])
    print("\n=== LongMemEval oracle (60 q), juge officiel ===")
    for c in sorted(per):
        m = {k: sum(per[c][k]) / len(per[c][k]) for k in ("P", "S")}
        print(f"  {c:28s} : PRESENT {m['P']:.2f} · PRESENT+VOISIN {m['S']:.2f}")
    g = {k: sum(t["j" + k] for t in done) / len(done) for k in ("P", "S")}
    print(f"  GLOBAL : PRESENT {g['P']:.3f} · PRESENT+VOISIN {g['S']:.3f}   (référence NEW sans présent : 0.417)")
    (HERE / "lme_v4_present_resultats.json").write_text(json.dumps({"global": g, "details": done}, ensure_ascii=False))

main()
