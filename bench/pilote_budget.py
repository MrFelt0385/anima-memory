#!/usr/bin/env python3
"""Deux pistes restantes, LongMemEval oracle (60 q), même politique SYS_NEW, juge officiel :
  K12 : budget élargi — le top-12 (au lieu du top-6)
  C9  : le conseil en surnuméraire — top-6 + jusqu'à 3 voix (PAROLE / CONTRAIRE / MANQUE) prises hors du top-6
Référence : top-6 = 25/60 (0.417)."""
import json, math, random, sys, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V
import pilote_lme as M
import juge_prompt as JP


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
            ov = sum(1 for w in qt if w in set(M.tok(l["text"])))
            scored.append((s, ov, i))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        s1 = scored[0][0] if scored else 0.0
        top_idx = [i for s, ov, i in scored[:6] if s > 0]
        top12_idx = [i for s, ov, i in scored[:12] if s > 0]
        # voix hors top-6, avec plancher (0,3×s1 et ≥2 mots communs)
        floor = [(s, i) for s, ov, i in scored if s > 0 and ov >= 2 and s >= 0.3 * s1 and i not in top_idx]
        took = set(top_idx); voices = []
        def take(i, v):
            voices.append((i, v)); took.add(i)
        if floor:
            for s, i in floor:                     # PAROLE
                if lines[i]["role"] == "user":
                    take(i, "PAROLE"); break
            if top_idx:                             # CONTRAIRE
                d0 = lines[top_idx[0]]["date"]
                for s, i in floor:
                    if i not in took and lines[i]["date"] != d0:
                        take(i, "CONTRAIRE"); break
            covered = set()                         # MANQUE
            for i in top_idx: covered.update(M.tok(lines[i]["text"]))
            for i, _ in voices: covered.update(M.tok(lines[i]["text"]))
            missing = [w for w in qt if w not in covered]
            if missing:
                for s, i in floor:
                    if i not in took and any(w in set(M.tok(lines[i]["text"])) for w in missing):
                        take(i, "MANQUE"); break
        k12 = "\n".join(fmt(lines[i]) for i in top12_idx)
        c9 = "\n".join([fmt(lines[i]) for i in top_idx] +
                       [f"[{v}] " + fmt(lines[i]) for i, v in voices[:3]])
        tasks.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""),
                      "k12": k12, "c9": c9})
    return tasks


def ask(ctx, q):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 220, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": V.SYS_NEW},
                            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQuestion: {q}"}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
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
        t["a_k12"] = ask(t["k12"], t["q"]) if t["k12"] else "No information."
        t["a_c9"] = ask(t["c9"], t["q"]) if t["c9"] else "No information."
        return t
    with ThreadPoolExecutor(max_workers=6) as ex:
        tasks = list(ex.map(run, tasks))
    print("généré :", len(tasks), flush=True)
    def jg(t):
        for k in ("k12", "c9"):
            o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["a_" + k]))
            t["j_" + k] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
        return t
    with ThreadPoolExecutor(max_workers=6) as ex:
        tasks = list(ex.map(jg, tasks))
    ref = {t["q"]: t["jnew"] for t in json.loads((HERE / "lme_v3_juge.json").read_text())["details"]}
    per = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        per[t["type"]]["base"].append(ref[t["q"]]); per[t["type"]]["k12"].append(t["j_k12"]); per[t["type"]]["c9"].append(t["j_c9"])
    print("\n=== LongMemEval oracle (60 q), juge officiel — top-6 vs K12 vs C9 ===")
    for c in sorted(per):
        m = {k: sum(per[c][k]) / len(per[c][k]) for k in ("base", "k12", "c9")}
        print(f"  {c:28s} : base {m['base']:.2f} · K12 {m['k12']:.2f} · C9 {m['c9']:.2f}")
    g = {k: sum(t["j_" + k] if k != "base" else ref[t["q"]] for t in tasks) / len(tasks) for k in ("base", "k12", "c9")}
    print(f"  GLOBAL : base {g['base']:.3f} · K12 {g['k12']:.3f} · C9 {g['c9']:.3f}")
    for k in ("k12", "c9"):
        w = sum(1 for t in tasks if t["j_" + k] > ref[t["q"]]); l = sum(1 for t in tasks if t["j_" + k] < ref[t["q"]])
        print(f"  {k.upper()} vs base : gagne {w} · perd {l}")
    (HERE / "lme_budget_resultats.json").write_text(json.dumps(tasks, ensure_ascii=False))
    print("→ lme_budget_resultats.json")

main()
