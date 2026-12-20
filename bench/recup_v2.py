#!/usr/bin/env python3
"""Réparation de la récupération — trois remèdes, même politique SYS_NEW, même juge, 60 q LME oracle :
  BM25     : BM25 (normalisation par longueur, k1=1,2, b=0,75) top-12 — le long bavardage de l'assistant est pénalisé
  VOISIN   : BM25 top-12 + le tour d'avant et d'après dans la même session (±1), max 16 lignes, tri par date
  ROLE+V   : BM25 × prior de rôle (user 1,3 / assistant 1,0) + voisins ±1, max 16 lignes
Référence IDF K12 : 28/60 (46,7 %)."""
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
        for si, (sess, date) in enumerate(zip(q["haystack_sessions"], q["haystack_dates"])):
            day = date[:10].replace("/", "-")
            for ti, turn in enumerate(sess):
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c, "s": si, "t": ti})
        n = len(lines); qt = list(dict.fromkeys(M.tok(q["question"])))
        docs = [M.tok(l["date"] + " " + l["text"]) for l in lines]
        df = Counter()
        for d in docs: df.update(set(d))
        avgdl = sum(len(d) for d in docs) / max(1, n)
        def bm25(i, prior=1.0):
            d = docs[i]; c = Counter(d); s = 0.0
            for w in qt:
                f = c.get(w, 0)
                if f:
                    idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                    s += idf * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * len(d) / max(1, avgdl)))
            return s * prior
        sc = [(bm25(i), i) for i in range(n)]
        sc.sort(reverse=True)
        top12 = [i for s, i in sc[:12] if s > 0]
        # voisins ±1 dans la même session pour chaque ligne retenue
        vois = []
        for i in top12:
            for dt in (-1, 1):
                j = None
                for k in (i + dt,):
                    if 0 <= k < n and lines[k]["s"] == lines[i]["s"] and k not in top12 and k not in vois:
                        vois.append(k)
        vois = vois[: max(0, 16 - len(top12))]
        if len(top12) + len(vois) < 16:   # compléter au BM25 suivant
            for s, i in sc:
                if len(top12) + len(vois) >= 16: break
                if s > 0 and i not in top12 and i not in vois: vois.append(i)
        idx_v = sorted(set(top12) | set(vois), key=lambda i: (lines[i]["date"], i))
        # régime ROLE+V
        sc_r = [(bm25(i, 1.3 if lines[i]["role"] == "user" else 1.0), i) for i in range(n)]
        sc_r.sort(reverse=True)
        top12r = [i for s, i in sc_r[:12] if s > 0]
        voisr = []
        for i in top12r:
            for dt in (-1, 1):
                k = i + dt
                if 0 <= k < n and lines[k]["s"] == lines[i]["s"] and k not in top12r and k not in voisr:
                    voisr.append(k)
        voisr = voisr[: max(0, 16 - len(top12r))]
        if len(top12r) + len(voisr) < 16:
            for s, i in sc_r:
                if len(top12r) + len(voisr) >= 16: break
                if s > 0 and i not in top12r and i not in voisr: voisr.append(i)
        idx_r = sorted(set(top12r) | set(voisr), key=lambda i: (lines[i]["date"], i))
        tasks.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""),
                      "bm25": "\n".join(fmt(lines[i]) for i in top12),
                      "voisin": "\n".join(fmt(lines[i]) for i in idx_v),
                      "role_v": "\n".join(fmt(lines[i]) for i in idx_r)})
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
    keys = ("bm25", "voisin", "role_v")
    def run(t):
        for k in keys:
            t["a_" + k] = ask(t[k], t["q"]) if t[k] else "No information."
        return t
    with ThreadPoolExecutor(max_workers=6) as ex:
        tasks = list(ex.map(run, tasks))
    print("généré", len(tasks), flush=True)
    def jg(t):
        for k in keys:
            o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["a_" + k]))
            t["j_" + k] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
        return t
    with ThreadPoolExecutor(max_workers=6) as ex:
        tasks = list(ex.map(jg, tasks))
    ref = {t["q"]: t["j_k12"] for t in json.loads((HERE / "lme_budget_resultats.json").read_text())}
    per = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        per[t["type"]]["k12"].append(ref[t["q"]])
        for k in keys: per[t["type"]][k].append(t["j_" + k])
    print("\n=== Récupération réparée — LongMemEval oracle (60 q), juge officiel ===")
    for c in sorted(per):
        print(f"  {c:28s} : K12-IDF {sum(per[c]['k12'])/10:.2f} · BM25 {sum(per[c]['bm25'])/10:.2f} · VOISIN {sum(per[c]['voisin'])/10:.2f} · ROLE+V {sum(per[c]['role_v'])/10:.2f}")
    g = {k: sum(t["j_" + k] for t in tasks) / 60 for k in keys}
    g["k12"] = sum(ref[t["q"]] for t in tasks) / 60
    print(f"  GLOBAL : K12-IDF {g['k12']:.3f} · BM25 {g['bm25']:.3f} · VOISIN {g['voisin']:.3f} · ROLE+V {g['role_v']:.3f}")
    for k in keys:
        w = sum(1 for t in tasks if t["j_" + k] > ref[t["q"]]); l = sum(1 for t in tasks if t["j_" + k] < ref[t["q"]])
        print(f"  {k.upper()} vs K12 : gagne {w} · perd {l}")
    (HERE / "lme_recup_v2_resultats.json").write_text(json.dumps(tasks, ensure_ascii=False))
    print("→ lme_recup_v2_resultats.json")

main()
