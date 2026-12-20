#!/usr/bin/env python3
"""Banc « ordre d'exécution » — 60 q LME oracle, base BM25 top-12 (31/60 = 0,517), mêmes consignes, même juge.
  CHRONO  : mêmes 12 lignes, présentées dans l'ordre chronologique (date croissante) au lieu du score
  INV     : mêmes 12 lignes, ordre chronologique décroissant (plus récent d'abord)
  QAVANT  : même contexte, mais la Question est posée AVANT le contexte
"""
import json, random, sys, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, pilote_lme as M, juge_prompt as JP, retrieval

def ask(sysmsg, user, max_tokens=220):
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

def build():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    sample = []
    for t, qs in by.items():
        qs = list(qs); random.shuffle(qs); sample += qs[:10]
    out = {}
    for q in sample:
        lines = []
        for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
            day = date[:10].replace("/", "-")
            for turn in sess:
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c})
        top = retrieval.top_lines(lines, q["question"])
        idx = [lines.index(l) for l in top]
        asc = sorted(idx, key=lambda i: (lines[i]["date"], i))
        desc = list(reversed(asc))
        f = lambda i: f"{lines[i]['date']} — {lines[i]['role']}: {lines[i]['text'][:240]}"
        out[q["question"]] = {"chrono": "\n".join(f(i) for i in asc), "inv": "\n".join(f(i) for i in desc),
                              "bm25": "\n".join(f(i) for i in idx)}
    return out

def main():
    C = build()
    rows = json.loads((HERE / "lme_recup_v2_resultats.json").read_text())
    for r in rows:
        r["ctx_chrono"] = C[r["q"]]["chrono"]; r["ctx_inv"] = C[r["q"]]["inv"]; r["ctx_qavant"] = C[r["q"]]["bm25"]
        r["j_base"] = r["j_bm25"]
    def gen(t):
        t["a_chrono"] = ask(V.SYS_NEW, f"CONTEXT:\n{t['ctx_chrono']}\n\nQuestion: {t['q']}")
        t["a_inv"] = ask(V.SYS_NEW, f"CONTEXT:\n{t['ctx_inv']}\n\nQuestion: {t['q']}")
        t["a_qavant"] = ask(V.SYS_NEW, f"Question: {t['q']}\n\nCONTEXT:\n{t['ctx_qavant']}")
        return t
    with ThreadPoolExecutor(max_workers=6) as ex: rows = list(ex.map(gen, rows))
    print("généré", len(rows), flush=True)
    def jg(t):
        for k in ("chrono", "inv", "qavant"):
            o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["a_" + k]))
            t["j_" + k] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
        return t
    with ThreadPoolExecutor(max_workers=6) as ex: rows = list(ex.map(jg, rows))
    ks = ("chrono", "inv", "qavant")
    per = defaultdict(lambda: defaultdict(list))
    for t in rows:
        for k in ("base",) + ks: per[t["type"]][k].append(t["j_" + k])
    print("\n=== Ordre d'exécution — 60 q ===")
    for c in sorted(per):
        print(f"  {c:26s} : base {sum(per[c]['base'])/10:.2f} | " + " · ".join(f"{k.upper()} {sum(per[c][k])/10:.2f}" for k in ks))
    for k in ks:
        g = sum(t["j_" + k] for t in rows)/60
        w = sum(1 for t in rows if t["j_" + k] > t["j_base"]); l = sum(1 for t in rows if t["j_" + k] < t["j_base"])
        print(f"  {k.upper():6s} global {g:.3f} (base {sum(t['j_base'] for t in rows)/60:.3f}) · gagne {w} · perd {l}")
    (HERE / "lme_ordre_resultats.json").write_text(json.dumps(rows, ensure_ascii=False))
main()
