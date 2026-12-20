#!/usr/bin/env python3
"""Teste les 3 pistes sur les mêmes 60 questions LME oracle (seed 7), contexte BM25 identique
(base : 31/60 = 51,7 %, a_bm25 / j_bm25 dans lme_recup_v2_resultats.json) :
  VIG   — vigilance épistémique ajoutée au système (contradictions, dates, source, ne pas accommoder)
  HORO  — horodatage complet (date + jour + heure) + « Aujourd'hui : <question_date> »
  RECONS— reconsolidation : 2e passage sur sa propre réponse (relire, corriger)
  RECUR — récurrence : le score BM25 est multiplié par la récurrence thématique de la ligne (nombre de
          sessions distinctes où un jumeau lexical apparaît) — consolidation déclenchée par la récurrence
"""
import json, random, sys, urllib.request
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, pilote_lme as M, juge_prompt as JP, retrieval

VIG = (" " + "Be epistemically vigilant: the memories are imperfect — they may be incomplete, ambiguous, "
       "contradictory or outdated. Before answering, check the dates and the sources; when a later statement "
       "contradicts an earlier one, trust the later one; never endorse an error merely because the question "
       "presupposes it; if the memories do not support an answer, say \"No information.\"")
RECONS_SYS = ("Re-read the memories and your first answer. Check for contradictions, dates and missed details. "
              "Correct your answer if needed. One short sentence.")

def build():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    sample = []
    for t, qs in by.items():
        qs = list(qs); random.shuffle(qs); sample += qs[:10]
    out = []
    for q in sample:
        lines = []; lines_full = []
        for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
            day = date[:10].replace("/", "-")
            for turn in sess:
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c})
                lines_full.append({"date": date, "role": turn.get("role", "?"), "text": c})
        top = dict(zip([id(l) for l in lines], [0] * len(lines)))
        bm = retrieval.top_lines(lines, q["question"])          # 12 lignes, jour seul
        idx = [lines.index(l) for l in bm]
        ctx = "\n".join(f"{l['date']} — {l['role']}: {l['text'][:240]}" for l in bm)
        ctx_h = "\n".join(f"{l['date']} — {l['role']}: {l['text'][:240]}" for l in (lines_full[i] for i in idx))
        ctx_h = f"Today is {q['question_date']}.\n" + ctx_h
        # RECUR : récurrence = nb de sessions distinctes où un jumeau (≥ 4 tokens communs) apparaît
        sess_of = []
        for si, s in enumerate(q["haystack_sessions"]):
            sess_of += [si] * len(s)
        rec = []
        for i, l in enumerate(lines):
            tset = set(M.tok(l["text"]))
            ss = set()
            for j, l2 in enumerate(lines):
                if j != i and len(tset & set(M.tok(l2["text"]))) >= 4: ss.add(sess_of[j])
            rec.append(1 + 0.25 * len(ss))
        # BM25 pondéré récurrence (mêmes docs, même requête)
        qt = list(dict.fromkeys(M.tok(q["question"])))
        docs = [M.tok(l["date"] + " " + l["text"]) for l in lines]
        df = Counter()
        for d in docs: df.update(set(d))
        n = len(lines); avgdl = sum(len(d) for d in docs) / n
        sc = []
        for i, d in enumerate(docs):
            c = Counter(d); s = 0.0
            for w in qt:
                f = c.get(w, 0)
                if f: s += math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * len(d) / avgdl))
            sc.append((s * rec[i], i))
        sc.sort(reverse=True)
        rtop = [lines[i] for s, i in sc[:12] if s > 0]
        ctx_r = "\n".join(f"{l['date']} — {l['role']}: {l['text'][:240]}" for l in rtop)
        out.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""), "ctx": ctx, "ctx_h": ctx_h, "ctx_r": ctx_r, "qdate": q["question_date"]})
    return out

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

import math
def main():
    ts = build()
    base = {t["q"]: t for t in json.loads((HERE / "lme_recup_v2_resultats.json").read_text())}
    def run(t):
        b = base[t["q"]]
        t["a_base"] = b["a_bm25"]; t["j_base"] = b["j_bm25"]
        t["a_vig"] = ask(V.SYS_NEW + VIG, f"CONTEXT:\n{t['ctx']}\n\nQuestion: {t['q']}")
        t["a_horo"] = ask(V.SYS_NEW, f"CONTEXT:\n{t['ctx_h']}\n\nQuestion: {t['q']}")
        t["a_recur"] = ask(V.SYS_NEW, f"CONTEXT:\n{t['ctx_r']}\n\nQuestion: {t['q']}")
        t["a_recons"] = ask(RECONS_SYS, f"CONTEXT:\n{t['ctx']}\n\nQuestion: {t['q']}\n\nYour first answer: {t['a_base']}\n\nNow re-read and give your final answer in one short sentence.")
        return t
    with ThreadPoolExecutor(max_workers=6) as ex: ts = list(ex.map(run, ts))
    print("généré", len(ts), flush=True)
    def jg(t):
        for k in ("vig", "horo", "recur", "recons"):
            o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["a_" + k]))
            t["j_" + k] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
        return t
    with ThreadPoolExecutor(max_workers=6) as ex: ts = list(ex.map(jg, ts))
    per = defaultdict(lambda: defaultdict(list))
    for t in ts:
        for k in ("base", "vig", "horo", "recur", "recons"): per[t["type"]][k].append(t["j_" + k])
    print("\n=== 3 pistes + horodatage (60 q, même contexte BM25 ainsi que la base) ===")
    for c in sorted(per):
        print(f"  {c:26s} : base {sum(per[c]['base'])/10:.2f} · VIG {sum(per[c]['vig'])/10:.2f} · HORO {sum(per[c]['horo'])/10:.2f} · RECUR {sum(per[c]['recur'])/10:.2f} · RECONS {sum(per[c]['recons'])/10:.2f}")
    for k in ("vig", "horo", "recur", "recons"):
        g = sum(t["j_" + k] for t in ts) / 60
        w = sum(1 for t in ts if t["j_" + k] > t["j_base"]); l = sum(1 for t in ts if t["j_" + k] < t["j_base"])
        print(f"  {k.upper():6s} global {g:.3f} (base {sum(t['j_base'] for t in ts)/60:.3f}) · gagne {w} · perd {l}")
    (HERE / "lme_pistes3_resultats.json").write_text(json.dumps(ts, ensure_ascii=False))

main()
