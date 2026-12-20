#!/usr/bin/env python3
"""Banc « compaction réelle » — la perte qu'une compaction de Hermes laisse vraiment.

Le banc précédent (bench_compaction.py) mesurait un plancher (question seule : 0.100). Ici on
simule ce que Hermes laisse après compaction : un RÉSUMÉ de la conversation (deepseek-v4.1-flash,
<= 220 mots, noms/dates/nombres/décisions gardés).
  SANS : résumé seul -> le lecteur répond.
  AVEC : résumé + paquet de réveil v34 ré-injecté (post_compaction -> pre_llm_call, v0.4.1+).
100 questions LongMemEval (D[::5]), juge officiel, apparié + McNemar exact.
"""
import json, re, math, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
HERE = Path(__file__).resolve().parent
src = (HERE / "bench_v14.py").read_text()
pre = src.split('print("LME 500')[0]
g = {"__file__": str(HERE / "bench_v14.py"), "__name__": "v14"}
exec(compile(pre, "v14", "exec"), g)
raw_ask = g["raw_ask"]; ask = g["ask"]; D = g["D"]; JP = g["JP"]
SYS_OBS = ("You are an observer. Read the transcript and output a compact dated observation log. One line per important fact, grouped by date, with a priority emoji: 🔴 important, 🟡 maybe important, 🟢 info only. Format: '- YYYY-MM-DD HH:MM 🔴 fact'. Keep every name, number, date and decision. Maximum 110 lines. No preamble, no conclusion.")
SYS_REF = "You are a reflector. Condense this observation log to its essential lines (max 120), keeping dates, numbers and every 🔴 item. Output only the lines."
SYS_COMPACT = ("Compact the conversation history below into a memory summary for the next session "
               "(at most 220 words). Keep names, dates, numbers, decisions, preferences and open "
               "questions. Plain text, no preamble.")

import datetime as _dt3
def compact(obs, q=None):
    qd = None
    if q:
        m = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})", str(q.get("question_date") or ""))
        if m:
            try: qd = _dt3.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except Exception: qd = None
    seen, groups, order, other = set(), {}, [], []
    for l in (obs or "").split("\n"):
        l = l.strip()
        if not l: continue
        k = re.sub(r"\s+", " ", l.lower())
        if k in seen: continue
        seen.add(k)
        m = re.match(r"^[-*]\s*(\d{4})-(\d{2})-(\d{2})(?:[\sT]+(\d{2}:\d{2}))?\s*[—–-]?\s*(.*)$", l)
        if m:
            d = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
            if d not in groups: groups[d] = []; order.append(d)
            _t = (m.group(4) + " ") if m.group(4) else ""
            groups[d].append((_t + m.group(5)).strip())
        else: other.append(l)
    out = []
    for d in order:
        tag = ""
        if qd:
            try: tag = f" J-{(qd - _dt3.date(int(d[:4]), int(d[5:7]), int(d[8:10]))).days}"
            except Exception: pass
        out.append(f"### {d}{tag}\n" + "\n".join("- " + r for r in groups[d] if r))
    out += other
    return "\n".join(x for x in out if x)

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

def _d(s):
    m = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})", str(s or ""))
    if not m: return None
    try: return _dt3.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except Exception: return None

def fulcrum(q):
    qd = _d(q.get("question_date")); ds = [d for d in (_d(x) for x in (q.get("haystack_dates") or [])) if d]
    if not qd or not ds: return ""
    first, last = min(ds), max(ds)
    gap = (qd - last).days
    listed = " ; ".join(f"{d.isoformat()} (J-{(qd - d).days})" for d in sorted(ds))
    return (f"- La question est posee le {qd.isoformat()} ; la derniere session date du {last.isoformat()}"
            f" ({gap} jour(s) avant la question) ; la plus ancienne du {first.isoformat()}"
            f" ({(qd - first).days} jours avant) ; {len(ds)} sessions au total."
            f"\n- Toutes les dates de session (J-N = jours avant la question) : {listed}")

def recent_lme(q, cap=4944):
    sess = q.get("haystack_sessions") or []; dates = q.get("haystack_dates") or []
    try:
        order = sorted(range(len(sess)), key=lambda i: str(dates[i]) if i < len(dates) else "")
    except Exception:
        order = list(range(len(sess)))
    out, tot = [], 0
    for i in reversed(order):
        d = dates[i] if i < len(dates) else ""
        block = [f"### {d}"]
        for t in sess[i]:
            c = (t.get("content") or "").strip()
            if c: block.append(f"{t.get('role','?')}: {c[:1500]}")
        b = "\n".join(block)
        if out and tot + len(b) > cap: break
        out.append(b); tot += len(b)
    return "\n\n".join(reversed(out)), tot

bm = g["bm25_idx"]; prep_lme = g["prep_lme"]

def build_ctx(q):
    obs = compress(flat(q))
    lines, docs, df, n, avgdl = prep_lme(q)
    ii = bm(docs, df, n, avgdl, q["question"], 6, expand=5)
    top = "\n".join(lines[i] for i in ii)
    obs = compact(obs, q)[:3056]
    rec, _ = recent_lme(q)
    ful = fulcrum(q)
    olines = [l for l in obs.split("\n") if l.strip()]
    rappel = "\n".join(olines[-3:]) if olines else ""
    return ("## THEME — OBSERVATIONS (dates, priorite, J-N)\n" + obs
            + "\n\n## LE LEVIER — REPERES DE TEMPS\n" + ful
            + "\n\n## VOIX FINE — SESSIONS RECENTES (texte exact, roles)\n" + rec
            + "\n\n## ECHOS — lignes brutes\n" + top
            + "\n\n## COLONNES D'ANGLE — les 3 derniers reperes (rappel)\n" + rappel)

def judge(q, ans):
    o = raw_ask("", JP.prompt_for(q["question_type"], q["question"], str(q.get("answer") or ""), ans), 5)
    return 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0

def run(q):
    summary = raw_ask(SYS_COMPACT, flat(q)[:60000], 500)
    only = "## RESUME DE LA CONVERSATION (apres compaction)\n" + summary
    j_only = judge(q, ask(only, q["question"]))
    j_with = judge(q, ask(only + "\n\n" + build_ctx(q), q["question"]))
    return {"type": q["question_type"], "only": j_only, "with": j_with, "sumlen": len(summary)}

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SAMPLE = D[::5][:N]
print(f"Banc compaction reelle (resume) — {len(SAMPLE)} questions", flush=True)
out = []
with ThreadPoolExecutor(max_workers=10) as ex:
    for i, r in enumerate(ex.map(run, SAMPLE), 1):
        out.append(r)
        if i % 20 == 0: print(f"… {i}/{len(SAMPLE)}", flush=True)
per = defaultdict(list)
for r in out: per[r["type"]].append(r)
print("=== LongMemEval — resume de compaction seul vs resume + paquet re-injecte ===")
for c in sorted(per):
    a = sum(x["with"] for x in per[c]); b = sum(x["only"] for x in per[c]); n = len(per[c])
    print(f"  {c:28s} avec {a/n:.2f} ({a}/{n}) · resume seul {b/n:.2f} ({b}/{n})")
aw = sum(x["with"] for x in out); bw = sum(x["only"] for x in out); n = len(out)
print(f"  GLOBAL : resume + paquet {aw/n:.3f} ({aw}/{n}) · resume seul {bw/n:.3f} ({bw}/{n})")
b = sum(1 for x in out if x["with"] == 1 and x["only"] == 0); c_ = sum(1 for x in out if x["with"] == 0 and x["only"] == 1)
disc = b + c_
if disc:
    p = sum(math.comb(disc, k) for k in range(0, min(b, c_) + 1)) / (2 ** disc) * 2
    print(f"  paires discordantes : +{b} / -{c_} (McNemar exact p = {p:.4f})")
print(f"  longueur moyenne du resume : {sum(x['sumlen'] for x in out)/len(out):.0f} caracteres")
