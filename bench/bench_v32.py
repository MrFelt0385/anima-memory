#!/usr/bin/env python3
import json, re, sys, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
HERE = Path(__file__).resolve().parent
src = (HERE / "bench_v14.py").read_text()
pre = src.split('print("LME 500')[0]
g = {"__file__": str(HERE / "bench_v14.py"), "__name__": "v14"}
exec(compile(pre, "v14", "exec"), g)
_seg = src[src.index("D2 = json.loads"):src.index("tasks = []")]
exec(compile(_seg, "lc", "exec"), g)
raw_ask = g["raw_ask"]; ask = g["ask"]; f1 = g["f1"]; D = g["D"]; prep_lc = g["prep_lc"]; D2 = g["D2"]
assert isinstance(D2, list) and callable(prep_lc)
JP = g["JP"]
SYS_OBS = ("You are an observer. Read the transcript and output a compact dated observation log. One line per important fact, grouped by date, with a priority emoji: 🔴 important, 🟡 maybe important, 🟢 info only. Format: '- YYYY-MM-DD HH:MM 🔴 fact'. Keep every name, number, date and decision. Maximum 110 lines. No preamble, no conclusion.")
SYS_REF = "You are a reflector. Condense this observation log to its essential lines (max 120), keeping dates, numbers and every 🔴 item. Output only the lines."

import datetime as _dt3
def compact(obs, q=None):
    """Compression sans perte : dedoublonne, regroupe par date (entete unique + J-N = date de la question)."""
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
    """Le levier d'Archimede : le point d'appui = la date de la question, le bras = l'age des sessions."""
    qd = _d(q.get("question_date")); ds = [d for d in (_d(x) for x in (q.get("haystack_dates") or [])) if d]
    if not qd or not ds: return ""
    first, last = min(ds), max(ds)
    gap = (qd - last).days
    return (f"- La question est posee le {qd.isoformat()} ; la derniere session date du {last.isoformat()}"
            f" ({gap} jour(s) avant la question) ; la plus ancienne du {first.isoformat()}"
            f" ({(qd - first).days} jours avant) ; {len(ds)} sessions au total.")

def bass_lme(q):
    """La note de basse : la premiere phrase (ouverture) de CHAQUE session, datee."""
    sess = q.get("haystack_sessions") or []; dates = q.get("haystack_dates") or []
    try:
        order = sorted(range(len(sess)), key=lambda i: str(dates[i]) if i < len(dates) else "")
    except Exception:
        order = list(range(len(sess)))
    out, seen = [], set()
    for i in order:
        d = dates[i] if i < len(dates) else ""
        first = ""
        for t in sess[i]:
            c = (t.get("content") or "").strip()
            if c:
                first = " ".join(c.split())[:170]; break
        if not first: continue
        k = first.lower()[:80]
        if k in seen: continue
        seen.add(k)
        out.append(f"- {d} — {first}")
    return "\n".join(out)

def bass_lc(conv):
    """La note de basse LoCoMo : premiere ligne de chaque session, datee."""
    out, seen = [], set(); i = 1
    while f"session_{i}" in conv["conversation"]:
        dt = str(conv["conversation"].get(f"session_{i}_date_time", ""))
        first = ""
        for t in conv["conversation"][f"session_{i}"]:
            if isinstance(t, dict) and t.get("text"):
                first = " ".join(t["text"].split())[:150]; break
        if first:
            k = first.lower()[:70]
            if k not in seen:
                seen.add(k); out.append(f"- {dt} — {first}")
        i += 1
    return "\n".join(out)


PHI = 0.618
def recent_lme(q, cap=4944):
    """Voix fine : les dernieres sessions en texte EXACT (roles separes = contrepoint)."""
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

def recent_lc(conv, cap=4944):
    """Voix fine LoCoMo : la derniere session en texte exact (locuteur + texte)."""
    i = 1; sess = []
    while f"session_{i}" in conv["conversation"]:
        sess.append(i); i += 1
    if not sess: return "", 0
    out, tot = [], 0
    for k in reversed(sess):
        dt = str(conv["conversation"].get(f"session_{k}_date_time", ""))
        block = [f"### {dt}"]
        for t in conv["conversation"][f"session_{k}"]:
            if isinstance(t, dict) and t.get("text"):
                block.append(f"{t.get('speaker','?')}: {t['text'][:1200]}")
        b = "\n".join(block)
        if out and tot + len(b) > cap: break
        out.append(b); tot += len(b)
    return "\n\n".join(reversed(out)), tot

bm = g["bm25_idx"]; prep_lme = g["prep_lme"]
def run_lme(q):
    obs = compress(flat(q))
    lines, docs, df, n, avgdl = prep_lme(q)
    ii = bm(docs, df, n, avgdl, q["question"], 6, expand=5)
    top = "\n".join(lines[i] for i in ii)
    obs = compact(obs, q)[:3056]
    rec, _ = recent_lme(q)
    ful = fulcrum(q)
    olines = [l for l in obs.split("\n") if l.strip()]
    rappel = "\n".join(olines[-3:]) if olines else ""
    bas = bass_lme(q)
    ctx = ("## THEME — OBSERVATIONS (dates, priorite, J-N)\n" + obs
           + "\n\n## BASSE — OUVERTURES DE SESSION (1re phrase, datee)\n" + bas
           + "\n\n## LE LEVIER — REPERES DE TEMPS\n" + ful
           + "\n\n## VOIX FINE — SESSIONS RECENTES (texte exact, roles)\n" + rec
           + "\n\n## ECHOS — lignes brutes\n" + top
           + "\n\n## COLONNES D'ANGLE — les 3 derniers reperes (rappel)\n" + rappel)
    ans = ask(ctx, q["question"])
    o = raw_ask("", JP.prompt_for(q["question_type"], q["question"], str(q.get("answer") or ""), ans), 5)
    return {"type": q["question_type"], "j": 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0}
print("LME v32 observational…", flush=True)
out = []
with ThreadPoolExecutor(max_workers=10) as ex:
    for i, r in enumerate(ex.map(run_lme, D), 1):
        out.append(r)
        if i % 100 == 0: print(f"… LME {i}/500", flush=True)
per = defaultdict(list)
for r in out: per[r["type"]].append(r["j"])
print("=== ANIMA v32 (observational memory) — LongMemEval oracle 500 ===")
for c in sorted(per): print(f"  {c:28s} {sum(per[c])/len(per[c]):.2f} (n={len(per[c])})")
print(f"  GLOBAL : {sum(r['j'] for r in out)/len(out):.3f} ({sum(r['j'] for r in out)}/500)", flush=True)
# LoCoMo
print("LoCoMo v32 observational…", flush=True)
def run_lc(conv):
    lines, docs, df, n, avgdl = prep_lc(conv)
    obs = compact(compress("\n".join(lines)))
    rec, _ = recent_lc(conv)
    bas = bass_lc(conv)
    res = []
    for q in conv["qa"]:
        gold = str(q.get("answer") or q.get("adversarial_answer") or "")
        ii = bm(docs, df, n, avgdl, q["question"], 6, expand=5)
        ctx = ("## THEME — OBSERVATIONS\n" + obs + "\n\n## BASSE — OUVERTURES DE SESSION\n" + bas
               + "\n\n## VOIX FINE — DERNIERE SESSION (texte exact)\n" + rec
               + "\n\n## ECHOS — lignes brutes\n" + "\n".join(lines[i] for i in ii))
        ans = ask(ctx, q["question"])
        res.append((int(q["category"]), round(f1(ans, gold), 3)))
    return res
res = []
with ThreadPoolExecutor(max_workers=5) as ex:
    for r in ex.map(run_lc, D2):
        res += r
per = defaultdict(list)
for c, f in res: per[c].append(f)
print("=== ANIMA v32 (observational memory) — LoCoMo complet 1986 ===")
for c in sorted(per): print(f"  cat {c} (n={len(per[c])}) : {sum(per[c])/len(per[c]):.3f}")
print(f"  GLOBAL F1 : {sum(f for _, f in res)/len(res):.3f}")
