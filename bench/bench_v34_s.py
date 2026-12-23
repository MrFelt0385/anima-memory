#!/usr/bin/env python3
"""LongMemEval **S** (haystack complet, 54 sessions/q) avec le pipeline **v34**.

Échantillon stratifié : N par type (défaut 10 → 60 questions), pour un chiffre
comparable a Mastra/Zep sans passer 500 questions (coût ~6-10 appels/q).
Usage : python3 bench_v34_s.py [N_PAR_TYPE]
Écrit bench_v34_s_sortie.txt + bench_v34_s_resultats.json
"""
import json, re, sys, datetime as _dt
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

HERE = Path(__file__).resolve().parent
src = (HERE / "bench_v14.py").read_text()
pre = src.split('print("LME 500')[0]
g = {"__file__": str(HERE / "bench_v14.py"), "__name__": "v14"}
exec(compile(pre, "v14", "exec"), g)
raw_ask = g["raw_ask"]; ask = g["ask"]; JP = g["JP"]; bm25_idx = g["bm25_idx"]; prep_lme = g["prep_lme"]

S_FILE = Path.home() / ".hermes/profiles/prompt-engineer/cache/scratch/longmemeval_s.json"
D = json.loads(S_FILE.read_text())

SYS_OBS = ("You are an observer. Read the transcript and output a compact dated observation log. "
           "One line per important fact, grouped by date, with a priority emoji: 🔴 important, 🟡 to verify, 🟢 info. "
           "Output only the lines.")
SYS_REF = "You are a reflector. Condense this observation log to its essential lines (max 120), keeping dates, numbers and every 🔴 item. Output only the lines."

def compact(obs, q=None):
    qd = None
    if q:
        m = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})", str(q.get("question_date") or ""))
        if m:
            try: qd = _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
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
            try: tag = f" J-{(qd - _dt.date(int(d[:4]), int(d[5:7]), int(d[8:10]))).days}"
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
    try: return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except Exception: return None

def fulcrum(q):
    qd = _d(q.get("question_date")); ds = [d for d in (_d(x) for x in (q.get("haystack_dates") or [])) if d]
    if not qd or not ds: return ""
    first, last = min(ds), max(ds); gap = (qd - last).days
    listed = " ; ".join(f"{d.isoformat()} (J-{(qd - d).days})" for d in sorted(ds))
    return (f"- La question est posee le {qd.isoformat()} ; la derniere session date du {last.isoformat()}"
            f" ({gap} jour(s) avant la question) ; la plus ancienne du {first.isoformat()}"
            f" ({(qd - first).days} jours avant) ; {len(ds)} sessions au total."
            f"\n- Toutes les dates de session (J-N = jours avant la question) : {listed}")

def recent_lme(q, cap=4944):
    sess = q.get("haystack_sessions") or []; dates = q.get("haystack_dates") or []
    try: order = sorted(range(len(sess)), key=lambda i: str(dates[i]) if i < len(dates) else "")
    except Exception: order = list(range(len(sess)))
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

def run_lme(q):
    obs = compress(flat(q))
    lines, docs, df, n, avgdl = prep_lme(q)
    ii = bm25_idx(docs, df, n, avgdl, q["question"], 6, expand=5)
    top = "\n".join(lines[i] for i in ii)
    obs = compact(obs, q)[:3056]
    rec, _ = recent_lme(q)
    olines = [l for l in obs.split("\n") if l.strip()]
    rappel = "\n".join(olines[-3:]) if olines else ""
    ctx = ("## THEME — OBSERVATIONS (dates, priorite, J-N)\n" + obs
           + "\n\n## LE LEVIER — REPERES DE TEMPS\n" + fulcrum(q)
           + "\n\n## VOIX FINE — SESSIONS RECENTES (texte exact, roles)\n" + rec
           + "\n\n## ECHOS — lignes brutes\n" + top
           + "\n\n## COLONNES D'ANGLE — les 3 derniers reperes (rappel)\n" + rappel)
    ans = ask(ctx, q["question"])
    o = raw_ask("", JP.prompt_for(q["question_type"], q["question"], str(q.get("answer") or ""), ans), 5)
    return {"type": q["question_type"], "j": 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0}

def main():
    per_type = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    by = defaultdict(list)
    for q in D: by[q["question_type"]].append(q)
    sample = []
    for t in sorted(by):
        sample += by[t][:per_type]
    print(f"Échantillon : {len(sample)} questions ({per_type}/type, {len(by)} types)", flush=True)
    out = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(run_lme, sample), 1):
            out.append(r)
            if i % 10 == 0: print(f"… {i}/{len(sample)}", flush=True)
    per = defaultdict(list)
    for r in out: per[r["type"]].append(r["j"])
    lines = [f"=== ANIMA v34 — LongMemEval S (haystack complet) — échantillon {len(sample)} ({per_type}/type) ==="]
    for c in sorted(per): lines.append(f"  {c:28s} {sum(per[c])/len(per[c]):.2f} (n={len(per[c])})")
    glob = sum(r["j"] for r in out) / len(out)
    lines.append(f"  GLOBAL : {glob:.3f} ({sum(r['j'] for r in out)}/{len(out)})")
    txt = "\n".join(lines)
    (HERE / "bench_v34_s_sortie.txt").write_text(txt + "\n")
    (HERE / "bench_v34_s_resultats.json").write_text(json.dumps({"n": len(sample), "per_type": per_type, "global": glob, "rows": out}, ensure_ascii=False))
    print(txt)

if __name__ == "__main__":
    main()
