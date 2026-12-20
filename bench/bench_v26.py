#!/usr/bin/env python3
import json, re, urllib.request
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
def raw_ask_t(system, user, mt=1800, temp=0.7):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    payload = {"model": g["V"].MODEL, "temperature": temp, "max_tokens": mt, "reasoning": {"enabled": False}, "messages": msgs}
    req = urllib.request.Request(g["V"].BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + g["V"].KEY})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=120, context=g["V"].CTX))
        return (r["choices"][0]["message"].get("content") or "").strip()
    except Exception:
        return ""
def compress_e(txt):
    a = compress(txt)
    chunks = [txt[i:i+60000] for i in range(0, len(txt), 60000)] or [""]
    b = "\n".join(p for p in (raw_ask_t(SYS_OBS, c, 1800, 0.7) for c in chunks) if p)
    seen, out = set(), []
    for l in (a + "\n" + b).split("\n"):
        k = re.sub(r"\s+", " ", l.strip().lower())
        if not k or k in seen: continue
        seen.add(k); out.append(l.strip())
    obs = "\n".join(out)
    if len(obs) > 30000:
        obs = raw_ask(SYS_REF, obs[:60000], 2500)
    return obs

bm = g["bm25_idx"]; prep_lme = g["prep_lme"]
def run_lme(q):
    obs = compress_e(flat(q))
    lines, docs, df, n, avgdl = prep_lme(q)
    ii = bm(docs, df, n, avgdl, q["question"], 6, expand=5)
    top = "\n".join(lines[i] for i in ii)
    obs = compact(obs, q)
    ans = ask(obs + "\n\n" + top, q["question"])
    o = raw_ask("", JP.prompt_for(q["question_type"], q["question"], str(q.get("answer") or ""), ans), 5)
    return {"type": q["question_type"], "j": 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0}
print("LME v26 observational…", flush=True)
out = []
with ThreadPoolExecutor(max_workers=10) as ex:
    for i, r in enumerate(ex.map(run_lme, D), 1):
        out.append(r)
        if i % 100 == 0: print(f"… LME {i}/500", flush=True)
per = defaultdict(list)
for r in out: per[r["type"]].append(r["j"])
print("=== ANIMA v26 (observational memory) — LongMemEval oracle 500 ===")
for c in sorted(per): print(f"  {c:28s} {sum(per[c])/len(per[c]):.2f} (n={len(per[c])})")
print(f"  GLOBAL : {sum(r['j'] for r in out)/len(out):.3f} ({sum(r['j'] for r in out)}/500)", flush=True)
# LoCoMo
print("LoCoMo v26 observational…", flush=True)
def run_lc(conv):
    lines, docs, df, n, avgdl = prep_lc(conv)
    obs = compact(compress_e("\n".join(lines)))
    res = []
    for q in conv["qa"]:
        gold = str(q.get("answer") or q.get("adversarial_answer") or "")
        ii = bm(docs, df, n, avgdl, q["question"], 6, expand=5)
        ctx = obs + "\n\n" + "\n".join(lines[i] for i in ii)
        ans = ask(ctx, q["question"])
        res.append((int(q["category"]), round(f1(ans, gold), 3)))
    return res
res = []
with ThreadPoolExecutor(max_workers=5) as ex:
    for r in ex.map(run_lc, D2):
        res += r
per = defaultdict(list)
for c, f in res: per[c].append(f)
print("=== ANIMA v26 (observational memory) — LoCoMo complet 1986 ===")
for c in sorted(per): print(f"  cat {c} (n={len(per[c])}) : {sum(per[c])/len(per[c]):.3f}")
print(f"  GLOBAL F1 : {sum(f for _, f in res)/len(res):.3f}")
