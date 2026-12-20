#!/usr/bin/env python3
"""Epreuve de l'« influence » : (A) sans contexte = l'a-priori du modele ; (B) contexte BM25 12 ; (C) le lecteur ne garde que les lignes qu'il declare avoir utilisees."""
import json, math, random, re, sys, unicodedata, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, juge_prompt as JP
STOP = set("a an the and or but if of to in on at for with from by is are was were be been being am do does did have has had will would can could should may might this that these those it its he she they them his her their you your i me my we our as so not no up out about into over after before what when where who whom which how why".split())
SYS_B = ("You answer from the CONTEXT in one short sentence. Statements the user made about themselves are authoritative facts. "
         "When facts conflict, the most recent one by date/time wins.")
SYS_NC = "You answer from memory in one short sentence. If you do not know, say I don't know."
SYS_I = ("You are given a QUESTION and numbered CONTEXT lines. Reply ONLY with the numbers of the lines you actually used to answer, comma-separated. No words.")
def tok(s):
    s = unicodedata.normalize("NFD", (s or "").lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP and len(w) > 1]
def bm25_idx(docs, df, n, avgdl, q, k=12, expand=0):
    qt = list(dict.fromkeys(tok(q)))
    def score(terms):
        sc = []
        for i, c in enumerate(docs):
            s = 0.0
            for t in terms:
                f = c.get(t, 0)
                if f: s += math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * sum(c.values()) / max(1, avgdl)))
            sc.append((s, i))
        sc.sort(reverse=True); return sc
    sc = score(qt)
    if expand:
        add = []
        for s, i in sc[:3]:
            if s <= 0: break
            for w, cnt in docs[i].items():
                if w not in qt and w not in add and df[w] <= 0.15 * n and len(w) > 3 and not w.isdigit():
                    add.append((w, cnt))
        add.sort(key=lambda x: -x[1] * math.log(1 + n / max(1, df[x[0]])))
        sc = score(qt + [w for w, _ in add[:expand]])
    return [i for s, i in sc[:k] if s > 0]
def raw_ask(system, user, mt=70):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    p = {"model": V.MODEL, "temperature": 0, "max_tokens": mt, "reasoning": {"enabled": False}, "messages": msgs}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(p).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120, context=V.CTX)); return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return ""
import pilote_lme as M
D = M.D[:60]
def prep_lme(q):
    lines = []
    for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
        day = date.replace("/", "-")
        for t in sess: lines.append(f"{day} — {t.get('role', '?')}: {(t.get('content') or '')[:240]}")
    docs = [Counter(tok(l)) for l in lines]; df = Counter()
    for d in docs: df.update(d.keys())
    return lines, docs, df, len(docs), sum(sum(d.values()) for d in docs) / max(1, len(docs))
def judge(q, ans):
    o = raw_ask("", JP.prompt_for(q["question_type"], q["question"], str(q.get("answer") or ""), ans), 5)
    return 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
import datetime as _dt
def _pd(x):
    m = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})(?:[ T(](\d{2}):(\d{2}))?", str(x or ""))
    if not m: return None
    try: return _dt.datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4) or 0), int(m.group(5) or 0))
    except Exception: return None
QD = _pd(D[0].get("question_date") or D[0].get("questionDate") or "")
print("question_date:", D[0].get("question_date"), "->", QD, "| keys:", [k for k in D[0] if "date" in k.lower()])
def _withage(ctx, q):
    qd = _pd(q.get("question_date") or "")
    if not qd: return ctx
    out = []
    for l in ctx.split("\n"):
        d = _pd(l)
        out.append(f"{l} [{(qd - d).days}d before question]" if d else l)
    return "\n".join(out)
def run(q):
    lines, docs, df, n, avgdl = prep_lme(q)
    ii = bm25_idx(docs, df, n, avgdl, q["question"], 12, expand=5)
    ctx = "\n".join(lines[i] for i in ii)
    qq = q["question"]
    a_nc = raw_ask(SYS_NC, qq, 70); j_nc = judge(q, a_nc)
    a_b = raw_ask(SYS_B, f"CONTEXT:\n{_withage(ctx, q)}\n\nQuestion: {qq}", 70); j_b = judge(q, a_b)
    num = "\n".join(f"[{k+1}] {l}" for k, l in enumerate(ctx.split("\n")))
    o = raw_ask(SYS_I, f"QUESTION: {qq}\n\nCONTEXT:\n{num}", 40)
    sel = sorted(set(int(x) for x in re.findall(r"\d+", o) if 1 <= int(x) <= len(ii)))
    ctx_s = "\n".join(ctx.split("\n")[k-1] for k in sel) if sel else ctx
    a_s = raw_ask(SYS_B, f"CONTEXT:\n{ctx_s}\n\nQuestion: {qq}", 70); j_s = judge(q, a_s)
    return {"t": q["question_type"], "j_nc": j_nc, "j_b": j_b, "j_s": j_s, "n": len(ii), "ns": len(sel) or len(ii),
            "chg": int((a_nc or "").lower()[:60] != (a_b or "").lower()[:60]), "tok_b": len(ctx)//4, "tok_s": len(ctx_s)//4}
res = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(run, D): res.append(r)
na = lambda k: sum(r[k] for r in res) / len(res)
print("v13a : age relatif a la DATE DE LA QUESTION, n =", len(res))
print(f"A sans contexte (a-priori)  : {na('j_nc'):.3f} ({sum(r['j_nc'] for r in res)})")
print(f"B BM25 top-12 plein         : {na('j_b'):.3f} ({sum(r['j_b'] for r in res)})")
print(f"C influence (lignes citees) : {na('j_s'):.3f} ({sum(r['j_s'] for r in res)})  lignes gardees moy {sum(r['ns'] for r in res)/len(res):.1f}/12, tokens {sum(r['tok_s'] for r in res)/max(1,sum(r['tok_b'] for r in res)):.0%}")
print(f"a-priori qui change avec le contexte (surprise) : {sum(r['chg'] for r in res)/len(res):.3f}")
per = defaultdict(list)
for r in res: per[r["t"]].append((r["j_nc"], r["j_b"], r["j_s"]))
for k in sorted(per): print(f"  {k:28s} nc {sum(x[0] for x in per[k])/len(per[k]):.2f} B {sum(x[1] for x in per[k])/len(per[k]):.2f} C {sum(x[2] for x in per[k])/len(per[k]):.2f} (n={len(per[k])})")
json.dump(res, open(HERE / "influence_test_age.json", "w"))
