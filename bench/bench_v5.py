#!/usr/bin/env python3
"""ANIMA v5 — expansion de requête par les termes rares des 3 meilleures lignes (BM25 2 passes).
LongMemEval oracle 500 + LoCoMo complet 1986, deepseek, SYS_B (réponse directe, sans abstention)."""
import json, math, re, sys, unicodedata, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, juge_prompt as JP
STOP = set("a an the and or but if of to in on at for with from by is are was were be been being am do does did have has had will would can could should may might this that these those it its he she they them his her their you your i me my we our as so not no up out about into over after before what when where who whom which how why".split())
SYS_B = "You answer from the CONTEXT in one short sentence."

def tok(s):
    s = unicodedata.normalize("NFD", (s or "").lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP and len(w) > 1]

def bm25_ctx(docs, df, n, avgdl, q, k=12, expand=0):
    qt = list(dict.fromkeys(tok(q)))
    def score(terms, w={}):
        sc = []
        for i, c in enumerate(docs):
            s = 0.0
            for t in terms:
                f = c.get(t, 0)
                if f: s += (w.get(t, 1.0)) * math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * sum(c.values()) / max(1, avgdl)))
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
        terms = qt + [w for w, _ in add[:expand]]
        sc = score(terms)
    return [i for s, i in sc[:k] if s > 0]

def ask(ctx, question):
    user = f"CONTEXT:\n{ctx}\n\nQuestion: {question}"
    payload = {"model": V.MODEL, "messages": [{"role": "system", "content": SYS_B}, {"role": "user", "content": user}],
               "temperature": 0, "max_tokens": 70, "reasoning": {"enabled": False}}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return "ERR"

def askj(p):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 5, "reasoning": {"enabled": False}, "messages": [{"role": "user", "content": p}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return ""

def f1(pred, gold):
    p, g = tok(pred), tok(gold)
    if not p or not g: return 0.0
    n = sum((Counter(p) & Counter(g)).values())
    if n == 0: return 0.0
    pr, rc = n / len(p), n / len(g); return 2 * pr * rc / (pr + rc)

# ---------- LongMemEval oracle 500 ----------
import pilote_lme as M
D = M.D
def prep_lme(q):
    lines = []
    for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
        day = date[:10].replace("/", "-")
        for t in sess:
            c = t.get("content") or ""
            lines.append(f"{day} — {t.get('role', '?')}: {c[:240]}")
    docs = [Counter(tok(l)) for l in lines]
    df = Counter()
    for d in docs: df.update(d.keys())
    return lines, docs, df, len(docs), sum(sum(d.values()) for d in docs) / max(1, len(docs))

def run_lme(q):
    lines, docs, df, n, avgdl = prep_lme(q)
    idx = bm25_ctx(docs, df, n, avgdl, q["question"], 12, expand=5)
    ctx = "\n".join(lines[i] for i in idx)
    r = {"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or "")}
    r["ans"] = ask(ctx, q["question"])
    o = askj(JP.prompt_for(r["type"], r["q"], r["gold"], r["ans"]))
    r["j"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
    return r

print("LME 500 (v5 expansion)…", flush=True)
out = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, r in enumerate(ex.map(run_lme, D), 1):
        out.append(r)
        if i % 100 == 0: print(f"… LME {i}/500", flush=True)
per = defaultdict(list)
for r in out: per[r["type"]].append(r["j"])
print("\n=== ANIMA v5 (expansion) — LongMemEval oracle 500 ===")
for c in sorted(per): print(f"  {c:28s} {sum(per[c])/len(per[c]):.2f} (n={len(per[c])})")
gl = sum(r["j"] for r in out) / len(out)
print(f"  GLOBAL : {gl:.3f} ({sum(r['j'] for r in out)}/{len(out)})")
json.dump({"global": round(gl, 3), "per_type": {c: round(sum(per[c])/len(per[c]), 3) for c in per}}, open(HERE / "lme_500_v5.json", "w"))

# ---------- LoCoMo complet 1986 ----------
D2 = json.loads((HERE / "locomo10.json").read_text())
from datetime import datetime
def prep_lc(conv):
    turns, i = [], 1
    while f"session_{i}" in conv["conversation"]:
        raw = conv["conversation"][f"session_{i}_date_time"]
        m = re.search(r"on (\d{1,2}) (\w+), (\d{4})", raw)
        dt = datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").strftime("%Y-%m-%d") if m else ""
        for t in conv["conversation"][f"session_{i}"]:
            if isinstance(t, dict) and t.get("text"):
                turns.append(f"{dt} — {t.get('speaker')}: {t['text'][:240]}")
        i += 1
    docs = [Counter(tok(l)) for l in turns]
    df = Counter()
    for d in docs: df.update(d.keys())
    return turns, docs, df, len(docs), sum(sum(d.values()) for d in docs) / max(1, len(docs))

tasks = []
for conv in D2:
    p = prep_lc(conv)
    for q in conv["qa"]:
        tasks.append({"p": p, "cat": int(q["category"]), "q": q["question"], "gold": str(q.get("answer") or q.get("adversarial_answer") or "")})
def run_lc(t):
    lines, docs, df, n, avgdl = t["p"]
    idx = bm25_ctx(docs, df, n, avgdl, t["q"], 12, expand=5)
    t["ans"] = ask("\n".join(lines[i] for i in idx), t["q"]); t.pop("p", None)
    t["f"] = round(f1(t["ans"], t["gold"]), 3); return t
print("\nLoCoMo 1986 (v5 expansion)…", flush=True)
out2 = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, r in enumerate(ex.map(run_lc, tasks), 1):
        out2.append(r)
        if i % 200 == 0: print(f"… LoCoMo {i}/1986", flush=True)
per2 = defaultdict(list)
for t in out2: per2[t["cat"]].append(t["f"])
print("\n=== ANIMA v5 (expansion) — LoCoMo complet 1986 ===")
for c in sorted(per2): print(f"  cat {c} (n={len(per2[c])}) : {sum(per2[c])/len(per2[c]):.3f}")
gl2 = sum(t["f"] for t in out2) / len(out2)
print(f"  GLOBAL F1 : {gl2:.3f}")
json.dump({"global": round(gl2, 3), "per_cat": {str(c): round(sum(per2[c])/len(per2[c]), 3) for c in per2}}, open(HERE / "locomo_v5_complet.json", "w"))
