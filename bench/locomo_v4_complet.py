#!/usr/bin/env python3
"""ANIMA v4 — LoCoMo COMPLET (10 convs, 1986 q, deepseek) : lignes datées, BM25 top-12, réponse directe
(SYS_B, sans consigne d'abstention). Score F1 sac-de-mots (même juge que pilote_locomo_v3)."""
import json, math, re, sys, unicodedata, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V

D = json.loads((HERE / "locomo10.json").read_text())
STOP = set("a an the and or but if of to in on at for with from by is are was were be been being am do does did have has had will would can could should may might this that these those it its he she they them his her their you your i me my we our as so not no up out about into over after before what when where who whom which how why".split())
def tok(s):
    s = unicodedata.normalize("NFD", (s or "").lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP and len(w) > 1]
SYS_B = "You answer from the CONTEXT in one short sentence."

def prep(conv):
    turns = []; i = 1
    while f"session_{i}" in conv["conversation"]:
        raw = conv["conversation"][f"session_{i}_date_time"]
        m = re.search(r"on (\d{1,2}) (\w+), (\d{4})", raw)
        dt = datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").strftime("%Y-%m-%d") if m else ""
        for t in conv["conversation"][f"session_{i}"]:
            if isinstance(t, dict) and t.get("text"):
                turns.append({"date": dt, "speaker": t.get("speaker"), "text": t["text"]})
        i += 1
    docs = [Counter(tok(t["date"] + " " + t["text"])) for t in turns]
    df = Counter()
    for d in docs: df.update(d.keys())
    return {"turns": turns, "docs": docs, "df": df, "avgdl": sum(sum(d.values()) for d in docs) / max(1, len(docs)), "n": len(turns)}

def top(p, q, k=12):
    qt = list(dict.fromkeys(tok(q))); n = p["n"]; avgdl = p["avgdl"]; sc = []
    for i, c in enumerate(p["docs"]):
        s = 0.0
        for w in qt:
            f = c.get(w, 0)
            if f: s += math.log(1 + (n - p["df"][w] + 0.5) / (p["df"][w] + 0.5)) * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * sum(c.values()) / max(1, avgdl)))
        sc.append((s, i))
    sc.sort(reverse=True)
    return "\n".join(f"{p['turns'][i]['date']} — {p['turns'][i]['speaker']}: {p['turns'][i]['text'][:240]}" for s, i in sc[:k] if s > 0)

def ask(ctx, question):
    user = f"CONTEXT:\n{ctx}\n\nQuestion: {question}" if ctx else f"Question: {question}"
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

def f1(pred, gold):
    p, g = tok(pred), tok(gold)
    if not p or not g: return 0.0
    n = sum((Counter(p) & Counter(g)).values())
    if n == 0: return 0.0
    pr, rc = n / len(p), n / len(g); return 2 * pr * rc / (pr + rc)

tasks = []
for conv in D:
    p = prep(conv)
    for q in conv["qa"]:
        gold = str(q.get("answer") or q.get("adversarial_answer") or "")
        tasks.append({"p": p, "cat": int(q["category"]), "q": q["question"], "gold": gold})
print("questions:", len(tasks), flush=True)

def run(t):
    ctx = top(t["p"], t["q"], 12)
    ans = ask(ctx, t["q"])
    t.pop("p", None)
    t["ans"] = ans; t["f"] = round(f1(ans, t["gold"]), 3)
    return t

out = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, r in enumerate(ex.map(run, tasks), 1):
        out.append(r)
        if i % 100 == 0: print(f"… {i}/{len(tasks)}", flush=True)

per = defaultdict(list)
for t in out: per[t["cat"]].append(t["f"])
print("\n=== ANIMA v4 — LoCoMo complet (1986 q) — deepseek ===")
for c in sorted(per): print(f"  cat {c} (n={len(per[c])}) : {sum(per[c])/len(per[c]):.3f}")
print(f"  GLOBAL F1 : {sum(t['f'] for t in out)/len(out):.3f} ({len(out)} q)")
(HERE / "locomo_v4_complet.json").write_text(json.dumps({"global": round(sum(t['f'] for t in out)/len(out), 3),
    "per_cat": {str(c): round(sum(per[c])/len(per[c]), 3) for c in per}, "n": len(out)}, ensure_ascii=False))
