#!/usr/bin/env python3
"""Portage ANIMA v3 sur LoCoMo (147 q, 10 convs, strate 3 q/cat, seed 7) — deepseek-v4.1-flash.
Bras : ANIMA-V3 (BM25 top-12, lignes datées, consigne d'abstention) · ANIMA-V3+EMO (BM25 × (1+0,3·saillance))
       · RAG BRUT (BM25 top-6, sans dates, sans abstention) · SANS MÉMOIRE.
Score : F1 sac-de-mots ; abstention sur catégorie 5."""
import json, math, random, re, sys, urllib.request, unicodedata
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

EMO = set("love hate happy sad angry afraid scared wonderful amazing terrible awful died death cancer accident wedding married divorce promotion fired lost won excited worried proud baby born hospital money debt gift surprise shocked anniversary funeral broke heart".split())
def salience(s):
    w = set(tok(s)); e = len(w & EMO)
    marks = min(3, len(re.findall(r"[!?]", s))); caps = sum(c.isupper() for c in s) / max(1, sum(c.isalpha() for c in s))
    return round(min(1.0, 0.3 * e + 0.15 * marks + 0.5 * caps), 2)

def build(conv):
    turns, i = [], 1
    while f"session_{i}" in conv["conversation"]:
        raw = conv["conversation"][f"session_{i}_date_time"]
        m = re.search(r"on (\d{1,2}) (\w+), (\d{4})", raw)
        dt = datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").strftime("%Y-%m-%d") if m else ""
        for t in conv["conversation"][f"session_{i}"]:
            if isinstance(t, dict) and t.get("text"):
                turns.append({"date": dt, "speaker": t.get("speaker"), "text": t["text"]})
        i += 1
    return turns

def bm25(turns, q, k=12, boost=None):
    n = len(turns); docs = [tok(t["date"] + " " + t["text"]) for t in turns]
    df = Counter()
    for d in docs: df.update(set(d))
    avgdl = sum(len(d) for d in docs) / max(1, n); qt = list(dict.fromkeys(tok(q)))
    sc = []
    for i, d in enumerate(docs):
        c = Counter(d); s = 0.0
        for w in qt:
            f = c.get(w, 0)
            if f: s += math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * len(d) / max(1, avgdl)))
        if boost: s *= boost(turns[i])
        sc.append((s, i))
    sc.sort(reverse=True)
    return [turns[i] for s, i in sc[:k] if s > 0]

SYS_A = ("You answer ONLY from the CONTEXT. Answer in one short sentence, copying the exact fact "
         "from the context. The lines start with their date. If the context does not contain the "
         "answer, say: No information.")
SYS_B = "You answer from the CONTEXT in one short sentence."
SYS_C = "Answer in one short sentence."
RE_ABS = re.compile(r"no information|not mention|no mention|cannot|don't know|do not know")

def ask(ctx, question, system):
    user = f"CONTEXT:\n{ctx}\n\nQuestion: {question}" if ctx else f"Question: {question}"
    payload = {"model": V.MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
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
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)

random.seed(7)
tasks = []
for conv in D:
    turns = build(conv)
    by_cat = defaultdict(list)
    for q in conv["qa"]: by_cat[int(q["category"])].append(q)
    for cat, qs in by_cat.items():
        qs = list(qs); random.shuffle(qs)
        for q in qs[:3]:
            gold = str(q.get("answer") or q.get("adversarial_answer") or "")
            ctx_a = "\n".join(f"{t['date']} — {t['speaker']}: {t['text'][:240]}" for t in bm25(turns, q["question"], 12))
            ctx_e = "\n".join(f"{t['date']} — {t['speaker']}: {t['text'][:240]}" for t in bm25(turns, q["question"], 12, boost=lambda t: 1 + 0.3 * salience(t["text"])))
            ctx_b = "\n".join(f"{t['speaker']}: {t['text'][:240]}" for t in bm25(turns, q["question"], 6))
            tasks.append({"conv": conv.get("sample_id", "?"), "cat": cat, "q": q["question"], "gold": gold,
                          "qa": ctx_a, "qe": ctx_e, "qb": ctx_b})
print("questions:", len(tasks), flush=True)

def run(t):
    t["a"] = ask(t["qa"], t["q"], SYS_A) if t["qa"] else "No information."
    t["e"] = ask(t["qe"], t["q"], SYS_A) if t["qe"] else "No information."
    t["b"] = ask(t["qb"], t["q"], SYS_B) if t["qb"] else "No information."
    t["c"] = ask("", t["q"], SYS_C)
    for k in "aebc": t["f" + k] = round(f1(t[k], t["gold"]), 3)
    return t

done = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, r in enumerate(ex.map(run, tasks), 1):
        done.append(r)
        if i % 25 == 0: print(f"… {i}/{len(tasks)}", flush=True)

per = defaultdict(lambda: defaultdict(list)); ab = {"a": 0, "e": 0, "b": 0, "c": 0, "n5": 0}
for t in done:
    for k in "aebc": per[t["cat"]][k].append(t["f" + k])
    if t["cat"] == 5:
        ab["n5"] += 1
        for k in "aebc": ab[k] += int(bool(RE_ABS.search(t[k].lower())))
print("\n=== LoCoMo 147 q — deepseek — portage ANIMA v3 ===")
for cat in sorted(per):
    print(f"  cat {cat} (n={len(per[cat]['a'])}) : ANIMA-V3 {sum(per[cat]['a'])/len(per[cat]['a']):.3f} · +EMO {sum(per[cat]['e'])/len(per[cat]['e']):.3f} · RAG BRUT {sum(per[cat]['b'])/len(per[cat]['b']):.3f} · SANS MÉMOIRE {sum(per[cat]['c'])/len(per[cat]['c']):.3f}")
g = {k: round(sum(sum(per[c][k]) for c in per) / len(done), 3) for k in "aebc"}
print(f"  GLOBAL F1 : ANIMA-V3 {g['a']} · ANIMA-V3+EMO {g['e']} · RAG BRUT {g['b']} · SANS MÉMOIRE {g['c']}")
print(f"  Abstention cat5 : ANIMA-V3 {ab['a']}/{ab['n5']} · +EMO {ab['e']}/{ab['n5']} · RAG BRUT {ab['b']}/{ab['n5']} · SANS MÉMOIRE {ab['c']}/{ab['n5']}")
(HERE / "locomo_v3_resultats.json").write_text(json.dumps({"global": g, "abstention": ab, "details": done}, ensure_ascii=False))
