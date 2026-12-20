#!/usr/bin/env python3
"""LoCoMo complet (échantillon stratifié large) — 3 régimes, lecteur local MiniCPM5-2B.

10 conversations × 3 questions/catégorie = ~150 questions, 3 systèmes :
  - ANIMA   : lignes datées (jour de session) + IDF top-K (12) + consigne d'abstention ;
  - RAG BRUT: mêmes lignes sans dates, même IDF top-6, sans consigne d'abstention ;
  - SANS MÉMOIRE : pas de contexte du tout (le modèle répond de lui-même).
Score : F1 sac-de-mots ; abstention sur catégorie 5 (non répondable).
"""
import json, math, random, re, unicodedata, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import config as CFG

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "locomo10.json").read_text())
LLM_URL = "http://127.0.0.1:8086/v1/chat/completions"
MODEL = "/Users/you/Projects/mlx-models/MiniCPM5-2B-MLX"
STOP = set("a an the and or but if of to in on at for with from by is are was were be been being am do does did have has had will would can could should may might this that these those it its he she they them his her their you your i me my we our as so not no up out about into over after before what when where who whom which how why".split())


def tok(s):
    s = unicodedata.normalize("NFD", (s or "").lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP and len(w) > 1]


def build(conv):
    turns, i = [], 1
    while f"session_{i}" in conv["conversation"]:
        raw = conv["conversation"][f"session_{i}_date_time"]
        m = re.search(r"on (\d{1,2}) (\w+), (\d{4})", raw)
        dt = datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").strftime("%Y-%m-%d") if m else ""
        for t in conv["conversation"][f"session_{i}"]:
            if isinstance(t, dict) and t.get("text"):
                turns.append({"id": t.get("dia_id"), "date": dt, "speaker": t.get("speaker"), "text": t["text"]})
        i += 1
    return turns


def idf_of(turns):
    df = Counter()
    for t in turns:
        df.update(set(tok(t["date"] + " " + t["text"])))
    return df, len(turns)


def top_idf(turns, df, n, q, k=None):
    k = CFG.TOP_K if k is None else k
    qt = list(dict.fromkeys(tok(q)))
    out = []
    for i, t in enumerate(turns):
        c = Counter(tok(t["date"] + " " + t["text"]))
        s = sum(min(3, c[w]) * math.log(1 + n / max(1, df[w])) for w in qt if c.get(w))
        out.append((s, i))
    out.sort(reverse=True)
    return [turns[i] for s, i in out[:k] if s > 0]


SYS_A = ("You answer ONLY from the CONTEXT. Answer in one short sentence, copying the exact fact "
         "from the context. The lines start with their date. If the context does not contain the "
         "answer, say: No information.")
SYS_B = "You answer from the CONTEXT in one short sentence."
SYS_C = "Answer in one short sentence."
RE_ABS = re.compile(r"no information|not mention|no mention|cannot|don't know|do not know")


def ask(ctx, question, system):
    user = f"CONTEXT:\n{ctx}\n\nQuestion: {question}" if ctx else f"Question: {question}"
    payload = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "temperature": 0, "max_tokens": 70, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(LLM_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=180))
    return (r["choices"][0]["message"].get("content") or "").strip()


def f1(pred, gold):
    p, g = tok(pred), tok(gold)
    if not p or not g:
        return 0.0
    n = sum((Counter(p) & Counter(g)).values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def main():
    random.seed(7)
    tasks = []
    for conv in D:
        turns = build(conv)
        df, n = idf_of(turns)
        by_cat = defaultdict(list)
        for q in conv["qa"]:
            by_cat[int(q["category"])].append(q)
        for cat, qs in by_cat.items():
            qs = qs[:]
            random.shuffle(qs)
            for q in qs[:3]:
                gold = str(q.get("answer") or q.get("adversarial_answer") or "")
                ctx_a = "\n".join(f"{t['date']} — {t['speaker']}: {t['text'][:240]}" for t in top_idf(turns, df, n, q["question"]))
                ctx_b = "\n".join(f"{t['speaker']}: {t['text'][:240]}" for t in top_idf(turns, df, n, q["question"]))
                tasks.append({"conv": conv.get("sample_id", "?"), "cat": cat, "q": q["question"], "gold": gold,
                              "qa": ctx_a, "qb": ctx_b})

    def run(t):
        t["a"] = ask(t["qa"], t["q"], SYS_A) if t["qa"] else "No information."
        t["b"] = ask(t["qb"], t["q"], SYS_B) if t["qb"] else "No information."
        t["c"] = ask("", t["q"], SYS_C)
        t["fa"] = round(f1(t["a"], t["gold"]), 3)
        t["fb"] = round(f1(t["b"], t["gold"]), 3)
        t["fc"] = round(f1(t["c"], t["gold"]), 3)
        return t

    done = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(run, tasks), 1):
            done.append(r)
            with open(HERE / "locomo_full_lignes.jsonl", "a", encoding="utf-8") as fj:
                fj.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 25 == 0:
                print(f"… {i}/{len(tasks)}", flush=True)

    per = defaultdict(lambda: {"a": [], "b": [], "c": []})
    ab = {"a": 0, "b": 0, "c": 0, "n5": 0}
    for t in done:
        for k in "abc":
            per[t["cat"]][k].append(t["f" + k])
        if t["cat"] == 5:
            ab["n5"] += 1
            for k in "abc":
                ab[k] += int(bool(RE_ABS.search(t[k].lower())))
    print("\n=== LoCoMo — échantillon stratifié (10 conversations, 3 q/catégorie) ===")
    print(f"questions : {len(done)}")
    for cat in sorted(per):
        print(f"  cat {cat} (n={len(per[cat]['a'])}) : ANIMA {sum(per[cat]['a'])/len(per[cat]['a']):.3f} · RAG BRUT {sum(per[cat]['b'])/len(per[cat]['b']):.3f} · SANS MÉMOIRE {sum(per[cat]['c'])/len(per[cat]['c']):.3f}")
    g = {k: round(sum(sum(per[c][k]) for c in per) / len(done), 3) for k in "abc"}
    print(f"  GLOBAL F1 : ANIMA {g['a']} · RAG BRUT {g['b']} · SANS MÉMOIRE {g['c']}")
    print(f"  Abstention cat5 : ANIMA {ab['a']}/{ab['n5']} · RAG BRUT {ab['b']}/{ab['n5']} · SANS MÉMOIRE {ab['c']}/{ab['n5']}")
    (HERE / "locomo_full_resultats.json").write_text(json.dumps({"global": g, "abstention": ab, "details": done}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
