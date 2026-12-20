#!/usr/bin/env python3
"""Pilote LongMemEval (oracle, 500 questions → 10 par type), 3 régimes.

Univers : les sessions de l'oracle (preuve seulement), lignes datées « date — role: texte ».
  - ANIMA   : IDF top-K (config.TOP_K, 12 par défaut) + dates + consigne d'abstention ;
  - RAG BRUT: mêmes lignes sans dates, sans consigne d'abstention ;
  - SANS MÉMOIRE : aucun contexte.
Score : F1 sac-de-mots (approximation du juge officiel).
"""
import json, math, random, re, unicodedata, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import config as CFG

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "longmemeval_oracle.json").read_text())
LLM_URL = "http://127.0.0.1:8086/v1/chat/completions"
MODEL = "/Users/you/Projects/mlx-models/MiniCPM5-2B-MLX"
STOP = set("a an the and or but if of to in on at for with from by is are was were be been being am do does did have has had will would can could should may might this that these those it its he she they them his her their you your i me my we our as so not no up out about into over after before what when where who whom which how why".split())


def tok(s):
    s = unicodedata.normalize("NFD", (s or "").lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP and len(w) > 1]


def f1(pred, gold):
    p, g = tok(pred), tok(gold)
    if not p or not g:
        return 0.0
    n = sum((Counter(p) & Counter(g)).values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


SYS_A = ("You answer ONLY from the CONTEXT. Answer in one short sentence, copying the exact fact "
         "from the context. The lines start with their date. If the context does not contain the "
         "answer, say: No information.")
SYS_B = "You answer from the CONTEXT in one short sentence."
SYS_C = "Answer in one short sentence."
RE_ABS = re.compile(r"no information|not mention|no mention|cannot|don't know|do not know|unknown")


def ask(ctx, question, system):
    user = f"CONTEXT:\n{ctx}\n\nQuestion: {question}" if ctx else f"Question: {question}"
    payload = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "temperature": 0, "max_tokens": 70, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(LLM_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=180))
    return (r["choices"][0]["message"].get("content") or "").strip()


def main():
    random.seed(7)
    by_type = defaultdict(list)
    for q in D:
        by_type[q["question_type"]].append(q)
    sample = []
    for t, qs in by_type.items():
        qs = qs[:]
        random.shuffle(qs)
        sample += qs[:10]
    tasks = []
    for q in sample:
        lines = []
        for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
            day = date[:10].replace("/", "-")
            for turn in sess:
                c = (turn.get("content") or "")
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c})
        import retrieval
        top = retrieval.top_lines(lines, q["question"])
        tasks.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""),
                      "ctx_a": "\n".join(f"{l['date']} — {l['role']}: {l['text'][:240]}" for l in top),
                      "ctx_b": "\n".join(f"{l['role']}: {l['text'][:240]}" for l in top)})

    def run(t):
        t["a"] = ask(t["ctx_a"], t["q"], SYS_A) if t["ctx_a"] else "No information."
        t["b"] = ask(t["ctx_b"], t["q"], SYS_B) if t["ctx_b"] else "No information."
        t["c"] = ask("", t["q"], SYS_C)
        for k in "abc":
            t["f" + k] = round(f1(t[k], t["gold"]), 3)
        return t

    done = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(run, tasks), 1):
            done.append(r)
            if i % 20 == 0:
                print(f"… {i}/{len(tasks)}", flush=True)

    per = defaultdict(lambda: {"a": [], "b": [], "c": []})
    for t in done:
        for k in "abc":
            per[t["type"]][k].append(t["f" + k])
    print("\n=== LongMemEval oracle — 10 questions/type ===")
    print(f"questions : {len(done)}")
    for ty in sorted(per):
        print(f"  {ty:28s} (n={len(per[ty]['a'])}) : ANIMA {sum(per[ty]['a'])/len(per[ty]['a']):.3f} · RAG BRUT {sum(per[ty]['b'])/len(per[ty]['b']):.3f} · SANS MÉMOIRE {sum(per[ty]['c'])/len(per[ty]['c']):.3f}")
    g = {k: round(sum(sum(per[c][k]) for c in per) / len(done), 3) for k in "abc"}
    print(f"  GLOBAL F1 : ANIMA {g['a']} · RAG BRUT {g['b']} · SANS MÉMOIRE {g['c']}")
    (HERE / "longmemeval_pilote_resultats.json").write_text(json.dumps({"global": g, "details": done}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
