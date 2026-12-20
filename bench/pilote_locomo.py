#!/usr/bin/env python3
"""Pilote ANIMA sur LoCoMo (benchmark public, anglais, 10 conversations, 1990 QA).

But : un premier chiffre honnête sur un banc public, sans prétendre au protocole
officiel. On prend la conversation 0 et un échantillon stratifié (6 questions
par catégorie). Deux systèmes, même lecteur local (MiniCPM5-2B, temp 0) :
  - ANIMA-LIKE : lignes datées (le jour de la session) + IDF lexical, top-6,
    consigne d'abstention (l'absence doit être dite) ;
  - BASELINE   : mêmes lignes SANS dates, top-6 par simple recouvrement de mots,
    sans consigne d'abstention.
Score : F1 sac-de-mots (ponctuation/casse/accents normalisés), et taux
d'abstention sur la catégorie 5 (adversariale, non répondable).
"""
import json, math, random, re, time, unicodedata, urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "locomo10.json").read_text())
LLM_URL = "http://127.0.0.1:8086/v1/chat/completions"
MODEL = "/Users/you/Projects/mlx-models/MiniCPM5-2B-MLX"
STOP = set("a an the and or but if of to in on at for with from by is are was were be been being am do does did have has had will would can could should may might this that these those it its he she they them his her their you your i me my we our as so not no up out about into over after before what when where who whom which how why did does do".split())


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


def top_idf(turns, df, n, q, k=12):
    qt = list(dict.fromkeys(tok(q)))
    out = []
    for i, t in enumerate(turns):
        c = Counter(tok(t["date"] + " " + t["text"]))
        s = sum(min(3, c[w]) * math.log(1 + n / max(1, df[w])) for w in qt if c.get(w))
        out.append((s, i))
    out.sort(reverse=True)
    return [turns[i] for s, i in out[:k] if s > 0]


def top_overlap(turns, n, q, k=6):
    qt = set(tok(q))
    out = []
    for i, t in enumerate(turns):
        s = len(qt & set(tok(t["text"])))
        out.append((s, i))
    out.sort(reverse=True)
    return [turns[i] for s, i in out[:k] if s > 0]


def appeler(ctx, question, abstention=True):
    sys = ("You answer ONLY from the CONTEXT. Answer in one short sentence, copying the "
           "exact fact from the context. If the context does not contain the answer, say: No information.")
    if not abstention:
        sys = "You answer from the CONTEXT in one short sentence."
    payload = {"model": MODEL, "messages": [{"role": "system", "content": sys},
               {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQuestion: {question}"}],
               "temperature": 0, "max_tokens": 80, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(LLM_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=120))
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
    random.seed(42)
    conv = D[0]
    turns = build(conv)
    df, n = idf_of(turns)
    by_cat = {}
    for q in conv["qa"]:
        by_cat.setdefault(q["category"], []).append(q)
    sample = []
    for cat in sorted(by_cat):
        qs = by_cat[cat][:]
        random.shuffle(qs)
        sample += qs[:6]
    tot = {"anima": [], "base": []}
    absten = {"anima": 0, "base": 0, "n5": 0}
    details = []
    for q in sample:
        qs = q["question"]
        ctx_a = "\n".join(f"{t['date']} — {t['speaker']}: {t['text'][:240]}" for t in top_idf(turns, df, n, qs))
        ctx_b = "\n".join(f"{t['speaker']}: {t['text'][:240]}" for t in top_overlap(turns, n, qs))
        ra = appeler(ctx_a, qs, True) if ctx_a else "No information."
        rb = appeler(ctx_b, qs, False) if ctx_b else "No information."
        gold = str(q.get("answer") or q.get("adversarial_answer") or "")
        fa, fb = f1(ra, gold), f1(rb, gold)
        tot["anima"].append(fa)
        tot["base"].append(fb)
        if int(q["category"]) == 5:
            absten["n5"] += 1
            absten["anima"] += int(bool(re.search(r"no information|not mention|no mention|cannot", ra.lower())))
            absten["base"] += int(bool(re.search(r"no information|not mention|no mention|cannot", rb.lower())))
        details.append({"cat": q["category"], "q": qs[:80], "gold": gold[:60],
                        "anima": ra[:90], "base": rb[:90], "f1_a": round(fa, 2), "f1_b": round(fb, 2)})
        print(f"c{q['category']} f1 A={fa:.2f} B={fb:.2f} | {qs[:70]}")
    from collections import defaultdict
    per = defaultdict(lambda: {"a": [], "b": []})
    for d in details:
        per[d["cat"]]["a"].append(d["f1_a"])
        per[d["cat"]]["b"].append(d["f1_b"])
    print("\n=== PILOTE LoCoMo (conv-0, 6 questions/catégorie) ===")
    for cat in sorted(per):
        print(f"  cat {cat} (n={len(per[cat]['a'])}) : ANIMA-LIKE F1 {sum(per[cat]['a'])/len(per[cat]['a']):.2f} · BASELINE F1 {sum(per[cat]['b'])/len(per[cat]['b']):.2f}")
    print(f"  GLOBAL : ANIMA-LIKE F1 {sum(tot['anima'])/len(tot['anima']):.2f} · BASELINE F1 {sum(tot['base'])/len(tot['base']):.2f}")
    print(f"  Abstentions cat5 : ANIMA-LIKE {absten['anima']}/{absten['n5']} · BASELINE {absten['base']}/{absten['n5']}")
    (HERE / "pilote_locomo_resultats.json").write_text(json.dumps(
        {"global": {k: round(sum(v)/len(v), 3) for k, v in tot.items()},
         "abstention": absten, "details": details}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
