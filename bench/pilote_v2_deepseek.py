#!/usr/bin/env python3
"""Bancs publics v2 — politique de réponse corrigée (inférence/calcul autorisés),
lecteur deepseek-v4.1-flash-1214 (API Nous, OAuth de la passerelle).

Configs par question, même contexte ANIMA daté (ctx_a) ou RAG brut (ctx_b) :
  old  : ancienne politique stricte (« copie le fait exact, sinon No information »)
  new  : politique corrigée — abstenir seulement si le contexte ne contient rien ;
         calculer/déduire autorisé à partir des dates et faits ; le fait le plus récent gagne
  newb : RAG brut (sans dates) + politique « réponds en une phrase » (peut déduire)
"""
import json, re, math, ssl, random, sys, threading, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_locomo_full as L
import pilote_lme as M
import config as CFG

AUTH = json.loads((Path.home() / ".hermes/auth.json").read_text())
_NOUS = AUTH["providers"]["nous"]
KEY = _NOUS.get("agent_key") or _NOUS.get("access_token")
BASE = (_NOUS.get("inference_base_url") or "https://inference-api.nousresearch.com/v1").rstrip("/")
MODEL = "deepseek/deepseek-v4.1-flash-1214"
CTX = ssl.create_default_context(); CTX.check_hostname = False; CTX.verify_mode = ssl.CERT_NONE

SYS_OLD = L.SYS_A
SYS_NEW = ("You answer questions using the CONTEXT as evidence. The lines start with their date. "
           "You MAY and SHOULD compute, compare and deduce from the dates and facts in the context "
           "(durations between dates, order of events, which value is the most recent; when facts "
           "conflict, the most recent dated fact wins). Answer in one short sentence. "
           "Answer 'No information.' ONLY if the context contains nothing relevant to the question.")
SYS_NEWB = ("You answer questions using the CONTEXT as evidence. You may compute or deduce from the "
            "facts given. Answer in one short sentence.")

_lock = threading.Lock()
N_CALLS = [0]


def ask(ctx, question, system):
    user = f"CONTEXT:\n{ctx}\n\nQuestion: {question}" if ctx else f"Question: {question}"
    payload = {"model": MODEL, "temperature": 0, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "max_tokens": 200}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    for attempt in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=90, context=CTX))
            with _lock:
                N_CALLS[0] += 1
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            if attempt == 2:
                return f"[ERREUR {type(e).__name__}]"
    return ""


def tok(s):
    return L.tok(s)


def f1(pred, gold):
    return L.f1(pred, gold)


RE_ABS = re.compile(r"no information|not mention|no mention|cannot|don't know|do not know|unknown")


def locomo_tasks():
    random.seed(7)
    tasks = []
    for conv in L.D:
        turns = L.build(conv)
        df, n = L.idf_of(turns)
        by_cat = defaultdict(list)
        for q in conv["qa"]:
            by_cat[int(q["category"])].append(q)
        for cat, qs in by_cat.items():
            qs = qs[:]
            random.shuffle(qs)
            for q in qs[:3]:
                gold = str(q.get("answer") or q.get("adversarial_answer") or "")
                top = L.top_idf(turns, df, n, q["question"])
                tasks.append({"cat": cat, "q": q["question"], "gold": gold,
                              "qa": "\n".join(f"{t['date']} — {t['speaker']}: {t['text'][:240]}" for t in top),
                              "qb": "\n".join(f"{t['speaker']}: {t['text'][:240]}" for t in top)})
    return tasks


def lme_tasks():
    random.seed(7)
    by_type = defaultdict(list)
    for q in M.D:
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
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c})
        import retrieval
        top = retrieval.top_lines(lines, q["question"])
        tasks.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""),
                      "qa": "\n".join(f"{l['date']} — {l['role']}: {l['text'][:240]}" for l in top),
                      "qb": "\n".join(f"{l['role']}: {l['text'][:240]}" for l in top)})
    return tasks


def run_all(tasks, key):
    def run(t):
        t["old"] = ask(t["qa"], t["q"], SYS_OLD) if t["qa"] else "No information."
        t["new"] = ask(t["qa"], t["q"], SYS_NEW) if t["qa"] else "No information."
        t["newb"] = ask(t["qb"], t["q"], SYS_NEWB) if t["qb"] else "No information."
        for k in ("old", "new", "newb"):
            t["f" + k] = round(f1(t[k], t["gold"]), 3)
        return t
    done = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(run, tasks), 1):
            done.append(r)
            if i % 20 == 0:
                print(f"… {key} {i}/{len(tasks)}", flush=True)
    return done


def summary(done, key, catkey):
    per = defaultdict(lambda: defaultdict(list))
    ab = {"old": 0, "new": 0, "newb": 0, "n": 0}
    for t in done:
        for k in ("old", "new", "newb"):
            per[t[catkey]][k].append(t["f" + k])
        if t.get(catkey) == 5:
            ab["n"] += 1
            for k in ("old", "new", "newb"):
                ab[k] += int(bool(RE_ABS.search(t[k].lower())))
    print(f"\n=== {key} — deepseek-v4.1-flash-1214 ===")
    for c in sorted(per):
        m = {k: sum(per[c][k]) / max(1, len(per[c][k])) for k in ("old", "new", "newb")}
        print(f"  {str(c):28s} (n={len(per[c]['old'])}) : OLD-STRICT {m['old']:.3f} · NEW-POLICY {m['new']:.3f} · RAG-BRUT-NEW {m['newb']:.3f}")
    g = {k: round(sum(sum(per[c][k]) for c in per) / len(done), 3) for k in ("old", "new", "newb")}
    print(f"  GLOBAL F1 : OLD-STRICT {g['old']} · NEW-POLICY {g['new']} · RAG-BRUT-NEW {g['newb']}")
    if ab["n"]:
        print(f"  Abstention (cat5) : OLD {ab['old']}/{ab['n']} · NEW {ab['new']}/{ab['n']} · RAG-BRUT {ab['newb']}/{ab['n']}")
    return {"global": g, "abstention": ab, "details": done}


def main():
    if "lme" in sys.argv:
        res = summary(run_all(lme_tasks(), "LongMemEval oracle (60 q)"), "LongMemEval oracle", "type")
        (HERE / "lme_v3_resultats.json").write_text(json.dumps(res, ensure_ascii=False))
    else:
        res = summary(run_all(locomo_tasks(), "LoCoMo"), "LoCoMo (147 q, 10 convs)", "cat")
        (HERE / "locomo_v2_resultats.json").write_text(json.dumps(res, ensure_ascii=False))
    print(f"\ncalls API : {N_CALLS[0]}")


if __name__ == "__main__":
    main()
