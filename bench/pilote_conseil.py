#!/usr/bin/env python3
"""Le conseil des voix d'Emma Jung — LongMemEval oracle (60 q : 10/type).
Même budget (6 lignes) et même politique (SYS_NEW) que la référence NEW (41,7 %).
Seule différence : le choix des 6 lignes est un conseil de voix distinctes, pas le top-6 :
  IMAGE     la trace la plus proche (ce qui a été vu)
  PAROLE    la meilleure ligne où l'utilisateur parle lui-même
  CONTRAIRE la meilleure ligne d'un autre moment (date différente de l'IMAGE)
  MANQUE    la meilleure ligne qui apporte un mot de la question autrement absent du conseil
  ÉCHO      le reste, au score, pour compléter à 6.
Juge officiel LongMemEval (yes/no)."""
import json, math, random, sys, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V
import pilote_lme as M
import juge_prompt as JP

HEADER = ("COUNCIL OF DATED VOICES — [IMAGE]: the closest trace (what was seen); "
          "[PAROLE]: what the user said themselves; [CONTRAIRE]: another moment or another version of the same theme; "
          "[MANQUE]: the voice that supplies a word of the question otherwise absent; [ECHO]: the rest of the council.")


def build():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    sample = []
    for t, qs in by.items():
        qs = list(qs); random.shuffle(qs); sample += qs[:10]
    tasks = []
    for q in sample:
        lines = []
        for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
            day = date[:10].replace("/", "-")
            for turn in sess:
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c})
        df = Counter()
        for l in lines: df.update(set(M.tok(l["date"] + " " + l["text"])))
        n = len(lines); qt = list(dict.fromkeys(M.tok(q["question"])))
        scored = []
        for i, l in enumerate(lines):
            c = Counter(M.tok(l["date"] + " " + l["text"]))
            s = sum(min(3, c[w]) * math.log(1 + n / max(1, df[w])) for w in qt if c.get(w))
            ov = sum(1 for w in qt if w in set(M.tok(l["text"])))
            scored.append((s, ov, i))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        s1 = scored[0][0] if scored else 0.0
        floor = [(s, ov, i) for s, ov, i in scored if s > 0 and ov >= 2 and s >= 0.3 * s1]
        cand = [(s, i) for s, ov, i in floor] or [(s, i) for s, ov, i in scored if s > 0][:6]
        chosen = []; took = set()
        def take(idx, voice):
            chosen.append((idx, voice)); took.add(idx)
        if cand:
            take(cand[0][1], "IMAGE")
        for s, i in cand:                                     # PAROLE
            if i not in took and lines[i]["role"] == "user":
                take(i, "PAROLE"); break
        if chosen:                                            # CONTRAIRE
            d0 = lines[chosen[0][0]]["date"]
            for s, i in cand:
                if i not in took and lines[i]["date"] != d0:
                    take(i, "CONTRAIRE"); break
        covered = set()
        for i, _ in chosen: covered.update(M.tok(lines[i]["text"]))   # MANQUE
        missing = [w for w in qt if w not in covered]
        if missing:
            for s, i in cand:
                if i not in took and any(w in set(M.tok(lines[i]["text"])) for w in missing):
                    take(i, "MANQUE"); break
        for s, i in cand:                                     # ECHO dans le conseil pertinent
            if len(chosen) >= 6: break
            if i not in took: take(i, "ECHO")
        for s, i in [(s, i) for s, ov, i in scored if s > 0]: # complément au score si le conseil est maigre
            if len(chosen) >= 6: break
            if i not in took: take(i, "ECHO")
        ctx = HEADER + "\n" + "\n".join(
            f"[{v}] {lines[i]['date']} — {lines[i]['role']}: {lines[i]['text'][:240]}" for i, v in chosen)
        tasks.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""),
                      "ctx": ctx, "voices": [v for _, v in chosen]})
    return tasks


def ask(ctx, q):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 220, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": V.SYS_NEW},
                            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQuestion: {q}"}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            if a == 2: return "ERR " + type(e).__name__

def askj(p):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 5, "reasoning": {"enabled": False},
               "messages": [{"role": "user", "content": p}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return ""

def main():
    tasks = build()
    def run(t):
        t["ans"] = ask(t["ctx"], t["q"])
        return t
    with ThreadPoolExecutor(max_workers=6) as ex:
        tasks = list(ex.map(run, tasks))
    print("conseils générés :", len(tasks), flush=True)
    def jg(t):
        o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["ans"]))
        t["j"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
        return t
    with ThreadPoolExecutor(max_workers=6) as ex:
        tasks = list(ex.map(jg, tasks))
    per = defaultdict(list)
    for t in tasks: per[t["type"]].append(t["j"])
    print("\n=== Conseil des voix d'Emma Jung — LongMemEval oracle (60 q), juge officiel ===")
    for c in sorted(per):
        print(f"  {c:28s} : CONSEIL {sum(per[c])/len(per[c]):.2f}")
    g = sum(t["j"] for t in tasks) / len(tasks)
    print(f"  GLOBAL : CONSEIL {g:.3f}   (référence top-6, même politique : 0.417)")
    vc = Counter(v for t in tasks for v in t["voices"])
    print("  voix servies :", dict(vc))
    (HERE / "lme_conseil_resultats.json").write_text(json.dumps({"global": g, "details": tasks}, ensure_ascii=False))
    print("→ lme_conseil_resultats.json")

main()
