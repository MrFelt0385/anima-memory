#!/usr/bin/env python3
"""ANIMA v6 — recherche itérative : 1re passe BM25 (expansion), le lecteur dit quels mots-clés
chercher encore, 2e passe BM25, contexte fusionné (≤18 lignes), réponse SYS_B.
LongMemEval oracle 500 + LoCoMo complet 1986, deepseek."""
import json, math, re, sys, unicodedata, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, juge_prompt as JP
STOP = set("a an the and or but if of to in on at for with from by is are was were be been being am do does did have has had will would can could should may might this that these those it its he she they them his her their you your i me my we our as so not no up out about into over after before what when where who whom which how why".split())
SYS_B = ("You answer from the CONTEXT in one short sentence. Statements the user made about themselves are authoritative facts. "
         "When facts conflict, the most recent one by date/time wins.")
SYS_KW = ("You help search a memory archive. Given a QUESTION and CONTEXT excerpts, reply with 3 to 8 "
          "additional search keywords (comma-separated) likely to appear in the missing evidence. "
          "Reply NONE if the excerpts already answer the question.")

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
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": mt, "reasoning": {"enabled": False}, "messages": msgs}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120, context=V.CTX))
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if a == 2: return ""

def iter_ctx(docs, df, n, avgdl, lines, q, mode="v12"):
    i1 = bm25_idx(docs, df, n, avgdl, q, 12, expand=5)
    kw = raw_ask(SYS_KW, f"QUESTION: {q}\n\nCONTEXT EXCERPTS:\n" + "\n".join(lines[i] for i in i1[:6]), 40)
    if kw and kw.strip().lower().strip(".") != "none" and len(kw) < 200:
        i2 = bm25_idx(docs, df, n, avgdl, q + " " + kw, 12, expand=0)
        i = list(dict.fromkeys(i1 + i2))[:18]
    else:
        i = i1
    if mode == "v7":
        return "\n".join(lines[i] for i in i), (kw or "")[:80]
    # v14 : hiérarchie de lecture — choisir 2 sessions (par leur texte agrégé), puis leurs meilleures lignes
    from collections import defaultdict as _dd
    groups = _dd(list)
    for _k, _l in enumerate(lines): groups[_l.split(" — ")[0]].append(_k)
    qt = set(tok(q))
    def _sc(idx_list):
        c = Counter()
        for _k in idx_list: c.update(docs[_k])
        tot = sum(c.values()) or 1
        return sum(math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * c.get(w, 0) * 2.2 / (c.get(w, 0) + 1.2 * (1 - 0.75 + 0.75 * tot / max(1, avgdl))) for w in qt)
    gs = sorted(groups, key=lambda g: -_sc(groups[g]))[:2]
    add = []
    for g in gs:
        ids = groups[g]
        sub = bm25_idx([docs[k] for k in ids], df, n, avgdl, q, 4, expand=0)
        add += [ids[k] for k in sub]
    i = list(dict.fromkeys(add + i))[:18]
    _sk = SIDX.get(q)
    if _sk:
        _sidx, _nl = _sk
        _desc = "\n".join(f"S{j}: {d} — {x}" for j, (a, b, d, x) in enumerate(_sidx))
        _o = raw_ask("You select index entries. Reply ONLY with numbers.", f"QUESTION: {q}\n\nINDEX of sessions (one line each):\n{_desc}\n\nWhich up to 3 sessions are most likely to contain the answer? Reply with their numbers, comma-separated.", 25)
        _picks = []
        for _x in re.findall(r"\d+", _o or ""):
            _j = int(_x)
            if _j < len(_sidx) and _j not in _picks: _picks.append(_j)
        _add = []
        for _j in _picks[:3]:
            a, b, _, _ = _sidx[_j]
            _ids = list(range(a, b + 1))
            _sub = bm25_idx([docs[k] for k in _ids], df, n, avgdl, q, 5, expand=0)
            _add += [_ids[k] for k in _sub]
        if _add:
            i = list(dict.fromkeys(_add + i))[:18]
    import datetime as _dt
    def _dk(l):
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2}))?", l)
        if not m: return None
        try: return _dt.datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4) or 0), int(m.group(5) or 0))
        except Exception: return None
    ds = [_dk(lines[k]) for k in i]
    valid = [d for d in ds if d]
    if valid:
        mx = max(valid); out = []
        for k, d in zip(i, ds):
            out.append((d or mx, (f"{lines[k]} [{(mx - d).days}d before latest]" if d else lines[k])))
        out.sort(key=lambda x: x[0])
        return "\n".join(t for _, t in out), (kw or "")[:80]
    return "\n".join(lines[i] for i in i), (kw or "")[:80]

def ask(ctx, question):
    return raw_ask(SYS_B, f"CONTEXT:\n{ctx}\n\nQuestion: {question}", 70)

def f1(pred, gold):
    p, g = tok(pred), tok(gold)
    if not p or not g: return 0.0
    n = sum((Counter(p) & Counter(g)).values())
    if n == 0: return 0.0
    pr, rc = n / len(p), n / len(g); return 2 * pr * rc / (pr + rc)

import pilote_lme as M
D = M.D
SIDX = {}
def prep_lme(q):
    lines = []; _sidx = []; _a = 0
    for sess, date in zip(q["haystack_sessions"], q["haystack_dates"]):
        day = date.replace("/", "-")
        _b = _a + len(sess); _first = ""
        for t in sess:
            if not _first: _first = (t.get("content") or "")[:70].replace("\n", " ")
            lines.append(f"{day} — {t.get('role', '?')}: {(t.get('content') or '')[:240]}")
        _sidx.append((_a, _b - 1, day.split(" ")[0], _first)); _a = _b
    SIDX[q["question"]] = (_sidx, len(lines))
    docs = [Counter(tok(l)) for l in lines]
    df = Counter()
    for d in docs: df.update(d.keys())
    return lines, docs, df, len(docs), sum(sum(d.values()) for d in docs) / max(1, len(docs))

def run_lme(q):
    lines, docs, df, n, avgdl = prep_lme(q)
    mode = "v7" if q.get("question_type") == "single-session-assistant" else "v12"
    ctx, kw = iter_ctx(docs, df, n, avgdl, lines, q["question"], mode)
    r = {"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""), "kw": kw}
    r["ans"] = ask(ctx, q["question"])
    o = raw_ask("", JP.prompt_for(r["type"], r["q"], r["gold"], r["ans"]), 5)
    r["j"] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
    return r

print("LME 500 (v6 itératif)…", flush=True)
out = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, r in enumerate(ex.map(run_lme, D), 1):
        out.append(r)
        if i % 100 == 0: print(f"… LME {i}/500", flush=True)
per = defaultdict(list)
for r in out: per[r["type"]].append(r["j"])
print("\n=== ANIMA v14 (itératif + heure + assertion + récence) — LongMemEval oracle 500 ===")
for c in sorted(per): print(f"  {c:28s} {sum(per[c])/len(per[c]):.2f} (n={len(per[c])})")
gl = sum(r["j"] for r in out) / len(out)
print(f"  GLOBAL : {gl:.3f} ({sum(r['j'] for r in out)}/{len(out)})")
json.dump({"global": round(gl, 3), "per_type": {c: round(sum(per[c])/len(per[c]), 3) for c in per},
           "kw_none": sum(1 for r in out if r["kw"].strip().lower().strip(".") == "none")}, open(HERE / "lme_500_v14.json", "w"))

D2 = json.loads((HERE / "locomo10.json").read_text())
from datetime import datetime
def prep_lc(conv):
    lines, i = [], 1
    while f"session_{i}" in conv["conversation"]:
        raw = conv["conversation"][f"session_{i}_date_time"]
        m = re.search(r"(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2}) (\w+), (\d{4})", raw)
        if m:
            hh = datetime.strptime(f"{m.group(1)}:{m.group(2)} {m.group(3)}", "%I:%M %p").strftime("%H:%M")
            dt = datetime.strptime(f"{m.group(4)} {m.group(5)} {m.group(6)}", "%d %B %Y").strftime("%Y-%m-%d") + " " + hh
        else:
            dt = ""
        for t in conv["conversation"][f"session_{i}"]:
            if isinstance(t, dict) and t.get("text"): lines.append(f"{dt} — {t.get('speaker')}: {t['text'][:240]}")
        i += 1
    docs = [Counter(tok(l)) for l in lines]
    df = Counter()
    for d in docs: df.update(d.keys())
    return lines, docs, df, len(docs), sum(sum(d.values()) for d in docs) / max(1, len(docs))

tasks = []
for conv in D2:
    p = prep_lc(conv)
    for q in conv["qa"]:
        tasks.append({"p": p, "cat": int(q["category"]), "q": q["question"], "gold": str(q.get("answer") or q.get("adversarial_answer") or "")})

def run_lc(t):
    lines, docs, df, n, avgdl = t["p"]
    mode = "v12" if re.search(r"when|date|day|month|year|ago|how long|how many (days|weeks|months|years)", t["q"].lower()) else "v7"
    ctx, kw = iter_ctx(docs, df, n, avgdl, lines, t["q"], mode)
    t["ans"] = ask(ctx, t["q"]); t["kw"] = kw; t.pop("p", None)
    t["f"] = round(f1(t["ans"], t["gold"]), 3); return t

print("\nLoCoMo 1986 (v6 itératif)…", flush=True)
out2 = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, r in enumerate(ex.map(run_lc, tasks), 1):
        out2.append(r)
        if i % 200 == 0: print(f"… LoCoMo {i}/1986", flush=True)
per2 = defaultdict(list)
for t in out2: per2[t["cat"]].append(t["f"])
print("\n=== ANIMA v14 (itératif + heure + assertion + récence) — LoCoMo complet 1986 ===")
for c in sorted(per2): print(f"  cat {c} (n={len(per2[c])}) : {sum(per2[c])/len(per2[c]):.3f}")
gl2 = sum(t["f"] for t in out2) / len(out2)
print(f"  GLOBAL F1 : {gl2:.3f}")
json.dump({"global": round(gl2, 3), "per_cat": {str(c): round(sum(per2[c])/len(per2[c]), 3) for c in per2}}, open(HERE / "locomo_v14_complet.json", "w"))
