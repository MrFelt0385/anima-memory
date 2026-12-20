#!/usr/bin/env python3
"""Les 4 pistes du blob (Physarum) testées sur les 60 questions LME oracle (seed 7), même politique/juge.
  COND  — graphe de conductances : arêtes entre lignes proches (jaccard ≥ 0,12), activation propagée depuis
          la question (3 tours : act = 0,6·act + 0,4·voisins), top-12 par activation.
  COND_S— COND + seuil d'utilité : on ne garde que les lignes à ≥ 35 % de l'activation maximale (max 12).
  TOPO  — topologie : top-12 BM25 présenté groupé par session, dans l'ordre du temps, avec en-têtes de session.
  RESID — résidu : top-12 COND avec rappel du chemin connu : en-tête « liens déjà connus » = les paires de
          lignes de la même session reliées par conductance ≥ 0,25, listées en une ligne.
Référence : BM25 top-12 = 31/60 (51,7 %)."""
import json, math, random, sys, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V, pilote_lme as M, juge_prompt as JP, retrieval

def ask(sysmsg, user, max_tokens=220):
    payload = {"model": V.MODEL, "temperature": 0, "max_tokens": max_tokens, "reasoning": {"enabled": False},
               "messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": user}]}
    req = urllib.request.Request(V.BASE + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
    for a in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120, context=V.CTX))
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

def build():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    sample = []
    for t, qs in by.items():
        qs = list(qs); random.shuffle(qs); sample += qs[:10]
    rows = []
    for q in sample:
        lines = []
        for si, (sess, date) in enumerate(zip(q["haystack_sessions"], q["haystack_dates"])):
            day = date[:10].replace("/", "-")
            for turn in sess:
                c = turn.get("content") or ""
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append({"date": day, "role": turn.get("role", "?"), "text": c, "s": si, "sdate": day})
        rows.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""), "lines": lines})
    return rows

def bm25_scores(lines, question):
    n = len(lines); docs = [M.tok(l["date"] + " " + l["text"]) for l in lines]
    df = Counter()
    for d in docs: df.update(set(d))
    avgdl = sum(len(d) for d in docs) / max(1, n); qt = list(dict.fromkeys(M.tok(question)))
    out = []
    for i, d in enumerate(docs):
        c = Counter(d); s = 0.0
        for w in qt:
            f = c.get(w, 0)
            if f: s += math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * f * 2.2 / (f + 1.2 * (1 - 0.75 + 0.75 * len(d) / avgdl))
        out.append(s)
    return out

def fmt(l): return f"{l['date']} — {l['role']}: {l['text'][:240]}"

def prepare():
    rows = build()
    for r in rows:
        lines = r["lines"]; n = len(lines); b = bm25_scores(lines, r["q"])
        # graphe de conductances (jaccard des tokens de contenu)
        tsets = [set(w for w in M.tok(l["text"]) if len(w) > 3) for l in lines]
        W = [[0.0]*n for _ in range(n)]
        for i in range(n):
            for j in range(i+1, n):
                inter = len(tsets[i] & tsets[j]); uni = len(tsets[i] | tsets[j])
                if uni and inter/uni >= 0.12: W[i][j] = W[j][i] = inter/uni
        mx = max(b) or 1.0
        a0 = [x/mx for x in b]
        act = list(a0)
        for _ in range(3):
            nxt = list(act)
            for i in range(n):
                s = sum(W[i][j]*act[j] for j in range(n) if W[i][j]); d = sum(W[i][j] for j in range(n) if W[i][j])
                if d: nxt[i] = 0.6*act[i] + 0.4*(s/d)*max(act)
            m = max(nxt) or 1.0; act = [x/m for x in nxt]
        cond_idx = [i for i in sorted(range(n), key=lambda i: -act[i])[:12] if act[i] > 0]
        seuil_idx = [i for i in cond_idx if act[i] >= 0.35*max(act[i2] for i2 in cond_idx)]
        # topo : BM25 top12 groupé par session
        top = sorted([i for i in sorted(range(n), key=lambda i: -b[i])[:12] if b[i] > 0], key=lambda i: (lines[i]["s"], i))
        blocks = []; cur = None
        for i in top:
            if lines[i]["s"] != cur:
                cur = lines[i]["s"]; blocks.append(f"[session du {lines[i]['sdate']}]")
            blocks.append(fmt(lines[i]))
        topo = "\n".join(blocks)
        # residu : paires liées dans la même session (conductance ≥ 0,25)
        pairs = []
        for i in range(n):
            for j in range(i+1, n):
                if lines[i]["s"] == lines[j]["s"] and W[i][j] >= 0.25: pairs.append((i, j))
        resid_txt = "; ".join(f"L{i+1}↔L{j+1} ({W[i][j]:.2f})" for i, j in pairs[:8])
        r["ctx_cond"] = "\n".join(fmt(lines[i]) for i in cond_idx)
        r["ctx_seuil"] = "\n".join(fmt(lines[i]) for i in seuil_idx)
        r["ctx_topo"] = topo
        r["ctx_resid"] = r["ctx_cond"] + ("\n\nLiens connus (conductance) : " + resid_txt if resid_txt else "")
        r["n_seuil"] = len(seuil_idx)


    return rows

def main():
    rows = json.loads((HERE / "lme_pistes3_resultats.json").read_text())
    # reconstruire les contextes
    base = {t["q"]: t for t in json.loads((HERE / "lme_recup_v2_resultats.json").read_text())}
    tasks = prepare(); byq = {r["q"]: r for r in tasks}
    for r in rows:
        t = byq[r["q"]]
        r["j_base"] = base[r["q"]]["j_bm25"]
        for k in ("cond", "seuil", "topo", "resid"):
            r["ctx_" + k] = t["ctx_" + k]; r["n_" + k] = len(t["ctx_" + k])
    def gen(t):
        for k in ("cond", "seuil", "topo", "resid"):
            t["a_" + k] = ask(V.SYS_NEW, f"CONTEXT:\n{t['ctx_' + k]}\n\nQuestion: {t['q']}")
        return t
    with ThreadPoolExecutor(max_workers=6) as ex: rows = list(ex.map(gen, rows))
    print("généré", len(rows), flush=True)
    def jg(t):
        for k in ("cond", "seuil", "topo", "resid"):
            o = askj(JP.prompt_for(t["type"], t["q"], t["gold"], t["a_" + k]))
            t["j_" + k] = 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0
        return t
    with ThreadPoolExecutor(max_workers=6) as ex: rows = list(ex.map(jg, rows))
    ks = ("cond", "seuil", "topo", "resid")
    per = defaultdict(lambda: defaultdict(list))
    for t in rows:
        for k in ("base",) + ks: per[t["type"]][k].append(t["j_" + k])
    print("\n=== 4 pistes du blob — 60 q LME oracle ===")
    for c in sorted(per):
        print(f"  {c:26s} : base {sum(per[c]['base'])/10:.2f} | " + " · ".join(f"{k.upper()} {sum(per[c][k])/10:.2f}" for k in ks))
    for k in ks:
        g = sum(t["j_" + k] for t in rows)/60
        w = sum(1 for t in rows if t["j_" + k] > t["j_base"]); l = sum(1 for t in rows if t["j_" + k] < t["j_base"])
        print(f"  {k.upper():5s} global {g:.3f} (base {sum(t['j_base'] for t in rows)/60:.3f}) · gagne {w} · perd {l}")
    (HERE / "lme_physarum4_resultats.json").write_text(json.dumps(rows, ensure_ascii=False))
main()
