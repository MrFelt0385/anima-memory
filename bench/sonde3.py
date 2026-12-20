#!/usr/bin/env python3
"""Sonde sur états cachés — lecteur local MiniCPM5-2B-MLX (mlx_lm), sans thinking.
Pour chaque question K12 : passe avant du prompt (mêmes messages que l'API, template avec enable_thinking=False),
état caché du dernier jeton de prompt (sortie du backbone, avant lm_head) → réponse générée en mode direct.
Sortie : sonde3_hs.npz (états) + sonde3_reponses.jsonl (une ligne par question)."""
import json, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm import load, generate
sys.path.insert(0, '/Users/you/Projects/memoire-anima/bench-publics')

HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
MODEL = "/Users/you/Projects/mlx-models/MiniCPM5-2B-MLX"
SYS = ("You answer questions using ONLY the provided dated memories (lines start with their date). "
       "The memories may include errors: take the date into account (the most recent statement wins for a fact that changed over time) "
       "and cross-check facts across lines. Copy exact words, names and numbers from the memories. "
       "You may compute or deduce from the dates. Give one short sentence. "
       "Always give your best answer from the memories, in one short sentence, even if you are not sure.")

import random
from collections import Counter, defaultdict
def build_next60():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    out = []
    for t, qs in by.items():
        qs = list(qs); random.shuffle(qs)
        for q in qs[10:20]:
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
                sc = sum(min(3, c[w]) * math.log(1 + n / max(1, df[w])) for w in qt if c.get(w))
                scored.append((sc, i))
            scored.sort(reverse=True)
            ctx = "\n".join(f"{lines[i]['date']} — {lines[i]['role']}: {lines[i]['text'][:240]}" for sc, i in scored[:12] if sc > 0)
            out.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""), "k12": ctx})
    return out
import math, pilote_lme as M
rows = build_next60()
outj = HERE / "sonde3_reponses.jsonl"; outnpz = HERE / "sonde3_hs.npz"
done = {}
if outj.exists():
    for line in outj.read_text().splitlines():
        r = json.loads(line); done[r["q"]] = r
print("déjà faits :", len(done), flush=True)
H = {}
if outnpz.exists():
    z = np.load(outnpz, allow_pickle=True); H = {k: z[k] for k in z.files}

t0 = time.time()
model, tokenizer = load(MODEL)
print("modèle chargé en %.1fs" % (time.time() - t0), flush=True)

def ids_of(sysmsg, usermsg):
    msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": usermsg}]
    try:
        return tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, add_generation_prompt=True)

with open(outj, "a") as f:
    for i, r in enumerate(rows):
        if r["q"] in done: continue
        user = f"CONTEXT:\n{r['k12']}\n\nQuestion: {r['q']}"
        ids = ids_of(SYS, user)
        try:
            h = model.model(mx.array([ids])); mx.eval(h)
            H[r["q"]] = np.array(h[0, -1, :].astype(mx.float16)).astype(np.float16)
        except Exception as e:
            print("ERREUR passe avant:", type(e).__name__, e, flush=True)
        try:
            ans = generate(model, tokenizer, prompt=ids, max_tokens=60, verbose=False)
        except Exception as e:
            ans = "ERR " + type(e).__name__
        rec = {"q": r["q"], "type": r["type"], "gold": r["gold"], "answer": ans.strip()}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(f"{i+1}/60 [{len(ids)}tok] {r['type'][:18]:18s} | {ans.strip()[:90]!r}", flush=True)
np.savez(outnpz, **H)
print("FIN · états:", len(H), "· temps %.0fs" % (time.time() - t0))
