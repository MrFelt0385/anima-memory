#!/usr/bin/env python3
"""Sonde — jeu B (60 q, positions 10-20) : mêmes états (dernier jeton toutes couches + moyenne 16 derniers
jetons couches 32,36,40). Complète le jeu A (sonde_couches.npz) pour une sonde pooling validée sur n=120."""
import json, random, math, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm import load
HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
sys.path.insert(0, str(HERE))
import pilote_lme as M
MODEL = "/Users/you/Projects/mlx-models/MiniCPM5-2B-MLX"
SYS = ("You answer questions using ONLY the provided dated memories (lines start with their date). "
       "The memories may include errors: take the date into account (the most recent statement wins for a fact that changed over time) "
       "and cross-check facts across lines. Copy exact words, names and numbers from the memories. "
       "You may compute or deduce from the dates. Give one short sentence. "
       "Always give your best answer from the memories, in one short sentence, even if you are not sure.")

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
            out.append({"type": q["question_type"], "q": q["question"], "gold": str(q.get("answer") or ""), "ctx": ctx})
    return out

rows = build_next60()
J = json.loads((HERE / "sonde3_reponses_jugees.json").read_text())
lab = {r["q"]: r["j"] for r in J}
rows = [r for r in rows if r["q"] in lab]
print("questions B:", len(rows), flush=True)
t0 = time.time()
model, tokenizer = load(MODEL); L = len(model.model.layers)
print("chargé %.1fs · %d couches" % (time.time() - t0, L), flush=True)
caps = []
class Cap:
    def __init__(self, l): self.l = l
    def __getattr__(self, n): return getattr(self.l, n)
    def __call__(self, *a, **k):
        o = self.l(*a, **k); caps.append(o); return o
model.model.layers = [Cap(l) for l in model.model.layers]
SEL = [32, 36, 40]
last = np.zeros((len(rows), L, 2048), dtype=np.float16)
mean16 = np.zeros((len(rows), len(SEL), 2048), dtype=np.float16)
qs = []; y = []
for i, r in enumerate(rows):
    ids = tokenizer.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": f"CONTEXT:\n{r['ctx']}\n\nQuestion: {r['q']}"}], add_generation_prompt=True, enable_thinking=False)
    caps.clear()
    h = model.model(mx.array([ids])); mx.eval(h)
    for li, c in enumerate(caps):
        last[i, li] = np.array(c[0, -1, :].astype(mx.float16))
        if li in SEL: mean16[i, SEL.index(li)] = np.array(c[0, -16:, :].mean(axis=0).astype(mx.float16))
    qs.append(r["q"]); y.append(lab[r["q"]])
    del caps[:], h
    try: mx.clear_cache()
    except Exception: pass
    if (i + 1) % 10 == 0: print(f"… {i+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
np.savez(HERE / "sonde_couches_B.npz", last=last, mean16=mean16, sel=np.array(SEL), qs=np.array(qs), y=np.array(y))
print("FIN %.0fs" % (time.time() - t0))
