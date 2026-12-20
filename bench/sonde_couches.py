#!/usr/bin/env python3
"""Sonde — toutes les couches + pooling (jeu A, 60 q ; frugal en mémoire : forward seul, cache vidé).
last[n,42,2048] float16 (dernier jeton) + mean16[n,11,2048] (moyenne des 16 derniers jetons, couches 0,4,…,40)."""
import json, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm import load
HERE = Path("/Users/you/Projects/memoire-anima/bench-publics")
MODEL = "/Users/you/Projects/mlx-models/MiniCPM5-2B-MLX"
SYS = ("You answer questions using ONLY the provided dated memories (lines start with their date). "
       "The memories may include errors: take the date into account (the most recent statement wins for a fact that changed over time) "
       "and cross-check facts across lines. Copy exact words, names and numbers from the memories. "
       "You may compute or deduce from the dates. Give one short sentence. "
       "Always give your best answer from the memories, in one short sentence, even if you are not sure.")
A = json.loads((HERE / "lme_budget_resultats.json").read_text())
ctxA = {r["q"]: r["k12"] for r in A}
J = json.loads((HERE / "sonde2_reponses_jugees.json").read_text())
rows = [r for r in J if r["q"] in ctxA]
print("questions:", len(rows), flush=True)
t0 = time.time()
model, tokenizer = load(MODEL)
L = len(model.model.layers)
print("chargé %.1fs · %d couches" % (time.time() - t0, L), flush=True)
caps = []
class Cap:
    def __init__(self, l): self.l = l
    def __getattr__(self, n): return getattr(self.l, n)
    def __call__(self, *a, **k):
        o = self.l(*a, **k)
        caps.append(o)
        return o
model.model.layers = [Cap(l) for l in model.model.layers]
SEL = list(range(0, L, 4))
last = np.zeros((len(rows), L, 2048), dtype=np.float16)
mean16 = np.zeros((len(rows), len(SEL), 2048), dtype=np.float16)
qs = []; y = []
for i, r in enumerate(rows):
    ids = tokenizer.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": f"CONTEXT:\n{ctxA[r['q']]}\n\nQuestion: {r['q']}"}], add_generation_prompt=True, enable_thinking=False)
    caps.clear()
    h = model.model(mx.array([ids])); mx.eval(h)
    for li, c in enumerate(caps):
        last[i, li] = np.array(c[0, -1, :].astype(mx.float16))
        if li in SEL:
            mean16[i, SEL.index(li)] = np.array(c[0, -16:, :].mean(axis=0).astype(mx.float16))
    qs.append(r["q"]); y.append(r["j"])
    del caps[:], h
    try: mx.clear_cache()
    except Exception: pass
    if (i + 1) % 10 == 0: print(f"… {i+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
np.savez(HERE / "sonde_couches.npz", last=last, mean16=mean16, sel=np.array(SEL), qs=np.array(qs), y=np.array(y))
print("FIN %.0fs" % (time.time() - t0))
