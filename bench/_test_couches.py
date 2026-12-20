
import json, sys, time
from pathlib import Path
import numpy as np, mlx.core as mx
from mlx_lm import load
HERE=Path("/Users/you/Projects/memoire-anima/bench-publics")
MODEL="/Users/you/Projects/mlx-models/MiniCPM5-2B-MLX"
A=json.loads((HERE/"lme_budget_resultats.json").read_text())[:3]
t0=time.time(); model, tok = load(MODEL); print("chargé %.1fs"%(time.time()-t0), flush=True)
L=len(model.model.layers); print("layers",L, flush=True)
caps=[]
class Cap:
    def __init__(self, l): self.l=l
    def __getattr__(self,n): return getattr(self.l,n)
    def __call__(self,*a,**k):
        o=self.l(*a,**k)
        caps.append(np.array(o[0,-1,:].astype(mx.float16)))
        return o
model.model.layers=[Cap(l) for l in model.model.layers]
msgs=[{"role":"system","content":"S"}]
for i,r in enumerate(A):
    ids=tok.apply_chat_template([{"role":"system","content":"short"},{"role":"user","content":f"CONTEXT:\n{r['k12']}\n\nQuestion: {r['q']}"}], add_generation_prompt=True, enable_thinking=False)
    caps.clear(); t1=time.time()
    h=model.model(mx.array([ids])); mx.eval(h)
    print(i, "forward %.1fs"%(time.time()-t1), "caps", len(caps), flush=True)
    del h
