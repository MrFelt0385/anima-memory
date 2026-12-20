#!/usr/bin/env python3
"""Influence contrefactuelle : retirer une ligne du contexte change-t-elle la reponse ?
30 questions LME reparties, pipeline v19. Pour chacune : jugement de base, puis retrait
de chacune des 6 lignes brutes (et d'un controle = une ligne BM25 lointaine)."""
import random
from concurrent.futures import ThreadPoolExecutor
import sys
HERE = __import__("pathlib").Path(__file__).resolve().parent
src = open(HERE / "bench_v19.py").read()
pre = src.split('print("LME v19 observational…", flush=True)')[0]
exec(compile(pre, "v19pre", "exec"), globals())

def judge(q, ans):
    o = raw_ask("", JP.prompt_for(q["question_type"], q["question"], str(q.get("answer") or ""), ans), 5)
    return 1 if ("yes" in o.lower() and "no" not in o.lower()) else 0

sel = D[::16][:30]

def work(q):
    try:
        obs = compact(compress(flat(q)), q)
        lines, docs, df, n, avgdl = prep_lme(q)
        idx = bm(docs, df, n, avgdl, q["question"], 40, expand=5)
        near = [lines[i] for i in idx[:6]]
        far_i = idx[-1] if len(idx) > 6 else None
        base = judge(q, ask(obs + "\n\n" + "\n".join(near), q["question"]))
        fl, tot = 0, 0
        for k in range(len(near)):
            t2 = [x for jx, x in enumerate(near) if jx != k]
            j = judge(q, ask(obs + "\n\n" + "\n".join(t2), q["question"]))
            fl += (j != base); tot += 1
        cf = None
        if far_i is not None:
            ctrl = lines[far_i]
            j = judge(q, ask(obs + "\n\n" + "\n".join(near[:5] + [ctrl]), q["question"]))
            cf = (j != base)
        return {"base": base, "flips": fl, "tot": tot, "ctrl": cf}
    except Exception as e:
        return {"err": repr(e)}

with ThreadPoolExecutor(max_workers=5) as ex:
    rows = list(ex.map(work, sel))
rows = [r for r in rows if "err" not in r]
fl = sum(r["flips"] for r in rows); tot = sum(r["tot"] for r in rows)
ct = [r["ctrl"] for r in rows if r["ctrl"] is not None]
print("n questions:", len(rows), "| lignes retirees:", tot, "| bascule jugement:", fl, f"({fl/max(1,tot):.1%})")
print("controle (ligne lointaine) bascule:", sum(ct), "/", len(ct), f"({sum(ct)/max(1,len(ct)):.1%})")
import json as _j
open(HERE / "influence_cf.json", "w").write(_j.dumps({"n": len(rows), "flips": fl, "tot": tot, "ctrl_flips": sum(ct), "ctrl_tot": len(ct)}))
