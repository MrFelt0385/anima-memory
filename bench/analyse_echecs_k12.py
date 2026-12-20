#!/usr/bin/env python3
"""Analyse des échecs de K12 (60 q, juge officiel) — lecture « métacognition » :
2×2 preuve présente/absente (taux de mots de la réponse d'or retrouvés dans le contexte) × réponse donnée/abstention.
Classes d'échec : récupération ratée (preuve absente), abstention excessive (preuve là, il dit No information),
mauvaise lecture (preuve là, il répond faux)."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_lme as M

data = json.loads((HERE / "lme_budget_resultats.json").read_text())
ref = {t["q"]: t for t in json.loads((HERE / "lme_v3_juge.json").read_text())["details"]}
ABST = re.compile(r"no information|not mention|no mention|cannot (find|determine)|don't know|do not know|unknown|wasn't mentioned|not specified|not provided", re.I)

def content_tokens(s):
    return [w for w in M.tok(s or "") if len(w) > 2]

def evidence_frac(gold, ctx):
    g = list(dict.fromkeys(content_tokens(gold)))
    if not g: return 0.0
    ct = set(M.tok(ctx))
    return sum(1 for w in g if w in ct) / len(g)

rows = []
for t in data:
    ans = t["a_k12"]; ev = evidence_frac(t["gold"], t["k12"])
    rows.append({"type": t["type"], "q": t["q"], "gold": t["gold"], "ans": ans, "j": t["j_k12"],
                 "ev": ev, "abst": bool(ABST.search(ans or ""))})
n = len(rows)
ok = [r for r in rows if r["j"] == 1]; ko = [r for r in rows if r["j"] == 0]
print(f"K12 : {len(ok)}/{n} justes · {len(ko)} échecs · abstentions {sum(r['abst'] for r in rows)}")

def evbin(r): return r["ev"] >= 0.5
print("\n=== Table de métacognition (preuve dans le contexte ≥ 50 % des mots de l'or) ===")
for evb in (True, False):
    sub = [r for r in rows if evbin(r) == evb]
    sub_ok = [r for r in sub if r["j"] == 1]
    sub_ab = [r for r in sub if r["abst"]]
    print(f"  preuve {'LÀ  ' if evb else 'ABSENTE'} : n={len(sub):2d} · justes {len(sub_ok):2d} ({len(sub_ok)/max(1,len(sub)):.0%}) · abstentions {len(sub_ab):2d}")
print("\n=== Classes d'échec (32) ===")
classes = Counter(); ex = defaultdict(list)
for r in ko:
    if r["abst"] and evbin(r): c = "abstention excessive (preuve là)"
    elif r["abst"]: c = "récupération ratée — abstention (preuve absente)"
    elif evbin(r): c = "mauvaise lecture (preuve là, réponse fausse)"
    else: c = "récupération ratée — répond faux (preuve absente)"
    classes[c] += 1; ex[c].append(r)
for c, k in classes.most_common(): print(f"  {k:2d}  {c}")
print("\n=== Par type (justes / échecs / dont abstentions) ===")
for ty in sorted(set(r["type"] for r in rows)):
    s = [r for r in rows if r["type"] == ty]
    print(f"  {ty:28s} {sum(r['j'] for r in s):2d}/10 · abst {sum(r['abst'] for r in s)} · preuve-là {sum(evbin(r) for r in s)}")
print("\n=== Échantillon des échecs avec preuve présente (abstention excessive / mauvaise lecture) ===")
for c in ("abstention excessive (preuve là)", "mauvaise lecture (preuve là, réponse fausse)"):
    for r in ex[c][:4]:
        print(f"  [{c[:22]}] {r['type']} | Q: {r['q'][:80]}")
        print(f"      or: {r['gold'][:110]!r} | dit: {r['ans'][:110]!r} | ev={r['ev']:.2f}")
(HERE / "analyse_echecs_k12.json").write_text(json.dumps({"classes": dict(classes), "rows": rows}, ensure_ascii=False))
