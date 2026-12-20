#!/usr/bin/env python3
"""Indicateur de complexe (Jung, exp. d'association 1904) transposé :
la « perturbation » d'une trace = (a) la marge entre le 1er et le 2e score de récupération,
(b) le changement de réponse entre deux passages (avec dates vs sans dates ; politique stricte vs nouvelle).
Prédit-il l'erreur ? Données : les 60 questions LME oracle déjà générées (v3) et jugées (juge officiel).
"""
import json, math, random, itertools, statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
import pilote_lme as M

juge = json.loads((HERE / "lme_v3_juge.json").read_text())
J = {t["q"]: t for t in juge["details"]}

def sample_tasks():
    random.seed(7)
    by = defaultdict(list)
    for q in M.D: by[q["question_type"]].append(q)
    sample = []
    for t, qs in by.items():
        qs = list(qs); random.shuffle(qs); sample += qs[:10]
    out = []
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
            scored.append((s, i))
        scored.sort(reverse=True)
        s_all = [s for s, i in scored]
        top = [i for s, i in scored[:6] if s > 0]
        out.append({"q": q["question"], "type": q["question_type"], "n_lines": n, "s": s_all,
                    "top": top, "roles": [lines[i]["role"] for i in top],
                    "dates": [lines[i]["date"] for i in top], "line_dates": [l["date"] for l in lines]})
    return out

def auc(pos, neg):
    """P(score d'un cas correct > score d'un cas faux), ties comptées 0,5."""
    if not pos or not neg: return None
    w = 0.0
    for a in pos:
        for b in neg:
            w += 1.0 if a > b else (0.5 if a == b else 0.0)
    return w / (len(pos) * len(neg))

def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]: j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1): r[order[k]] = avg
        i = j + 1
    return r

def spearman(x, y):
    rx, ry = ranks(x), ranks(y); n = len(x)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0

def mw_p(a, b):
    """p bilatéral approx normale de Mann-Whitney."""
    n1, n2 = len(a), len(b)
    if not n1 or not n2: return None
    u = sum((1.0 if x > y else 0.5 if x == y else 0.0) for x in a for y in b)
    mu = n1 * n2 / 2; sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    z = (u - mu) / sd
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))

def agree(a, b):
    """deux réponses concordantes : même abstention, ou recouvrement F1 >= 0.5"""
    ab = M.RE_ABS.search((a or "").lower()) is not None
    bb = M.RE_ABS.search((b or "").lower()) is not None
    if ab and bb: return True
    if ab != bb: return False
    return M.f1(a, b) >= 0.5

rows = []; missing = []
for t in sample_tasks():
    j = J.get(t["q"])
    if not j: missing.append(t["q"]); continue
    s = t["s"]; s1 = s[0] if s else 0.0; s2 = s[1] if len(s) > 1 else 0.0
    t["s1"], t["s2"] = s1, s2
    t["marge_abs"] = s1 - s2
    t["marge_rel"] = (s1 - s2) / s1 if s1 > 0 else 0.0
    t["ratio"] = s2 / s1 if s1 > 0 else 1.0
    t["cut"] = (s[5] if len(s) > 5 else 0.0) - (s[6] if len(s) > 6 else 0.0)
    t["j"] = j["jnew"]; t["ans"] = j["new"]; t["old"] = j["old"]; t["newb"] = j["newb"]
    t["abst"] = int(M.RE_ABS.search((j["new"] or "").lower()) is not None)
    t["chan_2e"] = 0 if agree(j["new"], j["newb"]) else 1     # changement entre les 2 passages
    t["chan_pol"] = 0 if agree(j["new"], j["old"]) else 1
    rows.append(t)

print("questions alignées :", len(rows), "· manquantes :", len(missing))
n = len(rows); acc = sum(r["j"] for r in rows) / n
print(f"justesse (juge officiel, NEW) : {acc:.3f}  · abstentions : {sum(r['abst'] for r in rows)}/{n}")

def report(name, key):
    cor = [r[key] for r in rows if r["j"] == 1]
    err = [r[key] for r in rows if r["j"] == 0]
    a = auc(cor, err)
    print(f"  {name:34s} AUC {a:.3f}  · moy juste {statistics.mean(cor):.3f} vs faux {statistics.mean(err):.3f} · p(MW) {mw_p(cor, err):.3f} · ρ {spearman([r[key] for r in rows],[r['j'] for r in rows]):+.2f}")

print("\n=== 1. Marge de récupération (s1−s2) prédit-elle la justesse ? ===")
for name, k in [("marge relative (s1−s2)/s1", "marge_rel"), ("marge absolue", "marge_abs"),
                ("ratio s2/s1 (bas = sûr)", "ratio"), ("force du 1er score (témoin)", "s1"),
                ("saut après le top-6 (témoin)", "cut")]:
    report(name, k)

print("\n=== 2. Le « second passage » (changement de réponse) ===")
for name, k in [("changement dates ↔ sans dates", "chan_2e"), ("changement politique stricte ↔ nouvelle", "chan_pol")]:
    a = [r for r in rows if r[k] == 0]; b = [r for r in rows if r[k] == 1]
    if a and b:
        print(f"  {name} : stable n={len(a)} justesse {sum(r['j'] for r in a)/len(a):.2f} · CHANGÉ n={len(b)} justesse {sum(r['j'] for r in b)/len(b):.2f} · AUC(score=changement) {auc([r['marge_rel'] for r in rows if r[k]==1],[r['marge_rel'] for r in rows if r[k]==0]):.2f} (marge↔changement)")

print("\n=== 3. La marge prédit-elle l'abstention ? ===")
ab = [r["marge_rel"] for r in rows if r["abst"]]; ok = [r["marge_rel"] for r in rows if not r["abst"]]
print(f"  abstentions n={len(ab)} marge moy {statistics.mean(ab):.3f} · réponses n={len(ok)} marge moy {statistics.mean(ok):.3f} · AUC {auc(ok, ab):.3f} (prob que non-abstention ait marge > abstention)")

print("\n=== 4. Parmi les réponses données (hors abstentions) ===")
r2 = [r for r in rows if not r["abst"]]
cor = [r["marge_rel"] for r in r2 if r["j"] == 1]; err = [r["marge_rel"] for r in r2 if r["j"] == 0]
print(f"  n={len(r2)} justesse {sum(r['j'] for r in r2)/len(r2):.2f} · AUC marge {auc(cor, err):.3f} · p(MW) {mw_p(cor, err):.3f}")

# conserve le détail
(HERE / "indicateur_perturbation_resultats.json").write_text(json.dumps(rows, ensure_ascii=False))
print("\n→ indicateur_perturbation_resultats.json")
