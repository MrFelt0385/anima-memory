"""Récupération ANIMA — BM25 (remplace l'IDF pondéré « min(3,c)·log(1+n/df) »).
Décidé le 2026-12-19 : BM25 top-12 = 31/60 (51,7 %) au juge officiel LongMemEval oracle,
contre 28/60 (46,7 %) pour l'IDF top-12 (gagne 3, perd 0). Le voisinage ±1 et le prior de rôle
n'ont pas aidé (45,0 % et 48,3 %).
"""
import math, re, unicodedata
from collections import Counter
import config as CFG

_STOP = set("a an the and or but if of to in on at for with from by is are was were be been being am do does did have has had will would can could should may might this that these those it its he she they them his her their you your i me my we our as so not no up out about into over after before what when where who whom which how why".split())

def tok(s):
    s = unicodedata.normalize("NFD", (s or "").lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in _STOP and len(w) > 1]

def bm25_rank(lines, question, k1=1.2, b=0.75):
    n = len(lines)
    if not n: return []
    docs = [tok(l["date"] + " " + l["text"]) for l in lines]
    df = Counter()
    for d in docs: df.update(set(d))
    avgdl = sum(len(d) for d in docs) / n
    qt = list(dict.fromkeys(tok(question)))
    scores = []
    for i, d in enumerate(docs):
        c = Counter(d); s = 0.0
        for w in qt:
            f = c.get(w, 0)
            if f:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / max(1e-9, avgdl)))
        scores.append((s, i))
    scores.sort(reverse=True)
    return [i for s, i in scores if s > 0]

def top_lines(lines, question, k=None):
    k = CFG.TOP_K if k is None else k
    idx = bm25_rank(lines, question)[:k]
    return [lines[i] for i in idx]
