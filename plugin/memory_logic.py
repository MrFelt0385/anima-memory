"""ANIMA memory logic for the anima-memory Hermes plugin (stdlib only).

Pure helpers over mem.py: topic matching for the per-turn mini-packet,
decision-marker extraction for the end-of-turn capture, per-session dedupe.
"""
from __future__ import annotations

import math
import re
import threading

STOP = {"fais", "faut", "veux", "veux", "peux", "dois", "sais", "vois", "viens", "mets", "prends", "donne", "parle", "dis", "dire", "allez", "voila", "voilà", "merci", "alors", "okii", "okay",
    "dans", "pour", "avec", "quoi", "quel", "quelle", "quels", "quelles", "comment",
    "pourquoi", "est", "sont", "les", "des", "une", "aux", "par", "sur", "que", "qui",
    "fait", "faire", "cette", "tout", "tous", "toute", "toutes", "elle", "elles", "nous",
    "vous", "mais", "donc", "alors", "quand", "combien", "encore", "depuis", "entre",
    "leur", "leurs", "même", "aussi", "plus", "moins", "sans", "sous", "chez", "vers",
    "peut", "doit", "être", "avoir", "était", "sera", "sais", "bien", "très", "toujours",
    "jamais", "rien", "donc", "voilà", "oui", "non", "merci", "salut", "bonjour",
}

_DECISION_RE = re.compile(
    r"(?im)^\s*(?:[-*\u2022]\s*)?(?:\*\*)?(?:d[ée]cision|d[ée]cid[ée]|ent[ée]rin[ée]|retenu)"
    r"(?:\*\*)?\s*[:\u2014\u2013-]\s*(.+)$"
)

_lock = threading.Lock()
_state: dict[str, dict] = {}


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", (text or "").lower())
            if len(w) >= 4 and w not in STOP]


def match_topics(mem, text: str, max_n: int = 3):
    """Topics scored by IDF over the query words, descending: [(score, topic)]."""
    ws = words(text)
    if not ws:
        return []
    ts = mem.load_all()
    if not ts:
        return []
    n = len(ts)
    uniq = list(dict.fromkeys(ws))
    tl = (text or "").lower()
    df = {w: sum(1 for t in ts if w in (t.get("full") or "").lower()) for w in uniq}
    out = []
    for t in ts:
        full = (t.get("full") or "").lower()
        s = 0.0
        for w in uniq:
            c = full.count(w)
            if c:
                s += min(4, c) * math.log(1 + n / max(1, df[w]))
        title = (t.get("title") or "").lower()
        if tl and title and (tl in title or any(w in title for w in uniq if df[w] <= 2)):
            s += 2.0
        if s > 0:
            out.append((s, t))
    out.sort(key=lambda x: -x[0])
    return out[:max_n]


def topic_mini_packet(mem, t: dict, budget_tokens: int = 160) -> str:
    """Compact per-turn context for one topic (bounded, never the whole body)."""
    maxc = int(budget_tokens * 3.2)
    age = mem.age_label(t["age"]) if hasattr(mem, "age_label") else f"{int(t.get('age', 0))} j"
    lignes = [f"[{t['addr']}] {t['title']} ({t.get('tier', '')}, il y a {age})"]
    nxt = (t.get("nxt") or "").strip()
    if nxt:
        lignes.append(f"Prochain pas : {nxt[:140]}")
    journal = [l.strip() for l in (t.get("body") or "").splitlines() if l.strip().startswith("- 20")]
    for l in journal[-2:]:
        lignes.append(l[:200])
    e = t.get("echeance") or ""
    try:
        if e and mem.age_days(e) > 0:
            lignes.append(f"Alerte : échéance {e} DÉPASSÉE, aucune trace de résolution")
    except Exception:
        pass
    absences = t.get("absences") or []
    if absences:
        lignes.append("Absences : " + absences[-1][:160])
    if any(re.search(r"\[s:[^\]\s]+\]", l) for l in journal[-2:]):
        lignes.append(f"Source d'origine : mem source {t['slug']}")
    if float(t.get("fraicheur") or t.get("age") or 0) > 30:
        lignes.append("⚠ état ancien : à revérifier avant d'affirmer (mem source ou mem verifier)")
    txt = "\n".join(lignes)
    if len(txt) > maxc:
        txt = txt[:maxc].rsplit("\n", 1)[0]
    return txt


def decision_lines(text: str, max_n: int = 2) -> list[str]:
    """Explicit decision markers only ('Décision : …' at line start)."""
    out = []
    for m in _DECISION_RE.finditer(text or ""):
        v = re.sub(r"[*_`]+", "", m.group(1)).strip().strip(" .;:")
        if 8 <= len(v) <= 220:
            out.append(v)
        if len(out) >= max_n:
            break
    return out


def set_last_topic(session_id, slug: str) -> None:
    with _lock:
        s = _state.setdefault(str(session_id or "_"), {})
        s["last"] = slug
        if len(_state) > 300:
            for k in list(_state)[:100]:
                _state.pop(k, None)


def get_last_topic(session_id) -> str:
    with _lock:
        return (_state.get(str(session_id or "_")) or {}).get("last", "")
