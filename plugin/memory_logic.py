"""ANIMA memory logic for the anima-memory Hermes plugin (stdlib only).

Pure helpers over mem.py: topic matching for the per-turn mini-packet,
decision-marker extraction for the end-of-turn capture, per-session dedupe.
"""
from __future__ import annotations

import math
import os
import re
import threading

STOP = {"voir", "vois", "voyons", "let", "go", "stp", "svp", "plait", "plaît", "check", "test", "tests","fais", "faut", "veux", "veux", "peux", "dois", "sais", "vois", "viens", "mets", "prends", "donne", "parle", "dis", "dire", "allez", "voila", "voilà", "merci", "alors", "okii", "okay",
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

_CORR_RE = re.compile(
    r"\b(correction|corrig[ée]e?s?|d[ée]menti|infirm[ée]e?s?|annul[ée]e?s?|remplac[ée]e?s?|"
    r"faux|fausse|erron[ée]e?s?|finalement|en fait|rectifi[ée]e?s?|actualis[ée]e?s?|"
    r"mis à jour|mise à jour|d[ée]sormais)\b", re.I)

_lock = threading.Lock()
_state: dict[str, dict] = {}

_CACHE_TOPICS = {"sig": None, "topics": []}


def topics(mem):
    """load_all() mis en cache par signature du dossier : (nom, mtime_ns, taille, ino) de chaque
    .md, mtime du fichier de rappels, date du jour (âges, tiers, chaleur sont recalculés au
    changement de jour). Tout sujet ajouté / modifié / supprimé change la signature -> relecture.
    Mesuré : 11 sujets 5,5 ms -> 0,03 ms ; 1000 sujets 491 ms -> 0,5 ms (lecture en cache)."""
    try:
        d = getattr(mem, "TOPICS", "") or ""
        if not d or not os.path.isdir(d):
            return mem.load_all()
        entries = []
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(".md"):
                    st = e.stat()
                    entries.append((e.name, st.st_mtime_ns, st.st_size, st.st_ino))
        entries.sort()
        rc = getattr(mem, "RECALLS", "") or ""
        try:
            rm = os.stat(rc).st_mtime_ns if rc else 0
        except OSError:
            rm = 0
        import datetime as _d
        sig = (d, tuple(entries), rm, _d.date.today().isoformat())
        if _CACHE_TOPICS.get("sig") == sig:
            return _CACHE_TOPICS["topics"]
        ts = mem.load_all()
        _CACHE_TOPICS.update({"sig": sig, "topics": ts})
        return ts
    except Exception:
        return mem.load_all()


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", (text or "").lower())
            if len(w) >= 4 and w not in STOP]


def match_topics(mem, text: str, max_n: int = 3):
    """Topics scored by IDF over the query words, descending: [(score, topic)]."""
    ws = words(text)
    if not ws:
        return []
    ts = topics(mem)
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


_EMB = {}


def affinite(mem, text: str):
    """Signal d'affinité (embeddings e5-small) : (slug, similarité) ou None si indisponible.

    L'intuition comme porte : le thème est « senti » avant toute similarité lexicale.
    Modèle chargé une fois par processus, vecteurs des sujets mémorisés tant que
    leur signature (slug, last_touch, longueur du corps) ne change pas."""
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None
    try:
        ts = topics(mem)
        if not ts:
            return None
        import zlib
        key = tuple((t["slug"], t.get("last_touch") or "", zlib.crc32((t.get("body") or "").encode("utf-8"))) for t in ts)
        if _EMB.get("key") != key:
            st = _EMB.get("model")
            if st is None:
                st = SentenceTransformer("intfloat/multilingual-e5-small")
                _EMB["model"] = st
            docs = [f"passage: {(t.get('title') or '')} {(t.get('body') or '')[:600]}" for t in ts]
            _EMB.update({"key": key, "slugs": [t["slug"] for t in ts],
                         "topics": ts, "V": st.encode(docs, normalize_embeddings=True)})
        q = _EMB["model"].encode([f"query: {text}"], normalize_embeddings=True)[0]
        sims = _EMB["V"] @ q
        j = int(sims.argmax())
        return _EMB["slugs"][j], float(sims[j])
    except Exception:
        return None


def match_topics_gated(mem, text: str, max_n: int = 3):
    """match_topics derrière une porte d'affinité (mesurée : 10/11 top-1, 0/6 faux positifs).

    Règle : accepté si sim ≥ 0.845 · ou si sim ≥ 0.84 ET accord avec le lexical ;
    sinon abstention (le verifier / la recherche prendront le relais). Sans modèle
    d'embeddings disponible : comportement lexical inchangé."""
    hits = match_topics(mem, text, max_n)
    aff = affinite(mem, text)
    if aff is None:
        return hits
    slug, sim = aff
    if sim >= 0.845 or (sim >= 0.84 and hits and hits[0][1].get("slug") == slug):
        t = next((h[1] for h in hits if h[1].get("slug") == slug), None)
        if t is None:
            t = next((x for x in _EMB.get("topics", []) if x.get("slug") == slug), None)
        if t is None:
            return hits
        s = max([h[0] for h in hits if h[1].get("slug") == slug], default=2.1)
        ordered = [(max(s, 2.1), t)] + [h for h in hits if h[1].get("slug") != slug]
        return ordered[:max_n]
    return []


_EMO_POS = {"merci", "parfait", "super", "bien", "réussi", "reussie", "gagné", "gagne", "validé", "valide",
            "bravo", "content", "fière", "fier", "excellent", "avance", "progrès", "progres", "succès", "succes",
            "résolu", "resolu", "conforme", "juste", "génial", "genial"}
_EMO_NEG = {"faux", "erreur", "échec", "echec", "raté", "rate", "perdu", "perte", "non", "contredit", "bug",
            "cassé", "casse", "panne", "grave", "danger", "problème", "probleme", "blocage", "bloqué", "bloque",
            "refus", "refusé", "refuse", "urgence", "urgent", "urgente", "oublie", "oublié", "oublie"}
_EMO_URG = {"urgent", "urgente", "maintenant", "vite", "immédiatement", "immediatement", "deadline", "échéance",
            "echeance", "aujourd'hui", "ce soir", "dernier"}
_EMO_STAKE = {"€", "euro", "euros", "santé", "sante", "médecin", "medecin", "juge", "tribunal", "avocat",
              "impôt", "impot", "amende", "contrat", "signer", "paie", "salaire", "investir", "retraite"}


def emotion_label(text: str) -> dict:
    """Vecteur émotion synthétique d'une ligne : valence (-1..1), éveil (0..1), enjeu (0..1), saillance (0..1).
    Heuristique : lexique + ponctuation + montants + vocabulaire d'échéance. Aucun modèle."""
    t = (text or "").lower()
    ws = set(re.findall(r"[a-zà-ÿ]+", t))
    pos = len(ws & _EMO_POS); neg = len(ws & _EMO_NEG)
    valence = round(max(-1.0, min(1.0, (pos - neg) / 2.0)), 2)
    letters = sum(c.isalpha() for c in text)
    caps = sum(c.isupper() for c in text) / max(1, letters)
    marks = min(3, len(re.findall(r"[!?]", text)))
    urgent = len(ws & _EMO_URG)
    arousal = round(min(1.0, 0.15 * marks + 0.7 * caps + 0.2 * min(2, urgent) + (0.15 if len(text) > 300 else 0)), 2)
    stake = round(min(1.0, 0.2 * len(ws & _EMO_STAKE) + (0.4 if re.search(r"\d+\s?(€|euros?|k€)", t) else 0)
                      + (0.3 if re.search(r"\b(\d{4}-\d{2}-\d{2})\b", t) else 0)), 2)
    surprise = 0.5 if re.search(r"contredit|contraire|alors que|mais", t) else 0.0
    salience = round(min(1.0, max(abs(valence), 0.5 * arousal + 0.3 * stake + 0.2 * surprise)), 2)
    return {"valence": valence, "eveil": arousal, "enjeu": stake, "surprise": surprise, "saillance": salience}


def constellation(mem, text: str):
    """Complexe constellé (Jung) : un indice — une ancre du sujet, ou un mot d'une de ses lignes à forte
    charge — suffit à activer le sujet. Retourne [(sujet, ligne_cœur, charge, indice)] ; la ligne_cœur
    est la ligne de journal la plus chargée (emotion_label)."""
    tl = (text or "").lower()
    if len(tl.strip()) < 4:
        return []
    out = []
    for t in topics(mem):
        anc = [str(a).lower() for a in (t.get("ancres") or []) if len(str(a)) >= 4]
        hit = next((a for a in anc if a in tl), "")
        if hit:
            j = [l.strip() for l in (t.get("body") or "").splitlines() if l.strip().startswith("- 20")]
            if j:
                e = {l: emotion_label(l)["saillance"] for l in j}
                best = max(j, key=lambda l: e[l])
                out.append((t, best, e[best], hit))
    return out


def ecarte(body: str, journal=None) -> str:
    """Neti neti : renvoie la derniere ligne du journal qui dit ce qui a ete ecarte / refuse
    (rejet, refus, non retenu, negatif, abandon) — pour que le reveil n'y revienne pas."""
    rx = re.compile(r"(REFUS[EÉ]E|rejet[ée]?e?\b|écart[éee]\b|non retenu|N[EÉ]GATIF|abandonn|échou|echou)", re.I)
    lines = journal if journal is not None else [l.strip() for l in (body or "").splitlines() if l.strip().startswith("- 20")]
    for l in reversed(lines):
        if rx.search(l):
            return l
    return ""



def obs_format(l: str, today=None) -> str:
    """Format « observation » de la mémoire vivante (v16/v18) : date du fait + priorité 🔴🟡🟢
    (issue de la saillance) + âge relatif [J-N] par rapport à aujourd'hui (modèle à trois dates)."""
    import datetime as _d
    try:
        today = today or _d.date.today()
        m = re.match(r"^-?\s*(\d{4})-(\d{2})-(\d{2})\s*[—–-]?\s*(.*)$", l.strip())
        if not m:
            return l.strip()
        d = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        try:
            days = (today - _d.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))).days
        except Exception:
            days = None
        try:
            sal = float(emotion_label(l).get("saillance", 0.3))
        except Exception:
            sal = 0.3
        emoji = "🔴" if sal >= 0.7 else ("🟡" if sal >= 0.4 else "🟢")
        tail = f" [J-{days}]" if days is not None else ""
        return f"- {d}{tail} {emoji} {m.group(4).strip()}"
    except Exception:
        return l.strip()


def levier(t: dict, today=None) -> str:
    """Le levier (v29/v34) : point d'appui temporel — aujourd'hui, fait le plus recent,
    fait le plus ancien, ages en jours, nombre de faits dates."""
    import datetime as _d
    try:
        today = today or _d.date.today()
        j = [l.strip() for l in (t.get("body") or "").splitlines() if l.strip().startswith("- 20")]
        try:
            ds = sorted(_d.date(int(l[2:6]), int(l[7:9]), int(l[10:12])) for l in j if len(l) >= 12 and l[2:6].isdigit())
        except Exception:
            ds = []
        if not ds:
            return ""
        first, last = ds[0], ds[-1]
        return (f"Le levier : dernier fait {last.isoformat()} (J-{(today - last).days}) · "
                f"premier {first.isoformat()} (J-{(today - first).days}) · {len(j)} faits")
    except Exception:
        return ""

def echeances_dues(mem, announced=None, horizon_days: int = 0) -> list:
    """Échéances pas encore annoncées cette session : échues (<= aujourd'hui) et, avec
    horizon_days, celles qui tombent dans les N prochains jours.
    Renvoie [{slug, echeance, nxt, days}] trié par date (days < 0 = dépassée)."""
    try:
        import datetime as _d
        today = _d.date.today()
        lim = (today + _d.timedelta(days=max(0, int(horizon_days)))).isoformat()
        seen = set(announced or [])
        out = []
        for t in topics(mem):
            e = (t.get("echeance") or "").strip()[:10]
            if e and e <= lim and t.get("slug") not in seen:
                try:
                    dd = (_d.date(int(e[:4]), int(e[5:7]), int(e[8:10])) - today).days
                except Exception:
                    dd = None
                out.append({"slug": t.get("slug"), "echeance": e,
                            "nxt": (t.get("nxt") or "").strip()[:120], "days": dd})
        return sorted(out, key=lambda x: x["echeance"])
    except Exception:
        return []


def micro_rappel(mem, max_n: int = 4) -> str:
    """Micro-rappel (~40 tokens) : date du jour, sujets les plus chauds avec leur age,
    echeances echues. Ceinture de securite des longues sessions (reancrage periodique)."""
    try:
        import datetime as _d
        today = _d.date.today()
        ts = topics(mem)
        hot = sorted(ts, key=lambda x: -(x.get("heat") or 0))[:max_n]
        parts = [f"{t['slug']} (J-{int(t['age'])})" for t in hot if t.get("age") is not None]
        ech = [f"{t['slug']} {t['echeance']}" for t in ts
               if (t.get("echeance") or "").strip() and str(t["echeance"]) <= today.isoformat()]
        out = f"Micro-rappel memoire : aujourd'hui {today.isoformat()} · chauds : {', '.join(parts)}"
        if ech:
            out += " · echus : " + "; ".join(ech)
        return out
    except Exception:
        return ""


def topic_mini_packet(mem, t: dict, budget_tokens: int = 160, query: str = "") -> str:
    """Compact per-turn context for one topic (bounded, never the whole body).

    Si `query` est fourni : les deux lignes de journal les plus en rapport avec la
    question sont servies (même nombre, même budget) au lieu des deux dernières."""
    maxc = int(budget_tokens * 3.2)
    age = mem.age_label(t["age"]) if hasattr(mem, "age_label") else f"{int(t.get('age', 0))} j"
    lignes = [f"[{t['addr']}] {t['title']} ({t.get('tier', '')}, il y a {age})"]
    nxt = (t.get("nxt") or "").strip()
    if nxt:
        lignes.append(f"Prochain pas : {nxt[:140]}")
    journal = [l.strip() for l in (t.get("body") or "").splitlines() if l.strip().startswith("- 20")]
    emo = [emotion_label(l)["saillance"] for l in journal]
    sel_idx = list(range(len(journal)))[-2:]
    if query and journal:
        qw = {w for w in re.findall(r"\w+", query.lower()) if len(w) >= 4}
        if qw:
            def _hit(i):
                return len(qw & set(re.findall(r"\w+", journal[i].lower())))
            scored = sorted(range(len(journal)), key=lambda i: (-_hit(i), -emo[i], -i))
            keep = [i for i in scored[:2] if _hit(i) > 0]
            if keep:
                sel_idx = sorted(keep)
            # aucun mot en commun : on reste sur les deux dernières (l'émotion seule ramenait de vieilles
            # lignes à pic — ex. « V0a REFUSÉE » — au lieu de l'état courant), cf. note §19.
        # sans requête : les deux dernières aussi
    # La dernière correction datée du journal est toujours servie : sinon une question dont les
    # mots ne recoupent pas la ligne de correction ne verrait que l'ancienne valeur (périmée).
    if journal:
        for _ci in range(len(journal) - 1, -1, -1):
            if _CORR_RE.search(journal[_ci]):
                if _ci not in sel_idx:
                    sel_idx = sorted((sorted(sel_idx)[1:] if len(sel_idx) >= 2 else sel_idx) + [_ci])
                break
    for i in sel_idx:
        l = obs_format(journal[i])
        lignes.append(l[:330 if emo[i] >= 0.7 else 220])
    # Correction datée : si la ligne la plus récente sélectionnée est une correction et qu'une
    # ligne plus ancienne est aussi montrée, on le dit explicitement (l'ancienne valeur est périmée).
    _s_idx = sorted(sel_idx)
    if len(_s_idx) >= 2:
        for i in reversed(_s_idx):
            if _CORR_RE.search(journal[i]):
                lignes.append(f"⚠ Correction datée ({journal[i][2:12]}) : elle remplace la ligne antérieure, "
                              f"périmée — le fait le plus récent l'emporte.")
                break
    _lev = levier(t)
    if _lev:
        lignes.append(_lev[:160])
    ec = ecarte(t.get("body") or "")
    if ec and ec not in "\n".join(lignes):
        lignes.append("Écarté (à ne pas refaire) : " + ec[:150])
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
    fr = float(t.get("fraicheur") or t.get("age") or 0)
    if 14 < fr <= 30:
        lignes.append(f"⏳ TTL état : dernier fait daté de {int(fr)} j — confirmer avant d'agir (viveka)")
    if query and journal:
        try:
            qw2 = {w for w in re.findall(r"\w+", query.lower()) if len(w) >= 4}
            hits = [len(qw2 & set(re.findall(r"\w+", journal[i].lower()))) for i in range(len(journal))]
            head = set(words((t.get("title") or "") + " " + (t.get("nxt") or "")))
            if qw2 and max(hits or [0]) <= 1 and not (qw2 & head):
                lignes.append("⚠ Confiance faible : peu de recouvrement avec ce sujet — ne pas affirmer")
        except Exception:
            pass
    txt = "\n".join(lignes)
    if len(txt) > maxc:
        # garder le levier : raccourcir d'abord les lignes de journal (jamais plus de 110 car.)
        excess = len(txt) - maxc
        for k in list(range(len(lignes))):
            if excess <= 0:
                break
            if lignes[k].startswith("- 20") and len(lignes[k]) > 90:
                cut = min(excess, len(lignes[k]) - 90)
                lignes[k] = lignes[k][:-cut].rstrip() + "…"
                excess -= cut + 1
        txt = "\n".join(lignes)
    if len(txt) > maxc:
        txt = txt[:maxc].rsplit("\n", 1)[0]
    return txt


def response_uses_topic(resp: str, t: dict) -> bool:
    """Boucle d'utilité : la réponse s'appuie-t-elle visiblement sur le sujet ?
    (≥ 2 mots significatifs communs avec le titre + le prochain pas + les 2 dernières lignes de journal)."""
    ws = set(words(resp))
    if not ws:
        return False
    j = [l for l in (t.get("body") or "").splitlines() if l.strip().startswith("- 20")]
    txt = " ".join([(t.get("title") or ""), (t.get("nxt") or "")] + j[-2:])
    return len(ws & set(words(txt))) >= 2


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
