"""ANIMA memory logic for the anima-memory Hermes plugin (stdlib only).

Pure helpers over mem.py: topic matching for the per-turn mini-packet,
decision-marker extraction for the end-of-turn capture, per-session dedupe.
"""
from __future__ import annotations

import math
import os
import re
import threading
from pathlib import Path

STOP = {"voir", "vois", "voyons", "let", "go", "stp", "svp", "plait", "plaît", "check", "test", "tests","fais", "faut", "veux", "veux", "peux", "dois", "sais", "vois", "viens", "mets", "prends", "donne", "parle", "dis", "dire", "allez", "voila", "voilà", "merci", "alors", "okii", "okay",
    "dans", "pour", "avec", "quoi", "quel", "quelle", "quels", "quelles", "comment",
    "pourquoi", "est", "sont", "les", "des", "une", "aux", "par", "sur", "que", "qui",
    "fait", "faire", "cette", "tout", "tous", "toute", "toutes", "elle", "elles", "nous",
    "vous", "mais", "donc", "alors", "quand", "combien", "encore", "depuis", "entre",
    "leur", "leurs", "même", "aussi", "plus", "moins", "sans", "sous", "chez", "vers",
    "peut", "doit", "doivent", "peuvent", "veulent", "faits", "faites", "devient", "être", "avoir", "était", "sera", "sais", "bien", "très", "toujours",
    "jamais", "rien", "donc", "voilà", "oui", "non", "merci", "salut", "bonjour",
    "doivent", "devoir", "peuvent", "veulent", "vouloir", "savoir", "après", "avant",
    "selon", "ainsi", "faites", "faits", "celui", "celle", "ceux", "celles", "dont", "lors",
}

_PHRASE_SEPS = (". ", " ; ", "; ", " · ", ", ")


def _coupe_phrase(s: str, maxc: int) -> str:
    """Coupe à la DERNIÈRE fin de phrase ou de clause avant maxc — jamais en plein mot
    ni au milieu d'un groupe (leçon du banc : « début décemb… » perdait la fenêtre 30/11-06/12).
    Les tirets cadratins et deux-points ne sont pas des frontières : on ne coupe pas dessus."""
    s = (s or "").strip()
    if maxc <= 0 or len(s) <= maxc:
        return s
    head = s[:max(1, maxc - 2)]
    k = max((head.rfind(sep) for sep in _PHRASE_SEPS), default=-1)
    if k >= int(maxc * 0.45):
        return head[:k + 1].rstrip() + " …"
    k = head.rfind(" ")
    if k > int(maxc * 0.3):
        head = head[:k]
    return head.rstrip() + "…"

_DECISION_RE = re.compile(
    r"(?im)^\s*(?:[-*\u2022]\s*)?(?:\*\*)?(?:d[ée]cision|d[ée]cid[ée]|ent[ée]rin[ée]|retenu)"
    r"(?:\*\*)?\s*[:\u2014\u2013-]\s*(.+)$"
)

_CORR_RE = re.compile(
    r"^(?:-\s*)?\d{4}-\d{2}-\d{2}\s*[—–-]?\s*([^:.\n]{0,50}?)\b"
    r"(correction|corrig[ée]e?s?|rectificatif|erratum|d[ée]menti)\b", re.I)
_CORR_WINDOW = 3  # une correction ne compte que dans les 3 dernières lignes du journal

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


def affinites(mem, text: str):
    """Similarités d'affinité (embeddings e5-small) pour TOUS les sujets : [(slug, sim)] trié,
    [] si indisponible. Modèle chargé une fois par processus, vecteurs des sujets mémorisés
    tant que leur signature (slug, last_touch, corps) ne change pas."""
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return []
    try:
        ts = topics(mem)
        if not ts:
            return []
        import zlib
        import numpy as np
        sigs = {t["slug"]: (t.get("last_touch") or "", zlib.crc32((t.get("body") or "").encode("utf-8")))
                for t in ts}
        if _EMB.get("sigs") != sigs:
            st = _EMB.get("model")
            if st is None:
                st = SentenceTransformer("intfloat/multilingual-e5-small")
                _EMB["model"] = st
            # cache incrémental : une écriture ne ré-encode que le sujet touché
            # (banc grossissement 20/12 : 132 sujets → 1 539 ms en tout ou rien, 1 sujet ≈ 20 ms)
            vecs = _EMB.get("vecs") or {}
            for t in ts:
                if (vecs.get(t["slug"]) or (None, None))[0] != sigs[t["slug"]]:
                    doc = f"passage: {(t.get('title') or '')} {(t.get('body') or '')[:600]}"
                    vecs[t["slug"]] = (sigs[t["slug"]], st.encode([doc], normalize_embeddings=True)[0])
            vecs = {t["slug"]: vecs[t["slug"]] for t in ts}
            _EMB.update({"sigs": sigs, "slugs": [t["slug"] for t in ts], "topics": ts, "vecs": vecs,
                         "V": np.array([vecs[t["slug"]][1] for t in ts])})
        q = _EMB["model"].encode([f"query: {text}"], normalize_embeddings=True)[0]
        sims = _EMB["V"] @ q
        return sorted(((sl, float(s)) for sl, s in zip(_EMB["slugs"], sims)), key=lambda x: -x[1])
    except Exception:
        return []


def affinite(mem, text: str):
    """Signal d'affinité (embeddings e5-small) : (slug, similarité) ou None si indisponible."""
    a = affinites(mem, text)
    return a[0] if a else None


def match_topics_gated(mem, text: str, max_n: int = 3):
    """match_topics derrière une porte d'affinité (mesurée : 10/11 top-1, 0/6 faux positifs).

    Règle d'origine : accepté si sim ≥ 0.845 · ou si sim ≥ 0.84 ET accord avec le lexical.
    Ajout 20/12 (2 questions réelles muettes malgré le bon sujet) :
      · le sujet lexicalement dominant (score ≥ 4) est accepté si sa similarité est ≥ 0.80
        et qu'il est dans les 3 premiers en affinité — ex. « Et AURORE ? » → bf3-aurore 0.8095 ;
      · le meilleur sujet d'affinité est accepté si sim ≥ 0.82 et qu'il figure dans les
        candidats lexicaux — ex. « Revenons à la mémoire de Hermes. » → hermes-memoire 0.8281.
    Sinon abstention (le verifier / la recherche prennent le relais). Sans embeddings : lexical."""
    hits = match_topics(mem, text, max(max_n, 5))
    aff = affinites(mem, text)
    if not aff:
        return hits
    top_slug, top_sim = aff[0]
    dsim = dict(aff)
    accept = ""
    if top_sim >= 0.845 or (top_sim >= 0.84 and hits and hits[0][1].get("slug") == top_slug):
        accept = top_slug
    elif hits and hits[0][0] >= 4.0:
        lex_slug = hits[0][1].get("slug")
        if dsim.get(lex_slug, 0.0) >= 0.80 and lex_slug in [s for s, _ in aff[:3]]:
            accept = lex_slug
    if not accept and top_sim >= 0.82 and any(h[1].get("slug") == top_slug for h in hits):
        accept = top_slug
    if not accept and hits and hits[0][0] >= 5.0:
        # 20/12 (banc grossissement) : question factuelle nette sur un sujet vivant — le
        # lexical est fort et sans rival (« Que devient le déficit en fin de période ? » :
        # chronolex 7,5 seul, affinité 0,788). La porte ne doit pas se taire devant une
        # évidence lexicale ; plancher d'affinité 0,77 pour écarter le hors-sujet.
        lex_slug = hits[0][1].get("slug")
        second = hits[1][0] if len(hits) > 1 else 0.0
        if dsim.get(lex_slug, 0.0) >= 0.77 and hits[0][0] >= 1.5 * max(second, 1e-9):
            accept = lex_slug
    if not accept:
        return []
    t = next((h[1] for h in hits if h[1].get("slug") == accept), None)
    if t is None:
        t = next((x for x in _EMB.get("topics", []) if x.get("slug") == accept), None)
    if t is None:
        return hits
    s = max([h[0] for h in hits if h[1].get("slug") == accept], default=2.1)
    ordered = [(max(s, 2.1), t)] + [h for h in hits if h[1].get("slug") != accept]
    return ordered[:max_n]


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
                out.append({"slug": t.get("slug"), "title": t.get("title") or t.get("slug"),
                            "echeance": e,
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


def _topic_name_words(t: dict) -> set:
    return set(re.findall(r"\w+", f"{t.get('slug') or ''} {t.get('title') or ''}".lower()))


def _journal_relevance(journal: list, query: str, t: dict) -> list:
    """Score de pertinence de chaque ligne de journal pour la question : IDF sur les lignes
    + rapprochement par racine de 5 lettres des deux côtés (calculs ≈ calculé, seuils ≈ seuil,
    corriger ≈ correction). Les mots du nom du sujet (slug/titre) sont ignorés : ils désignent
    le sujet, pas la question.
    Retourne [0.0] * N quand la question ne porte aucun mot informatif (briefing)."""
    N = len(journal)
    if not N or not (query or "").strip():
        return [0.0] * N
    qw = [w for w in dict.fromkeys(words(query)) if w not in _topic_name_words(t)]
    if not qw:
        return [0.0] * N
    toks = [set(re.findall(r"\w+", l.lower())) for l in journal]
    stems = [{w[:5] for w in tk if len(w) >= 5} for tk in toks]
    out = []
    for i in range(N):
        sc = 0.0
        for w in qw:
            df = sum(1 for tk in toks if w in tk)
            if df == 0 and len(w) >= 5:
                df = sum(1 for st in stems if w[:5] in st)
            if df == 0:
                continue
            idf = math.log(1 + N / (1 + df))
            if w in toks[i]:
                sc += idf
            elif len(w) >= 5 and w[:5] in stems[i]:
                sc += 0.6 * idf
        out.append(sc)
    return out


def etat_extrait(t: dict, maxc: int = 170) -> str:
    """Premier paragraphe de la section « ## État » du sujet, ou le paragraphe qui commence par
    « État » — la synthèse tenue par l'humain, servie au briefing quand le message ne fait que
    nommer le sujet. Jamais coupée en plein mot."""
    body = t.get("body") or ""
    m = re.search(r"^##\s*[ÉE]tat[^\n]*\n(.*?)(?=^##\s|\Z)", body, re.M | re.S)
    if not m:
        return ""
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", m.group(1)) if p.strip()]
    if not paras:
        return ""
    pick = ""
    for p in paras:
        plain = re.sub(r"^[\s*>#*-]+", "", p.replace("**", "").replace("`", "")).strip()
        if plain.lower().startswith("état"):
            pick = plain
            break
    if not pick:
        pick = re.sub(r"^[\s*>#*-]+", "", paras[0].replace("**", "").replace("`", "")).strip()
    return _coupe_phrase(pick, maxc)


def _voisins_liens(mem, slug: str) -> list:
    """Voisins du sujet dans liens.json (similarité, ordre décroissant).
    Repli : ordre des sujets. [] si le fichier est absent."""
    try:
        import json as _j
        base = Path(getattr(mem, "__file__", "") or "").parent
        p = base / "liens.json"
        if not p.exists():
            return []
        d = _j.loads(p.read_text(encoding="utf-8"))
        return [v[0] for v in (d.get(slug) or []) if isinstance(v, list) and v]
    except Exception:
        return []


def liens_inter_sujets(mem, t: dict, query: str = "", max_n: int = 1, maxc: int = 130) -> list:
    """Liens inter-sujets (source→sink) : une ligne de journal d'un AUTRE sujet — pris parmi les
    voisins du sujet dans liens.json — qui cite celui-ci (nom ou ancre) ET recoupe la question,
    réduite à sa clause porteuse. Ex. pour AURORE : « Lié (bf3-app, 2026-09-12) : base tests
    AURORE 1588 ». Classement : voisin le plus proche, clause courte (un fait, pas une phrase
    de contexte), chiffres d'abord, date la plus récente."""
    try:
        ts = topics(mem)
        keys = [w for w in _topic_name_words(t) if len(w) >= 5 and w not in STOP]
        keys += [str(a).strip().lower() for a in (t.get("ancres") or [])
                 if re.fullmatch(r"[\w'’-]{4,}", str(a).strip().lower())]
        keys = list(dict.fromkeys(keys))[:8]
        if not keys:
            return []
        # mot de tête du titre (« mémoire » pour hermes-memoire, « aurore » pour bf3-aurore) :
        # un lien qui le porte parle vraiment du sujet, pas d'une mention en passant.
        tete = next((w for w in re.findall(r"\w+", (t.get("title") or "").lower())
                     if len(w) >= 5 and w not in STOP), "")
        qw = set(words(query))
        ordre = {s: i for i, s in enumerate(_voisins_liens(mem, t.get("slug") or ""))}
        cands = []
        for o in ts:
            if o.get("slug") == t.get("slug"):
                continue
            lignes = [x.strip() for x in (o.get("body") or "").splitlines() if x.strip().startswith("- 20")]
            for l in lignes[-60:]:
                ll = l.lower()
                hit = next((k for k in keys if re.search(r"\b" + re.escape(k) + r"\b", ll)), "")
                if not hit:
                    continue
                if qw and not (qw & set(re.findall(r"\w+", ll))):
                    continue
                morceaux = [c.strip() for c in re.split(r"\s*[;·]\s*|(?<=\.)\s+", l) if c.strip()]
                cl = next((c for c in morceaux if re.search(r"\b" + re.escape(hit) + r"\b", c.lower())), l)
                cl = cl.lstrip("- ").strip()
                cl = re.sub(r"^(?:(?:\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})\s*[—–-]?\s*)+", "", cl).strip()
                if len(cl) < 20:
                    continue
                d = l[2:12] if re.match(r"^-?\s*\d{4}-\d{2}-\d{2}", l) else ""
                rang = ordre.get(o.get("slug"), 99)
                if ordre and rang == 99:  # liens.json présent : seuls les voisins déclarés comptent
                    continue
                cands.append({"rang": rang, "d": d, "slug": o.get("slug"),
                              "cl": cl, "long": len(cl) > 120,
                              "tete": 1 if tete and tete in cl.lower() else 0,
                              "chiffres": len(re.findall(r"\d", cl)),
                              "hits": len(qw & set(re.findall(r"\w+", ll)))})
        cands.sort(key=lambda x: x["d"], reverse=True)
        cands.sort(key=lambda x: (x["rang"], x["long"], -x["tete"], -x["chiffres"], -x["hits"]))
        out, seen = [], set()
        for c in cands:
            if (c["slug"], c["cl"][:50]) in seen or not c["cl"]:
                continue
            seen.add((c["slug"], c["cl"][:50]))
            out.append(f"Lié ({c['slug']}{', ' + c['d'] if c['d'] else ''}) : {_coupe_phrase(c['cl'], maxc)}")
            if len(out) >= max_n:
                break
        return out
    except Exception:
        return []


def _clause_pert(c: str, terms: list) -> int:
    """Pertinence d'une clause : mot exact = 2, racine de 5 lettres = 1."""
    toks = re.findall(r"\w+", c.lower())
    tk = set(toks)
    st = {w[:5] for w in toks if len(w) >= 5}
    s = 0
    for t in terms:
        if t in tk:
            s += 2
        elif len(t) >= 5 and t[:5] in st:
            s += 1
    return s


def _ligne_condensee(l: str, terms: list, maxc: int) -> str:
    """Ligne de journal trop longue : garde le préfixe daté et les clauses qui portent un mot
    de la question, jointes par « … » (banc grossissement : le fait « seuils 48h… » vit à la
    fin de la ligne Découvertes, une coupe en tête le perdait). Sinon, coupe à la phrase."""
    l = (l or "").strip()
    if len(l) <= maxc:
        return l
    m = re.match(r"^(-\s*\d{4}-\d{2}-\d{2}\s*(?:\[J-\d+\])?\s*(?:🔴|🟡|🟢)?\s*)(.*)$", l)
    prefixe, corps = (m.group(1), m.group(2)) if m else ("", l)
    morceaux = [c.strip(" ;·") for c in re.split(r"\s*[;·]\s*|\.\s+|:\s+", corps) if c.strip(" ;·")]
    if len(morceaux) > 1 and terms:
        gardes = [0]  # la tête de la ligne (le titre du fait) reste toujours lisible
        for i, c in enumerate(morceaux):
            if _clause_pert(c, terms) > 0:
                gardes.append(i)
                # un titre court « … : » garde sa clause de développement
                if c.endswith(":") and i + 1 < len(morceaux):
                    gardes.append(i + 1)
        gardes = sorted(set(gardes))
        if gardes:
            out = prefixe
            prec = None
            for i in gardes:
                c = morceaux[i]
                sep = "" if prec is None else (" " if i == prec + 1 else " … ")
                if len(out) + len(sep) + len(c) > maxc:
                    reste = maxc - len(out) - len(sep) - 2
                    if reste >= 30:
                        out += sep + _coupe_phrase(c, reste)
                    break
                out += sep + c
                prec = i
            return out.strip() if len(out) > len(prefixe) + 5 else _coupe_phrase(l, maxc)
    return _coupe_phrase(l, maxc)


def topic_mini_packet(mem, t: dict, budget_tokens: int = 160, query: str = "", reserve_chars: int = 0) -> str:
    """Mini-paquet par tour pour un sujet (borné, jamais tout le corps).

    · question avec des mots informatifs → les 2 lignes de journal les plus pertinentes
      (IDF sur les lignes + racine de 6 lettres) ;
    · message qui nomme seulement le sujet → briefing : état du sujet + dernière ligne
      + ligne la plus chargée (saillance) ;
    · liens inter-sujets : un fait d'un autre sujet qui cite celui-ci et recoupe la question ;
    · coupes toujours à la phrase ou au mot (jamais « début décemb… ») ;
    · l'échéance dépassée porte le nom du sujet ; la correction datée l'emporte.
    `reserve_chars` : place gardée pour un bloc ajouté par l'appelant (ligne du complexe constellé)."""
    maxc = int(budget_tokens * 3.0) - max(0, int(reserve_chars))
    age = mem.age_label(t["age"]) if hasattr(mem, "age_label") else f"{int(t.get('age', 0))} j"
    journal = [l.strip() for l in (t.get("body") or "").splitlines() if l.strip().startswith("- 20")]
    emo = [emotion_label(l)["saillance"] for l in journal]
    scores = _journal_relevance(journal, query, t)
    briefing = not (journal and scores and max(scores) > 0)
    terms_q = [w for w in dict.fromkeys(words(query)) if w not in _topic_name_words(t)] if query else []
    sel_idx = []
    if journal:
        if briefing:
            dernier = len(journal) - 1
            chaud = max(range(len(journal)), key=lambda i: (emo[i], i))
            if chaud == dernier and len(journal) >= 2:  # la plus chargée est déjà la dernière
                chaud = max(range(dernier), key=lambda i: (emo[i], i))
            sel_idx = sorted({dernier, chaud})
        else:
            ranked = sorted(range(len(journal)), key=lambda i: (-scores[i], -emo[i], -i))
            sel_idx = sorted(i for i in ranked[:2] if scores[i] > 0)
    # La dernière correction datée du journal (3 dernières lignes seulement : « mise à jour » ou
    # « corrigé » dans une ligne d'avancement n'est pas une correction de fait) est toujours servie.
    if journal:
        for _ci in range(len(journal) - 1, max(-1, len(journal) - 1 - _CORR_WINDOW), -1):
            if _CORR_RE.search(journal[_ci]):
                if _ci not in sel_idx:
                    sel_idx = sorted((sorted(sel_idx)[1:] if len(sel_idx) >= 2 else sel_idx) + [_ci])
                break

    B = []  # [priorité, texte, longueur mini si le bloc accepte une coupe]

    def add(prio, texte, mini=0):
        if texte:
            B.append([prio, texte, mini])

    add(99, f"[{t['addr']}] {t['title']} ({t.get('tier', '')}, {age})")
    e = t.get("echeance") or ""
    try:
        if e and mem.age_days(e) > 0:
            add(98, f"Alerte : « {t['title']} » — échéance {e} DÉPASSÉE, aucune trace de résolution")
    except Exception:
        pass
    nxt = (t.get("nxt") or "").strip()
    if nxt:
        add(95, "Prochain pas : " + _coupe_phrase(nxt, 120), 90)
    if briefing:
        et = etat_extrait(t, 230)
        if et:
            add(92, et if et.lower().startswith("état") else "État : " + et, 200)
    for i in sel_idx:
        l = obs_format(journal[i])
        if not briefing and terms_q:
            add(86, _ligne_condensee(l, terms_q, 260), 160)
        else:
            add(86, _coupe_phrase(l, 300 if emo[i] >= 0.7 else 200), 160)
    for lb in liens_inter_sujets(mem, t, query=query, max_n=1, maxc=130):
        add(88, lb, 0)
    # Correction datée : si la ligne la plus récente sélectionnée est une correction et qu'une
    # ligne plus ancienne est aussi montrée, on le dit explicitement (l'ancienne valeur est périmée).
    _s_idx = sorted(sel_idx)
    if len(_s_idx) >= 2:
        for i in reversed(_s_idx):
            if _CORR_RE.search(journal[i]):
                add(76, f"⚠ Correction datée ({journal[i][2:12]}) : elle remplace la ligne antérieure, "
                        f"périmée — le fait le plus récent l'emporte.")
                break
    _lev = levier(t)
    if _lev and not briefing:  # au briefing, l'état daté et les lignes datées portent déjà le temps
        add(60, _lev[:160])
    ec = ecarte(t.get("body") or "")
    if ec:
        add(50, "Écarté (à ne pas refaire) : " + _coupe_phrase(ec, 150))
    absences = t.get("absences") or []
    if absences:
        add(45, "Absences : " + _coupe_phrase(absences[-1], 160))
    if any(re.search(r"\[s:[^\]\s]+\]", l) for l in journal[-2:]):
        add(40, f"Source d'origine : mem source {t['slug']}")
    fr = float(t.get("fraicheur") or t.get("age") or 0)
    if fr > 30:
        add(35, "⚠ état ancien : à revérifier avant d'affirmer (mem source ou mem verifier)")
    if 14 < fr <= 30:
        add(34, f"⏳ TTL état : dernier fait daté de {int(fr)} j — confirmer avant d'agir (viveka)")
    if query and journal:
        try:
            qw2 = {w for w in re.findall(r"\w+", query.lower()) if len(w) >= 4}
            hits = [len(qw2 & set(re.findall(r"\w+", journal[i].lower()))) for i in range(len(journal))]
            head = set(words((t.get("title") or "") + " " + (t.get("nxt") or "")))
            if qw2 and max(hits or [0]) <= 1 and not (qw2 & head):
                add(30, "⚠ Confiance faible : peu de recouvrement avec ce sujet — ne pas affirmer")
        except Exception:
            pass

    def total():
        return len("\n".join(b[1] for b in B))

    while total() > maxc:
        prog = False
        for b in sorted(B, key=lambda x: x[0]):
            if b[0] >= 98 or not b[2] or len(b[1]) <= b[2]:
                continue
            exces = total() - maxc
            cible = max(b[2], len(b[1]) - exces)
            nv = _coupe_phrase(b[1], cible)
            if len(nv) < len(b[1]):
                b[1] = nv
                prog = True
            if total() <= maxc:
                break
        if total() <= maxc:
            break
        cands = [b for b in B if b[0] < 98]
        if not cands:
            break
        B.remove(min(cands, key=lambda x: x[0]))
        if not prog and not B:
            break
    txt = "\n".join(b[1] for b in B)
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
