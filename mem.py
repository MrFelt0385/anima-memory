#!/usr/bin/env python3
"""MEM — mémoire à plusieurs échelles de temps (par sujet).

Le problème : chaque session repart de zéro ; retrouver « où on s'était arrêté
sur le sujet X » demande de fouiller sessions, vault, bases → des dizaines de
minutes. MEM garde, PAR SUJET, un état vivant et daté, à 5 échelles de temps.

ÉCHELLES (façon mémoire humaine) :
  chaud   : touché aujourd'hui          → à avoir en tête tout de suite
  frais   : ≤ 3 j                       → « on en a parlé il y a peu »
  actif   : ≤ 21 j                      → chantier en cours
  dormant : ≤ 90 j                      → en veille, à réactiver si besoin
  froid   : > 90 j                      → archivé (consultable, jamais poussé)

Chaleur (heat) : décroît avec le temps (demi-vie 7 j) et monte à chaque contact.
Un sujet « actif mais non touché » refroidit tout seul — comme la mémoire humaine.

Commandes :
  brief [--budget N]     digest compact pour démarrer une session (cœur de l'outil)
  hot [--days 3]         sujets frais/chauds avec leur prochain pas
  resume <sujet>         contexte complet pour reprendre le travail
  touch <sujet> "note"   contact daté + note (met à jour chaleur et last_touch)
  next <sujet> "action"  définit/écrase le prochain pas
  decide <sujet> "texte" ajoute une décision datée
  find <requête>         retrouver un sujet (nom, tags, contenu)
  verifier "<question>"  boucle retour : le paquet ne sait pas → le magasin
                         répond (mini-paquet) ; sinon absence datée
  echeance <sujet> <date>  échéance (alerte au réveil une fois dépassée ; « - » retire)
  champ <sujet> <cle> <val>  fixe un champ du frontmatter (aile, status, horizon, domaine, tags, ancres, cible, intention, voie, sous_cibles)
  touch <sujet> "note" [--deduit]  ajoute une note ; --deduit la marque « [déduit] » (non observé directement)
  absence <sujet> "texte"  inscrit une absence datée (« vérifié, aucune trace »)
  source <ref|sujet> [--texte "…"]  suivre une référence [s:…] jusqu'au message d'origine (state.db, lecture seule)
  couverture             route de couverture : tous les sujets par échelle (statut, prochain pas, échéance, alerte)
  new <sujet> --title X  créer un sujet
  tiers                  vue des 5 échelles
  sync                   reconstruire l'index JSON

Stockage : ~/.hermes-memory/topics/<slug>.md — Markdown + frontmatter (lisible
par l'humain ET par Obsidian), versionné git. Aucune dépendance.
"""
import os
import re
import sys
import json
import time
import math
import unicodedata
from datetime import datetime, timedelta

HOME = os.path.expanduser("~")
ROOT = os.path.join(HOME, ".hermes-memory")
INDEX = os.path.join(ROOT, "topics_index.json")
RECALLS = os.path.join(ROOT, "recalls.json")

# Sujets = miroir moyen terme DANS le vault Obsidian (source unique, lisible par
# l'humain et interrogeable par Bases). Repli sur le stockage interne si le
# volume du vault n'est pas monté : on ne casse jamais une session.
VAULT_TOPICS = os.environ.get("HERMES_MEM_VAULT", "")
TOPICS = (
    os.environ.get("HERMES_MEM_TOPICS")
    or (VAULT_TOPICS if os.path.isdir(VAULT_TOPICS) else os.path.join(ROOT, "topics"))
)
HALF_LIFE_DAYS = 7.0


# ---------- utilitaires ----------

def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def slug(s: str) -> str:
    s = nfc(s).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-") or "sujet"


def today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def parse_date(s: str):
    try:
        return datetime.strptime(s.strip()[:10], "%Y-%m-%d")
    except (ValueError, AttributeError):
        return None


def age_days(d: str) -> float:
    """Âge en JOURS CALENDAIRES (aujourd'hui = 0) — comme un humain compte."""
    dt = parse_date(d)
    if not dt:
        return 9999.0
    return float(max(0, (datetime.now().date() - dt.date()).days))


def age_label(a: float) -> str:
    if a < 1:
        return "aujourd'hui"
    if a == 1:
        return "hier"
    if a < 30:
        return f"il y a {int(a)} j"
    if a < 365:
        return f"il y a {a/30.44:.1f} mois"
    return f"il y a {a/365.25:.1f} an(s)"


def _charge(body: str) -> float:
    """Charge émotionnelle max d'un sujet (0..1) : même esprit que emotion_label du plugin
    (lexique ±, majuscules, montants, échéance, ponctuation). Module la chaleur x(1+0,3·charge)."""
    import re as _re
    best = 0.0
    pos = {"merci","parfait","super","bien","réussi","gagné","validé","bravo","content","excellent","succès","résolu","juste"}
    neg = {"faux","erreur","échec","raté","perdu","non","contredit","bug","cassé","panne","grave","danger","problème","blocage","refusée","refusé"}
    urg = {"urgent","maintenant","vite","immédiatement","deadline","échéance","aujourd'hui"}
    stake = {"€","euros","santé","médecin","juge","tribunal","avocat","impôt","amende","contrat","salaire","retraite"}
    for l in (body or "").splitlines():
        l = l.strip()
        if not l.startswith("- 20"): continue
        t = l.lower(); ws = set(_re.findall(r"[a-zà-ÿ]+", t))
        val = min(1.0, (len(ws & pos) + len(ws & neg)) / 2.0)
        letters = sum(c.isalpha() for c in l) or 1
        caps = sum(c.isupper() for c in l) / letters
        marks = min(3, len(_re.findall(r"[!?]", l)))
        ev = min(1.0, 0.15 * marks + 0.7 * caps + 0.2 * min(2, len(ws & urg)))
        en = min(1.0, 0.2 * len(ws & stake) + (0.4 if _re.search(r"\d+\s?(€|euros?|k€)", t) else 0))
        best = max(best, min(1.0, max(val, 0.5 * ev + 0.3 * en)))
    return round(best, 2)


def heat_of(last_touch: str, touches: int = 1, recalls: int = 0, last_recall: str | None = None,
            gaps: list | None = None) -> float:
    """Chaleur = force de la trace × décroissance exponentielle (demi-vie 7 j).

    Force de la trace (inspiration synaptogenèse) : ce n'est pas l'écriture qui
    consolide, c'est la RÉCUPÉRATION répétée, et un rappel après une longue
    pause consolide plus qu'un rappel à chaud (effet d'espacement).
    La récence retenue est celle du dernier contact OU du dernier rappel.
    Stabilité (loi FSRS) : le gain de demi-vie d'un rappel espacé est
    proportionnel à (1 − récupérabilité) au moment du rappel — un rappel juste
    avant l'oubli consolide plus qu'un rappel à chaud ; plafond ×2,5. La charge
    et l'importance, elles, ne décroissent jamais (force de stockage ≠ force de
    récupération, Bjork).
    """
    strongest = last_touch
    dl = parse_date(last_touch)
    dr = parse_date(last_recall) if last_recall else None
    if dr is not None and (dl is None or dr >= dl):
        strongest = last_recall or last_touch
    a = age_days(strongest)
    hl = HALF_LIFE_DAYS
    for g in (gaps or []):
        try:
            gi = float(g)
        except (TypeError, ValueError):
            continue
        if gi >= 1:
            r = 0.5 ** (gi / hl)                     # récupérabilité au rappel
            hl = min(HALF_LIFE_DAYS * 2.5, hl * (1.0 + 0.6 * (1.0 - r)))
    return round(trace_strength(touches, recalls) * (0.5 ** (a / hl)), 3)


def trace_strength(touches: int, recalls: int = 0) -> float:
    """Écriture = 1 contact ; chaque rappel ajoute, mais avec rendement décroissant."""
    base = 1.0 + min(1.0, math.log1p(max(1, touches)) / 3.0)
    return base + min(1.5, math.log1p(max(0, recalls)) / 2.5)


def last_touch_weight(n: int) -> float:
    return 1.0 + min(1.0, math.log1p(max(1, n)) / 3.0)


def tier_of(last_touch: str, last_recall: str | None = None) -> str:
    """Échelle de chaleur : récence = dernier contact OU dernier rappel réussi."""
    dl, dr = parse_date(last_touch), (parse_date(last_recall) if last_recall else None)
    strongest = (last_recall or "") if (dr is not None and (dl is None or dr >= dl)) else last_touch
    a = age_days(strongest or last_touch)
    if a < 1:
        return "chaud"
    if a <= 3:
        return "frais"
    if a <= 21:
        return "actif"
    if a <= 90:
        return "dormant"
    return "froid"


TIER_ICON = {"chaud": "🔥", "frais": "🌤", "actif": "🟢", "dormant": "🌙", "froid": "🧊"}
TIER_ORDER = ["chaud", "frais", "actif", "dormant", "froid"]


# ---------- lecture / écriture ----------

FM_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)


def read_topic(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None
    fm, off = {}, 0
    m = FM_RE.match(text)
    if m:
        off = m.end()
        for line in m.group(1).splitlines():
            if ":" in line and not line.lstrip().startswith("-"):
                k, v = line.split(":", 1)
                fm[k.strip().lower()] = v.strip().strip("\"'")
    return {
        "slug": os.path.splitext(os.path.basename(path))[0],
        "path": path,
        "meta": fm,
        "body": text[off:],
        "full": text,
    }


def load_recalls() -> dict:
    try:
        with open(RECALLS, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save_recalls(d: dict) -> None:
    os.makedirs(ROOT, exist_ok=True)
    with open(RECALLS, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=False, indent=1, sort_keys=True)


def record_recall(slug_: str) -> dict:
    """Une récupération consolidée : c'est elle qui renforce la trace, pas l'écriture.

    L'intervalle depuis le rappel précédent est conservé (effet d'espacement).
    """
    d = load_recalls()
    e = d.get(slug_) or {"n": 0, "last": "", "gaps": []}
    if e.get("last") == today():
        # même journée : c'est la même récupération, pas une consolidation de plus
        return e
    if e.get("last"):
        gap = age_days(e["last"])
        if gap >= 1:
            e["gaps"] = (e.get("gaps") or [])[-9:] + [round(gap, 1)]
    e["n"] = int(e.get("n") or 0) + 1
    e["last"] = today()
    d[slug_] = e
    save_recalls(d)
    return e


def load_all() -> list:
    if not os.path.isdir(TOPICS):
        return []
    recall_index = load_recalls()
    out = []
    for f in sorted(os.listdir(TOPICS)):
        if f.endswith(".md"):
            t = read_topic(os.path.join(TOPICS, f))
            if not t:
                continue
            # nombre de contacts = lignes de journal datées
            t["touches"] = len(re.findall(r"^- \d{4}-\d{2}-\d{2}", t["body"], re.M))
            lt = t["meta"].get("last_touch") or t["meta"].get("created") or "1970-01-01"
            t["last_touch"] = lt
            rec = recall_index.get(t["slug"]) or {}
            t["recalls"] = int(rec.get("n") or 0)
            t["last_recall"] = rec.get("last") or ""
            t["gaps"] = rec.get("gaps") or []
            t["age"] = age_days(lt)
            t["tier"] = tier_of(lt, t["last_recall"] or None)
            t["heat"] = round(heat_of(lt, t["touches"], t["recalls"], t["last_recall"] or None, t["gaps"]) * (1 + 0.3 * _charge(t.get("body") or "")), 3)
            strong = max([x for x in (lt, t["last_recall"] or "") if x])
            t["fraicheur"] = age_days(strong)
            t["title"] = t["meta"].get("title") or t["slug"]
            t["status"] = t["meta"].get("status") or "—"
            t["nxt"] = extract_next(t["body"])
            t["tags"] = extract_tags(t)
            t["aile"] = t["meta"].get("aile") or ""
            t["ancres"] = [x.strip() for x in t["meta"].get("ancres", "").strip("[]").split(",") if x.strip()]
            t["addr"] = f"{t['aile']}/{t['slug']}" if t["aile"] else t["slug"]
            t["echeance"] = t["meta"].get("echeance") or ""
            t["absences"] = extract_absences(t["body"])
            out.append(t)
    return out


def extract_tags(t: dict) -> list:
    raw = t["meta"].get("tags", "")
    raw = raw.strip("[]")
    return [x.strip() for x in raw.split(",") if x.strip()]


def extract_next(body: str) -> str:
    """Prochain pas = premier item non coché de la section 'Prochain pas'."""
    m = re.search(r"^##+\s*Prochain pas\s*\n(.*?)(?=\n##|\Z)", body, re.S | re.M)
    if not m:
        return ""
    for line in m.group(1).splitlines():
        s = line.strip()
        if s.startswith("- [ ]"):
            return s[5:].strip()
        if s.startswith("-") and not s.startswith("- [x]"):
            return s[1:].strip()
    return ""


def extract_absences(body: str) -> list:
    """Section 'Absences' : mémoire du « vérifié, aucune trace » (lignes datées)."""
    m = re.search(r"^##+\s*Absences?\s*\n(.*?)(?=\n##|\Z)", body, re.S | re.M)
    if not m:
        return []
    return [s.strip()[2:].strip() for s in m.group(1).splitlines() if s.strip().startswith("- ")]


def alertes(ts: list) -> list:
    """Le temps qui parle : échéances dépassées sans trace de résolution."""
    out = []
    for t in ts:
        e = t.get("echeance") or ""
        if e and age_days(e) > 0:
            out.append(f"Alerte : « {t['title']} » [{t['addr']}] — échéance {e} DÉPASSÉE, "
                       f"aucune trace de résolution")
    return out


def _add_absence(body: str, line: str) -> str:
    m = re.search(r"^##+\s*Absences?\s*$", body, re.M)
    if m:
        start = m.end()
        nxt = re.search(r"^##+\s", body[start:], re.M)
        end = start + (nxt.start() if nxt else len(body))
        block = body[start:end].strip("\n")
        return body[:start] + "\n" + block + ("\n" if block else "") + line + "\n" + body[end:]
    return body.rstrip() + f"\n\n## Absences\n{line}\n"


def yaml_value(v) -> str:
    """Rend une valeur sûre pour le frontmatter lu par Obsidian (YAML)."""
    s = str(v)
    if not s or s.startswith(("[", "{", "\"", "'")):
        return s
    if s[0] in "-?:,[]{}#&*!|>'%@`" or ": " in s or " #" in s:
        return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'
    return s


def write_topic(path: str, meta: dict, body: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = ["---"]
    for k, v in meta.items():
        lines.append(f"{k}: {yaml_value(v)}")
    lines.append("---")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n" + body.lstrip("\n"))


def find_topic(q: str):
    ts = load_all()
    if not ts:
        return None
    qn = nfc(q).strip().lower()
    for t in ts:
        if t["slug"] == slug(q) or t["title"].lower() == qn:
            return t
    for t in ts:
        if qn in t["slug"] or qn in t["title"].lower():
            return t
    for t in ts:
        if qn in t["full"].lower():
            return t
    return None


# ---------- commandes ----------

def cmd_brief(budget: int = 1400) -> str:
    """Digest pour démarrer une session : ce qui est chaud/frais + le prochain pas."""
    ts = load_all()
    if not ts:
        return "aucun sujet enregistré"
    ts.sort(key=lambda t: -t["heat"])
    hot = [t for t in ts if t["tier"] in ("chaud", "frais")]
    active = [t for t in ts if t["tier"] == "actif"]
    out = [f"MÉMOIRE VIVANTE — {datetime.now().strftime('%A %d %B %Y %H:%M')}",
           f"  {len(hot)} chauds/frais · {len(active)} actifs · {len(ts)} sujets au total", ""]
    al = alertes(ts)
    if al:
        out.append("⚠ ALERTES (échéances dépassées, aucune trace de résolution)")
        out.extend("  " + x for x in al)
        out.append("")
    if hot:
        out.append("🔥 EN COURS (à avoir en tête tout de suite)")
        for t in hot[:8]:
            out.append(f"  {TIER_ICON[t['tier']]} {t['title']}  ({age_label(t['age'])}, "
                       f"{t['touches']} contacts, {t['recalls']} rappels)")
            if t["nxt"]:
                out.append(f"      → prochain pas : {t['nxt'][:110]}")
        out.append("")
    if active:
        out.append("🟢 ACTIFS (chantiers ouverts, non touchés depuis > 3 j)")
        for t in active[:8]:
            out.append(f"  · {t['title']}  ({age_label(t['age'])})")
            if t["nxt"]:
                out.append(f"      → {t['nxt'][:110]}")
        out.append("")
    out.append("Commandes : mem resume <sujet> · mem find <mots> · mem verifier \"<question>\" · mem hot · mem tiers")
    txt = "\n".join(out)
    if len(txt) > budget:
        txt = (txt[:budget].rsplit("\n", 1)[0] + "\n  …(tronqué — `mem resume <sujet>` pour un sujet précis)"
               + "\nCommandes : mem resume <sujet> · mem find <mots> · mem verifier \"<question>\" · mem hot · mem tiers")
    return txt


def cmd_hot(days: float = 3.0) -> str:
    ts = [t for t in load_all() if t["age"] <= days]
    ts.sort(key=lambda t: -t["heat"])
    if not ts:
        return f"aucun sujet touché depuis {days:g} j"
    out = [f"Sujets touchés depuis ≤ {days:g} j :", ""]
    for t in ts:
        out.append(f"  {TIER_ICON[t['tier']]} {t['title']}  ({age_label(t['age'])} · {t['touches']} contacts · chaleur {t['heat']})")
        if t["nxt"]:
            out.append(f"      → {t['nxt'][:120]}")
    return "\n".join(out)


def cmd_tiers() -> str:
    ts = load_all()
    out = ["Répartition par échelle de temps :", ""]
    for tier in TIER_ORDER:
        grp = [t for t in ts if t["tier"] == tier]
        if not grp:
            continue
        out.append(f"{TIER_ICON[tier]} {tier.upper()} — {len(grp)}")
        for t in sorted(grp, key=lambda x: -x["heat"])[:12]:
            out.append(f"    {t['title']:46s} {age_label(t['age']):16s} statut {t['status']}")
        out.append("")
    return "\n".join(out)


def cmd_resume(q: str) -> str:
    t = find_topic(q)
    if not t:
        cands = load_all()
        near = [x["title"] for x in cands if any(w in x["title"].lower() for w in q.lower().split())][:5]
        return f"sujet introuvable : « {q} »" + (f"\nproches : {', '.join(near)}" if near else "")
    e = record_recall(t["slug"])
    heat = heat_of(t["last_touch"], t["touches"], e["n"], e["last"] or None, e.get("gaps"))
    out = [
        f"═══ {t['title']} ═══",
        f"statut {t['status']} · dernier contact {age_label(t['age'])} ({t['last_touch']}) · "
        f"{t['touches']} contacts · {e['n']} rappels (dernier : {e['last']}) · chaleur {heat}",
        f"fichier : {t['path']}",
        "",
    ]
    out.append(t["body"].strip())
    return "\n".join(out)


def cmd_find(q: str) -> str:
    ql = nfc(q).lower()
    words = [w for w in re.findall(r"\w+", ql) if len(w) > 2]
    scored = []
    for t in load_all():
        s = 0.0
        if ql in t["title"].lower():
            s += 20
        if ql in t["slug"]:
            s += 15
        for w in words:
            if w in t["title"].lower():
                s += 6
            if any(w in tag.lower() for tag in t["tags"]):
                s += 4
            s += min(5, t["full"].lower().count(w)) * 0.8
        if s > 0:
            s += min(3.0, t["heat"])
            scored.append((s, t))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return f"aucun sujet pour « {q} »"
    out = [f"{len(scored)} sujet(s) pour « {q} » :", ""]
    for s, t in scored[:10]:
        out.append(f"  [{s:5.1f}] {t['title']}  ({t['tier']}, {age_label(t['age'])})")
        if t["nxt"]:
            out.append(f"          → {t['nxt'][:100]}")
    return "\n".join(out)


def cmd_touch(q: str, note: str, ref: str = "", deduit: bool = False) -> str:
    t = find_topic(q)
    if not t:
        return f"sujet introuvable : « {q} » (créez-le avec `mem new`)"
    meta = dict(t["meta"])
    meta["last_touch"] = today()
    body = t["body"].rstrip()
    if "## Journal" not in body:
        body += "\n\n## Journal\n"
    suffix = f" [{(ref or '').strip()}]" if (ref or "").strip() else ""
    if deduit and not note.strip().lower().startswith("["):
        note = "[déduit] " + note.strip()
    else:
        note = note.strip()
    body += f"\n- {today()} — {note.strip()}{suffix}"
    write_topic(t["path"], meta, body + "\n")
    return f"✓ {t['title']} : contact enregistré ({today()})"


def cmd_next(q: str, action: str) -> str:
    t = find_topic(q)
    if not t:
        return f"sujet introuvable : « {q} »"
    body = t["body"]
    sec = f"## Prochain pas\n\n- [ ] {action.strip()}\n"
    if re.search(r"^##+\s*Prochain pas\s*$", body, re.M):
        body = re.sub(r"^##+\s*Prochain pas\s*\n(.*?)(?=\n##|\Z)", sec, body, flags=re.S | re.M)
    else:
        # insérer après l'état actuel si présent, sinon en tête
        m = re.search(r"^##+\s*État actuel\s*\n(.*?)(?=\n##|\Z)", body, re.S | re.M)
        if m:
            body = body[:m.end()] + "\n\n" + sec + body[m.end():]
        else:
            body = sec + "\n" + body
    meta = dict(t["meta"])
    meta["last_touch"] = today()
    meta["prochain_pas"] = action.strip()
    write_topic(t["path"], meta, body)
    return f"✓ {t['title']} : prochain pas = {action.strip()[:90]}"


def cmd_decide(q: str, text: str) -> str:
    t = find_topic(q)
    if not t:
        return f"sujet introuvable : « {q} »"
    meta = dict(t["meta"])
    meta["last_touch"] = today()
    body = t["body"]
    entry = f"- {today()} — {text.strip()}"
    if re.search(r"^##+\s*Décisions\s*$", body, re.M):
        m = re.search(r"^##+\s*Décisions\s*\n", body, re.M)
        body = body[:m.end()] + "\n" + entry + body[m.end():]
    else:
        body = re.sub(r"(^##+\s*Journal\s*\n)", r"\1", body, flags=re.M)
        body = body.rstrip() + f"\n\n## Décisions\n\n{entry}\n"
    write_topic(t["path"], meta, body)
    return f"✓ {t['title']} : décision enregistrée"


def cmd_new(name: str, title: str = "", tags: str = "") -> str:
    s = slug(name)
    path = os.path.join(TOPICS, s + ".md")
    if os.path.exists(path):
        return f"le sujet existe déjà : {path} (utilisez touch/resume)"
    meta = {
        "topic": s,
        "title": title or name,
        "status": "actif",
        "created": today(),
        "last_touch": today(),
        "tags": f"[{tags}]" if tags else "[]",
    }
    body = "## État actuel\n\n(nouveau sujet — à compléter)\n\n## Prochain pas\n\n- [ ] \n\n## Journal\n"
    write_topic(path, meta, body)
    return f"✓ sujet créé : {path}"


STOP = {"dans", "pour", "avec", "quoi", "quel", "quelle", "quels", "quelles", "comment",
        "pourquoi", "est", "sont", "les", "des", "une", "aux", "par", "sur", "que", "qui",
        "fait", "faire", "cette", "tout", "tous", "toute", "toutes", "elle", "elles", "nous",
        "vous", "mais", "donc", "alors", "quand", "combien", "encore", "depuis", "entre",
        "leur", "leurs", "même", "aussi", "plus", "moins", "sans", "sous", "chez", "vers",
        "peut", "doit", "être", "avoir", "était", "sera", "sais", "t-a-t-il", "elle-a"}


def cmd_echeance(q: str, date: str) -> str:
    """Fixe (ou retire avec « - ») l'échéance d'un sujet = le temps qui parle."""
    t = find_topic(q)
    if not t:
        return f"sujet introuvable : « {q} »"
    meta = dict(t["meta"])
    if date.strip() in ("-", "", "aucune", "none"):
        meta.pop("echeance", None)
        msg = "échéance retirée"
    else:
        if not parse_date(date):
            return "date attendue AAAA-MM-JJ (ou « - » pour retirer)"
        meta["echeance"] = date.strip()[:10]
        msg = f"échéance = {meta['echeance']}"
    write_topic(t["path"], meta, t["body"])
    return f"✓ {t['title']} : {msg}"


CHAMPS_FRONTMATTER = ("aile", "status", "horizon", "domaine", "tags", "ancres",
                      "cible", "intention", "voie", "sous_cibles", "cible_etat")


def cmd_champ(q: str, key: str, value: str) -> str:
    """Fixe un champ du frontmatter (aile, status, horizon, domaine, tags, ancres,
    cible, intention, voie, sous_cibles). Valeur « - » = retire le champ."""
    t = find_topic(q)
    if not t:
        return f"sujet introuvable : « {q} »"
    k = key.strip().lower()
    if k not in CHAMPS_FRONTMATTER:
        return "champ inconnu : « " + key + " » (connus : " + ", ".join(CHAMPS_FRONTMATTER) + ")"
    meta = dict(t["meta"])
    v = value.strip()
    if k in ("tags", "ancres", "sous_cibles") and not v.startswith("[") and v not in ("-", ""):
        v = "[" + ", ".join(x.strip() for x in v.split(",") if x.strip()) + "]"
    if v in ("-", "", "aucun", "none"):
        meta.pop(k, None)
        msg = f"{k} retiré"
    else:
        meta[k] = v
        msg = f"{k} = {v}"
    write_topic(t["path"], meta, t["body"])
    return f"✓ {t['title']} : {msg}"


def cmd_absence(q: str, question: str) -> str:
    """Inscrit une absence datée : « vérifié le J, aucune trace pour … »."""
    t = find_topic(q)
    if not t:
        return f"sujet introuvable : « {q} »"
    question = question.strip()[:160]
    if not question:
        return "absence : question vide"
    for a in t.get("absences") or []:
        if question.lower() in a.lower():
            return f"✓ {t['title']} : absence déjà inscrite ({a[:10]})"
    line = f"- {today()} — vérifié, aucune trace : {question}"
    write_topic(t["path"], dict(t["meta"]), _add_absence(t["body"], line))
    return f"✓ {t['title']} : absence datée enregistrée ({today()})"


def cmd_verifier(question: str, sujet: str = "", budget: int = 900) -> str:
    """Boucle retour : le paquet ne sait pas → le magasin répond (mini-paquet) ;
    s'il ne sait pas non plus, l'absence est inscrite, datée."""
    ts = load_all()
    ql = nfc(question).lower()
    words = [w for w in re.findall(r"\w+", ql) if len(w) >= 4 and w not in STOP]
    n_docs = max(1, len(ts))
    idf = {}
    for w in set(words):
        df = sum(1 for t in ts if w in t["full"].lower())
        idf[w] = math.log(1 + n_docs / df) if df else 0.0
    hits = []
    for t in ts:
        full = t["full"].lower()
        score = float(sum(min(4, full.count(w)) * idf[w] for w in words)) if words else 0.0
        if ql and ql in t["title"].lower():
            score += 3
        if score < 2.0:
            continue
        lignes = []
        for line in t["body"].splitlines():
            s = line.strip()
            if len(s) < 18 or s.startswith("#"):
                continue
            n = sum(1 for w in words if w in s.lower())
            if n:
                lignes.append((n, s))
        lignes.sort(key=lambda x: -x[0])
        hits.append((score, t, [s for _, s in lignes[:3]]))
    hits.sort(key=lambda x: -x[0])
    if not hits:
        cible = find_topic(sujet) if sujet else None
        if not cible and ts:
            cible = max(ts, key=lambda t: t["heat"])
        if cible:
            cmd_absence(cible["slug"], question)
            return (f"Absent de la mémoire au {today()} : aucune trace pour « {question} ».\n"
                    f"  absence inscrite dans [{cible['addr']}] (visible dans `mem resume {cible['slug']}`)")
        return f"Absent de la mémoire au {today()} : aucune trace pour « {question} »."
    out = [f"VÉRIFIÉ — « {question} » : le magasin sait ({len(hits)} sujet(s))", ""]
    for score, t, lignes in hits[:2]:
        out.append(f"[{t['addr']}] {t['title']}  ({t['tier']}, {age_label(t['age'])})")
        for s in lignes:
            out.append(f"   · {s[:220]}")
        e = t.get("echeance") or ""
        if e and age_days(e) > 0:
            out.append(f"   Alerte : « {t['title']} » — échéance {e} DÉPASSÉE, aucune trace de résolution")
        if t.get("fraicheur", 0) > 30:
            out.append(f"   ⚠ état ancien ({int(t['fraicheur'])} j) : à revérifier avant d'affirmer "
                       f"— `mem source {t['slug']}` ou une source vivante")
        out.append("")
    txt = "\n".join(out).strip()
    if len(txt) > budget:
        txt = txt[:budget].rsplit("\n", 1)[0]
    return (txt + "\n\n→ si ces lignes ne répondent pas : `mem absence <sujet> \"<question>\"` "
                  "(absent daté) ; sinon c'est le mini-paquet à lire.")


def _state_db(default: str = "") -> str:
    """state.db de Hermes (messages d'origine) : env, sinon profils."""
    import glob as _glob
    if default and os.path.exists(default):
        return default
    cands = [os.environ.get("HERMES_STATE_DB", "")]
    cands += sorted(_glob.glob(os.path.join(HOME, ".hermes", "profiles", "*", "state.db")))
    for c in cands:
        if c and os.path.exists(c):
            return c
    return ""


def _last_ref(t: dict):
    """Dernière ligne du journal portant une référence [s:…] → (ref, aiguille)."""
    for line in reversed((t.get("body") or "").splitlines()):
        m = re.search(r"\[(s:[^\]\s]+)\]", line)
        if m:
            txt = re.sub(r"^- \d{4}-\d{2}-\d{2} — ", "", line.strip())
            txt = re.sub(r"\s*\[s:[^\]\s]+\]", "", txt).strip()
            return m.group(1), txt
    return "", ""


def cmd_source(arg: str, needle: str = "", db: str = "") -> str:
    """Suivre une référence jusqu'au message d'origine (Hermes state.db, lecture seule).

    arg = « s:<session>/m:<id> » · « m:<id> » · « s:<session> » · ou un sujet mem
    (sa dernière ligne référencée sert d'aiguille)."""
    import sqlite3
    arg = (arg or "").strip()
    ref = arg
    if arg and ":" not in arg:
        t = find_topic(arg)
        if t:
            ref, auto_needle = _last_ref(t)
            needle = needle or auto_needle
        else:
            ref = ""
    if not ref:
        return f"aucune référence pour « {arg} » (les lignes captées portent [s:…])"
    dbp = _state_db(db)
    if not dbp:
        return "state.db introuvable (HERMES_STATE_DB ?)"
    mid = ""
    m = re.search(r"/m:(\d+)", ref)
    if m:
        mid = m.group(1)
    sess = ref[2:].split("/")[0] if ref.startswith("s:") else ""
    try:
        cx = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        cx.row_factory = sqlite3.Row
        if mid:
            q, a = "SELECT id, session_id, role, content, timestamp FROM messages WHERE id = ?", [int(mid)]
        elif sess and needle:
            q = ("SELECT id, session_id, role, content, timestamp FROM messages "
                 "WHERE session_id = ? AND role = 'assistant' AND content LIKE ? ORDER BY id DESC LIMIT 1")
            a = [sess, "%" + needle[:48] + "%"]
        elif sess:
            q = ("SELECT id, session_id, role, content, timestamp FROM messages "
                 "WHERE session_id = ? ORDER BY id DESC LIMIT 1")
            a = [sess]
        else:
            return f"référence incomplète : {ref}"
        row = cx.execute(q, a).fetchone()
        cx.close()
    except Exception as e:
        return f"lecture state.db impossible : {type(e).__name__}: {e}"
    if not row:
        hint = f" (aiguille : « {needle[:40]}… »)" if needle else ""
        return f"source introuvable pour {ref}{hint}"
    import datetime as _dt
    ts = _dt.datetime.fromtimestamp(row["timestamp"] or 0).strftime("%Y-%m-%d %H:%M")
    body = re.sub(r"\s+", " ", row["content"] or "").strip()[:600]
    return f"SOURCE — s:{row['session_id']} · m:{row['id']} · {ts} · {row['role']}\n{body}"


def fiabilite(t: dict) -> str:
    """Marqueur somatif du sujet : décisions consignées vs démentis (« Démenti : … »)."""
    body = t.get("body") or ""
    dec = body.count("Décision :")
    dem = len(re.findall(r"(?m)^-\s*\d{4}-\d{2}-\d{2}\b.*\b(D[ée]menti|Annul[ée]e?|Infirm[ée]e?|INFIRM[ÉE])\b", body))
    if dec == 0 and dem == 0:
        return ""
    taux = max(0.0, (dec - dem) / dec) if dec else 0.0
    return f"fiabilité {int(round(taux * 100))}% ({max(0, dec - dem)}/{dec})"


def cmd_couverture() -> str:
    """Route System-2 (couverture) : parcours de tous les sujets, sans similarité.

    Pour les questions « où en est-on partout ? » : chaque sujet par échelle de
    temps, avec statut, prochain pas, échéance et alerte. Aucun score lexical —
    la complétude vient de l'arborescence, pas du top-k (Mnemis, ACL 2026).
    """
    ts = load_all()
    out = [f"COUVERTURE — {len(ts)} sujet(s), parcours hiérarchique (sans similarité)", ""]
    for tier in TIER_ORDER:
        grp = [t for t in ts if t["tier"] == tier]
        if not grp:
            continue
        out.append(f"{TIER_ICON[tier]} {tier.upper()} — {len(grp)}")
        for t in sorted(grp, key=lambda x: -x["heat"]):
            ech = f" · échéance {t['echeance']}" if t.get("echeance") else ""
            old = " · ANCIEN : à revérifier" if t.get("fraicheur", 0) > 30 else ""
            fi = fiabilite(t)
            out.append(f"  {t['title']} [{t['status']}] — {age_label(t['age'])}{ech}{old}" + (f" · {fi}" if fi else ""))
            if t.get("nxt"):
                out.append(f"      → {t['nxt'][:150]}")
        out.append("")
    al = [x for x in alertes(ts) if x.strip()]
    if al:
        out.append("ALERTES :")
        out += al
    return "\n".join(out).rstrip()


def cmd_sync() -> str:
    ts = load_all()
    data = [
        {
            "slug": t["slug"], "title": t["title"], "status": t["status"],
            "last_touch": t["last_touch"], "age_days": round(t["age"], 2),
            "tier": t["tier"], "heat": t["heat"], "touches": t["touches"],
            "next": t["nxt"], "tags": t["tags"], "path": t["path"],
        }
        for t in sorted(ts, key=lambda x: -x["heat"])
    ]
    with open(INDEX, "w", encoding="utf-8") as fh:
        json.dump({"built_at": time.time(), "count": len(data), "topics": data},
                  fh, ensure_ascii=False, indent=1)
    return f"✓ index : {len(data)} sujets → {INDEX}"


# ---------- WAKE (L0/L1) — réveil à coût minimal (papier arXiv 2604.21284) ----------
# Principe : ne charger SYSTÉMATIQUEMENT que l'identité (L0) + l'essentiel (L1),
# et laisser le reste (L2 par sujet, L3 recherche profonde) à la demande.
# MemPalace mesure un coût de réveil L0+L1 ≈ 170 tokens. Objectif identique ici.

IDENTITY_FILE = os.path.join(ROOT, "identity.md")


def est_tokens(txt: str) -> int:
    """Estimation ~4 caractères/token (bonne approx. pour du français)."""
    return max(1, len(txt) // 4)


def cmd_wake(budget: int = 500) -> str:
    """Paquet de réveil. Le budget se paie d'abord sur les listes de sujets (OUVERTS, puis
    EN COURS) : les ALERTES d'échéance et le pied ne sont jamais coupés — leçon du banc
    grossissement (60 sujets ouverts → les alertes disparaissaient avant les sujets)."""
    ts = load_all()
    # L0 — identité (toujours)
    l0 = ""
    if os.path.exists(IDENTITY_FILE):
        l0 = open(IDENTITY_FILE, encoding="utf-8").read().strip()
    # L1 — essentiel : sujets chauds/frais, une ligne chacun
    ts.sort(key=lambda t: -t["heat"])
    hot = [t for t in ts if t["tier"] in ("chaud", "frais")]
    act = [t for t in ts if t["tier"] == "actif"]
    hot_l = [f"  {t['addr']} : {(t['nxt'] or '').split(':')[0][:70]}" for t in hot]
    act_l = [f"  {t['addr']} ({age_label(t['age'])}) : {(t['nxt'] or '')[:60]}" for t in act]
    al = alertes(ts)
    pied = ["", "Détail : mem route <nom> · mem pull <sujet> · mem verifier \"<question>\""]
    bloc_al = (["", "ALERTES (échéances dépassées) :"] + ["  " + x for x in al]) if al else []

    def composer(nh: int, na: int) -> str:
        out = [l0] if l0 else []
        if nh:
            out += ["", "EN COURS (" + age_label(0) + ") :"] + hot_l[:nh]
        if na:
            out += ["OUVERTS (>3 j) :"] + act_l[:na]
        return "\n".join(out + bloc_al + pied)

    nh, na = len(hot_l), len(act_l)
    txt = composer(nh, na)
    while est_tokens(txt) > budget and (na > 0 or nh > 1):
        if na > 0:
            na -= 1
        elif nh > 1:
            nh -= 1
        txt = composer(nh, na)
    return txt + f"\n(~{est_tokens(txt)} tokens)"


def cmd_pull(q: str) -> str:
    """L2 — contexte d'un sujet, à la demande (alias compact de resume)."""
    return cmd_resume(q)


def cmd_deep(q: str) -> str:
    """L3 — recherche profonde par activation propagée (sujets + vault)."""
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(ROOT, "mem_spread.py"), q, "--top", "12"],
                       capture_output=True, text=True)
    return r.stdout.strip() or r.stderr.strip() or "(aucun résultat)"


# ---------- PALACE (aile = lieu stable, route = chemin balisé) ----------

WINGS_FILE = os.path.join(ROOT, "wings.json")
ROUTES_FILE = os.path.join(ROOT, "routes.json")


def load_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return default


def load_wings() -> list:
    return load_json(WINGS_FILE, [])


def load_routes() -> dict:
    return load_json(ROUTES_FILE, {})


def find_by_addr(addr: str):
    a = nfc(addr).strip().lower()
    for t in load_all():
        if t["addr"].lower() == a or t["slug"].lower() == a:
            return t
    return None


def compact_state(body: str, chars: int = 240) -> str:
    """État actuel réduit à l'essentiel (pour parcourir une route sans tout charger)."""
    m = re.search(r"^##+\s*État actuel\s*\n(.*?)(?=\n##|\Z)", body, re.S | re.M)
    txt = (m.group(1) if m else body).strip()
    txt = re.sub(r"\s+", " ", txt)
    return txt[:chars] + ("…" if len(txt) > chars else "")


def cmd_palace() -> str:
    ts = load_all()
    wings = load_wings()
    by = {}
    for t in ts:
        by.setdefault(t["aile"] or "(sans aile)", []).append(t)
    items = wings.items() if isinstance(wings, dict) else [(w.get("nom", "?"), w) for w in wings]
    out = [f"PALAIS DE MÉMOIRE — {len(ts)} sujets · {len(by)} ailes occupées", ""]
    known = set()
    for nom, w in items:
        known.add(nom)
        desc = w.get("desc", "") if isinstance(w, dict) else str(w)
        grp = by.get(nom, [])
        out.append(f"◆ {nom} — {desc}   ({len(grp)})")
        if not grp:
            out.append("     (vide — aucune note de travail)")
        for t in sorted(grp, key=lambda x: -x["heat"]):
            out.append(f"     {TIER_ICON[t['tier']]} {t['slug']:22s} {age_label(t['age']):15s} {t['title']}")
            if t["nxt"]:
                out.append(f"         → {t['nxt'][:92]}")
        out.append("")
    for a, grp in by.items():
        if a not in known:
            out.append(f"◆ {a} (aile non déclarée — {len(grp)}) : " + ", ".join(x["slug"] for x in grp))
    out.append("Parcourir un chemin : `mem route --list` puis `mem route <nom>`")
    return "\n".join(out)


def cmd_route(name: str = "") -> str:
    routes = load_routes()
    if not name:
        if not routes:
            return "aucune route définie (voir ~/.hermes-memory/routes.json)"
        out = ["ROUTES — chemins balisés : on les PARCOURT au lieu de chercher", ""]
        for k, v in routes.items():
            out.append(f"  {k:16s} {v.get('desc','')}")
            out.append(f"       {'  →  '.join(v.get('stops', []))}")
        out.append("")
        out.append("Usage : mem route <nom> [--full]")
        return "\n".join(out)
    if name not in routes:
        return f"route inconnue : « {name} »\n\n" + cmd_route()
    r = routes[name]
    full = "--full" in sys.argv
    out = [f"═══ ROUTE « {name} » — {r.get('desc','')} ═══", ""]
    for i, addr in enumerate(r.get("stops", []), 1):
        t = find_by_addr(addr)
        if not t:
            out.append(f"{i}. {addr}  ⚠ introuvable")
            continue
        out.append(f"{i}. {t['title']}   [{t['addr']}]   {TIER_ICON[t['tier']]} {age_label(t['age'])}")
        if full:
            out.append(f"     {compact_state(t['body'], 900)}")
        else:
            out.append(f"     état : {compact_state(t['body'], 230)}")
        if t["nxt"]:
            out.append(f"     ⏭ prochain pas : {t['nxt'][:120]}")
        for a in t["ancres"][:3]:
            out.append(f"     ⚓ {a}")
        out.append("")
    out.append("Pour tout charger sur un arrêt : `mem resume <sujet>`")
    return "\n".join(out)


def cmd_goto(addr: str) -> str:
    t = find_by_addr(addr)
    if not t:
        return f"adresse introuvable : « {addr} »\nutiliser `mem palace` pour la carte"
    return cmd_resume(t["slug"])


# ---------- CLI ----------

def main(argv: list) -> int:
    if not argv:
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]

    def flag(name, default):
        if name in rest:
            i = rest.index(name)
            try:
                return rest[i + 1]
            except IndexError:
                return default
        return default

    args = [a for a in rest if not a.startswith("--")]
    # retirer les valeurs des flags des positionnels
    for f in ("--budget", "--days", "--title", "--tags", "--sujet", "--ref", "--texte"):
        v = flag(f, None)
        if v is not None and v in args:
            args.remove(v)

    if cmd == "brief":
        out = cmd_brief(int(flag("--budget", 1400)))
    elif cmd == "hot":
        out = cmd_hot(float(flag("--days", 3)))
    elif cmd == "tiers":
        out = cmd_tiers()
    elif cmd == "couverture":
        out = cmd_couverture()
    elif cmd == "resume":
        out = cmd_resume(" ".join(args)) if args else __doc__
    elif cmd == "find":
        out = cmd_find(" ".join(args)) if args else __doc__
    elif cmd == "verifier":
        out = cmd_verifier(" ".join(args), flag("--sujet", "")) if args else "usage : verifier \"<question>\" [--sujet X]"
    elif cmd == "echeance":
        out = cmd_echeance(args[0], args[1]) if len(args) >= 2 else "usage : echeance <sujet> <AAAA-MM-JJ|->"
    elif cmd == "champ":
        out = cmd_champ(args[0], args[1], " ".join(args[2:])) if len(args) >= 3 else "usage : champ <sujet> <cle> <valeur|->"
    elif cmd == "absence":
        out = cmd_absence(args[0], " ".join(args[1:])) if len(args) >= 2 else "usage : absence <sujet> \"<question vérifiée>\""
    elif cmd == "touch":
        out = cmd_touch(args[0], " ".join(args[1:]), ref=flag("--ref", ""), deduit="--deduit" in rest) if len(args) >= 2 else "usage : touch <sujet> \"note\" [--ref s:…/m:…] [--deduit]"
    elif cmd == "source":
        out = cmd_source(" ".join(args), needle=flag("--texte", "")) if args else __doc__
    elif cmd == "next":
        out = cmd_next(args[0], " ".join(args[1:])) if len(args) >= 2 else "usage : next <sujet> \"action\""
    elif cmd == "decide":
        out = cmd_decide(args[0], " ".join(args[1:])) if len(args) >= 2 else "usage : decide <sujet> \"texte\""
    elif cmd == "new":
        out = cmd_new(args[0], flag("--title", ""), flag("--tags", "")) if args else "usage : new <sujet> --title X"
    elif cmd == "sync":
        out = cmd_sync()
    elif cmd == "palace":
        out = cmd_palace()
    elif cmd == "route":
        out = cmd_route(args[0] if args else "")
    elif cmd == "goto":
        out = cmd_goto(" ".join(args)) if args else "usage : goto <AILE/sujet>"
    elif cmd == "wake":
        out = cmd_wake(int(flag("--budget", 500)))
    elif cmd == "pull":
        out = cmd_pull(" ".join(args)) if args else "usage : pull <sujet>"
    elif cmd == "deep":
        out = cmd_deep(" ".join(args)) if args else "usage : deep \"<question>\""
    else:
        out = f"commande inconnue : {cmd}\n" + __doc__
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
