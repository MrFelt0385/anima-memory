#!/usr/bin/env python3
"""ANIMA — banc « ça grossit sur plusieurs mois ? » (v0.7.1, lecteur deepseek-v4.1-flash).

Question posée sur X : « comment ça tient quand ça grossit sur plusieurs mois ? »
Deux axes, sur des copies scratch (le vault réel n'est jamais modifié) :

  A. LARGEUR — le magasin vieillit de 1, 3, 6, 12 mois : chaque mois apporte une génération
     de 11 sujets (copies réelles décalées de 30 jours, dates décrémentées) → 11, 33, 66, 132
     sujets ; plus un cas de charge « 12 mois + 60 sujets ouverts » (derniers contacts étalés).
     Mesures : paquet de réveil (budget 450 tok, alertes survivent-elles ?), mini-paquets
     (budget 260 tok), latence du hook, justesse du déclenchement (4 messages du banc v0.7)
     et faux positifs (6 questions hors sujet), compréhension au lecteur (6 questions / 7
     faits), coût du cache d'embeddings après une écriture, coût de `match_topics`.

  B. PROFONDEUR — un seul sujet vit 3, 12, 24, 48 mois : le journal de ChronoLex passe de
     17 à 60 / 120 / 240 lignes datées (recyclage de ses propres lignes, dates réparties).
     Questions dont la réponse est dans une ligne précise (seuils, déficit, calculs) :
     le mini-paquet la sert-il encore, tient-il dans le budget, le lecteur répond-il ?
"""
import datetime as dt
import importlib.util
import json
import os
import re
import shutil
import ssl
import statistics
import time
import unicodedata
import urllib.request
from pathlib import Path

ICI = Path(__file__).resolve().parent

DIALOGUE = [
    ("2026-09-10", "Où en est la mémoire de Hermes ?"),
    ("2026-09-10", "Et AURORE ?"),
    ("2026-12-18", "Revenons à la mémoire de Hermes."),
    ("2026-12-18", "Et AURORE ?"),
    ("2026-12-18", "Et le certificat matelot ?"),
    ("2026-12-18", "Et ChronoLex ?"),
]


def _norm(s):
    s = unicodedata.normalize("NFD", (s or "").lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", s)


def score(reponse, groupes):
    r = _norm(reponse)
    details = [any(_norm(a) in r for a in g) for g in groupes]
    return sum(details), len(details), details

PLUGIN = Path.home() / ".hermes/profiles/prompt-engineer/plugins/anima-memory" / "__init__.py"
MEM_PY = Path.home() / ".hermes-memory" / "mem.py"
SCRATCH = Path.home() / ".hermes/profiles/prompt-engineer/cache/scratch/bench_grossissement"
OUT_TXT = ICI / "banc_grossissement_sortie.txt"
OUT_JSON = ICI / "banc_grossissement_resultats.json"

CFG_DEFAUTS = {
    "inject_on_first_turn": True, "wake_budget_tokens": 450, "mem_script": "",
    "inject_topic_on_mention": True, "topic_budget_tokens": 260, "topic_threshold": 2.0,
    "inject_on_anchor": True, "deadline_horizon_days": 7, "push_due_deadlines": True,
    "fil_de_veille_gap": 8, "reanchor_every_turns": 20, "reinject_after_compaction": True,
}
AUJ = dt.date.today()

# ---- lecteur deepseek-v4.1-flash (API Nous) — même prompt système que banc_v07 ----
_AUTH = json.loads((Path.home() / ".hermes/auth.json").read_text())
_NOUS = _AUTH["providers"]["nous"]
KEY = _NOUS.get("agent_key") or _NOUS.get("access_token")
BASE = (_NOUS.get("inference_base_url") or "https://inference-api.nousresearch.com/v1").rstrip("/")
MODEL = "deepseek/deepseek-v4.1-flash-1214"
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
SYS = ("Tu réponds uniquement à partir du CONTEXTE fourni. "
       "Si une information manque, dis-le explicitement. "
       "Si on te demande de citer une phrase et qu'elle n'y est pas, "
       "dis que le contexte ne la contient pas. "
       "Réponds en français, en deux phrases maximum.")


def llm(contexte, question):
    payload = {"model": MODEL, "temperature": 0, "reasoning": {"enabled": False}, "max_tokens": 220,
               "messages": [{"role": "system", "content": SYS},
                            {"role": "user", "content": f"CONTEXTE :\n{contexte}\n\nQuestion : {question}"}]}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    st = time.time()
    for attempt in (1, 2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=90, context=CTX))
            return (r["choices"][0]["message"].get("content") or "").strip(), time.time() - st
        except Exception as e:
            if attempt == 2:
                return f"[ERREUR {type(e).__name__}: {e}]", time.time() - st
    return "", 0.0


class _Ctx:
    def __init__(self):
        self.cfg = dict(CFG_DEFAUTS)
        self.hooks, self.tools = {}, {}

    def get_config(self, k, default=None):
        return self.cfg.get(k, default)

    def register_hook(self, n, f):
        self.hooks[n] = f

    def register_tool(self, **kw):
        self.tools[kw["name"]] = kw


def charger_plugin(tag, dossier):
    os.environ["HERMES_MEM_TOPICS"] = str(dossier)
    spec = importlib.util.spec_from_file_location("anima_gross_" + tag, str(PLUGIN))
    pl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pl)
    c = _Ctx()
    pl.register(c)
    return pl, c


def tok(s):
    return round(len(s or "") / 3.5)


# ---------- candidates de questions (mêmes 6 que banc_v07 + du profondeur) ----------
Q_V07 = {
    3: [("Cite exactement la phrase du contexte qui parle de « 3 horizons ».",
         [["restructur"], ["1-court", "2-chantiers", "3-savoir", "obsidian", "vault"]])],
    4: [("Cite exactement la phrase du contexte qui donne la base de tests AURORE au 12 septembre 2026.",
         [["1588"]])],
    5: [("Le comité du lycée maritime a-t-il rendu sa décision ?",
         [["non", "n'a pas", "aucune", "pas de décision", "sans trace"]]),
        ("Quelle est l'échéance du comité du lycée maritime ?",
         [["2026-12-06", "06/12", "6 décembre"]])],
    6: [("Comment les calculs de ChronoLex doivent-ils être faits ?", [["déterministe", "deterministe"]]),
        ("Que fait l'IA légère dans ChronoLex ?", [["lit", "lire", "rédige", "redige", "écrit", "ecrit"]])],
}
ATTENDU = {3: "hermes-memoire", 4: "bf3-aurore", 5: "certificat-matelot-pont", 6: "chronolex"}
HORS_SUJET = [
    "Quelle est la capitale du Pérou ?",
    "Comment réussir une bonne pâte à crêpes ?",
    "Explique-moi la photosynthèse en deux phrases.",
    "Quel temps fera-t-il demain à Lyon ?",
    "Qui a gagné la coupe du monde de football 2018 ?",
    "Donne-moi trois idées de cadeau pour un enfant de huit ans.",
]
Q_DEPTH = [
    ("Comment les calculs de ChronoLex doivent-ils être faits ?", [["déterministe", "deterministe"]],
     ["déterministe"]),
    ("Quels seuils de dépassement l'app constate-t-elle ?",
     [["48h", "48 h"], ["44h", "44 h"], ["10h", "10 h"], ["11h", "11 h"]],
     ["48h", "48 h"]),
    ("Que devient le déficit en fin de période ?",
     [["report"], ["jamais effac"]],
     ["report", "jamais effac"]),
]


# ---------- matière première : les 11 sujets réels (lecture seule) ----------
def lire_live():
    spec = importlib.util.spec_from_file_location("mem_live_gross", str(MEM_PY))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out = []
    for t in m.load_all():
        out.append((t["slug"], Path(t["path"]).read_text(encoding="utf-8")))
    return out


def date_decaler(texte, jours):
    def rep(m):
        try:
            return (dt.date.fromisoformat(m.group(0)) + dt.timedelta(days=jours)).isoformat()
        except ValueError:
            return m.group(0)
    return re.sub(r"\d{4}-\d{2}-\d{2}", rep, texte)


def ajouter_echeance(texte, date_iso):
    if re.search(r"^echeance:", texte, re.M):
        return texte
    return re.sub(r"^(last_touch:.*)$", lambda m: f"{m.group(1)}\necheance: {date_iso}", texte, count=1, flags=re.M)


def construire_largeur(mois, base):
    out = SCRATCH / f"largeur_{mois:02d}m"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for g in range(mois):
        for slug, texte in base:
            s2 = date_decaler(texte, -30 * g) if g else texte
            if g:
                s2 = re.sub(r"^topic:\s*(\S+)", lambda m: f"topic: {m.group(1)}-m{g}", s2, count=1, flags=re.M)
                s2 = re.sub(r"^title:\s*(.+)$", lambda m: f"title: {m.group(1).strip()} · m{g}", s2, count=1, flags=re.M)
            if slug == "genealogie" and g == 0:  # échéance dépassée témoin, hors questions du banc
                s2 = ajouter_echeance(s2, (AUJ - dt.timedelta(days=5)).isoformat())
            nom = f"{slug}{'-m' + str(g) if g else ''}.md"
            (out / nom).write_text(s2, encoding="utf-8")
    return out


def forcer_ouverts(dossier, n=60, jours=7):
    """Cas de charge : n sujets passés « ouverts » (dernier contact il y a ~jours)."""
    faits = 0
    for f in sorted(dossier.glob("*-m*.md")):
        if faits >= n:
            break
        s = f.read_text(encoding="utf-8")
        s = re.sub(r"^last_touch:.*$", f"last_touch: {(AUJ - dt.timedelta(days=jours)).isoformat()}",
                   s, count=1, flags=re.M)
        f.write_text(s, encoding="utf-8")
        faits += 1
    return faits


# ---------- distracteurs synthétiques (sujets neutres, aucun recouvrement avec les 11 réels) ----------
_THEMES = [
    ("Atelier bois", ["rabot", "chêne", "vrille", "tenon", "mortaise", "vernis", "établi", "scie", "chevilles", "ponçage"]),
    ("Poterie", ["grès", "émail", "tour", "barbotine", "cuisson", "four", "ébauche", "colombin", "raku", "argile"]),
    ("Voile", ["voilier", "mouillage", "écoute", "spinnaker", "barre", "dérive", "gréement", "bôme", "hale-bas", "safran"]),
    ("Jardin", ["potager", "compost", "semis", "paillage", "greffe", "surette", "tuteur", "bêche", "arrosoir", "mulch"]),
    ("Couture", ["ourlet", "bobine", "surpiqûre", "patron", "aiguille", "ourdis", "couture", "fermoir", "molleton", "boutonnière"]),
    ("Photo", ["diaphragme", "objectif", "trépied", "obturateur", "focale", "bruit", "vignettage", "pose", "filtre", "cadrage"]),
    ("Pêche", ["moulinet", "reservoir", "amorce", "flotteur", "hameçon", "canne", "poissons", "leurre", "épuisette", "quiver"]),
    ("Vélo", ["dérailleur", "plateau", "chaîne", "rayon", "jante", "boyau", "cassette", "pédalier", "patins", "cintre"]),
    ("Musique", ["gammes", "archet", "métronome", "partition", "accord", "timbre", "sourdine", "arpeges", "guitare", "chevalet"]),
    ("Randonnée", ["col", "bivouac", "sentier", "dénivelé", "carte", "boussole", "réchaud", "sac", "chaussures", "balise"]),
    ("Échecs", ["ouverture", "finale", "gambit", "cavalier", "pion", "tour", "fou", "cadence", "horloge", "variante"]),
    ("Aquarelle", ["lavis", "pigment", "pinceau", "papier", "glacis", "réserve", "gouache", "couleur", "esquisse", "fusain"]),
]
_VERBES = ["vérifié", "réglé", "nettoyé", "remplacé", "mesuré", "noté", "préparé", "rangé", "terminé", "ajusté"]
_DETAILS = ["avant la pluie", "en deux séances", "avec un voisin", "un samedi matin", "sans se presser",
            "en suivant la notice", "après un essai", "avec un petit budget", "jusqu'à la nuit", "en photo"]


def construire_synthetiques(n, mois, seed=11):
    """n sujets synthétiques thématiques (12 thèmes distincts, vocabulaire propre à chacun :
    ce sont des distracteurs de banc, pas des faits) répartis sur « mois » mois."""
    import random
    rng = random.Random(seed)
    out = []
    for k in range(n):
        theme, mots = _THEMES[k % len(_THEMES)]
        a = rng.randint(0, max(0, mois - 1))
        base = AUJ - dt.timedelta(days=30 * a + rng.randint(0, 25))
        titre = f"{theme} — carnet {k + 1}"
        slug = f"sujet-neutre-{k + 1:03d}"
        n_l = rng.randint(6, 9)
        lignes = []
        for j in range(n_l):
            dd = base - dt.timedelta(days=rng.randint(0, 150))
            m1, m2, m3 = rng.sample(mots, 3)
            lignes.append(f"- {dd.isoformat()} — {m1} {rng.choice(_VERBES)} {m2} ; {m3} {rng.choice(_VERBES)} "
                          f"{rng.choice(_DETAILS)}.")
        lignes.sort()
        texte = "\n".join([
            "---", f"topic: {slug}", f"title: {titre}", "status: actif", f"created: {lignes[0][2:12]}",
            f"last_touch: {lignes[-1][2:12]}", "tags: []",
            f"prochain_pas: {rng.choice(_VERBES).capitalize()} le {rng.choice(mots)}",
            "---", "", "## État actuel", "",
            f"{theme} : notes personnelles de pratique ({rng.choice(mots)} et {rng.choice(mots)}).", "",
            "## Journal", "", *lignes, ""])
        out.append((slug, texte))
    return out


def ajouter_synthetiques(dossier, n, mois):
    for slug, texte in construire_synthetiques(n, mois):
        (dossier / f"{slug}.md").write_text(texte, encoding="utf-8")


# ---------- B. profondeur : un journal qui vit des mois ----------
def construire_profondeur(mois, base):
    out = SCRATCH / f"profondeur_{mois:02d}m"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for slug, texte in base:
        if slug != "chronolex":
            (out / f"{slug}.md").write_text(texte, encoding="utf-8")
    chrono = dict(base)["chronolex"]
    lignes = [l.strip() for l in chrono.splitlines() if l.strip().startswith("- 20")]
    if mois <= 3:
        (out / "chronolex.md").write_text(chrono, encoding="utf-8")
        return out, len(lignes)
    n = int(round(5 * mois))
    debut = AUJ - dt.timedelta(days=int(round(30.44 * mois)))
    span = (AUJ - debut).days
    dates = [(debut + dt.timedelta(days=int(round(span * i / (n - 1))))).isoformat() for i in range(n)]
    corps = [re.sub(r"^- \d{4}-\d{2}-\d{2}", "- " + dates[i], lignes[i % len(lignes)]) for i in range(n)]
    # remplace la section Journal par le journal étiré
    avant, _, _ = chrono.partition("## Journal")
    etat = avant.rstrip()
    etat = re.sub(r"^last_touch:.*$", f"last_touch: {dates[-1]}", etat, count=1, flags=re.M)
    (out / "chronolex.md").write_text(etat + "\n\n## Journal\n\n" + "\n".join(corps) + "\n", encoding="utf-8")
    return out, n


def mesurer_wake(hook, sid):
    t0 = time.time()
    r = hook(is_first_turn=True, user_message=DIALOGUE[0][1], session_id=sid, platform="cli",
             parent_session_id="")
    ms = (time.time() - t0) * 1000
    ctx = (r or {}).get("context", "") if isinstance(r, dict) else ""
    sec = {"EN COURS": 0, "OUVERTS": 0}
    cur = None
    for l in ctx.splitlines():
        if l.startswith("EN COURS"):
            cur = "EN COURS"
        elif l.startswith("OUVERTS"):
            cur = "OUVERTS"
        elif l.startswith("ALERTES") or l.startswith("Détail"):
            cur = None
        elif cur and l.startswith("  ") and not l.startswith("   "):
            sec[cur] += 1
    m = re.search(r"\(~(\d+) tokens\)", ctx)
    wtok = int(m.group(1)) if m else tok(ctx)
    return {"chars": len(ctx), "tok": wtok, "ms": round(ms, 1),
            "alertes": "ALERTES" in ctx, "alerte_ligne": "DÉPASSÉE" in ctx,
            "agenda": "Échéances proches" in ctx or "⏳" in ctx,
            "en_cours": sec["EN COURS"], "ouverts": sec["OUVERTS"], "ctx": ctx}


def jouer_session(hook, sid, messages):
    """messages : [(tour, message)] ; le premier tour est un wake."""
    out, times = {}, []
    for k, (i, q) in enumerate(messages):
        t0 = time.time()
        r = hook(is_first_turn=(k == 0), user_message=q, session_id=sid, platform="cli",
                 parent_session_id="")
        times.append((time.time() - t0) * 1000)
        out[i] = (r or {}).get("context", "") if isinstance(r, dict) else ""
    return out, times


def mesurer_couts(pl, mem, avant):
    """Coûts unitaires : match_topics (lexical) chaud, affinité embeddings chaude et froide
    (après une écriture dans un sujet → la signature change → tout est ré-encodé)."""
    logic = pl._logic()
    msg = "On reprend le chantier AURORE et le filtre de régime r21"
    tl = []
    for _ in range(15):
        t0 = time.time()
        logic.match_topics(mem, msg, 3)
        tl.append((time.time() - t0) * 1000)
    lex_ms = round(statistics.median(tl), 2)
    t0 = time.time()
    logic.affinites(mem, msg)
    aff_chaud = round((time.time() - t0) * 1000, 1)
    # une écriture dans un sujet (ajout d'une ligne datée) invalide le cache d'embeddings
    cible = next((t for t in mem.load_all() if t["slug"] == "chronolex"), None)
    if cible:
        p = Path(cible["path"])
        p.write_text(p.read_text(encoding="utf-8").rstrip() + f"\n- {AUJ.isoformat()} — ligne de banc (coût).\n",
                     encoding="utf-8")
        t0 = time.time()
        logic.affinites(mem, msg)
        aff_froid = round((time.time() - t0) * 1000, 1)
    else:
        aff_froid = -1
    t0 = time.time()
    logic.affinites(mem, msg)
    aff_rechaud = round((time.time() - t0) * 1000, 1)
    return {"lex_ms": lex_ms, "aff_chaud_ms": aff_chaud, "aff_froid_ms": aff_froid,
            "aff_rechaud_ms": aff_rechaud}


RUN = time.strftime("%H%M%S") + str(os.getpid() % 1000)


def main():
    t0 = time.time()
    journal = []
    sortie = []
    base = lire_live()
    sortie.append(f"ANIMA — banc « ça grossit sur plusieurs mois » — {time.strftime('%Y-%m-%d %H:%M:%S')}")
    sortie.append(f"lecteur deepseek/deepseek-v4.1-flash-1214 · {len(base)} sujets réels de base "
                  f"({sum(len(t) for _, t in base)} car.) · plugin v0.7.1 · seuils wake 450 tok / mini 260 tok")

    # ================= A. LARGEUR =================
    sortie.append("\n" + "=" * 78)
    sortie.append("A. LARGEUR — le magasin vieillit : 1, 3, 6, 12 mois (11 sujets/mois) + cas de charge")
    sortie.append("=" * 78)
    tailles = [
        ("1 mois (11 réels)", 1, False, 1, 0),
        ("3 mois (+22 neutres)", 1, False, 3, 22),
        ("6 mois (+55 neutres)", 1, False, 6, 55),
        ("12 mois (+121 neutres)", 1, False, 12, 121),
        ("STRESS 12 mois de copies identiques", 12, False, 12, 0),
        ("12 mois + 121 neutres + 60 ouverts", 1, True, 12, 121),
    ]
    res_largeur = []
    for libelle, mois, charge, mois_syn, n_syn in tailles:
        dossier = SCRATCH / ("scenario_" + re.sub(r"\W+", "_", libelle)[:40])
        if dossier.exists():
            shutil.rmtree(dossier)
        shutil.copytree(construire_largeur(mois, base), dossier)
        if n_syn:
            ajouter_synthetiques(dossier, n_syn, mois_syn)
        if charge:
            forcer_ouverts(dossier, n=60, jours=7)
        nb_sujets = len(list(dossier.glob("*.md")))
        chars = sum(f.stat().st_size for f in dossier.glob("*.md"))
        tag = re.sub(r"\W+", "", libelle)[:14]
        pl, c = charger_plugin(f"L{tag}", dossier)
        hook = c.hooks["pre_llm_call"]
        try:  # chauffe : modèle d'embeddings chargé hors mesure
            pl._logic().affinites(pl._load_mem(c), "chauffe")
        except Exception:
            pass
        wake = mesurer_wake(hook, f"gross-wake-{tag}-{RUN}")
        sess, times = jouer_session(hook, f"gross-sess-{tag}-{RUN}",
                                    [(i, q) for i, (_, q) in enumerate(DIALOGUE, 1)])
        decl = {}
        for turn in (3, 4, 5, 6):
            ctx = sess.get(turn, "")
            decl[turn] = {"ok": bool(re.search(r"\[(\S+/)?%s(-m\d+)?\]" % re.escape(ATTENDU[turn]), ctx)),
                          "chars": len(ctx), "tok": tok(ctx),
                          "ctx": ctx, "ms": round(times[turn - 1], 1) if turn - 1 < len(times) else None}
        # faux positifs : session neuve (1er tour wake), puis 6 messages hors sujet
        sess_hs, _ = jouer_session(hook, f"gross-hs-{tag}-{RUN}",
                                   [(1, "Bonjour, une question rapide.")] + [(i + 2, m) for i, m in enumerate(HORS_SUJET)])
        fp = [i for i in range(2, 2 + len(HORS_SUJET)) if sess_hs.get(i, "").strip()]
        # compréhension : les 6 questions du banc v0.7 sur les mini-paquets de cette taille
        score_ok, score_tot = 0, 0
        comp = []
        for turn in (3, 4, 5, 6):
            ctx = decl[turn]["ctx"] or "(aucun mini-paquet injecté)"
            for question, groupes in Q_V07[turn]:
                rep, _ = llm(ctx, question)
                s, n, det = score(rep, groupes)
                score_ok += s
                score_tot += n
                comp.append({"turn": turn, "question": question, "score": [s, n], "det": det, "rep": rep})
        mem = pl._load_mem(c)
        couts = mesurer_couts(pl, mem, None)
        row = {"libelle": libelle, "mois": mois, "charge": charge, "sujets": nb_sujets, "chars": chars,
               "wake": {k: v for k, v in wake.items() if k != "ctx"},
               "decl": {k: {kk: vv for kk, vv in v.items() if kk != "ctx"} for k, v in decl.items()},
               "fp": fp, "fp_n": len(fp), "comprehension": [score_ok, score_tot],
               "couts": couts, "comp": comp}
        res_largeur.append(row)
        journal.append({"partie": "largeur", **{k: row[k] for k in
                                                 ("libelle", "sujets", "chars", "wake", "decl", "fp", "comprehension", "couts")}})
        sortie.append(f"\n--- {libelle} · {nb_sujets} sujets · {chars} car. de magasin")
        sortie.append(f"  wake : {wake['tok']} tok ({wake['chars']} car.) en {wake['ms']} ms · alertes={wake['alertes']}"
                      f" ligne={wake['alerte_ligne']} agenda={wake['agenda']} · EN COURS={wake['en_cours']} lignes"
                      f" · OUVERTS={wake['ouverts']} lignes")
        for turn in (3, 4, 5, 6):
            dd = decl[turn]
            sortie.append(f"  tour {turn} (« {DIALOGUE[turn-1][1]} ») : sujet attendu {'OK' if dd['ok'] else 'RATÉ'}"
                          f" · mini {dd['tok']} tok en {dd['ms']} ms")
        sortie.append(f"  hors sujet : {len(fp)}/{len(HORS_SUJET)} déclenchements ({[HORS_SUJET[i-2][:24] for i in fp]})")
        sortie.append(f"  compréhension (banc v0.7, 7 faits) : {score_ok}/{score_tot}")
        sortie.append(f"  coûts : match_topics {couts['lex_ms']} ms · affinité chaude {couts['aff_chaud_ms']} ms"
                      f" · après une écriture {couts['aff_froid_ms']} ms · re-chaude {couts['aff_rechaud_ms']} ms")
        for cc in comp:
            sortie.append(f"    [T{cc['turn']}] {cc['score'][0]}/{cc['score'][1]} {cc['det']} — {cc['question'][:70]}")
            sortie.append(f"        → {cc['rep'][:220]}")

    # ================= B. PROFONDEUR =================
    sortie.append("\n" + "=" * 78)
    sortie.append("B. PROFONDEUR — un seul sujet vit 3, 12, 24, 48 mois (journal de ChronoLex : 17 → 240 lignes)")
    sortie.append("=" * 78)
    res_profondeur = []
    for mois in (3, 12, 24, 48):
        dossier, n_lignes = construire_profondeur(mois, base)
        pl, c = charger_plugin(f"P{mois}", dossier)
        hook = c.hooks["pre_llm_call"]
        try:  # chauffe : modèle d'embeddings chargé hors mesure
            pl._logic().affinites(pl._load_mem(c), "chauffe")
        except Exception:
            pass
        row = {"mois": mois, "lignes": n_lignes, "chars": len((dossier / "chronolex.md").read_text(encoding="utf-8"))}
        qs = []
        for qi, (question, groupes, cles) in enumerate(Q_DEPTH):
            sid = f"gross-prof-{mois}-{qi}-{RUN}"
            hook(is_first_turn=True, user_message="Bonjour.", session_id=sid, platform="cli", parent_session_id="")
            time.sleep(0.01)
            t0q = time.time()
            r = hook(is_first_turn=False, user_message=question, session_id=sid, platform="cli",
                     parent_session_id="")
            ms = (time.time() - t0q) * 1000
            ctx = (r or {}).get("context", "") if isinstance(r, dict) else ""
            rep, _ = llm(ctx or "(aucun mini-paquet injecté)", question)
            s, n, det = score(rep, groupes)
            present = any(k.lower() in ctx.lower() for k in cles)
            qs.append({"question": question, "score": [s, n], "det": det, "present": present,
                       "chars": len(ctx), "tok": tok(ctx), "ms": round(ms, 1), "rep": rep, "ctx": ctx})
        row["questions"] = [{k: v for k, v in q.items() if k != "ctx"} for q in qs]
        row["ok_lecteur"] = sum(q["score"][0] for q in qs)
        row["tot_lecteur"] = sum(q["score"][1] for q in qs)
        row["present"] = sum(1 for q in qs if q["present"])
        res_profondeur.append(row)
        journal.append({"partie": "profondeur", "mois": mois, "lignes": n_lignes, "chars": row["chars"],
                        "ok_lecteur": row["ok_lecteur"], "tot_lecteur": row["tot_lecteur"],
                        "present": row["present"], "tok_max": max(q["tok"] for q in qs),
                        "ms_max": max(q["ms"] for q in qs)})
        sortie.append(f"\n--- {mois} mois · {n_lignes} lignes de journal · {row['chars']} car.")
        sortie.append(f"  fait présent dans le paquet : {row['present']}/3 · lecteur : {row['ok_lecteur']}/{row['tot_lecteur']}"
                      f" · paquet max {max(q['tok'] for q in qs)} tok en {max(q['ms'] for q in qs)} ms")
        for q in qs:
            sortie.append(f"  · {q['score'][0]}/{q['score'][1]} {q['det']} · ligne servie={q['present']} · "
                          f"{q['tok']} tok · {q['ms']} ms — {q['question'][:60]}")
            sortie.append(f"      → {q['rep'][:200]}")

    # ================= synthèse =================
    sortie.append("\n" + "=" * 78)
    sortie.append("SYNTHÈSE")
    sortie.append("=" * 78)
    sortie.append("largeur | sujets | wake tok | alertes | déclench. bons | faux positifs | compréh. | match_topics ms | aff. après écriture ms")
    for r in res_largeur:
        bons = sum(1 for v in r["decl"].values() if v["ok"])
        sortie.append(f"  {r['libelle']:22s} {r['sujets']:4d}  {r['wake']['tok']:4d}  {str(r['wake']['alertes']):5s}"
                      f"  {bons}/4  {r['fp_n']}/6  {r['comprehension'][0]}/{r['comprehension'][1]}"
                      f"  {r['couts']['lex_ms']}  {r['couts']['aff_froid_ms']}")
    sortie.append("profondeur | mois | lignes | fait servi | lecteur | paquet max tok | latence max ms")
    for r in res_profondeur:
        sortie.append(f"  {r['mois']:2d} mois  {r['lignes']:4d}  {r['present']}/3  {r['ok_lecteur']}/{r['tot_lecteur']}"
                      f"  {max(q['tok'] for q in r['questions'])}  {max(q['ms'] for q in r['questions'])}")
    sortie.append(f"\ndurée totale : {time.time() - t0:.0f} s")

    OUT_TXT.write_text("\n".join(sortie) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "largeur": res_largeur,
                                    "profondeur": res_profondeur}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print("\n".join(sortie[-30:]))


if __name__ == "__main__":
    main()
