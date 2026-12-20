#!/usr/bin/env python3
"""Banc « correction datée » (v0.6.0) — le paquet marque-t-il l'ancienne valeur comme périmée ?

12 mini-scénarios : un ancien fait, puis une correction datée plus récente (« Correction : … »).
Chaque scénario est lu deux fois par le lecteur standard (deepseek-v4.1-flash) :
  AVANT : le paquet tel qu'avant le correctif (ligne « ⚠ Correction datée » retirée)
  APRES : le paquet avec le marqueur
On note la réponse juste si elle contient la nouvelle valeur.
"""
import importlib.util, os, re, tempfile, pathlib, shutil
from concurrent.futures import ThreadPoolExecutor
HERE = pathlib.Path(__file__).resolve().parent
src = (HERE / "bench_v14.py").read_text()
pre = src.split('print("LME 500')[0]
g = {"__file__": str(HERE / "bench_v14.py"), "__name__": "v14"}
exec(compile(pre, "v14", "exec"), g)
ask = g["ask"]

def load(name_, p):
    spec = importlib.util.spec_from_file_location(name_, str(p)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

HOME = pathlib.Path.home()
PLUGIN_LOGIC = HOME / ".hermes/profiles/prompt-engineer/plugins/anima-memory/memory_logic.py"
logic = load("logic_corr_bench", PLUGIN_LOGIC)

SCEN = [
    ("tarif-abonnement", "Tarif abonnement", "Quel est le tarif de l'abonnement ?",
     "Tarif de l'abonnement : 10 EUR par mois, decide avec le prestataire.", "Correction : le prix mensuel est 12 EUR.", "12"),
    ("demenagement", "Date de demenagement", "Quelle est la date du demenagement ?",
     "Demenagement prevu le 12 mars 2027.", "Correction : l'emménagement se fera le 19 mars 2027.", "19 mars"),
    ("wifi", "Code wifi", "Quel est le code wifi ?",
     "Le code wifi est toto1234.", "Correction : le mot de passe du reseau est soleil2026.", "soleil2026"),
    ("bureau", "Adresse du bureau", "Quelle est l'adresse du bureau ?",
     "Le bureau est au 14 rue des Lilas.", "Correction : les nouveaux locaux sont au 22 avenue Victor Hugo.", "victor hugo"),
    ("ciment", "Sacs de ciment", "Combien de sacs de ciment faut-il ?",
     "Prevoir 20 sacs de ciment pour le chantier.", "Correction : la quantite exacte est de 25.", "25"),
    ("reunion", "Date de la reunion", "Quand a lieu la reunion ?",
     "Reunion d'equipe jeudi a 14 heures.", "Correction : c'est finalement vendredi a 14 heures.", "vendredi"),
    ("dossier", "Numero de dossier", "Quel est le numero de dossier ?",
     "Numero de dossier : A-1042.", "Correction : la nouvelle reference est A-1188.", "a-1188"),
    ("train", "Horaire du train", "A quelle heure est le train ?",
     "Le train part a 8h12.", "Correction : depart retarde, 8h47.", "8h47"),
    ("billet", "Prix du billet", "Quel est le prix du billet ?",
     "Le billet coute 45 EUR.", "Correction : le tarif final est 52 EUR.", "52"),
    ("contact", "Nom du contact", "Qui est le contact sur le dossier ?",
     "Le contact sur le dossier est M. Dupont.", "Correction : l'affaire est suivie par Mme Laurent.", "laurent"),
    ("livraison", "Delai de livraison", "Quel est le delai de livraison ?",
     "Le delai de livraison est de 5 jours.", "Correction : comptez 8 jours.", "8 jours"),
    ("produit", "Reference produit", "Quelle est la reference du produit ?",
     "Reference produit : XR-220.", "Correction : la reference devient XR-240.", "xr-240"),
]

def norm(s):
    s = (s or "").lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

def build():
    d = tempfile.mkdtemp(prefix="anima_corr_bench_")
    for slug, title, q, old, new, gold in SCEN:
        open(os.path.join(d, slug + ".md"), "w").write(
            f"---\ntopic: {slug}\ntitle: {title}\ncreated: 2026-11-01\nlast_touch: 2026-12-18\nstatus: actif\n"
            f"---\n## Journal\n- 2026-11-01 {old}\n- 2026-12-18 {new}\n- 2026-12-19 RAS.\n")
    return d

STORE = build()
os.environ["HERMES_MEM_TOPICS"] = STORE
MEM = load("mem_corr_bench", HOME / ".hermes-memory" / "mem.py")
TOPICS = {t["slug"]: t for t in MEM.load_all()}

def run(i):
    slug, title, q, old, new, gold = SCEN[i]
    t = TOPICS[slug]
    mini = logic.topic_mini_packet(MEM, t, budget_tokens=160, query=q)
    B = "\n".join(l for l in mini.splitlines() if not l.startswith("⚠ Correction datée"))
    A = "\n".join(l for l in B.splitlines() if not (l.startswith("- 20") and logic._CORR_RE.search(l)))
    res = {}
    for tag, ctx in (("A", A), ("B", B), ("C", mini)):
        ans = ask(ctx, q)
        res[tag] = norm(gold) in norm(ans)
        res["ans_" + tag] = ans[:70]
    return {"slug": slug, **res}

with ThreadPoolExecutor(max_workers=6) as ex:
    out = list(ex.map(run, range(len(SCEN))))
shutil.rmtree(STORE)
print("=== Correction datée (corrections sans mots de la question) — deepseek-v4.1-flash, 12 scénarios ===")
for x in out:
    print(f"  {x['slug']:18s} A {'OK ' if x['A'] else 'NON'} | B {'OK ' if x['B'] else 'NON'} | C {'OK ' if x['C'] else 'NON'} | {x['ans_C']}")
for tag, lab in (("A", "A sans la correction (ancien comportement)"), ("B", "B correction servie, sans marqueur"), ("C", "C correction servie + marqueur")):
    k = sum(x[tag] for x in out)
    print(f"  {lab:40s} : {k}/12 ({k/12:.2f})")
for t1, t2 in (("A", "B"), ("B", "C")):
    b = sum(1 for x in out if x[t2] and not x[t1]); c = sum(1 for x in out if x[t1] and not x[t2])
    print(f"  paires discordantes {t1}->{t2} : +{b} / -{c}")
