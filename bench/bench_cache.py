#!/usr/bin/env python3
"""Banc du cache de sujets (v0.6.0) — le coût de load_all() à chaque message vs cache par signature.

Avant : chaque message relisait TOUS les fichiers de sujets (match_topics, affinite, constellation,
echeances_dues). Après : une signature (nom, mtime_ns, taille, ino) est comparée ; si rien n'a changé,
les sujets déjà analysés sont réutilisés (la date du jour et le mtime des rappels font partie de la
signature -> âges, tiers et chaleur restent justes).
"""
import importlib.util, time, pathlib, os, shutil, tempfile, statistics

def load(name, p):
    spec = importlib.util.spec_from_file_location(name, str(p)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

HOME = pathlib.Path.home()
mem = load("mem_cache_bench", HOME / ".hermes-memory" / "mem.py")
logic = load("logic_cache_bench", HOME / ".hermes/profiles/prompt-engineer/plugins/anima-memory/memory_logic.py")
real_dir = mem.TOPICS
base_texts = [p.read_text() for p in sorted(pathlib.Path(real_dir).glob("*.md"))]
Q = "on avance sur le sujet du jour, quelles sont les prochaines etapes du chantier"

def timeit(fn, n):
    t0 = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t0) / n * 1000

def make_store(tmp, n):
    for i in range(n):
        open(os.path.join(tmp, f"topic-{i:04d}.md"), "w").write(base_texts[i % len(base_texts)])

print(f"vraie memoire : {len(base_texts)} sujets", flush=True)
old = mem.TOPICS
rows = []
for label, n in (("reel", len(base_texts)), ("200", 200), ("1000", 1000)):
    tmp = None
    if label == "reel":
        d = real_dir
    else:
        tmp = tempfile.mkdtemp(prefix="anima_cache_bench_")
        make_store(tmp, n); d = tmp
    mem.TOPICS = d
    logic._CACHE_TOPICS.update({"sig": None, "topics": []})
    logic.match_topics(mem, Q)  # chauffe
    k = 20 if n <= 200 else 4
    def cold():
        logic._CACHE_TOPICS["sig"] = None
        logic.match_topics(mem, Q)
    def warm():
        logic.match_topics(mem, Q)
    tc = statistics.median([timeit(cold, 1) for _ in range(k)])
    tw = statistics.median([timeit(warm, 5) for _ in range(max(3, k // 5))])
    def cold_tour():  # un tour de pre_llm_call sans cache : echeance + match + constellation
        logic._CACHE_TOPICS["sig"] = None
        logic.echeances_dues(mem, [])
        logic.match_topics(mem, Q)
        logic.constellation(mem, Q)
    def warm_tour():
        logic.echeances_dues(mem, [])
        logic.match_topics(mem, Q)
        logic.constellation(mem, Q)
    cold_tour(); warm_tour()
    ttc = statistics.median([timeit(cold_tour, 1) for _ in range(k)])
    ttw = statistics.median([timeit(warm_tour, 4) for _ in range(max(3, k // 5))])
    def cold_topics():
        logic._CACHE_TOPICS["sig"] = None
        logic.topics(mem)
    logic.topics(mem)
    tk_c = statistics.median([timeit(cold_topics, 1) for _ in range(max(3, k // 2))])
    tk_w = statistics.median([timeit(lambda: logic.topics(mem), 20) for _ in range(3)])
    print(f"{label:>5s} sujets | topics() seul sans {tk_c:8.2f} ms · avec {tk_w:6.3f} ms (x{tk_c/max(tk_w,1e-6):6.0f})"
          f" | match_topics  sans {tc:8.2f} ms · avec cache {tw:7.3f} ms (x{tc/max(tw,1e-6):6.1f})"
          f" | tour (echeance+match+constellation) sans {ttc:8.2f} ms · avec {ttw:7.3f} ms (x{ttc/max(ttw,1e-6):6.1f})", flush=True)
    rows.append((label, n, tc, tw, ttc, ttw))
    mem.TOPICS = old
    if tmp: shutil.rmtree(tmp)

# ---- justesse du cache : modification, ajout, suppression, date -------------------------------
tmp = tempfile.mkdtemp(prefix="anima_cache_valid_")
p = os.path.join(tmp, "sujet-test.md")
open(p, "w").write("---\ntitle: Avant\ntopic: sujet-test\ncreated: 2026-12-01\nlast_touch: 2026-12-01\n---\n## Journal\n- 2026-12-01 Premier fait.\n")
mem.TOPICS = tmp; logic._CACHE_TOPICS.update({"sig": None, "topics": []})
t1 = logic.topics(mem); ok1 = any(t["title"] == "Avant" for t in t1)
open(p, "w").write("---\ntitle: Apres\ntopic: sujet-test\ncreated: 2026-12-01\nlast_touch: 2026-12-02\n---\n## Journal\n- 2026-12-01 Premier fait.\n- 2026-12-02 Correction.\n")
t2 = logic.topics(mem); ok2 = any(t["title"] == "Apres" for t in t2)
open(os.path.join(tmp, "sujet-b.md"), "w").write("---\ntitle: B\ntopic: sujet-b\ncreated: 2026-12-02\nlast_touch: 2026-12-02\n---\n## Journal\n- 2026-12-02 Ajout.\n")
t3 = logic.topics(mem); ok3 = len(t3) == 2
os.remove(os.path.join(tmp, "sujet-b.md"))
t4 = logic.topics(mem); ok4 = len(t4) == 1
print("cache — justesse : modification", ok1 and ok2, "· ajout", ok3, "· suppression", ok4)
mem.TOPICS = old; shutil.rmtree(tmp)
print("OK" if all([ok1, ok2, ok3, ok4]) else "ECHEC")
