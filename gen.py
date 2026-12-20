#!/usr/bin/env python3
"""Generations de la memoire ANIMA : snapshot hache des sujets, verify, rollback verifie.
Inspire de la consolidation deux-temps (Gen 0 -> Gen 1) : chaque generation est un etat
hache et verifiable, et un rollback restaure un fichier a l'octet pres (sha256 verifie)."""
import hashlib, json, os, shutil, sys, time
from pathlib import Path

HOME = Path(os.path.expanduser("~/.hermes-memory"))
TOP = HOME / "topics"
GEN = HOME / "gen.json"
ARCH = HOME / "topics-archive"

def _sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def _topics():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mem", HOME / "mem.py")
    mem = importlib.util.module_from_spec(spec); spec.loader.exec_module(mem)
    return {t["slug"]: Path(t["path"]) for t in mem.load_all() if t.get("path")}

def _state():
    return json.loads(GEN.read_text()) if GEN.exists() else {"gen": 0, "history": []}

def snapshot(note=""):
    hashes = {slug: _sha(p) for slug, p in sorted(_topics().items())}
    st = _state(); g = st["gen"] + 1; st["gen"] = g
    st["history"].append({"gen": g, "ts": int(time.time()), "note": note, "hashes": hashes})
    GEN.write_text(json.dumps(st, ensure_ascii=False, indent=1))
    return st

def verify():
    st = _state(); last = st["history"][-1]["hashes"]
    cur = {slug: _sha(p) for slug, p in sorted(_topics().items())}
    changed = sorted(k for k in cur if last.get(k) != cur[k])
    missing = sorted(k for k in last if k not in cur)
    return st["gen"], changed, missing

def rollback(archive_name, target_name, expected_sha=None):
    """Restaure topics/<target_name> depuis topics-archive/<archive_name> et verifie le sha."""
    src = ARCH / archive_name
    if not src.exists(): raise SystemExit(f"archive introuvable: {src}")
    dst = _topics().get(target_name) or (TOP / target_name)
    shutil.copyfile(src, dst)
    got = _sha(dst)
    if expected_sha and got != expected_sha:
        raise SystemExit(f"ROLLBACK ECHEC: sha {got[:12]} != {expected_sha[:12]}")
    return got

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "snapshot":
        st = snapshot(" ".join(sys.argv[2:]))
        print("GEN", st["gen"], "— sujets:", len(st["history"][-1]["hashes"]))
    elif cmd == "rollback":
        print("RESTAURE", rollback(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)[:16])
    else:
        g, ch, mi = verify()
        print(f"GEN {g} — {len(ch)} modifies, {len(mi)} manquants" + (f" : {', '.join(ch[:5])}" if ch else ""))
