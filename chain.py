#!/usr/bin/env python3
"""Chaine de hachage tamper-evident pour la memoire vivante ANIMA.
Chaque ecriture ajoute h = sha256(prev_h | kind | payload | ts). verify() detecte toute
reecriture silencieuse d'une entree passee. Stdlib seule."""
import hashlib, json, os, sys, time
from pathlib import Path

CH = Path(os.path.expanduser("~/.hermes-memory/chain.jsonl"))

def _h(prev, kind, payload, ts):
    return hashlib.sha256(f"{prev}|{kind}|{payload}|{ts}".encode("utf-8")).hexdigest()

def last_hash():
    if not CH.exists(): return "GENESIS"
    lines = [l for l in CH.read_text(encoding="utf-8").splitlines() if l.strip()]
    return json.loads(lines[-1])["h"] if lines else "GENESIS"

def append(payload, kind="note"):
    ts = int(time.time()); prev = last_hash()
    rec = {"ts": ts, "kind": kind, "payload": payload, "prev": prev, "h": _h(prev, kind, payload, ts)}
    with CH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec

def verify():
    if not CH.exists(): return True, 0, ""
    prev = "GENESIS"; n = 0
    for i, l in enumerate(CH.read_text(encoding="utf-8").splitlines(), 1):
        if not l.strip(): continue
        r = json.loads(l); n += 1
        if r.get("prev") != prev or r.get("h") != _h(prev, r.get("kind", ""), r.get("payload", ""), r.get("ts")):
            return False, i, f"entree {i}"
        prev = r["h"]
    return True, n, ""

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "append":
        r = append(" ".join(sys.argv[2:]) or "note")
        print("APPEND", r["h"][:16])
    else:
        ok, n, why = verify()
        print("CHAINE OK (%d entrees)" % n if ok else "CHAINE ROMPUE a l'" + why)
