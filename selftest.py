#!/usr/bin/env python3
"""ANIMA memory self-test — portable, temp dir only, no network, stdlib only.

Checks the engine (mem.py: new, touch, wake, brief, verifier, absence, echeance)
and the Hermes plugin (pre_llm_call wake + topic mini-packet, post_llm_call
decision capture, anima_mem tool).  Run:  python3 selftest.py
"""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEM = HERE / "mem.py"
PLUGIN = HERE / "plugin" / "__init__.py"

RES = []


def check(name, ok, detail=""):
    RES.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    td = Path(tempfile.mkdtemp(prefix="anima-selftest-"))
    os.environ["HOME"] = str(td)
    os.environ["HERMES_MEM_TOPICS"] = str(td / "topics")
    (td / "topics").mkdir(parents=True)
    (td / ".hermes-memory").mkdir(parents=True)

    m = load(MEM, "anima_mem_selftest")
    check("engine imports", hasattr(m, "cmd_wake"))

    m.cmd_new("demo-projet", "Démo — suivi d'un projet", "demo")
    m.cmd_touch("demo-projet", "Déploiement reporté au 2026-01-15, décidé avec l'équipe.")
    m.cmd_touch("demo-projet", "Base de tests : 128 tests.")
    m.cmd_verifier("xyzzyquant blabla")  # absence
    m.cmd_echeance("demo-projet", "2020-01-01")

    w = m.cmd_wake()
    check("wake packet", "demo-projet" in w and "EN COURS" in w)
    check("échéance passée → alerte au wake", "ALERTE" in w.upper() and "2020-01-01" in w)
    b = m.cmd_brief()
    check("brief", "ALERTE" in b.upper() and "Commandes" in b)
    v = m.cmd_verifier("Quelle est la base de tests ?")
    check("verifier finds the store", "VÉRIFIÉ" in v and "128" in v)
    a = m.cmd_verifier("xyzzyquant blabla")
    raw = (td / "topics" / "demo-projet.md").read_text()
    check("absence recorded", "Absent de la mémoire" in a and "## Absences" in raw)
    m.cmd_absence("demo-projet", "xyzzyquant blabla")
    check("absence deduplicated", raw.count("xyzzyquant") == (td / "topics" / "demo-projet.md").read_text().count("xyzzyquant"))
    import sqlite3
    sdb = td / "state.db"
    cx = sqlite3.connect(sdb)
    cx.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL)")
    cx.execute("INSERT INTO messages VALUES(7,'sess-demo','assistant','Décision : le déploiement reste au 15 janvier. (phrase d''origine)',1797626000)")
    cx.commit(); cx.close()
    os.environ["HERMES_STATE_DB"] = str(sdb)
    m.cmd_touch("demo-projet", "Décision : le déploiement reste au 15 janvier.", ref="s:sess-demo")
    check("touch --ref → [s:…]", "[s:sess-demo]" in (td / "topics" / "demo-projet.md").read_text())
    out = m.cmd_source("demo-projet")
    check("source → message d'origine (state.db)", out.startswith("SOURCE") and "m:7" in out and "phrase d'origine" in out)

    pl = load(PLUGIN, "anima_plugin_selftest")

    class Ctx:
        def __init__(self):
            self.hooks, self.tools = {}, {}
            self.cfg = {"mem_script": str(MEM), "inject_on_first_turn": True, "wake_budget_tokens": 450,
                        "inject_topic_on_mention": True, "topic_budget_tokens": 160,
                        "topic_threshold": 2.0, "auto_capture_decisions": True}

        def get_config(self, k, default=None):
            return self.cfg.get(k, default)

        def register_hook(self, n, f):
            self.hooks[n] = f

        def register_tool(self, **kw):
            self.tools[kw["name"]] = kw

    c = Ctx()
    pl.register(c)
    pre = c.hooks["pre_llm_call"]
    post = c.hooks["post_llm_call"]
    r = pre(is_first_turn=True, user_message="bonjour", session_id="s1", platform="cli")
    check("plugin: wake at first turn", bool(r) and "paquet de réveil" in (r.get("context") or ""))
    r = pre(is_first_turn=False, user_message="Où en est le déploiement de demo-projet ?", session_id="s1", platform="cli")
    check("plugin: topic mini-packet on mention", bool(r) and "demo-projet" in (r.get("context") or ""))
    r = pre(is_first_turn=False, user_message="Où en est le déploiement de demo-projet ?", session_id="s1", platform="cli")
    check("plugin: no repeat on next turn", r is None)
    post(session_id="s1", platform="cli",
         assistant_response="Décision : le déploiement reste fixé au 2026-01-15.\n", turn_id="t1")
    raw = (td / "topics" / "demo-projet.md").read_text()
    check("plugin: decision captured", "Décision : le déploiement reste fixé" in raw)
    post(session_id="s1", platform="cli", assistant_response="Décision : le déploiement reste fixé au 2026-01-15.\n", turn_id="t2")
    check("plugin: decision deduplicated", raw.count("Décision : le déploiement reste fixé") == 1)
    out = json.loads(c.tools["anima_mem"]["handler"]({"action": "verifier", "question": "base de tests"}))
    check("plugin: anima_mem tool", out.get("ok") is True and "VÉRIFIÉ" in out.get("output", ""))

    ok = sum(RES)
    print(f"\nBILAN : {ok}/{len(RES)} PASS")
    return 0 if ok == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
