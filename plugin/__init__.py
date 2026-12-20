"""ANIMA memory plugin for Hermes.

Wires Hermes' turn lifecycle to the living memory `mem` (~/.hermes-memory/mem.py):

- hook ``pre_llm_call``: on the first turn of a session (``is_first_turn=True``),
  injects the ``mem wake`` packet (L0 identity + hot/open topics + échéance
  alerts). One-shot: resumed sessions and later turns get nothing.
- tool ``anima_mem``: structured access to the mem commands (wake, brief,
  verifier, source, absence, echeance, find, resume, touch, next, decide, hot, tiers).
  The logic and the store stay in mem.py — this plugin only routes Hermes to them.

Every failure is fail-open: a missing mem.py or a broken topic never blocks a turn.
"""
from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_TOOLSET = "anima"
_MEM_MODS: dict[str, object] = {}

ANIMA_MEM_SCHEMA = {
    "name": "anima_mem",
    "description": (
        "Mémoire vivante ANIMA (mem). Actions : wake (paquet de réveil), brief, "
        "verifier (boucle retour : le magasin cherche quand le paquet ne sait pas), "
        "source (suivre une référence [s:…] jusqu'au message d'origine), "
        "absence (noter un « vérifié, aucune trace » daté), echeance (date AAAA-MM-JJ, "
        "« - » retire ; alerte au wake une fois dépassée), find, resume, touch, next, "
        "decide, hot, tiers. Règle : paquet muet → verifier ; aucune ligne ne répond → absence."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["wake", "brief", "verifier", "source", "absence", "echeance", "find",
                         "resume", "touch", "next", "decide", "hot", "tiers"],
            },
            "sujet": {"type": "string", "description": "Sujet (slug ou mots) pour resume/touch/next/decide/absence/echeance/verifier."},
            "question": {"type": "string", "description": "Question pour verifier / absence / find."},
            "text": {"type": "string", "description": "Texte de la note (touch), du prochain pas (next) ou de la décision (decide)."},
            "date": {"type": "string", "description": "Échéance AAAA-MM-JJ (ou « - » pour retirer)."},
            "ref": {"type": "string", "description": "Référence source pour source/touch : « s:<session>/m:<id> », « s:<session> » ou un sujet."},
            "budget": {"type": "integer", "description": "Budget pour brief/wake (optionnel)."},
        },
        "required": ["action"],
    },
}


def _resolve_mem_path(ctx) -> Path:
    cfg = ""
    try:
        cfg = str(ctx.get_config("mem_script", default="") or "")
    except Exception:
        cfg = ""
    return Path(cfg).expanduser() if cfg else Path.home() / ".hermes-memory" / "mem.py"


_STATE_FILE = Path.home() / ".hermes-memory" / "inject_state.json"
_INJECT_LOG = Path.home() / ".hermes-memory" / "inject.log"


def _state_load() -> dict:
    """Etat d'injection par session (turn, pending_rewake, last_ts). Fail-open."""
    try:
        if _STATE_FILE.exists():
            d = json.loads(_STATE_FILE.read_text())
            return d if isinstance(d, dict) else {}
    except Exception:
        pass
    return {}


def _state_save(st: dict) -> None:
    try:
        import os as _os
        if len(st) > 60:  # garde les 60 sessions les plus recentes
            st = dict(sorted(st.items(), key=lambda kv: kv[1].get("last_ts", 0), reverse=True)[:60])
        tmp = str(_STATE_FILE) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f, ensure_ascii=False)
        _os.replace(tmp, _STATE_FILE)
    except Exception:
        pass


def _inject_log(sid: str, kind: str, chars: int) -> None:
    try:
        import time as _time
        with open(_INJECT_LOG, "a") as f:
            f.write(f"{_time.strftime('%Y-%m-%d %H:%M:%S')}\t{sid}\t{kind}\t{chars}\n")
    except Exception:
        pass


_LOGIC = None


def _logic():
    global _LOGIC
    if _LOGIC is None:
        p = Path(__file__).with_name("memory_logic.py")
        spec = importlib.util.spec_from_file_location("anima_memory_logic", str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        _LOGIC = mod
    return _LOGIC


def _load_mem(ctx):
    """Import mem.py once (it is a standalone stdlib script)."""
    p = _resolve_mem_path(ctx)
    key = str(p)
    if key in _MEM_MODS:
        return _MEM_MODS[key]
    if not p.exists():
        raise FileNotFoundError(f"mem.py introuvable : {p}")
    spec = importlib.util.spec_from_file_location("hermes_anima_mem", str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"mem.py illisible : {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MEM_MODS[key] = mod
    return mod


def _call(mem, action: str, args: dict) -> str:
    if action == "wake":
        return mem.cmd_wake(budget=float(args.get("budget") or 500))
    if action == "brief":
        return mem.cmd_brief(budget=int(args.get("budget") or 1400))
    if action == "verifier":
        return mem.cmd_verifier(args.get("question", ""), sujet=args.get("sujet", ""))
    if action == "source":
        return mem.cmd_source(args.get("ref") or args.get("sujet") or args.get("question") or "",
                              needle=args.get("text", ""))
    if action == "absence":
        return mem.cmd_absence(args.get("sujet", ""), args.get("question", ""))
    if action == "echeance":
        return mem.cmd_echeance(args.get("sujet", ""), args.get("date", ""))
    if action == "find":
        return mem.cmd_find(args.get("question") or args.get("text") or "")
    if action == "resume":
        return mem.cmd_resume(args.get("sujet", ""))
    if action == "touch":
        return mem.cmd_touch(args.get("sujet", ""), args.get("text", ""))
    if action == "next":
        return mem.cmd_next(args.get("sujet", ""), args.get("text", ""))
    if action == "decide":
        return mem.cmd_decide(args.get("sujet", ""), args.get("text", ""))
    if action == "hot":
        return mem.cmd_hot()
    if action == "tiers":
        return mem.cmd_tiers()
    raise ValueError(f"action inconnue : {action}")


def register(ctx):
    def inject_first_turn() -> bool:
        try:
            return bool(ctx.get_config("inject_on_first_turn", default=True))
        except Exception:
            return True

    def wake_budget() -> float:
        try:
            return float(ctx.get_config("wake_budget_tokens", default=450) or 450)
        except Exception:
            return 450.0

    def cfg_bool(name, default=True):
        try:
            return bool(ctx.get_config(name, default=default))
        except Exception:
            return default

    def cfg_float(name, default):
        try:
            v = ctx.get_config(name, default=default)
            return float(default if v is None else v)
        except Exception:
            return float(default)

    def _skip(kw: dict) -> bool:
        if kw.get("parent_session_id"):
            return True
        return str(kw.get("platform") or "") in ("cron", "subagent", "webhook")

    def pre_llm_call(**kwargs):
        """1er tour : paquet de réveil ; tours suivants : mini-paquet du sujet touché (fail-open)."""
        if _skip(kwargs):
            return None
        try:
            mem = _load_mem(ctx)
        except Exception as e:
            logger.debug("anima-memory: mem indisponible : %s", e)
            return None
        sid = str(kwargs.get("session_id") or "")
        st = _state_load()
        s = st.get(sid) if isinstance(st.get(sid), dict) else {}
        s["turn"] = int(s.get("turn", 0)) + 1
        s["last_ts"] = __import__("time").time()
        st[sid] = s
        _state_save(st)
        if kwargs.get("is_first_turn"):
            if not cfg_bool("inject_on_first_turn", True):
                return None
            try:
                packet = (mem.cmd_wake(budget=wake_budget()) or "").strip()
            except Exception as e:
                logger.debug("anima-memory: wake indisponible : %s", e)
                return None
            if not packet:
                return None
            s["pending_rewake"] = False
            # Agenda du jour : échéances proches (<= horizon) et dépassées, annoncées une fois.
            agenda = ""
            try:
                logic0 = _logic()
                dues0 = logic0.echeances_dues(mem, announced=[], horizon_days=int(cfg_float("deadline_horizon_days", 7)))
                if dues0:
                    s["echeances_announced"] = [d_["slug"] for d_ in dues0]
                    proches = [d_ for d_ in dues0 if (d_.get("days") is not None and d_["days"] >= 0)]
                    if proches:
                        agenda = ("\n⏳ Échéances proches : " + " ; ".join(
                            f"{d_.get('title') or d_['slug']} ({d_['slug']}) — {d_['echeance']} (dans {d_['days']} j)"
                            for d_ in proches[:5]))
            except Exception:
                pass
            _state_save(st)
            _inject_log(sid, "wake", len(packet))
            import datetime as _dt
            return {
                "context": f"Aujourd'hui : {_dt.date.today().isoformat()} (les [J-N] comptent en jours avant aujourd'hui).\n"
                           "MÉMOIRE VIVANTE (paquet de réveil, injecté par anima-memory) — "
                           "lis-le avant de répondre ; si le paquet est muet sur la question : "
                           "anima_mem action=verifier. Règle de réponse : abstiens-toi seulement si "
                           "le paquet ne contient rien de pertinent ; s'il donne des dates et des "
                           "faits, calcule, compare et déduis (durées, ordre, valeur la plus récente ; "
                           "en cas de conflit, le fait le plus récent l'emporte).\n" + packet + agenda
            }
        # (1) Une compaction vient de résumer le fil : le détail injecté peut avoir été effacé.
        #     On re-injecte le paquet de réveil au tour suivant (post_compaction -> pending_rewake).
        if s.get("pending_rewake") and cfg_bool("reinject_after_compaction", True):
            s["pending_rewake"] = False
            _state_save(st)
            try:
                packet = (mem.cmd_wake(budget=wake_budget()) or "").strip()
            except Exception as e:
                logger.debug("anima-memory: re-wake indisponible : %s", e)
                packet = ""
            if packet:
                _inject_log(sid, "rewake_compaction", len(packet))
                import datetime as _dt
                return {
                    "context": f"Aujourd'hui : {_dt.date.today().isoformat()} (les [J-N] comptent en jours avant aujourd'hui).\n"
                               "MÉMOIRE VIVANTE (rappel après compaction — le résumé de session a pu "
                               "effacer le détail ; relis ce paquet avant de répondre) — "
                               "si le paquet est muet sur la question : anima_mem action=verifier.\n" + packet
                }
        # (2) Réancrage périodique : une ligne de ~40 tokens tous les N tours (ceinture de sécurité).
        try:
            k = int(cfg_float("reanchor_every_turns", 0))
            if k > 0 and s["turn"] % k == 0:
                logic = _logic()
                micro = logic.micro_rappel(mem)
                if micro:
                    _inject_log(sid, "micro_rappel", len(micro))
                    return {"context": micro + "\nRègle : abstiens-toi seulement si rien de pertinent ici ; "
                                               "sinon calcule/déduis à partir des dates (le fait le plus récent l'emporte)."}
        except Exception as e:
            logger.debug("anima-memory: micro-rappel indisponible : %s", e)
        # Tours suivants : le message est-il sur un sujet connu ?
        msg = kwargs.get("user_message") or ""
        if not isinstance(msg, str) or len(msg.strip()) < 8:
            return None
        try:
            logic = _logic()
            hits = []
            if cfg_bool("inject_topic_on_mention", True):
                hits = logic.match_topics_gated(mem, msg, max_n=1)
            hit_slug = hits[0][1]["slug"] if hits and hits[0][0] >= cfg_float("topic_threshold", 2.0) else ""
            t_hit = hits[0][1] if hit_slug else None
            via_ancre = False
            if not hit_slug and cfg_bool("inject_on_anchor", True):
                # Complexe constellé (Jung) : une ancre du sujet suffit à l'activer, même sans
                # aucun mot commun avec la question (ex. « Chronolex », « prud'homale »).
                try:
                    cons_l = logic.constellation(mem, msg)
                    if cons_l:
                        t_hit = cons_l[0][0]
                        hit_slug = t_hit["slug"]
                        via_ancre = True
                except Exception:
                    pass
            # (3) Échéance en direct : une date-limite tombe pendant la session -> poussée au tour
            #     suivant. Si le sujet de l'échéance est celui du message, le mini-paquet la porte
            #     déjà (« Alerte : échéance … DÉPASSÉE ») : pas de doublon.
            if cfg_bool("push_due_deadlines", True):
                ann = list(s.get("echeances_announced") or [])
                dues = [d_ for d_ in logic.echeances_dues(mem, announced=ann, horizon_days=int(cfg_float("deadline_horizon_days", 7)))
                        if d_["slug"] != hit_slug]
                if dues:
                    s["echeances_announced"] = ann + [d_["slug"] for d_ in dues]
                    _state_save(st)
                    import datetime as _dt
                    line = "⏰ Échéance (le temps parle) : " + " ; ".join(
                        f"{d_.get('title') or d_['slug']} ({d_['slug']}) — {d_['echeance']}"
                        + (f" (dans {d_['days']} j)" if d_.get("days") is not None and d_["days"] >= 0
                           else (f" (DÉPASSÉE depuis {-d_['days']} j)" if d_.get("days") is not None else ""))
                        + (f" — {d_['nxt']}" if d_.get("nxt") else "")
                        for d_ in dues[:3])
                    _inject_log(sid, "echeance_due", len(line))
                    return {"context": f"Aujourd'hui : {_dt.date.today().isoformat()}. " + line +
                                       "\nRègle : abstiens-toi seulement si rien de pertinent ici ; sinon calcule/déduis "
                                       "à partir des dates (le fait le plus récent l'emporte)."}
            # (2bis) Mini-paquet du sujet touché.
            if hit_slug and logic.get_last_topic(sid) != hit_slug:
                t = t_hit
                mini = logic.topic_mini_packet(mem, t, budget_tokens=int(cfg_float("topic_budget_tokens", 260)),
                                               query=msg, reserve_chars=240 if via_ancre else 0)
                if via_ancre:
                    try:  # complexe constellé (Jung) : l'indice (ancre) active la ligne cœur du sujet
                        cons = logic.constellation(mem, msg)
                        if cons and cons[0][0].get("slug") == t["slug"]:
                            coeur = logic._coupe_phrase(cons[0][1], 200)
                            if coeur not in mini:
                                mini += f"\nComplexe constellé (indice « {cons[0][3]} », charge {cons[0][2]}) : {coeur}"
                    except Exception:
                        pass
                logic.set_last_topic(sid, t["slug"])
                touched = dict(s.get("touched") or {})
                touched[t["slug"]] = s["turn"]
                s["touched"] = touched
                s["last_topic_turn"] = s["turn"]
                _state_save(st)
                import datetime as _dt
                return {"context": f"MÉMOIRE (sujet touché, anima-memory) — aujourd'hui {_dt.date.today().isoformat()} :\n" + mini +
                          "\nRègle : abstiens-toi seulement si rien de pertinent ici ; sinon calcule/déduis à partir des dates (le fait le plus récent l'emporte)."}
            # (4) Fil de veille : après une longue dérive sans sujet, rappeler les sujets déjà touchés.
            gap = int(cfg_float("fil_de_veille_gap", 0))
            touched = s.get("touched") or {}
            if gap > 0 and touched:
                last_t = max(int(v) for v in touched.values())
                last_v = int(s.get("last_veille_turn", 0))
                if s["turn"] - last_t >= gap and s["turn"] - last_v >= gap:
                    s["last_veille_turn"] = s["turn"]
                    _state_save(st)
                    items = list(touched.items())[-4:]
                    parts = [f"{sl} (il y a {s['turn'] - int(tn)} tours)" for sl, tn in items]
                    line = "Fil de veille — sujets touchés cette session : " + ", ".join(parts)
                    _inject_log(sid, "fil_de_veille", len(line))
                    return {"context": line + "\nSi tu en as besoin : anima_mem action=brief <slug>."}
            return None
        except Exception as e:
            logger.debug("anima-memory: mention indisponible : %s", e)
            return None

    def post_compaction(**kwargs):
        """Une compaction vient d'être validée : marque la session pour re-injection au prochain tour."""
        try:
            if _skip(kwargs):
                return None
            if str(kwargs.get("kind") or "") == "prune_tool_results":
                return None
            sid = str(kwargs.get("session_id") or "")
            if not sid:
                return None
            st = _state_load()
            s = st.get(sid) if isinstance(st.get(sid), dict) else {}
            s["pending_rewake"] = True
            s["compactions"] = int(s.get("compactions", 0)) + 1
            s["last_ts"] = __import__("time").time()
            st[sid] = s
            _state_save(st)
            _inject_log(sid, f"post_compaction:{kwargs.get('kind', '?')}", int(kwargs.get("after_tokens") or 0))
        except Exception as e:
            logger.debug("anima-memory: post_compaction indisponible : %s", e)
        return None

    def post_llm_call(**kwargs):
        """Fin de tour : capture les décisions explicites ('Décision : …') dans le sujet touché."""
        if _skip(kwargs) or not cfg_bool("auto_capture_decisions", True):
            return None
        resp = kwargs.get("assistant_response") or ""
        if not isinstance(resp, str):
            resp = str(resp)
        try:
            logic = _logic()
            lines = logic.decision_lines(resp)
            if not lines:
                return None
            mem = _load_mem(ctx)
            sid = kwargs.get("session_id") or ""
            slug = logic.get_last_topic(sid)
            if not slug:
                msg = kwargs.get("user_message") or ""
                hits = logic.match_topics_gated(mem, msg if isinstance(msg, str) else "", max_n=1) if msg else []
                if hits and hits[0][0] >= cfg_float("topic_threshold", 2.0):
                    slug = hits[0][1]["slug"]
            if not slug:
                return None
            t = mem.find_topic(slug)
            full = ((t or {}).get("full") or "").lower() if t else ""
            for ln in lines:
                if ln.lower()[:60] in full:
                    continue
                mem.cmd_decide(slug, "Décision : " + ln + (f" [s:{sid}]" if sid else ""))
                try:
                    with open(Path.home() / ".hermes-memory" / "autocapture.log", "a") as f:
                        f.write(f"{kwargs.get('turn_id', '')}\t{slug}\t{ln}\n")
                except Exception:
                    pass
        except Exception as e:
            logger.debug("anima-memory: capture indisponible : %s", e)
        # Boucle d'utilité : un sujet injecté ce tour que la réponse s'approprie -> le rappel compte.
        try:
            if cfg_bool("auto_recall_use", True):
                logic = _logic()
                sid = kwargs.get("session_id") or ""
                slug = logic.get_last_topic(sid)
                if slug:
                    mem = _load_mem(ctx)
                    t = mem.find_topic(slug)
                    if t and logic.response_uses_topic(resp, t):
                        mem.record_recall(slug)
        except Exception as e:
            logger.debug("anima-memory: utilité indisponible : %s", e)
        return None

    def anima_mem(args, **kw):
        action = str((args or {}).get("action") or "").strip().lower()
        try:
            mem = _load_mem(ctx)
            out = _call(mem, action, args or {})
            return json.dumps({"ok": True, "action": action, "output": out}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"ok": False, "action": action,
                               "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)

    ctx.register_hook("pre_llm_call", pre_llm_call)
    ctx.register_hook("post_llm_call", post_llm_call)
    ctx.register_hook("post_compaction", post_compaction)
    ctx.register_tool(
        name="anima_mem", toolset=_TOOLSET, schema=ANIMA_MEM_SCHEMA,
        handler=anima_mem,
        description="Mémoire vivante ANIMA (mem) — wake, verifier, absence, echeance…",
        emoji="🧠",
    )
