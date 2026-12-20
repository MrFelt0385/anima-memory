"""ANIMA memory plugin for Hermes.

Wires Hermes' turn lifecycle to the living memory `mem` (~/.hermes-memory/mem.py):

- hook ``pre_llm_call``: on the first turn of a session (``is_first_turn=True``),
  injects the ``mem wake`` packet (L0 identity + hot/open topics + échéance
  alerts). One-shot: resumed sessions and later turns get nothing.
- tool ``anima_mem``: structured access to the mem commands (wake, brief,
  verifier, absence, echeance, find, resume, touch, next, decide, hot, tiers).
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
            import datetime as _dt
            return {
                "context": f"Aujourd'hui : {_dt.date.today().isoformat()} (les [J-N] comptent en jours avant aujourd'hui).\n"
                           "MÉMOIRE VIVANTE (paquet de réveil, injecté par anima-memory) — "
                           "lis-le avant de répondre ; si le paquet est muet sur la question : "
                           "anima_mem action=verifier. Règle de réponse : abstiens-toi seulement si "
                           "le paquet ne contient rien de pertinent ; s'il donne des dates et des "
                           "faits, calcule, compare et déduis (durées, ordre, valeur la plus récente ; "
                           "en cas de conflit, le fait le plus récent l'emporte).\n" + packet
            }
        # Tours suivants : mini-paquet seulement si le message touche un sujet connu.
        if not cfg_bool("inject_topic_on_mention", True):
            return None
        msg = kwargs.get("user_message") or ""
        if not isinstance(msg, str) or len(msg.strip()) < 8:
            return None
        try:
            logic = _logic()
            hits = logic.match_topics_gated(mem, msg, max_n=1)
            if not hits or hits[0][0] < cfg_float("topic_threshold", 2.0):
                return None
            t = hits[0][1]
            sid = kwargs.get("session_id") or ""
            if logic.get_last_topic(sid) == t["slug"]:
                return None  # pas deux tours de suite sur le même sujet (épreuve I3)
            mini = logic.topic_mini_packet(mem, t, budget_tokens=int(cfg_float("topic_budget_tokens", 160)), query=msg)
            try:  # complexe constellé (Jung) : l'indice (ancre) active la ligne cœur du sujet
                cons = logic.constellation(mem, msg)
                if cons and cons[0][0].get("slug") == t["slug"] and cons[0][1] not in mini:
                    mini += f"\nComplexe constellé (indice « {cons[0][3]} », charge {cons[0][2]}) : {cons[0][1][:220]}"
            except Exception:
                pass
            logic.set_last_topic(sid, t["slug"])
            import datetime as _dt
            return {"context": f"MÉMOIRE (sujet touché, anima-memory) — aujourd'hui {_dt.date.today().isoformat()} :\n" + mini +
                      "\nRègle : abstiens-toi seulement si rien de pertinent ici ; sinon calcule/déduis à partir des dates (le fait le plus récent l'emporte)."}
        except Exception as e:
            logger.debug("anima-memory: mention indisponible : %s", e)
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
    ctx.register_tool(
        name="anima_mem", toolset=_TOOLSET, schema=ANIMA_MEM_SCHEMA,
        handler=anima_mem,
        description="Mémoire vivante ANIMA (mem) — wake, verifier, absence, echeance…",
        emoji="🧠",
    )
