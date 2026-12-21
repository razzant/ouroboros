"""The pure engine-pin rule and its sentences, shared by Apply disclosure, the Restart Claudexor preview, every restart
teardown, Restore's dialog, ``vcs_rollback``, Accounts and the mind's runtime facts.

One rule for every restart door, the owner's Restart included (owner 3A, 2026-11-06): a forward
pin replaces the serving engine, a lower pin keeps the newer live one, an unknown comparison
preserves the handoff. Restart restarts Ouroboros, never the shared engine by itself; the
engine's own restart is the Accounts action (``claudexor_restart``).

Keeping the newer engine does not make its forward-only data readable by the lower pin on a later cold start
(docs/PERSISTENCE.md). Going back to such a pin stays the owner's choice, said loudly and concretely and never
refused (owner, 07.12.2026, item 28 option A): ``engine_pin_lines`` says it before the move (a live handshake, or the
record of what served when the engine is silent) and in the restart's log, leaving what starts after a stop to the
target's own code; ``standing_lines`` says where the engine stands after the move, from that record
(``claudexor_served_runtime.engine_standing``); ``unchecked_lines`` says when the effect could not be checked. Two
readers of live facts sit beside them: ``main_on_owned_engine`` (whether new work in the Main chat runs on this
computer's engine) and ``_explicit_binary`` (``OUROBOROS_CLAUDEXOR_BIN`` names the binary a cold start runs instead
of the pin). Only where no mind can speak, Main positively running on this engine whose own start was refused on newer
data, does the host write one Main row (``engine_floor_notice``, DESIGN "Chat authorship and System rows").
"""

import logging
from datetime import datetime, timezone

from ouroboros.claudexor_runtime import release_below

log = logging.getLogger(__name__)
# What stops a kept engine (docs/PERSISTENCE.md "Once it stops"); Ouroboros's own crash leaves the engine serving.
_STOPS = ("Quit, Restart Claudexor, Panic, or an engine exit such as a computer or container restart; "
          "an Ouroboros crash does not stop it")


def engine_pin_transition(pin, serving: tuple[str, str] | None) -> dict:
    """Unknown comparisons preserve the handoff; a lower pin keeps a newer live engine.

    Keeping it does not make its forward-only data readable on a later cold start.
    """
    target = {"version": pin.version, "build_sha": pin.build_sha} if pin is not None else None
    result = {"target": target, "serving": {"version": serving[0], "build_sha": serving[1]} if serving else None,
              "action": "unknown", "direction": "unknown", "data_direction": "forward_only"}
    if pin is None or serving is None:
        return result
    if serving == (pin.version, pin.build_sha):
        return {**result, "action": "keep", "direction": "unchanged"}
    if release_below(pin.version, serving[0]):
        return {**result, "action": "keep", "direction": "backward"}
    direction = ("forward" if release_below(serving[0], pin.version)
                 else "same_release" if pin.version == serving[0] else "unordered")
    return {**result, "action": "replace", "direction": direction}


def _main_clause(main: bool | None) -> list:
    """Main's voice with this engine: said both ways when known, unsaid when unknown."""
    if main is None:
        return []
    return ["Main runs on this engine, so Main does not answer while it cannot start." if main
            else "Main runs on another route and keeps answering."]


def _explicit_binary() -> bool:
    """Whether ``OUROBOROS_CLAUDEXOR_BIN`` names the engine binary (the runtime's ``override`` source): a cold start
    runs that binary instead of the pin."""
    from ouroboros.claudexor_runtime import _explicit_binary as named

    return bool(named()[0])


def _override_sentence(served: str) -> str:
    """What a cold start runs while ``OUROBOROS_CLAUDEXOR_BIN`` names the engine binary instead of the pin."""
    return (f"A cold start here runs the binary OUROBOROS_CLAUDEXOR_BIN names instead, which starts only if it is "
            f"{served} or newer.")


def _minute(stamp: str) -> str:
    """The record's instant as a person reads it (DESIGN: an instant shown is humanized), to the minute in UTC:
    ``2026-12-09 00:00 UTC``; a value that is no ISO instant with its zone is said as stored. The record keeps its
    own value."""
    try:
        moment = datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return str(stamp)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if moment.utcoffset() is not None else stamp


def engine_pin_lines(transition: dict, *, current_pin=None, main: bool | None = None,
                     subject: str = "The selected version", served_at: str = "") -> list:
    """What moving to ``transition``'s target pin does to this computer's engine, in owner words; never a refusal.

    A lower pin beside the serving newer engine: both versions, that the newer one keeps serving, what stops it,
    what the lower pin cannot do then, and the way out. What starts after a stop is the target's own code (one that
    keeps the newer build's copy starts it, an older one cannot start its engine): said as such, the target never
    inspected. ``served_at``: the newer side is the record of what served this data (``claudexor_served_runtime``),
    recorded then and said as having served it, never as serving now. An engine that did not answer and no record:
    only what the pins show against ``current_pin`` (this process's), never a version that was not read and never
    "stopped" from a failed probe. ``main`` is whether the Main chat runs on this engine (``None``: unknown, unsaid);
    ``subject`` names the pinned side (the selected version before a move, the next generation in a restart's log).
    While ``OUROBOROS_CLAUDEXOR_BIN`` names the binary, "nothing runs until an update" is said of the pin only and
    that binary gets its own conditional sentence. Nothing for an unchanged, forward, unordered or unknown pin."""
    target = (transition.get("target") or {}).get("version")
    serving = (transition.get("serving") or {}).get("version")
    explicit = _explicit_binary()
    if transition.get("action") == "keep" and transition.get("direction") == "backward":
        first = (f"Claudexor {serving} served this computer's engine data (recorded {_minute(served_at)}). {subject} "
                 f"pins the older {target}." if served_at else
                 f"Claudexor {serving} is serving now. {subject} pins the older {target}, so {serving} keeps serving.")
        stops = f"Once it stops ({_STOPS}), {target} cannot start with the data {serving} used"
        until = f"until an update to a version that pins {serving} or newer"
        cold = (f"{stops}: on the pin alone, nothing runs on this engine {until}. {_override_sentence(serving)}"
                if explicit else f"{stops}; what starts then is up to {subject[:1].lower()}{subject[1:]}'s own code: "
                f"one that keeps a copy of {serving} starts that copy again, off its pin; an older one runs nothing on "
                f"this engine {until}.")
        return [first, cold, *_main_clause(main)]
    current = str(getattr(current_pin, "version", "") or "")
    if serving is None and target and current and release_below(target, current):
        return [f"Current code pins {current}. {subject} pins {target}. The engine's data minimum could not be "
                f"checked. If {current} has opened this data, {target} cannot start with it." + (
                    " OUROBOROS_CLAUDEXOR_BIN overrides the pin here: a cold start runs the binary it names."
                    if explicit else ""), *_main_clause(main)]
    return []


def standing_lines(standing: dict) -> list:
    """Where this computer's engine stands after this version's pin went back below the release recorded as having
    served its data (``claudexor_served_runtime.engine_standing``), in the words above, never "is serving" from the
    record alone: with the kept copy here, a stopped engine starts it again, untested; without it, or across a protocol
    major, nothing runs until an update, and Main's dependence is said; an explicit binary gets its own sentence.
    Nothing at or above the record, without one or without a pin."""
    record, pin = standing.get("record"), standing.get("pin")
    if not record or not pin or standing.get("relation") not in ("below", "major_differs"):
        return []
    served = record["version"]
    first = (f"Claudexor {served} served this computer's engine data (recorded {_minute(record['recorded_at'])}). "
             f"This version pins the older {pin}")
    until = f"until an update to a version that pins {served} or newer"
    if standing.get("next_start") == "override":
        return [f"{first}. {_override_sentence(served)}"]
    if standing.get("next_start") == "preserved":
        return [f"{first}; a stopped engine starts again on the kept copy of {served}, a pairing not tested in CI. An "
                f"update to a version that pins {served} or newer returns to the tested one."]
    lost = (f" and cannot talk to {served}, which uses another protocol. Once the engine stops, {pin} cannot start "
            f"with the data {served} used" if standing.get("relation") == "major_differs" else
            f". Once the engine stops, {pin} cannot start with the data {served} used and no copy of {served} is on "
            "this computer")
    return [f"{first}{lost}: nothing runs on this engine {until}.", *_main_clause(main_on_owned_engine())]


def unchecked_lines(reason: str, *, main: bool | None = None) -> list:
    """The engine effect could not be checked (``reason``: what was not read), said rather than hidden, with what
    forward-only engine data means for an older pin; never a refusal: the move stays possible."""
    return [f"The engine effect of this change could not be checked: {reason}. Engine data cannot be downgraded: if "
            "the selected version pins an older Claudexor than the one that used this data, its engine cannot start "
            "here.", *_main_clause(main)]


def main_on_owned_engine() -> bool | None:
    """Whether new Main chat work is configured to start on this computer's Claudexor engine.

    Read the ordinary carrier exactly as admission does from one strict settings snapshot: the chat's own model
    or Main's followed route. A saved policy under Rules can decide another lead or withhold dispatch, so it gives
    no definite dependence here. Unreadable settings stay unknown; only absent settings use launch defaults."""
    from ouroboros import config
    from ouroboros.composer_cognition import main_chat_choice, ordinary_model_choice
    from ouroboros.provider_models import parse_model_route
    from ouroboros.route_choice import following_route
    from ouroboros.routing_policy import saved_profile

    try:
        settings = config.load_settings(strict=True)
        choice = main_chat_choice(settings)["model_choice"]
        if choice["kind"] == "rules" and saved_profile(settings)["policy"] is not None:
            return None
        choice = ordinary_model_choice(choice)
        model, local = ((choice["model"], bool(choice["use_local"])) if choice.get("kind") == "model"
                        else following_route("main", read=settings.get))
        route = parse_model_route(model, use_local=local)
    except Exception:
        log.debug("The Main chat's route is unreadable; its dependence on this engine stays unsaid", exc_info=True)
        return None
    return route.kind == "claudexor" and route.valid and not route.connection


def engine_floor_notice(record: dict, *, wanted: bool = True):
    """Main's one row where no mind can speak, prepared outside the manager's lock and returned as ``say``, which the
    caller runs under the lock that replaces the start latch, only while this exact classified record still holds it:
    an attach that released the latch meanwhile, or an attach's own settle (``wanted`` false), leaves nothing said. It
    is said when this manager's own managed or kept-build start (``record``, the classified start failure, its
    ``source``) exited without a control descriptor on data a newer engine used (``engine_floor``: the class decides
    only whether this is said, never a spawn, stop or retry), and the Main chat positively runs on this engine. One
    typed notice in owner words (``host_notice``: phrase, step, details) through the owed outbox, on the worker's own
    bus in a worker process; its id is the facts' own (the attempted release and build, the recorded release), so the
    outbox registry under ``state/`` is the only delivery state: a repeat of the same pairing adds none, a registration
    that failed is retried by the next failure, and a new profile after Reset is told once. ``say`` answers the outbox's
    word, "" when nothing is said; neither raises."""
    event = queue = enqueue = None
    try:
        if (wanted and record.get("source") in ("managed", "preserved")
                and record.get("classification") == "engine_floor" and main_on_owned_engine() is True):
            from ouroboros.claudexor_served_runtime import read_served
            from ouroboros.claudexor_startup_failure import start_failure_detail
            from ouroboros.config import DATA_DIR
            from ouroboros.deployment_policy import body_replacement_refusal
            from ouroboros.host_notice import phrase
            from supervisor import worker_chat_lane
            from supervisor.schedule_notes import owner_chat_id
            from supervisor.terminal_delivery import enqueue_terminal_delivery_outcome as enqueue

            served = read_served()
            text, said = phrase("engine_floor_notice", "Main cannot answer: Claudexor {version}, the engine this version "
                                "of Ouroboros starts, cannot open data a newer Claudexor already used.",
                                step="deploy_newer_ouroboros" if body_replacement_refusal() else "update_ouroboros",
                                details=start_failure_detail(record), version=record["pin_version"])
            delivery_id = (f"engine_floor:{record['pin_version']}:{str(record['pin_build'])[:12]}:"
                           f"{served['version'] if served else 'none'}")
            event = (DATA_DIR, {"type": "send_message", "chat_id": owner_chat_id(DATA_DIR), "task_id": "", "text": text,
                                "role": "system", "system_type": "engine_floor_notice", "progress_meta": said,
                                "delivery_id": delivery_id})
            queue = worker_chat_lane._WORKER_BUS  # None outside a worker: the server's own bus
    except Exception:
        log.warning("The engine floor notice was not prepared", exc_info=True)
        event = None

    def say() -> str:
        if event is None:
            return ""
        try:
            return enqueue(*event, event_queue=queue)
        except Exception:
            log.warning("The engine floor notice was not queued", exc_info=True)
            return ""

    return say
