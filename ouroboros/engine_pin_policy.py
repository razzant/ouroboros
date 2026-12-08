"""The pure engine-pin rule and its sentence, shared by Apply disclosure, the Restart Claudexor preview, every restart
teardown, Restore's dialog, ``vcs_rollback``, Accounts and the mind's runtime facts.

One rule for every restart door, the owner's Restart included (owner 3A, 2026-11-06): a forward
pin replaces the serving engine, a lower pin keeps the newer live one, an unknown comparison
preserves the handoff. Restart restarts Ouroboros, never the shared engine by itself; the
engine's own restart is the Accounts action (``claudexor_restart``).

Keeping the newer engine does not make its forward-only data readable by the lower pin on a later cold start
(docs/PERSISTENCE.md). Going back to such a pin stays the owner's choice, said loudly and concretely and never
refused (owner, 07.12.2026, item 28 option A): ``engine_pin_lines`` says it before the move (a live handshake) and to
the mind after it (the durable record of what served, ``claudexor_served_engine``), ``floor_refusal_lines`` once the
lower pin's engine refused the data, ``refused_target_lines`` for a move made after such a refusal,
``unchecked_lines`` when the effect could not be checked. Two readers of live facts sit beside them:
``main_on_owned_engine`` (whether new work in the Main chat runs on this computer's engine) and ``_explicit_binary``
(``OUROBOROS_CLAUDEXOR_BIN`` names the binary a cold start runs instead of the pin). Only when the Main chat positively
runs on that engine does the host write a Main row (``say_floor_refusal``, DESIGN "Chat authorship and System rows":
no mind can speak); otherwise the mind's runtime facts and Accounts carry it.
"""

import logging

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


def engine_pin_lines(transition: dict, *, current_pin=None, main: bool | None = None,
                     subject: str = "The selected version", served_at: str = "") -> list:
    """What moving to ``transition``'s target pin does to this computer's engine, in owner words; never a refusal.

    A lower pin beside the serving newer engine: both versions, that the newer one keeps serving, what stops it,
    what the lower pin cannot do then, and the way out. ``served_at``: the newer side is the durable record's, recorded
    then (``claudexor_served_engine``), said as what served this data, never as serving now. An engine that did not
    answer: only what the pins show against ``current_pin`` (this process's), never a version that was not read and
    never "stopped" from a failed probe. ``main`` is whether the Main chat runs on this engine (``None``: unknown,
    unsaid); ``subject`` names the pinned side (the selected version before a move, this version after it). While
    ``OUROBOROS_CLAUDEXOR_BIN`` names the binary, "nothing runs until an update" is said of the pin only and that
    binary gets its own conditional sentence. Nothing for an unchanged, forward, unordered or unknown pin."""
    target = (transition.get("target") or {}).get("version")
    serving = (transition.get("serving") or {}).get("version")
    explicit = _explicit_binary()
    if transition.get("action") == "keep" and transition.get("direction") == "backward":
        first = (f"Claudexor {serving} served this computer's engine data (recorded {served_at}). {subject} pins the "
                 f"older {target}; a restart keeps {serving} serving while it runs." if served_at else
                 f"Claudexor {serving} is serving now. {subject} pins the older {target}, so {serving} keeps serving.")
        stops = f"Once it stops ({_STOPS}), {target} cannot start with the data {serving} used"
        until = f"until an update to a version that pins {serving} or newer"
        cold = (f"{stops}: on the pin alone, nothing runs on this engine {until}. A cold start here runs the binary "
                f"OUROBOROS_CLAUDEXOR_BIN names instead, which starts only if it is {serving} or newer."
                if explicit else f"{stops}, and nothing runs on this engine {until}.")
        return [first, cold, *_main_clause(main)]
    current = str(getattr(current_pin, "version", "") or "")
    if serving is None and target and current and release_below(target, current):
        return [f"Current code pins {current}. {subject} pins {target}. The engine's data minimum could not be "
                f"checked. If {current} has opened this data, {target} cannot start with it." + (
                    " OUROBOROS_CLAUDEXOR_BIN overrides the pin here: a cold start runs the binary it names."
                    if explicit else ""), *_main_clause(main)]
    return []


def unchecked_lines(reason: str, *, main: bool | None = None) -> list:
    """The engine effect could not be checked (``reason``: what was not read), said rather than hidden, with what
    forward-only engine data means for an older pin; never a refusal: the move stays possible."""
    return [f"The engine effect of this change could not be checked: {reason}. Engine data cannot be downgraded: if "
            "the selected version pins an older Claudexor than the one that used this data, its engine cannot start "
            "here.", *_main_clause(main)]


def refused_target_lines(refused: str, target: str | None, *, main: bool | None = None) -> list:
    """A move's effect once this computer's engine already refused ``refused`` on data a newer engine used (the
    standing floor refusal, ``claudexor_served_engine``): a target pin at or below it cannot open that data either;
    whether a newer or unread one can is not known here (the engine's floor is never read)."""
    said = f"Claudexor {refused} could not open this computer's engine data: a newer Claudexor already used it."
    if target and (target == refused or release_below(target, refused)):
        said += (f" The selected version pins {target}, which cannot open it either: nothing runs on this engine "
                 "until an update to a version that pins a newer Claudexor.")
    else:
        named = f"{target}, which the selected version pins," if target else "the selected version's Claudexor"
        said += f" Whether {named} can open it could not be checked."
    return [said, *_main_clause(main)]


def floor_refusal_lines(version: str, *, main: bool | None = None) -> list:
    """The trap sprung: the start of ``version`` (the pin the start-failure record names) was refused because a newer
    engine already used this data (``StartupFailureClass.ENGINE_FLOOR``: a diagnostic name, never a selector)."""
    return [f"Claudexor {version}, which this version pins, could not open its data: a newer Claudexor already used "
            "it. Nothing runs on this engine until an update to a version that pins a newer Claudexor.",
            *_main_clause(main)]


def main_on_owned_engine() -> bool | None:
    """Whether new work in the Main chat runs on this computer's own Claudexor engine, as admission binds it
    (``route_choice.capture_lead``): the chat's own model choice when it names one (the composer's), else Main's
    followed route, both from one strict read of the settings; read by the one route grammar, a valid ``claudexor``
    route naming no remote engine. ``None`` when unreadable: a saved document that cannot be read or decoded is
    unknown, never the launch configuration's guess; with no saved document the launch configuration is the route."""
    from ouroboros import config
    from ouroboros.composer_cognition import main_chat_choice
    from ouroboros.provider_models import parse_model_route
    from ouroboros.route_choice import following_route

    try:
        settings = config.load_settings(strict=True)
        choice = main_chat_choice(settings)["model_choice"]
        model, local = ((choice["model"], bool(choice["use_local"])) if choice.get("kind") == "model"
                        else following_route("main", read=settings.get))
        route = parse_model_route(model, use_local=local)
    except Exception:
        log.debug("The Main chat's route is unreadable; its dependence on this engine stays unsaid", exc_info=True)
        return None
    return route.kind == "claudexor" and route.valid and not route.connection


def say_floor_refusal(record: dict) -> str:
    """This version's engine refused data a newer engine used (``record``: the classified start failure, once the
    call's outcome is known): its durable episode opens or continues (``claudexor_served_engine.record_refusal``), and
    the owner's one Main row is owed when no mind can speak: the Main chat positively runs on this engine (unknown or
    unreadable writes none; the mind's runtime facts still carry it). Once per episode: the episode's ``notice`` says
    whether its row was owed, so the latch's ten-minute retries, other processes and a delivered registry that forgot
    the id add none, while a refusal of the same episode after Main moved onto this engine owes the first; the delivery
    id names the episode, so an outage after a recorded end is said again. One typed notice (``host_notice``: phrase,
    step, details) through the owed outbox, put on the worker's own bus in a worker process. The diagnostic class
    decides only what is said, never a spawn, stop or retry. The outbox's word, "" when nothing is said; never
    raises."""
    try:
        if record.get("classification") != "engine_floor":
            return ""
        from ouroboros.claudexor_served_engine import note_notice, record_refusal

        episode = record_refusal(record)
        if episode is None or episode["notice"] is not None or main_on_owned_engine() is not True:
            return ""
        from ouroboros.claudexor_startup_failure import start_failure_detail
        from ouroboros.config import DATA_DIR
        from ouroboros.deployment_policy import body_replacement_refusal
        from ouroboros.host_notice import phrase
        from supervisor import worker_chat_lane
        from supervisor.schedule_notes import owner_chat_id
        from supervisor.terminal_delivery import (
            ENQUEUE_ALREADY_DELIVERED, ENQUEUE_QUEUED, ENQUEUE_QUEUED_UNREGISTERED, enqueue_terminal_delivery_outcome,
        )

        text, said = phrase("engine_floor_notice", "Main cannot answer: Claudexor {version}, which this version of "
                            "Ouroboros uses, cannot open data a newer Claudexor already used.",
                            step="deploy_newer_ouroboros" if body_replacement_refusal() else "update_ouroboros",
                            details=start_failure_detail(record), version=record["pin_version"])
        word = enqueue_terminal_delivery_outcome(DATA_DIR, {
            "type": "send_message", "chat_id": owner_chat_id(DATA_DIR), "task_id": "", "text": text, "role": "system",
            "system_type": "engine_floor_notice", "progress_meta": said,
            "delivery_id": f"engine_floor:{episode['pin_version']}:{episode['pin_build']}:{episode['episode']}"},
            event_queue=worker_chat_lane._WORKER_BUS)  # None outside a worker: the server's own bus
        if word in (ENQUEUE_QUEUED, ENQUEUE_QUEUED_UNREGISTERED, ENQUEUE_ALREADY_DELIVERED):
            note_notice(episode["episode"], "delivered" if word == ENQUEUE_ALREADY_DELIVERED else "owed")
        return word
    except Exception:
        log.warning("The engine floor notice was not queued", exc_info=True)
        return ""
