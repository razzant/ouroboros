"""The pure engine-pin rule and its sentence, shared by Apply disclosure, the Restart Claudexor preview, every restart
teardown, Restore's dialog, ``vcs_rollback`` and the mind's runtime facts.

One rule for every restart door, the owner's Restart included (owner 3A, 2026-11-06): a forward
pin replaces the serving engine, a lower pin keeps the newer live one, an unknown comparison
preserves the handoff. Restart restarts Ouroboros, never the shared engine by itself; the
engine's own restart is the Accounts action (``claudexor_restart``).

Keeping the newer engine does not make its forward-only data readable by the lower pin on a later cold start
(docs/PERSISTENCE.md). Going back to such a pin stays the owner's choice, said loudly and concretely and never
refused (owner, 07.12.2026, item 28 option A): ``engine_pin_lines`` says it before the move and to the mind after
it. ``main_on_owned_engine`` is the one reader of live settings here: whether Main loses its voice with this
computer's engine.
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


def engine_pin_lines(transition: dict, *, current_pin=None, main: bool | None = None,
                     subject: str = "The selected version") -> list:
    """What moving to ``transition``'s target pin does to this computer's engine, in owner words; never a refusal.

    A lower pin beside the serving newer engine: both versions, that the newer one keeps serving, what stops it,
    what the lower pin cannot do then, and the way out. An engine that did not answer: only what the pins show
    against ``current_pin`` (this process's), never a version that was not read and never "stopped" from a failed
    probe. ``main`` is whether Main's route runs on this engine (``None``: unknown, unsaid); ``subject`` names the
    pinned side (the selected version before a move, this version after it). Nothing for an unchanged, forward,
    unordered or unknown pin."""
    target = (transition.get("target") or {}).get("version")
    serving = (transition.get("serving") or {}).get("version")
    if transition.get("action") == "keep" and transition.get("direction") == "backward":
        return [f"Claudexor {serving} is serving now. {subject} pins the older {target}, so {serving} keeps serving.",
                f"Once it stops ({_STOPS}), {target} cannot start with the data {serving} used, and nothing runs on "
                f"this engine until an update to a version that pins {serving} or newer.", *_main_clause(main)]
    current = str(getattr(current_pin, "version", "") or "")
    if serving is None and target and current and release_below(target, current):
        return [f"Current code pins {current}. {subject} pins {target}. The engine's data minimum could not be "
                f"checked. If {current} has opened this data, {target} cannot start with it.", *_main_clause(main)]
    return []


def main_on_owned_engine() -> bool | None:
    """Whether Main's configured route runs on this computer's own Claudexor engine: Main's following route read by
    the one route grammar, a valid ``claudexor`` route naming no remote engine. ``None`` when unreadable."""
    from ouroboros.provider_models import parse_model_route
    from ouroboros.route_choice import following_route

    try:
        model, local = following_route("main")
        route = parse_model_route(model, use_local=local)
    except Exception:
        log.debug("Main's route is unreadable; its dependence on this engine stays unsaid", exc_info=True)
        return None
    return route.kind == "claudexor" and route.valid and not route.connection
