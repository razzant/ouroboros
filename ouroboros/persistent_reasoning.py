"""Persistent reasoning: one delegated task run in an agent session's Persistent reasoning mode.

My human may ask that one task run on a configured agent session in the engine's Persistent
reasoning mode in place of an ordinary effort level. This module owns that intent; the start
path, the continuation floor, scheduling, dispatch and the terminal read only call it.

- Intent. ``delegate_start`` and ``schedule_subagent`` take ``persistent``: my human's exact
  words asking for it. The host verifies that they are my human's (``owner_words.cited_owner_basis``);
  the citing mind judges that they ask for Persistent. A scheduled child's intent is captured once,
  at scheduling (task field ``persistent``), and is the dispatch's effort decision (``effort_source``
  ``persistent``; the bootstrap rebuilds its origin and basis from that field across a restore).
  Its nanny cannot add one.
- Effort. Persistent replaces ordinary effort and the start sends none. An explicit ``effort``,
  ``continue_from`` or plan ``mode`` beside it is an argument conflict; a row whose effort is locked
  (my human's pin, a level its model names) or without one concrete model is the row's own typed
  conflict; an Auto-effort row runs it.
- Wire. ``POST /v2/runs`` carries ``reasoningMode: "persistent"`` and ``strictModel: true`` on the
  row's one harness and model, only when the engine's ``runControlKeys`` declare both and the
  harness's capability row lists the mode in ``reasoningModes``. Otherwise the start is a typed
  definite no-run before any preparation, and no run in another mode takes its place. No harness
  name is read here: the engine's catalog says which harness serves the mode.
- Carriage. A scheduled work order's first assignment start alone: what its custody records of
  that start (``delegate_bootstrap_identity.initial_receipt``, pending claims included) or this
  episode's own assignment start, never another run's physical start; an unreadable record sends
  nothing and claims no no-run. Its later fresh starts are ordinary and say so. A continuation of a
  run that sent it: the custody floors bind that run before any engine is reached, then its mode
  and exact harness and model for either carrier (not the account or configuration), then an
  effort lock, then the engine's catalog. ``retry_of`` and the restart sweep look up the accepted
  run first, then replay its recorded bytes only on a compatible engine. Reviewers, supervisors,
  fallbacks and Auto effort never inherit the mode.
- Receipt. ``delegate_wait`` compares the final attempt's ``effortResolution`` with what was sent.
  ``effort_evidence`` validates it; ``gateways/claudexor_metadata.py`` owns native-turn source recognition.
  ``confirmed``, ``rejected``, ``mismatched`` and ``missing`` stay distinct, and the observation's source is named.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from ouroboros.delegate_shared import SubagentSelectionError

PERSISTENT = "persistent"
RUN_CONTROL_KEYS = ("reasoningMode", "strictModel")
HARNESS_MODES = "reasoningModes"  # a harness capability row's list of the reasoning modes it serves
SELECTOR_CONFLICT = "persistent_selector_conflict"  # explicit arguments that cannot combine with the mode


def persistent_parameter() -> Dict[str, Any]:
    """The one ``persistent`` property ``delegate_start`` and ``schedule_subagent`` share."""
    return {"type": "string", "description": (
        "My human's exact words choosing Persistent for this task, or their row address. The row is an agent session with one "
        "concrete model and its effort on auto; the mode is ask or agent, and effort is left out. A continuation keeps it by itself.")}


def effort_parameter(whose: str) -> Dict[str, Any]:
    """The one ``effort`` property of the same two tools; ``whose`` closes it with what each of them adds."""
    from ouroboros.settings_scales import EFFORT_SCALE

    return {"type": "string", "enum": ["auto", *EFFORT_SCALE], "default": "auto", "description": (
        "auto or omitted: the level my human pinned on the row, else my own working level. Pins, bounds and a level in the "
        "model's name can change the one I ask for. " + whose)}


def persistent_fact(origin: str, basis: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The effort decision of a Persistent start: no ordinary level, the mode in its place."""
    return {"requested": "", "applied": "", "source": PERSISTENT, "origin": origin,
            **({"basis": dict(basis)} if basis else {})}


def is_persistent(fact: Any) -> bool:
    return isinstance(fact, Mapping) and fact.get("source") == PERSISTENT


def _sent(event: Any) -> Optional[Mapping[str, Any]]:
    """The Persistent fact of a custody START_REQUESTED event that sent the mode, else ``None``."""
    fact = event.get(PERSISTENT) if isinstance(event, Mapping) else None
    return fact if isinstance(fact, Mapping) and fact.get("submitted") == PERSISTENT else None


def cited_persistent(ctx: Any, words: Any) -> Tuple[Optional[Dict[str, str]], str]:
    """``(basis, problem)``: the door and message of my human's words, or why they do not verify."""
    if not isinstance(words, str) or not words.strip():
        return None, "persistent quotes my human's words asking for Persistent reasoning"
    if ctx is None or isinstance(getattr(ctx, "_configured_actor_bootstrap", None), dict):
        return None, ("a scheduled session's mode is chosen when it is scheduled (schedule_subagent persistent); "
                      "its nanny cannot add one")
    from ouroboros.owner_words import cited_owner_basis

    basis, unfound = cited_owner_basis(ctx, words)
    if basis is None:
        return None, unfound.replace("owner_words", "these words") + " An ordinary start is a separate choice"  # the argument is persistent
    return {key: str(basis[key]) for key in ("source", "msg_id") if basis.get(key)}, ""


def locked_effort(snapshot: Any, requested_effort: Any = "", mode: Any = None) -> Tuple[str, str]:
    """``(code, problem)`` when this request or row cannot run Persistent, else ``("", "")``. An explicit ordinary
    level or plan mode is the call's own argument conflict, answered before the row's."""
    from ouroboros.route_spec import RouteSpec, is_model_family_selector, model_named_effort
    from ouroboros.settings_scales import EFFORT_SCALE
    from ouroboros.subagents import parse_subagent_harness

    asked = str(requested_effort or "").strip().lower()
    if asked not in ("", "auto"):
        return SELECTOR_CONFLICT, f"Persistent replaces ordinary effort; omit effort {asked} (or pass auto)."
    if mode == "plan":
        return SELECTOR_CONFLICT, "Persistent runs ask and agent turns; omit mode plan."
    snapshot = snapshot if isinstance(snapshot, Mapping) else {}
    route = snapshot.get("route") if isinstance(snapshot.get("route"), Mapping) else {}
    spec = RouteSpec(str(route.get("kind") or ""), str(route.get("target_id") or ""))
    parsed = parse_subagent_harness(spec.target_id) if spec.is_session else None
    model = str(getattr(parsed, "model", "") or "").strip()
    if parsed is None:
        return "persistent_needs_agent_session", "Persistent runs an agent-session row's task; select an agent_session row."
    if not model or model.lower() == "auto" or is_model_family_selector(model):
        return "persistent_needs_concrete_model", ("Persistent needs a row naming one concrete model; "
                                                   "this row leaves the model to the engine.")
    named = model_named_effort(spec)
    pin = str(snapshot.get("effort") or getattr(parsed, "effort", "") or "").strip().lower()
    if named or pin in EFFORT_SCALE:
        by = "its model name" if named else "my human's pin"
        return "persistent_effort_conflict", (f"This row's effort is locked at {named or pin} by {by}; Persistent "
                                              "needs an Auto-effort row. Choose one, or ask my human to set this row to Auto.")
    return "", ""


def start_choice(ctx: Any, words: Any, choice: Any, *, snapshot: Any, effort: Any, options: Mapping[str, Any],
                 prior: Any, first: Optional[bool]) -> Optional[Dict[str, Any]]:
    """This start's Persistent effort decision, else ``None``: the caller's ordinary decision stands.

    The run takes it from my human's words quoted now, from the dispatch of a child scheduled with them
    (``choice``) on its work order's first assignment start (``first``; ``None`` when what custody records of
    that start cannot be read), or from the run it continues (``prior``, the custody row read at selection).
    Quoted words answer an explicit argument conflict first, then unverified words, then the row's lock; a scheduled
    first start answers its lock; each is a typed definite no-run, and an unreadable first start is refused without
    that claim. A continuation is checked by nothing here: its lock waits for the custody floors
    (``continuation_refusal``), so a run this task cannot continue never answers with its mode. ``retry_of``
    replays its recorded request."""
    def refuse(code: str, detail: str, **facts: Any) -> None:
        raise SubagentSelectionError(code, detail, facts)

    if options.get("retry_of"):
        return None
    if words not in (None, ""):
        if options.get("continue_from"):
            refuse("persistent_continuation_conflict", "A continuation keeps the reasoning mode of the run it "
                   "continues; omit persistent, or start a new run.", definitely_unrun=True)
        code, problem = locked_effort(snapshot, effort, options.get("mode"))
        if code == SELECTOR_CONFLICT:
            refuse(code, problem, definitely_unrun=True)
        basis, unverified = cited_persistent(ctx, words)
        if unverified:
            refuse("persistent_words_unverified", unverified[:1].upper() + unverified[1:] + ". Nothing was started.",
                   definitely_unrun=True)
        fact = persistent_fact("owner_words", basis)
    elif options.get("continue_from"):
        return persistent_fact("continuation") if _sent(getattr(prior, "request_event", None)) else None
    elif not is_persistent(choice) or first is False:
        return None
    elif first is None:
        refuse("initial_invocation_unknown", "What custody records of this work order's first start could not be "
                                             "read, so whether its Persistent mode applies is unknown; nothing was "
                                             "sent. Reconcile that custody.")
    else:
        code, problem = locked_effort(snapshot, effort, options.get("mode"))
        fact = {**choice, "origin": str(choice.get("origin") or "scheduled")}
    if code:
        refuse(code, problem, definitely_unrun=True)
    return fact


def replacement_note(fact: Any) -> str:
    """What a later fresh start of a work order scheduled with Persistent says of itself: an ordinary run."""
    level = str(fact.get("applied") or "") if isinstance(fact, Mapping) else ""
    return (f"Ordinary effort{' ' + level if level else ''}: this work order's Persistent mode belonged to its first "
            "assignment start; this start is not another Persistent run.")


def continuation_refusal(prior: Any, actor: Mapping[str, Any], route: Any, mode: Any = None) -> Tuple[str, str]:
    """Bind Persistent to the same requested target in custody, not to profile or observed model; then lock this
    start's own row and arguments (``actor["effort_inputs"]``, read at selection and never recorded) against it.
    Called inside the custody floors, after the run is held."""
    sent = _sent(prior.request_event) is not None
    if sent != is_persistent(actor.get("effort_fact")):
        return "persistent_continuation_unread", ("The custody reads disagree about the continued run's reasoning mode; "
                                                  "nothing was sent. Continue it again.")
    if not sent:
        return "", ""
    harness, model = prior.route_id, prior.model
    if not harness or not model:
        return "persistent_continuation_target_unread", ("The continued run's exact harness or model is "
                                                        "not recorded; nothing was sent.")
    if (harness, model) != (route.route_id, route.model):
        return "persistent_continuation_target_mismatch", (
            f"This Persistent run requested {harness}={model}. Select a row with that same harness and model, "
            "even for a packet continuation. Nothing was sent.")
    snapshot, asked = actor.get("effort_inputs") or (None, "")
    return locked_effort(snapshot, asked, mode)


def _read_catalog(gateway: Any) -> Any:
    try:
        return gateway.agent_capabilities()
    except Exception:  # an unread catalog is a typed no-run, never an ordinary start
        return None


def _unsupported(catalog: Any, harness: str) -> Tuple[str, str]:
    """``(code, said)`` when the serving engine does not declare Persistent for ``harness``, else ``("", "")``."""
    keys = catalog.get("runControlKeys") if isinstance(catalog, Mapping) else None
    missing = [key for key in RUN_CONTROL_KEYS if not isinstance(keys, list) or key not in keys]
    rows = catalog.get("harnesses") if not missing else None
    row = next((item for item in rows if isinstance(item, Mapping) and item.get("id") == harness), {}) if isinstance(rows, list) else {}
    if not missing and isinstance(row.get(HARNESS_MODES), list) and PERSISTENT in row[HARNESS_MODES]:
        return "", ""
    if not isinstance(catalog, Mapping):
        return "persistent_engine_unread", "The engine's capabilities could not be read"
    if missing:
        return "persistent_engine_unsupported", f"The engine does not declare {' and '.join(missing)}"
    return "persistent_harness_unsupported", f"The engine does not list Persistent for harness {harness}"


def replay_unsupported(gateway: Any, request: Any) -> str:
    """The code the restart sweep holds a recorded body that sends Persistent under, unsent and still pending, when
    the serving engine does not declare the mode for its harness; ``""`` for any other body. Read after the
    sweep's lookup of accepted work, so a run the engine already holds is bound and never needs a replay."""
    if not _requests_persistent(request):
        return ""
    harnesses = request.get("harnesses")
    return _unsupported(_read_catalog(gateway), str(harnesses[0] if isinstance(harnesses, list) and harnesses else ""))[0]


def start_gate(ctx: Any, gateway: Any, actor: Mapping[str, Any], route: Any, authority: Any, *,
               request: Any = None, retry_of: str = "", beside: Any = None) -> Tuple[Any, Optional[Mapping[str, Any]]]:
    """(refusal, catalog): check Persistent first and share its successful read with route health in this start."""
    if not (is_persistent(actor.get("effort_fact")) or _requests_persistent(request)):
        return None, None
    route_id, facts = str(getattr(route, "route_id", "") or ""), {}
    if getattr(authority, "mode", "") == "plan":
        code = "persistent_mode_unsupported"
        detail = ("The recorded mode is plan, which cannot carry Persistent. No replay was sent." if retry_of else
                  "Persistent runs ask and agent turns; choose mode=agent or ask.")
    else:
        catalog = _read_catalog(gateway)
        code, said = _unsupported(catalog, route_id)
        if not code:
            return None, catalog
        facts = {"engine_version": str(getattr(gateway, "engine_version", "") or "")}
        detail = said + (". No replay was sent; the original start may already have landed." if retry_of else
                         ", so nothing was sent. No run in another mode took Persistent's place; running the task "
                         "without it would be a different request.")
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import _fail

    record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), code)
    if retry_of:
        from ouroboros.helper_receipt import service_gap_fact

        facts.update(pending_invocation_id=retry_of, **service_gap_fact(beside))
    else:
        facts["definitely_unrun"] = True
    return _fail("delegate_start", code, detail, route=route_id, **facts), None


def start_request(request: Dict[str, Any], actor: Mapping[str, Any]) -> None:
    """Put the actor's Persistent mode on this start's body; an ordinary actor's body is untouched."""
    if is_persistent(actor.get("effort_fact")):
        request.pop("effort", None)  # no ordinary level competes with the mode
        request.update({RUN_CONTROL_KEYS[0]: PERSISTENT, RUN_CONTROL_KEYS[1]: True})


def _requests_persistent(request: Any) -> bool:
    return isinstance(request, Mapping) and request.get(RUN_CONTROL_KEYS[0]) == PERSISTENT


def sent_fact(request: Any, actor: Optional[Mapping[str, Any]] = None, *, recorded: Any = None) -> Dict[str, Any]:
    """Project the mode sent by this body, retaining the first request's provenance on recovery."""
    if not _requests_persistent(request):
        return {}
    if recorded is not None:
        chosen = _sent(recorded) or {}
    else:
        choice = (actor or {}).get("effort_fact")
        chosen = choice if is_persistent(choice) else {}
    basis = chosen.get("basis") if isinstance(chosen.get("basis"), Mapping) else None
    return {PERSISTENT: {"requested": PERSISTENT, "submitted": PERSISTENT, "origin": str(chosen.get("origin") or ""),
                         **({"basis": dict(basis)} if basis else {})}}


def persistent_receipt(start_event: Any, observed: Any) -> Optional[Dict[str, Any]]:
    """Whether the final attempt's native turn confirms Persistent for a run that sent it, else ``None``."""
    fact = _sent(start_event)
    if fact is None:
        return None
    from ouroboros.effort_evidence import validated_effort_resolution
    from ouroboros.gateways.claudexor_metadata import has_native_turn_effort

    report = validated_effort_resolution(observed.get("effort_resolution") if isinstance(observed, Mapping) else None)
    receipt = dict(fact)
    if report is None:
        return {**receipt, "receipt": "missing", "observed": None, "observed_source": None}
    resolution = report["resolution"]
    if resolution == "rejected":
        state = "rejected"
    elif (resolution in {"downward", "floor", "omitted"}
          or any(report[key] not in (None, PERSISTENT) for key in ("requested", "submitted", "observed"))):
        state = "mismatched"
    elif resolution == "exact" and report["observed"] == PERSISTENT and has_native_turn_effort(report):
        state = "confirmed"
    else:
        state = "missing"
    return {**receipt, "receipt": state, "observed": report["observed"], "observed_source": report["observedSource"],
            **({} if state == "confirmed" else {"engine": {key: report[key] for key in (
                "requested", "submitted", "parameter", "resolution", "source", "reason") if key in report}})}


def scheduled_intent(ctx: Any, words: Any, requested_effort: str, mode: Any = None) -> Tuple[Dict[str, Any], str]:
    """``({"persistent": intent}, "")`` for a schedule that quotes my human's words, ``({}, "")`` without them,
    or ``({}, refusal)``. The selected row is checked once it is known (``scheduled_row_refusal``)."""
    if words in (None, ""):
        return {}, ""
    basis, problem = cited_persistent(ctx, words)
    if not problem and requested_effort:
        problem = f"Persistent replaces ordinary effort; omit effort {requested_effort} (or pass auto)"
    if not problem and mode == "plan":
        problem = "Persistent runs ask and agent turns; choose mode agent or ask"
    if problem:
        return {}, f"⚠️ TOOL_ARG_ERROR (schedule_subagent): persistent: {problem}."
    return {PERSISTENT: {"origin": "scheduled", **({"basis": basis} if basis else {})}}, ""


def scheduled_row_refusal(fields: Mapping[str, Any], configured: Any) -> Tuple[str, str]:
    """``(text, code)`` when the selected row cannot run the scheduled Persistent task, else ``("", "")``."""
    if PERSISTENT not in fields:
        return "", ""
    code, problem = locked_effort(configured)
    return (f"⚠️ {code}: {problem}", code) if code else ("", "")


def dispatched_fact(task: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The dispatch's effort decision for a child scheduled with Persistent, else ``None``."""
    intent = task.get(PERSISTENT)
    if not isinstance(intent, Mapping):
        return None
    return persistent_fact("scheduled", intent.get("basis") if isinstance(intent.get("basis"), Mapping) else None)
