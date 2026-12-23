"""Routing rules: my human's rules choose the lead model a work starts on (PluginAPI 2.8 model routers).

Admission. A room, or the Main chat, whose saved choice is the rules (``composer_cognition``: ``{"kind": "rules",
"fallback"}``) admits its work on the carrier its ordinary choice stamps, exactly as that choice alone would (a copied
fallback stays a copy), and adds the work's intent (``INTENT_KEY``; a place's own start takes the carrier alone,
``route_choice.capture_lead``): the policy revision or proven absence at acceptance, the destination room and whether
the saved rules keep it on this computer (every option runs here), all from the settings that acceptance read
(``admission_carriers``; a Send's ``new_work_choice`` stamps them). Nothing else
is read there: under Q only the saved profile of the settings the door read before Q
(``routing_policy.policy_revision``), else nothing, and the worker checks the rules live. ``start_task`` from work that
carries an intent gives the work it starts one of its own, for that work alone, unless the destination binds a model of
its own (``start_intent``) or the start is the mind's own; a room that start registers copies only the ordinary choice.
A Continue keeps the same work's decision, or its halt (``carried``).

Decision. The worker settles the intent once, before the route binds (``decide``), on the task document:

- ``selected``: the router chose an offered, permitted option; ``default``: it abstained, so the policy's default
  option runs. Either becomes the lead (source ``rules``) only after the document holds it with ``RESULT_KEY`` and the
  approval it was chosen under (``APPROVAL_KEY``: its route to that confirmed recipient, ``routing_policy
  .lead_approval``). Each of its own sends is checked again where it leaves (``lead_send``), after a queue wait, before
  a server engine's upload and create, and pinned to that recipient (``routing_policy.lead_dispatch``): an edit of the
  rules since leaves it. Lost consent there is the host's veto over every model of the work's round, its fallbacks too,
  of the lead's name among them: the rules unread or off, a recipient they need unconfirmed, or the approval the lead
  was chosen under gone (its option removed, its recipient replaced, confirmed again or not, or another recipient met
  where the lead's own send leaves).
- ``unavailable``: routing could not decide, while the rules are off or their recipients still stand (they changed,
  another room, the router's model paid at a reached limit or the default's after it abstained, sources or router
  failed, an earlier dispatch with unknown outcome). The admitted ordinary carrier runs with its own authorization,
  never leaving this computer for local-only rules (``keeps_local``) until my human chooses this work's model.
- A halt ends the turn without any model: a Stop, rules unread now or a recipient they need unconfirmed
  (``routing_policy.active_profile``, read before every fallback: no other model on lost consent), local-only rules
  without a local ordinary model, or a decision that could not be saved (nothing runs on a decision the document does
  not hold). The document keeps it (``HALT_KEY``) and a Continue carries it: a later attempt ends the same way, until
  my human's own model act for this work (which stands over every halt but a Stop).
- No lead opens when this work's own time is spent before the rules chose (``model_wait``'s execution window, its
  calendar deadlines): the record says so, and that window ends the turn as it ends any. The router gets at most
  what remains of it, beside its own bound; only a router that ran out of its own time leaves the ordinary carrier.

The router is asked at most once per work: the dispatch mark (``MARK_KEY``) is durable on the document before the call
and is never asked again after it. The router's model calls count under this work (``extension_routing``), so a turn
that asked it never reads as unsent. My human's model act for this work (``owner_model``: a durable receipt of their
choice, a cited one or an explicit Follow) stands over a pending decision, whatever the admitted carrier already says.
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

from ouroboros import route_choice

log = logging.getLogger(__name__)

SOURCE = "rules"
INTENT_KEY = "model_routing"  # metadata: revision, policy_absent, room, inherited, local_only, decided, carried, halt
RESULT_KEY = "model_routing_result"  # public: {"status", "model", "reason"} on the document, ctx and live frames
MARK_KEY = "model_routing_dispatch"  # document only: {"token", "revision"} written before the router is asked
HALT_KEY = "model_routing_halt"  # document only: {"kind", "detail"} of the halt a later attempt repeats
LOCAL_KEY = "model_routing_local_only"  # document only: True while local-only rules keep this work here
REVISION_KEY = "routing_revision"  # ctx.task_metadata: the confirmed revision ``extension_routing`` checks
APPROVAL_KEY = "routing_approval"  # metadata beside the ruled lead: the approval its sends stand on (``lead_send``)
STATUSES = ("selected", "default", "unavailable")
DECISION_DEADLINE_SEC = 300.0
_OWNER_ACTS = ("owner", *route_choice.CITED_LEAD_SOURCES)
_WORDS = {
    "abstained": "The router chose no option, so the default option runs.",
    "paid_default": "The router chose no option; the total budget is spent, and the default option's model would be "
                    "paid.",
    "unknown": "An earlier start may already have asked the router; it is not asked again.",
    "room": "This work moved to another room after it was accepted.",
    "off": "The routing rules are off now.",
    "off_at_admission": "The routing rules were off when this work was accepted.",
    "changed": "The routing rules changed after this work was accepted.",
    "unbound": "No routing revision was confirmed when this work was accepted.",
    "limit": "The total budget is spent, and the router's model would be paid.",
    "sources": "The router could not read this work.",
    "deadline": "The router did not answer in time.",
    "budget": "This work's budget did not allow the router's model.",
    "context_overflow": "The router's request did not fit its model's context window.",
    "router": "The router could not decide ({code}).",
    "stopped": "Stopped before the routing rules chose a model.",
    "consent": "A model the routing rules need is not confirmed now.",
    "unread": "The routing rules could not be read now.",
    "local": "The routing rules keep this work on this computer, and no local model could take it.",
    "unrecorded": "The routing decision could not be saved.",
    "expired": "This work's time ran out before the routing rules chose a model.",
}
_HALTS = {  # kind: (code, notice, execution status)
    "stopped": ("model_routing_stopped", "Stopped before the routing rules chose a model.", "cancelled"),
    "consent": ("model_routing_unconfirmed", "This work did not start: a model its routing rules need is not "
                "confirmed now. Confirm it in Settings › Models, then send again.", "infra_failed"),
    "unread": ("model_routing_unreadable", "This work did not start: its routing rules could not be read now. "
               "Send it again.", "infra_failed"),
    "local": ("model_routing_local", "This work did not start: its routing rules keep it on this computer, and no "
              "local model could take it now. Check the rules in Settings › Models, then send again.", "infra_failed"),
    "unrecorded": ("model_routing_unrecorded", "This work did not start: its routing decision could not be saved. "
                   "Send it again.", "infra_failed"),
}
_LOST = {"unreadable": "unread", "recipient_unconfirmed": "consent"}  # ``active_profile`` states that halt
_PAID = "The total budget is spent, and this option's model would be paid."  # an option not offered at the limit


def intent(metadata: Any) -> Optional[dict]:
    """The routing intent admission or a start recorded on this work, None for work the rules do not route."""
    value = metadata.get(INTENT_KEY) if isinstance(metadata, Mapping) else None
    if not isinstance(value, Mapping):
        return None
    found = {key: value[key] for key in ("revision", "room", "decided") if isinstance(value.get(key), str)}
    kept, halt = value.get("carried"), value.get("halt")
    if isinstance(kept, Mapping) and kept.get("status") in STATUSES:
        found["carried"] = _result(str(kept["status"]), str(kept.get("model") or ""), str(kept.get("reason") or ""))
    if isinstance(halt, Mapping) and halt.get("kind") in _HALTS:  # a Continue's predecessor ended on it
        found["halt"] = {"kind": str(halt["kind"]), "detail": str(halt.get("detail") or "")}
    return {**found, **{key: True for key in ("inherited", "local_only", "policy_absent") if value.get(key) is True}}


def admission_carriers(choice: Mapping, copied: bool, room: str, settings: Optional[Mapping],
                       revision: Any = None, *, live: bool = False, local_only: Any = None,
                       policy_absent: Any = None) -> dict:
    """The carriers work admitted on a room's saved ``choice`` starts with: its lead (the room's model, else a recorded
    follow of Main) and, for the rules, their ordinary carrier with this work's intent. Its revision and local-only fact
    are the acceptance's (``revision``, ``local_only``) or those of the ``settings`` read before Q; ``live`` (outside
    Q) reads the current ones. ``{}`` for a malformed model choice."""
    rules = choice.get("kind") == SOURCE
    if rules:
        from ouroboros.composer_cognition import ordinary_model_choice

        copied, choice = choice.get("fallback_copied") is True, ordinary_model_choice(choice)
    lead = (route_choice.lead_snapshot({"source": "room", "model": choice.get("model"), "use_local": choice.get(
        "use_local"), "copied": copied is True}) if choice.get("kind") == "model" else {"source": "main"})
    if lead is None:
        return {}
    if not rules:
        return {route_choice.LEAD_KEY: lead}
    if live and settings is None and (view := route_choice.route_settings_view()) is not None:
        settings = view[0]
    if not isinstance(revision, str):
        revision = _revision(settings) if settings is not None else ""
    if not isinstance(local_only, bool):
        local_only = settings is not None and saved_local_only(settings)
    if not isinstance(policy_absent, bool):
        policy_absent = settings is not None and saved_routing_absent(settings)
    return {route_choice.LEAD_KEY: lead, INTENT_KEY: {"revision": revision, "room": str(room or ""),
                                                      **({"local_only": True} if local_only else {}),
                                                      **({"policy_absent": True} if policy_absent and not revision else {})}}


def _revision(settings: Optional[Mapping]) -> str:
    try:
        from ouroboros.routing_policy import policy_revision

        return policy_revision(settings)
    except Exception:
        log.warning("Routing rules revision unreadable at admission; the worker checks it", exc_info=True)
        return ""


def saved_local_only(settings: Optional[Mapping]) -> bool:
    """Whether the saved rules, confirmed or not, offer only models on this computer: pure with ``settings``, None reads
    the current view (outside Q). Unreadable rules answer False here; the worker reads them again."""
    try:
        from ouroboros.routing_policy import normalize_policy, saved_profile

        saved = normalize_policy(saved_profile(settings)["policy"])
    except Exception:
        return False
    return bool(saved) and all(option["use_local"] for option in saved["options"])


def saved_routing_absent(settings: Optional[Mapping]) -> bool:
    """Proven absence in an admission's settings snapshot; unreadable or malformed is not off."""
    from ouroboros.routing_policy import SETTINGS_KEY

    if settings is None:
        if (view := route_choice.route_settings_view()) is None:
            return False
        settings = view[0]
    value = settings.get(SETTINGS_KEY)
    return value is None or (isinstance(value, Mapping) and "policy" in value and value["policy"] is None)


def start_intent(ctx: Any, project_id: str) -> tuple:
    """``start_task``'s carriers for work it starts without a model of its own, from work its rules route: that work's
    own intent, for it alone, unless its destination binds a model (a room's own model or rules, or the Main chat's
    saved model or rules, outranks the starter's). ``({}, "")`` otherwise."""
    previous = intent(getattr(ctx, "task_metadata", None))
    if previous is None:
        return {}, ""
    from ouroboros.composer_cognition import main_chat_choice, model_choice_binds, project_model_choice, read_room
    from ouroboros.tool_access_paths import canonical_data_root

    with route_choice.live_route_scope():
        try:
            room = read_room(canonical_data_root(ctx), project_id, unregistered=True) if project_id else None
            view = route_choice.route_settings_view() if room is None else None
            own = ((model_choice_binds(room) or project_model_choice(room).get("kind") == SOURCE) if room
                   else view is not None and main_chat_choice(view[0])["model_choice"].get("kind") in ("model", SOURCE))
        except (OSError, ValueError):
            log.warning("Destination choice unreadable before admitting the started work", exc_info=True)
            own = False  # only a proven destination choice outranks inheritance; admission checks it again
        if own or (state := _profile()[0]) == "off":
            return {}, ""
        revision = "" if state == "unreadable" else _revision(None)
        local = saved_local_only(None) or (state in _LOST and previous.get("local_only"))
    return ({INTENT_KEY: {"revision": revision, "room": str(project_id or ""), "inherited": True,
                          **({"local_only": True} if local else {})}},
            (" My human's routing rules choose that work's model when it starts, for that work alone."
             if state == "active" else " That work inherits my human's routing rules; their confirmation is unavailable now."))


def door_refuses(paths: Iterable[Iterable[Any]], paid: Callable[[Any], Optional[bool]]) -> Optional[bool]:
    """Three-valued: True when every path has a call needing paid admission, False when one path needs none, None
    while a tariff is still being read. Each physical call still meets its own reservation."""
    answers = []
    for path in paths:
        each = [paid(found) for found in path]
        answers.append(True if True in each else False if all(answer is False for answer in each) else None)
    return False if False in answers else True if all(answer is True for answer in answers) else None


def _on(work: Mapping, route: Mapping) -> dict:
    """``work`` as if its lead were ``route`` (``{model, use_local}``), with no intent of its own."""
    metadata = {key: value for key, value in dict(work.get("metadata") or {}).items() if key != INTENT_KEY}
    metadata[route_choice.LEAD_KEY] = {"source": SOURCE, "model": route["model"], "use_local": route["use_local"]}
    return {**work, "metadata": metadata}


def _evaluator_route(evaluator: Mapping) -> tuple:
    """Price the evaluator's own role as ``model_waitable`` resolves it, with no tools or server search."""
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.provider_models import provider_for_model

    model, local = evaluator["model"], evaluator["use_local"]
    tier = resolve_processing_preference("model_router", model=model, use_local=local)
    return model, provider_for_model(model, use_local=local) == "local", tier, False


def door_paths(work: Any, read: str) -> list:
    """The other ways an undecided work may open at a reached global limit: the router's model, then each option, as
    ``usage_admission.task_route`` tuples. A supervisor door (``warm``, ``cache``) reads only the saved rules in the
    settings view, never their recipients; the worker's own gate (``fetch``) takes only confirmed ones."""
    it = intent(work.get("metadata")) if isinstance(work, Mapping) else None
    if it is None or not it.get("revision") or it.get("decided") or isinstance(work.get(RESULT_KEY), Mapping):
        return []
    from ouroboros import routing_policy
    from ouroboros.usage_admission import task_route

    try:
        with route_choice.live_route_scope():
            if it["revision"] != routing_policy.policy_revision():
                return []
            policy = (routing_policy.get_policy() if read == "fetch" else
                      routing_policy.normalize_policy(routing_policy.saved_profile()["policy"]))
            if policy is None:
                return []
            router = _evaluator_route(policy["evaluator"])
            return [[router, task_route(_on(work, option))] for option in policy["options"]]
    except Exception:
        log.debug("Routing rules give no other door path", exc_info=True)
        return []


def here_only(ctx: Any) -> bool:
    """Whether this work's rules keep it on this computer now: rules whose every option runs here, and no model act of
    my human's for this work since (their own model, a cited one or an explicit Follow: ``owner_chose``, ``_adopt``)."""
    metadata = getattr(ctx, "task_metadata", None)
    it = intent(metadata)
    if not it or not it.get("local_only"):
        return False
    lead = route_choice.lead_snapshot(metadata.get(route_choice.LEAD_KEY))
    return not (lead and lead["source"] in _OWNER_ACTS)


def keeps_local(ctx: Any, model: str, use_local: bool, *, row: Optional[Mapping] = None) -> bool:
    """Whether this work's rules keep a route off it: rules whose every option runs on this computer never let the
    work reach the cloud on its own (a configured fallback, the mind's own switch, Main moving after the choice), until
    my human changes its model. ``row``: its document, whose own fact stands where a carrier lost it."""
    if not (here_only(ctx) or (row or {}).get(LOCAL_KEY) is True):
        return False
    try:
        from ouroboros.provider_models import provider_for_model

        return provider_for_model(model, use_local=use_local) != "local"
    except Exception:
        return True


def owner_chose(metadata: Any) -> None:
    """My human chose this work's model in this turn (``owner_model.apply_current``: set, keep or an explicit Follow):
    nothing of the rules holds it any longer, neither local-only nor an undecided intent. The document keeps their act
    for a later attempt and a Continue (``_adopt``, ``carried``)."""
    it = metadata.get(INTENT_KEY) if isinstance(metadata, dict) else None
    if not isinstance(it, Mapping):
        return
    if it.get("decided"):
        metadata[INTENT_KEY] = {key: value for key, value in it.items() if key != "local_only"}
    else:
        metadata.pop(INTENT_KEY, None)


# A send these rules speak for, while it runs: ``(tool_ctx, model, use_local, role, waiter)``.
_HELD: ContextVar = ContextVar("route_rules_send", default=None)
_START_SEPARATE = (" If you still need a result, check any work already done, then choose a model by name and start "
                   "a separate task.")
_SEND_WORDS = {  # kind: what my human reads when the rules refuse a send ({model}: the route refused)
    "consent": "{model} was not asked: a model this work's routing rules need is not confirmed now.",
    "unread": "{model} was not asked: this work's routing rules could not be read now.",
    "changed": "{model} was not asked: the routing rules changed its option or recipient after they chose it for this "
               "work.",
    "off": "{model} was not asked: the routing rules are off now.",
    "local": "{model} was not asked: this work's routing rules keep it on this computer.",
    "recipient": "{model} was not asked: its connection now points to a different recipient than the one confirmed "
                 "for the routing rules.",
}


def _ruled(metadata: Any) -> Optional[dict]:
    """The lead the rules chose for this work, None for any other."""
    lead = route_choice.lead_snapshot(metadata.get(route_choice.LEAD_KEY)) if isinstance(metadata, Mapping) else None
    return lead if lead and lead["source"] == SOURCE else None


def _own(lead: Optional[Mapping], held: tuple) -> bool:
    """``held`` is the chosen lead's own send: its route on its own role, the one its pin names (a fallback of the same
    name is another route, with its own authorization)."""
    return bool(lead) and held[3] in ("", route_choice.LEAD_ROLE) and (lead["model"], lead["use_local"]) == held[1:3]


def _switched(held: tuple) -> bool:
    """My human switched this very send's route on its wait card in this turn: their choice, with its own recipient,
    stands over the rules."""
    overrides = getattr(held[4], "overrides", None)
    entry = overrides.get(held[3] or route_choice.LEAD_ROLE) if isinstance(overrides, Mapping) else None
    return isinstance(entry, Mapping) and (str(entry.get("model") or "").strip(),
                                           bool(entry.get("use_local"))) == held[1:3]


def _admitted(lead: Mapping, metadata: Mapping) -> bool:
    """The chosen lead still stands on the approval it was chosen under (``APPROVAL_KEY``): its route to the same
    confirmed recipient, whatever else of the rules changed since."""
    approval = str(metadata.get(APPROVAL_KEY) or "")
    return bool(approval) and _approval(lead) == approval


def _refusal(held: tuple) -> Optional[tuple]:
    """``(withheld, kind)`` when this work's rules do not admit ``held`` now, None when they do or do not speak for it.
    ``withheld``: lost consent, the host's veto over every model of this work's round, its fallbacks too (the rules
    unread or off, a recipient they need unconfirmed, or the approval the lead was chosen under gone: its option
    removed, its recipient replaced, confirmed again or not). Local-only rules refuse only this route. The lead's own
    send on its approval passes, an edit of the rules since or another recipient unconfirmed notwithstanding."""
    metadata = getattr(held[0], "task_metadata", None)
    if not isinstance(metadata, Mapping) or _switched(held):
        return None
    lead = _ruled(metadata)
    if lead is not None:
        admitted = _admitted(lead, metadata)
        if not (admitted and _own(lead, held)):
            state = _profile()[0]
            if state in _LOST:
                return True, _LOST[state]
            if state == "off" or not admitted:  # no model of this work runs on what is gone
                return True, "off" if state == "off" else "changed"
    if keeps_local(held[0], held[1], held[2]):
        return False, "local"
    return None


def _verdict(found: tuple, held: tuple) -> tuple:
    """``(code, words)`` of a refusal: ``llm_attempt.ROUTING_WITHHELD`` or ``ROUTING_REFUSED``, and my human's words."""
    from ouroboros.llm_attempt import ROUTING_REFUSED, ROUTING_WITHHELD
    from ouroboros.model_slots import local_lane_label

    withheld, kind = found
    return (ROUTING_WITHHELD if withheld else ROUTING_REFUSED,
            _SEND_WORDS[kind].format(model=local_lane_label(held[1], held[2]) or "This model") + _START_SEPARATE)


def _refuse(found: tuple, held: tuple, cause: Optional[BaseException] = None) -> None:
    """Refuse ``held`` typed ($0, ``llm_attempt.RoutingRefusal``). A Stop, a Pause or this work's spent window decides
    first, as it would a moment later (``require_physical_dispatch_window``)."""
    from ouroboros.llm_attempt import RoutingRefusal, require_physical_dispatch_window

    require_physical_dispatch_window()
    raise RoutingRefusal(*_verdict(found, held)) from cause


class _Admission:
    """A queue wait's re-admission of a send these rules admitted (``physical_attempt_context
    .with_queue_wait_admission``): their check once more, then the caller's own check it wraps. Read only."""

    def __init__(self, held: tuple, then: Any = None):
        self.held, self.then = held, then

    def for_send(self, sent: Any) -> "_Admission":
        """A request prepared anew in the same attempt keeps this send's rules and takes the wrapped check's own."""
        return _Admission(self.held, self.then.for_send(sent) if callable(getattr(self.then, "for_send", None))
                          else self.then)

    def __call__(self) -> None:
        if found := _refusal(self.held):
            _refuse(found, self.held)
        if self.then is not None:
            self.then()


@contextmanager
def helper_send() -> Iterator[None]:
    """A call inside a send these rules admitted that is not that send (a caption prepared for it, or a request
    prepared anew on another route): it keeps its own authorization, never that send's pin, its re-admission or the
    facts its later gates read (``refuse_in_flight``)."""
    from ouroboros.physical_attempt_context import queue_wait_admission, with_queue_wait_admission
    from ouroboros.routing_policy import unpinned

    with ExitStack() as stack:
        stack.enter_context(unpinned())
        if _HELD.get() is not None:
            stack.callback(_HELD.reset, _HELD.set(None))
        if isinstance(current := queue_wait_admission(), _Admission):
            stack.enter_context(with_queue_wait_admission(current.then))
        yield


@contextmanager
def lead_send(tool_ctx: Any, model: Any, use_local: Any, scope: Any, *, role: str = "") -> Iterator[None]:
    """One physical send's work-route ``scope`` (``loop_llm_call._main_work_route_scope``; ``role``: its own
    ``model_role``). For work the rules speak for (a lead they chose, or local-only rules) the send is checked before
    anything is prepared, again after a queue wait and, on a server engine, at its own gates up to its first create
    (``refuse_in_flight``). A refusal is typed and unsent (``llm_attempt.RoutingRefusal``, $0): lost consent (``_refusal``,
    the lead's approval gone among it) is the host's veto over every model of the round; local-only rules leave the
    configured fallback its own authorization. The chosen lead's own send passes ``routing_policy.lead_dispatch``: the
    approval it was chosen under, pinned for this send alone; another recipient met where it leaves
    (``llm_attempt.recipient_refused``) is lost consent. A gate's refusal another error wrapped before dispatch leaves
    here as the refusal it was (``_gate``). My human's switch on the wait card keeps its own recipient. Any other work's
    send keeps its own authorization, unchecked here."""
    metadata = getattr(tool_ctx, "task_metadata", None)
    pinned, held = False, None
    with ExitStack() as stack:
        stack.enter_context(helper_send())  # an enclosing send's pin, re-admission and facts are not this send's
        if (lead := _ruled(metadata)) is not None or here_only(tool_ctx):
            from ouroboros.model_wait import current_model_wait
            from ouroboros.physical_attempt_context import queue_wait_admission, with_queue_wait_admission

            held = (tool_ctx, str(model or "").strip(), bool(use_local), str(role or ""), current_model_wait())
            if found := _refusal(held):
                _refuse(found, held)
            if _own(lead, held) and not _switched(held):
                from ouroboros.routing_policy import lead_dispatch

                try:
                    stack.enter_context(lead_dispatch(lead["model"], lead["use_local"],
                                                      str(metadata.get(APPROVAL_KEY) or "")))
                except (OSError, ValueError, RuntimeError) as exc:  # its recipient is not the approved one now
                    _refuse(_refusal(held) or (True, "recipient"), held, exc)
                pinned = True
            stack.callback(_HELD.reset, _HELD.set(held))
            stack.enter_context(with_queue_wait_admission(_Admission(held, queue_wait_admission())))
        stack.enter_context(scope)
        try:
            yield
        except Exception as exc:
            if held is not None and (gate := _gate(exc)) is not None:  # wrapped before dispatch: typed as it was
                from ouroboros.llm_attempt import RoutingRefusal

                raise RoutingRefusal(gate.code, gate.presend_guidance) from exc
            from ouroboros.llm_attempt import recipient_refused

            # Another recipient than the confirmed one, refused unsent where the pinned send leaves (an API target's
            # connection, endpoint, account or SDK environment, a server engine's store, tunnel or source), on the
            # error or its explicit cause; a helper's refusal inside it, on its own role, is the helper's own.
            if not (pinned and recipient_refused(exc, held[3], route_choice.LEAD_ROLE)):
                raise
            _refuse(_refusal(held) or (True, "recipient"), held, exc)


def _gate(exc: BaseException) -> Optional[BaseException]:
    """This send's own gate refusal (``refuse_in_flight``) that another error wraps on its explicit causes (a physical
    attempt's preparation failure before dispatch, ``usage_accounting._pre_dispatch_failure``), None when ``exc``
    states it itself or carries none: an ordinary failure stays its own."""
    from ouroboros.llm_attempt import ROUTING_REFUSED, ROUTING_WITHHELD
    from ouroboros.transport_custody import transport_exception_cause

    seen, cause = {id(exc)}, transport_exception_cause(exc)
    if getattr(exc, "code", "") in (ROUTING_WITHHELD, ROUTING_REFUSED):
        return None
    while isinstance(cause, BaseException) and id(cause) not in seen:
        if getattr(cause, "code", "") in (ROUTING_WITHHELD, ROUTING_REFUSED) and getattr(cause, "presend_guidance", ""):
            return cause
        seen.add(id(cause))
        cause = transport_exception_cause(cause)
    return None


def refuse_in_flight(refusal: Callable[[dict], BaseException]) -> None:
    """A server engine's own gates (``llm_claudexor``'s control check: as it reaches the engine, before the upload, in
    and after its queue wait, before its first create) ask this work's rules once more about the send in flight
    (``lead_send``): a refusal raises the engine's own not-dispatched error, which ``refusal`` builds from the problem,
    with my human's words. Nothing for a send the rules do not speak for, or admit now."""
    held = _HELD.get()
    if held is not None and (found := _refusal(held)):
        code, words = _verdict(found, held)
        error = refusal({"code": code, "message": words})
        error.presend_guidance = words
        raise error


def carried(predecessor: Mapping) -> dict:
    """What a Continue's successor keeps of the same work's routing (``continuation_admission``), never asked again:
    its decision, with the approval a ruled lead's sends stand on and the revision its router was asked under (the
    predecessor's mark, else the one it carried itself); its very halt; ``unavailable`` after an ask of unknown
    outcome. Else its intent, still undecided. ``{}`` for work the rules do not route, and for work my human chose the
    model of (their lead carries on)."""
    held = predecessor.get("metadata") if isinstance(predecessor.get("metadata"), Mapping) else {}
    it, mark, approval = intent(held) or {}, predecessor.get(MARK_KEY), held.get(APPROVAL_KEY)
    found = predecessor.get(RESULT_KEY) if isinstance(predecessor.get(RESULT_KEY), Mapping) else {}
    halt = predecessor.get(HALT_KEY) if isinstance(predecessor.get(HALT_KEY), Mapping) else it.get("halt")
    if (not it and not found) or (owner_act(predecessor) and not (halt and halt.get("kind") == "stopped")):
        return {}
    facts = {key: True for key in ("policy_absent", "local_only") if it.get(key)}
    if predecessor.get(LOCAL_KEY) is True:
        facts["local_only"] = True
    revision = mark.get("revision") if isinstance(mark, Mapping) else held.get(REVISION_KEY)
    if halt:
        kind = str(halt.get("kind")) if halt.get("kind") in _HALTS else "unrecorded"
        kept = {"carried": _result("unavailable", "", _WORDS[kind]),
                "halt": {"kind": kind, "detail": str(halt.get("detail") or "")}}
    elif found.get("status") in STATUSES and found.get("model"):
        kept = {"carried": _result(str(found["status"]), str(found["model"]), str(found.get("reason") or ""))}
    elif "carried" in it and not found:  # a successor that never settled what it carried carries it on
        kept = {"carried": it["carried"]}
    elif isinstance(mark, Mapping) or (it.get("decided") and not found):  # the router may have been asked: never again
        kept = {"carried": _result("unavailable", "", _WORDS["unknown"])}
    else:
        return {INTENT_KEY: {**{key: value for key, value in it.items() if key in ("revision", "room", "inherited")},
                             **facts}}
    return {INTENT_KEY: {"decided": kept["carried"]["status"], **kept, **facts},
            **({REVISION_KEY: revision} if isinstance(revision, str) and revision else {}),
            **({APPROVAL_KEY: approval} if isinstance(approval, str) and approval and not halt else {})}


def _document(root: Any, task_id: str) -> Optional[dict]:
    """The task document as stored, with its own top-level fields ({} without one), None when it cannot be read."""
    return _patch(root, task_id, lambda row: None) if task_id else None


def _patch(root: Any, task_id: str, mutate: Callable[[dict], Optional[dict]]) -> Optional[dict]:
    """The document after ``mutate`` (None from it leaves it as it stands), None when it could not be written."""
    from ouroboros.task_store import patch_document

    try:
        stored = patch_document(root, task_id, lambda row: mutate(dict(row)) if row else None)
    except Exception:
        log.warning("Routing decision of %s not recorded", task_id, exc_info=True)
        return None
    return dict(stored) if isinstance(stored, Mapping) else None


def _lead(row: Optional[Mapping]) -> Optional[dict]:
    return route_choice.lead_snapshot(((row or {}).get("metadata") or {}).get(route_choice.LEAD_KEY))


def work_choice(lead: Optional[Mapping]) -> bool:
    """A lead my human chose for this very work: their model, one their words or press chose, or their own Follow of
    Main. Only their next act changes it. A room's or Main's model the work merely inherited is none."""
    return bool(lead) and (lead.get("source") in _OWNER_ACTS or lead.get("chosen") is True)


def owner_act(row: Optional[Mapping]) -> bool:
    """My human chose this work's model (``owner_model``: the act's receipt is durable on the document, and its lead
    is theirs: their own model, one their cited words chose, or an explicit Follow of Main; never my own choice,
    ``own``). Return and wait happen only on running work, and work runs without a routing record only on their act."""
    act = (row or {}).get("owner_model")
    request_id = act.get("request_id") if isinstance(act, Mapping) else None
    if not isinstance(request_id, str) or request_id not in (act.get("receipts") or {}) or act.get("own") is True:
        return False
    lead = _lead(row)
    if lead and lead["source"] in _OWNER_ACTS:
        return True
    if not lead or lead["source"] != "main":
        return False
    if act.get("action") == "follow":
        return True
    from ouroboros.owner_model import primary_choice_id

    return act.get("action") in ("return", "wait") and (
        bool(primary_choice_id(act)) or not isinstance(row.get(RESULT_KEY), Mapping))


def _result(status: str, model: str, reason: str) -> dict:
    return {"status": status, "model": model, "reason": reason}


def _adopt(ctx: Any, metadata: dict, row: Mapping) -> None:
    """Carry the document's lead (my human's act, or a decision that stands) and its decision on this attempt. My
    human's act leaves the rules nothing to hold this work to: no local-only fact, and no intent before a decision."""
    from ouroboros.remote_recipients import STARTED_KEY

    held = dict(row.get("metadata") or {})
    for key in (route_choice.LEAD_KEY, STARTED_KEY, APPROVAL_KEY):
        if key in held:
            metadata[key] = held[key]
        elif key != route_choice.LEAD_KEY:
            metadata.pop(key, None)
    result, mark, owner = row.get(RESULT_KEY), row.get(MARK_KEY), owner_act(row)
    if not (isinstance(result, Mapping) and result.get("status") in STATUSES and result.get("model")):
        if owner:
            metadata.pop(INTENT_KEY, None)  # they chose before the rules did: nothing of the rules stays
        return
    ctx.model_routing_result = dict(result)
    kept = {key: value for key, value in dict(metadata.get(INTENT_KEY) or {}).items() if key != "local_only"}
    local = {"local_only": True} if row.get(LOCAL_KEY) is True and not owner else {}
    metadata[INTENT_KEY] = {**kept, "decided": str(result["status"]), **local}
    if isinstance(mark, Mapping) and isinstance(mark.get("revision"), str):
        metadata[REVISION_KEY] = mark["revision"]


def _opening(task: Mapping, metadata: Mapping) -> tuple:
    """``(model, local)`` the admitted carrier opens on, as ``usage_admission.task_route`` resolves it."""
    from types import SimpleNamespace

    from ouroboros.provider_models import provider_for_model

    probe = SimpleNamespace(task_metadata=dict(metadata), primary_route=None)
    route_choice.bind_task_route(probe, probe.task_metadata, presence=False,
                                 admission_author=task.get("admission_author"))
    model, local, _ = route_choice.open_route(probe, None)
    return model, provider_for_model(model, use_local=local) == "local"


def _profile() -> tuple:
    """``routing_policy.active_profile()`` now: ``(state, confirmed policy or None)``; unreadable if it cannot say."""
    try:
        from ouroboros.routing_policy import active_profile

        return active_profile()
    except Exception:
        log.warning("Routing rules unreadable", exc_info=True)
        return "unreadable", None


def _code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    return code if isinstance(code, str) and code else "failed"


class _Decision:
    """One attempt's settlement of its work's intent on the task document."""

    def __init__(self, ctx: Any, task: Mapping, metadata: dict, it: dict):
        from ouroboros.tool_access_paths import canonical_data_root

        self.ctx, self.task, self.metadata, self.it = ctx, task, metadata, it
        self.root = canonical_data_root(ctx)
        self.task_id = str(getattr(ctx, "task_id", "") or task.get("id") or "")
        self.admitted = route_choice.lead_snapshot(metadata.get(route_choice.LEAD_KEY))
        self.local_only, self.token = bool(it.get("local_only")), ""

    def steered(self, row: Optional[Mapping]) -> bool:
        """My human chose this work's model (``owner_act``): their act stands, before admission or meanwhile."""
        return owner_act(row)

    def facts(self) -> dict:
        """The document-only facts every record of this decision keeps (the local-only rules it was routed under)."""
        return {LOCAL_KEY: True} if self.local_only else {}

    def finish(self, result: dict) -> None:
        self.ctx.model_routing_result = result
        self.metadata[INTENT_KEY] = {**self.it, "decided": result["status"],
                                     **({"local_only": True} if self.local_only else {})}

    def halt(self, kind: str, detail: str = "") -> Optional[dict]:
        """End the turn without a model, recorded (``HALT_KEY``) so a later attempt ends the same way. My human's model
        act for this work meanwhile stands over it (None: that lead runs), except over a Stop."""
        result, stop = _result("unavailable", "", _WORDS[kind]), kind == "stopped"
        held = _patch(self.root, self.task_id, lambda row: None if self.steered(row) and not stop else {
            **row, RESULT_KEY: result, HALT_KEY: {"kind": kind, "detail": str(detail or "")}, **self.facts()})
        if self.steered(held) and not stop:
            _adopt(self.ctx, self.metadata, held)
            return None
        self.finish(result)
        return {"kind": kind, "detail": detail, "result": result}

    def again(self, row: Mapping) -> dict:
        """An earlier attempt's halt, the same way again: no router and no other model."""
        stored = row[HALT_KEY]
        kind = str(stored.get("kind") or "")
        kind = kind if kind in _HALTS else "unrecorded"
        found = row.get(RESULT_KEY) if isinstance(row.get(RESULT_KEY), Mapping) else {}
        result = _result("unavailable", "", str(found.get("reason") or _WORDS[kind]))
        self.finish(result)
        return {"kind": kind, "detail": str(stored.get("detail") or ""), "result": result}

    def keep(self, result: dict) -> Optional[dict]:
        """A Continue's successor keeps the same work's decision: a chosen lead as carried (its sends stand on the
        carried approval), an ``unavailable`` one as a fallback is. Never asked again."""
        if result["status"] == "unavailable":
            return self.fallback(result["reason"])
        return self.record(result)

    def record(self, result: dict) -> Optional[dict]:
        """Write ``result`` without a new lead; only a document that holds it lets the work go on."""
        held = _patch(self.root, self.task_id, lambda row: None if self.steered(row) else {
            **row, RESULT_KEY: result, **self.facts()})
        if self.steered(held):
            _adopt(self.ctx, self.metadata, held)
            return None
        if held is None or held.get(RESULT_KEY) != result:
            return self.halt("unrecorded")
        self.finish(result)
        return None

    def fallback(self, why: str, *, checked: bool = False) -> Optional[dict]:
        """``unavailable``: the admitted ordinary carrier runs, if it may: never while the rules are unread or a
        recipient they need is unconfirmed (lost consent halts; ``checked``: the caller just read that), never to the
        cloud for local-only rules."""
        if not (checked or self.it.get("policy_absent")):
            state = _profile()[0]
            if state in _LOST:
                return self.halt(_LOST[state], state)
        try:
            model, local = _opening(self.task, self.metadata)
        except Exception:
            log.warning("Ordinary route of %s unreadable after its routing rules", self.task_id, exc_info=True)
            return self.halt("local" if self.local_only else "unrecorded")
        if self.local_only and not local:
            return self.halt("local")
        return self.record(_result("unavailable", model, why))

    def settle(self, option: Mapping, status: str, reason: str, approval: str) -> Optional[dict]:
        """Record the chosen lead with its result and the approval it was chosen under; only a document that holds
        exactly them lets it run."""
        from ouroboros.remote_recipients import STARTED_KEY

        lead = {"source": SOURCE, "model": option["model"], "use_local": option["use_local"]}
        result = _result(status, option["model"], reason)
        moved = self.admitted is None or (self.admitted.get("model"), self.admitted.get("use_local")) != (
            lead["model"], lead["use_local"])

        def mutate(row: dict) -> Optional[dict]:
            if self.steered(row) or (row.get(MARK_KEY) or {}).get("token") != self.token:
                return None
            metadata = {**dict(row.get("metadata") or {}), route_choice.LEAD_KEY: lead, APPROVAL_KEY: approval}
            if moved:  # the ordinary start stamp never speaks for another route (``lead_dispatch`` gates this one)
                metadata.pop(STARTED_KEY, None)
            return {**row, "metadata": metadata, RESULT_KEY: result, **self.facts()}

        held = _patch(self.root, self.task_id, mutate)
        if self.steered(held):
            _adopt(self.ctx, self.metadata, held)
            return None
        if (held is None or held.get(RESULT_KEY) != result or _lead(held) != route_choice.lead_snapshot(lead)
                or (held.get("metadata") or {}).get(APPROVAL_KEY) != approval):
            return self.halt("unrecorded")
        self.metadata[route_choice.LEAD_KEY], self.metadata[APPROVAL_KEY] = lead, approval
        if moved:
            self.metadata.pop(STARTED_KEY, None)
        self.finish(result)
        return None

    def mark(self, revision: str) -> str:
        """Write the dispatch mark; "" when it stands, else the outcome ("unknown", "steered", "unrecorded")."""
        self.token = f"{self.task_id}:{getattr(self.ctx, 'task_attempt', None) or 1}:{uuid.uuid4().hex[:12]}"
        mark = {"token": self.token, "revision": revision}

        def mutate(row: dict) -> Optional[dict]:
            decided = (row.get(RESULT_KEY) or {}).get("model") if isinstance(row.get(RESULT_KEY), Mapping) else None
            if row.get(MARK_KEY) or decided or row.get(HALT_KEY) or self.steered(row):
                return None
            return {**row, MARK_KEY: mark, **self.facts()}

        held = _patch(self.root, self.task_id, mutate)
        if self.steered(held):
            return "steered"
        if held is not None and held.get(MARK_KEY) == mark:
            return ""
        return "unknown" if held and held.get(MARK_KEY) else "unrecorded"


def decide(ctx: Any, task: Mapping, metadata: dict) -> Optional[dict]:
    """Settle this work's routing intent once, before its route binds. None goes on (``metadata`` carries the lead it
    starts on, ``ctx.model_routing_result`` the decision); a dict is the halt the turn ends with (``halt_terminal``)."""
    it = intent(metadata)
    if (it is None or task.get("_presence_turn") or getattr(ctx, "task_depth", 0)
            or str(metadata.get("delegation_role") or "").lower() == "subagent"):
        return None
    run = _Decision(ctx, task, metadata, it)
    row = _document(run.root, run.task_id)
    if row is None:
        return run.halt("unrecorded")
    result, stored = row.get(RESULT_KEY), row.get(HALT_KEY) if isinstance(row.get(HALT_KEY), Mapping) else None
    halted = stored or it.get("halt")
    if not (halted and halted.get("kind") == "stopped") and (
            run.steered(row) or (isinstance(result, Mapping) and result.get("model"))):
        _adopt(ctx, metadata, row)  # my human's act, or an earlier attempt's decision
        return None
    run.local_only = bool(run.local_only or row.get(LOCAL_KEY) is True
                          or (not it.get("policy_absent") and saved_local_only(None)))
    if stored:
        return run.again(row)  # an earlier attempt's halt stands until my human's own model act (a Stop, always)
    if halted:  # a Continue's predecessor ended on it: so does this one, recorded on its own document
        return run.halt(halted["kind"], halted.get("detail", ""))
    if "carried" in it:
        return run.keep(it["carried"])  # a Continue keeps the same work's decision
    if run.admitted and it.get("inherited") and run.admitted["source"] == "room" and not run.admitted.get("copied"):
        metadata.pop(INTENT_KEY, None)  # the destination room bound a model of its own by admission: it outranks
        return None
    from ouroboros.extension_routing import model_router_publication
    from ouroboros.work_sources import open_work_sources

    with route_choice.live_route_scope():
        state, policy = ("off", None) if it.get("policy_absent") else _profile()
        if state in _LOST:  # the rules unread now, or a recipient they need unconfirmed: no other model
            return run.halt(_LOST[state], state)
        now, left = time.monotonic(), _time_left(ctx, task)
        if left is not None and left <= 0:  # this work's own time is spent
            return run.record(_result("unavailable", "", _WORDS["expired"]))
        if row.get(MARK_KEY):  # an earlier dispatch's outcome is unknown: never again
            return run.fallback(_WORDS["unknown"], checked=True)
        if it.get("room") and it["room"] != str(task.get("project_id") or metadata.get("project_id") or ""):
            return run.fallback(_WORDS["room"], checked=True)
        if policy is None:
            return run.fallback(_WORDS["off_at_admission" if it.get("policy_absent") else "off"], checked=True)
        current = _revision(None)
        if not current:
            return run.halt("unread")
        if not (accepted := it.get("revision")) or accepted != current:
            return run.fallback(_WORDS["changed" if accepted else "unbound"], checked=True)
        evaluator = {**policy["evaluator"], "reads": policy["reads"]}  # active_profile confirmed this exact snapshot
    if _pays(task, evaluator):
        return run.fallback(_WORDS["limit"])
    publication = model_router_publication(policy["router"])
    if publication is None:
        return run.fallback(_WORDS["router"].format(code="not_found"))
    try:
        reads = evaluator["reads"] if "read_sources" in publication["permissions"] else ()
        sources = open_work_sources(task, ctx=ctx, reads=list(reads))
    except Exception:
        log.warning("Work sources unavailable to the router of %s", run.task_id, exc_info=True)
        return run.fallback(_WORDS["sources"])
    return _ask(run, policy, current, evaluator, sources, now + min(DECISION_DEADLINE_SEC, (
        DECISION_DEADLINE_SEC if left is None else left)), publication=publication)


def _ask(run: _Decision, policy: Mapping, revision: str, evaluator: Mapping, sources: Any,
         deadline: float, *, publication: Mapping) -> Optional[dict]:
    """Mark the dispatch, ask the router once by ``deadline`` (monotonic: its own bound or this work's remaining
    time, the nearer, which ``extension_routing`` enforces), check the answer again after it, record the lead."""
    from ouroboros import routing_policy
    from ouroboros.contracts.model_routing import MODEL_ROUTE_SCHEMA

    available = _availability(routing_policy, revision)  # one snapshot under exactly this revision
    paid = _paid(run.task, policy["options"])  # at a reached global limit, a model known to be paid is not offered
    options = []
    for option in policy["options"]:
        why = "Not confirmed now." if available.get(option["id"]) is not True else _PAID if option["id"] in paid else ""
        options.append({**option, "available": not why, "reason": why})
    default = next(option for option in options if option["id"] == policy["default"])
    request = {**dict(getattr(sources, "request", None) or {}), "schema": MODEL_ROUTE_SCHEMA, "rules": policy["rules"],
               "model": {"name": str(evaluator.get("model") or ""), "context_tokens": _window(evaluator)},
               "default": default["id"],
               "options": [{"id": option["id"], "name": option["name"], "model": option["model"],
                            "local": option["use_local"], "available": option["available"],
                            "reason": option["reason"]} for option in options]}
    if outcome := run.mark(revision):
        if outcome == "steered":
            _adopt(run.ctx, run.metadata, _document(run.root, run.task_id) or {})
            return None
        return run.fallback(_WORDS["unknown"]) if outcome == "unknown" else run.halt("unrecorded")
    run.metadata[REVISION_KEY] = revision
    try:
        from ouroboros.extension_routing import dispatch_model_router

        answer = dispatch_model_router(run.ctx, policy["router"], request, sources=sources, deadline=deadline,
                                       publication=publication)
    except Exception as exc:
        code = _code(exc)
        if code in ("stopped", "recipient_unconfirmed"):
            return run.halt("stopped" if code == "stopped" else "consent", code)
        if code == "deadline" and (left := _time_left(run.ctx, run.task)) is not None and left <= 0:
            return run.record(_result("unavailable", "", _WORDS["expired"]))  # this work's time, not the router's
        log.info("Router of %s refused (%s); its ordinary model runs", run.task_id, code)
        return run.fallback(_WORDS[code] if code in ("deadline", "budget", "context_overflow")
                            else _WORDS["router"].format(code=code))
    chosen = next((option for option in options if answer and option["id"] == answer.get("option")), default)
    approval = _approval(chosen)  # read before the revision below confirms it: both of the policy the router saw
    try:
        changed = routing_policy.policy_revision() != revision
    except Exception:
        changed = True
    if changed:
        return run.fallback(_WORDS["changed"])
    if not approval:  # its agreement is gone since: no other model takes its place
        return run.halt("consent", "lead")
    if answer is None:  # at a reached limit a paid default is no choice of the router's: the ordinary carrier runs
        return (run.fallback(_WORDS["paid_default"]) if _paid(run.task, (default,))
                else run.settle(chosen, "default", _WORDS["abstained"], approval))
    return run.settle(chosen, "selected", answer["reason"], approval)


def _availability(routing_policy: Any, revision: str) -> Mapping:
    """``{option id: bool}`` of the options' recipients in one read under exactly ``revision``; {} offers none."""
    try:
        found = routing_policy.option_availability(revision)
    except Exception:
        log.warning("Routing options unreadable; none is offered as available", exc_info=True)
        return {}
    return found if isinstance(found, Mapping) else {}


def _approval(option: Mapping) -> str:
    """The approval a lead on ``option``'s route stands on now (``routing_policy.lead_approval``), "" without one."""
    try:
        from ouroboros.routing_policy import lead_approval

        return str(lead_approval({"model": option["model"], "use_local": option["use_local"]}) or "")
    except Exception:
        log.warning("Routing approval of %s unreadable; none stands", option.get("model"), exc_info=True)
        return ""


def _window(evaluator: Mapping) -> Optional[int]:
    """The router model's usable context window from evidence already held for its exact route (as
    ``llm_helper_window`` reads it: no server is asked), None for a model on this computer, an engine, or no record."""
    if evaluator.get("use_local"):
        return None
    try:
        from ouroboros.llm_helper_window import cached_helper_window
        from ouroboros.llm_routing import resolve_target

        target = resolve_target(str(evaluator.get("model") or ""))
        if target.get("provider") != "local" and (window := cached_helper_window(target, publish=False)) is not None:
            return window[0].usable
    except Exception:
        log.debug("Router window unknown before routing", exc_info=True)
    return None


def _time_left(ctx: Any, task: Mapping) -> Optional[float]:
    """Seconds this work may still run, as its own sends read them: its execution window (``model_wait``: the bound
    owner's clock, else the context's carriers) and its calendar deadlines, the nearest; None when nothing bounds it
    or it cannot be read (the router keeps its own bound, and each send meets the work's window)."""
    try:
        from ouroboros.deadline_utils import seconds_until
        from ouroboros.model_wait import execution_window_remaining_for_context

        metadata = getattr(ctx, "task_metadata", None)
        contract = task.get("task_contract")
        calendar = (task.get("deadline_at"), metadata.get("deadline_at") if isinstance(metadata, Mapping) else None,
                    contract.get("deadline_at") if isinstance(contract, Mapping) else None)
        found = [execution_window_remaining_for_context(ctx), *(seconds_until(value) for value in calendar if value)]
    except Exception:
        log.debug("This work's window is unreadable before routing", exc_info=True)
        return None
    known = [float(value) for value in found if value is not None]
    return min(known) if known else None


def _paid(task: Mapping, options: Iterable[Mapping]) -> set:
    """The ids of ``options`` whose model would need paid admission at the reached global limit, by the budget's own
    reading (``usage_admission.global_limit_refusals``: the money first, a tariff only at a reached limit). An option
    whose route does not resolve, or an unreadable answer, is left to its own first call's reservation."""
    try:
        from ouroboros.usage_admission import global_limit_refusals, task_route
        from ouroboros.usage_origin import payer_root

        routes = {}
        for option in options:
            try:
                routes[option["id"]] = task_route(_on(task, option))
            except Exception:
                log.debug("Routing option %s does not resolve before routing", option.get("id"), exc_info=True)
        found = global_limit_refusals(routes, root=payer_root(task), read="fetch") if routes else {}
    except Exception:
        log.debug("Option admission unreadable before routing", exc_info=True)
        return set()
    return {key for key, refused in found.items() if refused is True}


def _pays(task: Mapping, evaluator: Mapping) -> bool:
    """Whether the router's own first call needs paid admission at a reached global limit (then the ordinary carrier
    runs without paying for a router). An unreadable answer leaves it to that call's own reservation."""
    try:
        from ouroboros.usage_admission import needs_paid_admission
        from ouroboros.usage_origin import payer_root

        return needs_paid_admission(_evaluator_route(evaluator), root=payer_root(task))
    except Exception:
        log.debug("Router admission unreadable before routing", exc_info=True)
        return False


def halt_terminal(halt: Mapping) -> tuple:
    """``(text, usage)`` of the host notice a halted turn ends with; its usage carries the decision."""
    from ouroboros.host_notice import phrase
    from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_NOTICE

    code, words, status = _HALTS[halt["kind"]]
    text, meta = phrase(code, words, details=str(halt.get("detail") or ""))
    return text, {"terminal_origin": TERMINAL_ORIGIN_HOST_NOTICE, "execution_status": status, "reason_code": code,
                  "host_notice_row": {"text": text, "record": text, **meta}, RESULT_KEY: dict(halt["result"])}
