"""Session task/request preparation shared by first-send sizing and dispatch.

This module checks send admission after dispatch's lookup. Oversized text can
be stored as exact sources; this module never starts, waits or collects a run.
"""
from __future__ import annotations

import copy
import json
import hashlib
import logging
import math
import subprocess
import uuid
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ouroboros.deadline_utils import bounded_seconds
from ouroboros.delegate_start_instructions import HOST_FACTS_INSTRUCTION, SHARED_ENVIRONMENT_INSTRUCTION
from ouroboros.launch_roots import packaged_body
from ouroboros.review_copy_write import TIME_OVER, CopyWatch
from ouroboros.route_spec import is_model_context_selector
from ouroboros.triad_review import default_output_contract, request_output_shape


def render_review_session_prompt(request: Any, slot: Any, task: str) -> str:
    """The session wrapper, shared by source preparation's exact first-send measurement."""
    shape = request_output_shape(request)
    contract = str((request.policy or {}).get("output_contract") or "") or default_output_contract(shape)
    if shape not in ("report", "plan_reply"):
        contract += ("\nA contract-clean final after a background event covers the whole assigned review; any other "
                     "final is read together with your earlier report. Restate the full conclusion if you replace it; "
                     "label a correction to only one part as partial.")
    access = str(getattr(slot, "session_access", "") or "readonly")
    return "\n".join((
        ("You are an independent Ouroboros reviewer slot running as a read-only agent session."
         if access == "readonly" else
         f"You are an independent Ouroboros reviewer slot running as an agent session with {access} "
         "technical access in a private checking folder.")
        + HOST_FACTS_INSTRUCTION,  # an agent session has a shell HOME; the raw API reviewer prompt does not
        SHARED_ENVIRONMENT_INSTRUCTION,
        f"Surface: {request.surface}", f"Role hint: {slot.role_hint or 'general reviewer'}", "", task, "",
        "OUTPUT CONTRACT (your host parses this structurally):",
        contract + "\nThis contract governs the unwrapped substantive deliverable; emit any host-required transport metadata outside it exactly as separately instructed.",
        f"Slot: {slot.slot_id}",
    ))


# Claudexor through 6.13.0 uses the same 10 MiB HTTP body limit to create or look up runs and thread
# turns. Its catalog only declares some harnesses' text limits. Recheck all four routes at an engine
# pin: too high brings back HTTP 413 for busy rooms; too low sends more of the discussion by file.
# ``delegate_accepted.decide_unclaimed`` uses this bound to prove a larger request was never accepted:
# before lowering it here, give that proof a bound of its own.
ENGINE_POST_BODY_BYTES = 10 * 1024 * 1024
# What a turn's body carries beside its prompt and instructions: options, paths, the execution grant, a schema.
_POST_OPTIONS_BYTES = 64 * 1024
# A writable seat's instructions are written at dispatch from its own copy (``review_checking.session_checking``), so
# a layout made earlier keeps room for them: about 6,000 characters on a frozen tree of this repository
# (2026-12-17), and some 200 more for each attached exhibit.
_WRITABLE_INSTRUCTION_CHARS = 16_000


def session_instruction_chars(slot: Any) -> int:
    """The share of a session seat's turn text its instructions take, known before dispatch: the read-only text's
    own length, or the room kept for a writable seat's."""
    from ouroboros.review_checking import writable_seat

    return _kept_instruction_chars(writable_seat(slot))


def _kept_instruction_chars(writable: bool) -> int:
    from ouroboros.review_execution import _REVIEW_SESSION_INSTRUCTIONS

    return _WRITABLE_INSTRUCTION_CHARS if writable else len(_REVIEW_SESSION_INSTRUCTIONS)


def _post_body(body: Dict[str, Any]) -> bytes:
    """The JSON body exactly as the gateway's client encodes it; encoded only, never sent."""
    import httpx

    return httpx.Request("POST", "http://localhost/", json=body).content


def session_post_bytes(prompt: str, instruction_chars: int) -> int:
    """Layout estimate only. Dispatch measures the final body, including the actual instructions and options."""
    return len(_post_body({"prompt": prompt})) + instruction_chars + _POST_OPTIONS_BYTES


def measure_local_start(body: dict, facts: dict, *, plan: bool) -> int:
    """Record the Plan POST or ordinary prepared JSON. Return an upper bound in bytes, exact on overflow."""
    if plan:
        from ouroboros.review_thread_continuity import thread_turn_request

        wire = _post_body(thread_turn_request(body) if body.get("_use_thread") or body.get("_thread_id") else body)
        chars, size = len(wire.decode("utf-8")), len(wire)
    else:
        text = json.dumps(body, ensure_ascii=False)
        chars, size = len(text), len(text.encode("utf-8"))
    facts.update(first_send_chars=chars, first_send_bytes=size)
    return len(_post_body(body)) if not plan and size > ENGINE_POST_BODY_BYTES else size


def session_material(surface: str, contract: str, schema: Any, accesses: Any) -> list:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): an agent-session seat's wrapper
    over a placeholder task for each seated access: the work-order frame with ``contract``, the read-only system
    instructions or the checking copy's, the answer ``schema`` and the paged-turn pointers. The host and environment
    facts every delegated run shares are not review text and are left out."""
    from types import SimpleNamespace

    from ouroboros.review_checking import checking_material
    from ouroboros.review_execution import _REVIEW_SESSION_INSTRUCTIONS
    from ouroboros.tools.review_brief_coupling import paged_review_text
    from ouroboros.tools.review_multi_model import TRIAD_ROLE_HINT

    source = {"session_relative_path": "⟨path⟩", "sha256": "⟨sha⟩"}
    material = [json.dumps(schema, sort_keys=True), *(paged_review_text("⟨text⟩", source, label=f"review {key}",
                                                                        delegated=True) for key in ("prompt", "instructions"))]
    for access in sorted(set(accesses)):
        prompt = render_review_session_prompt(SimpleNamespace(surface=surface, policy={"output_contract": contract}),
                                              SimpleNamespace(role_hint=TRIAD_ROLE_HINT, slot_id="⟨slot⟩", session_access=access),
                                              "⟨task⟩")
        material += [prompt.replace(HOST_FACTS_INSTRUCTION, "").replace(SHARED_ENVIRONMENT_INSTRUCTION, ""),
                     *([_REVIEW_SESSION_INSTRUCTIONS] if access == "readonly" else [
                         *checking_material(), *(_ENVIRONMENT_NOTE["note"].format(where=where) for where in (
                             _ENVIRONMENT_NOTE["scratch"].format(scratch="⟨scratch⟩"), _ENVIRONMENT_NOTE["outside"]))])]
    return material


def seat_service_directories(gateway: Any, route_id: str, shape: Any, data_root: Any, task_id: str,
                             operation_id: str, area: str, thread_seat: str = "", *, capabilities: Any = None) -> Any:
    """What a writable seat may write outside its copy (``workspace_preflight.session_service_directories``):
    one run's short scratch is held by the seat's own home beside the copy it serves (its record is
    ``<home>/session_scratch_owners/seat-<home>/scratch.json``, released with the copy, never waiting for
    the task: #2706, and the Skills-page and marketplace pseudo task ids hold nothing: #2707), and granted,
    or at full access only named. A sticky thread's turns carry only geometry
    (``start_review_thread_turn``), so its seat gets none."""
    from ouroboros.review_checking import seat_dir
    from ouroboros.workspace_preflight import SEAT_SCRATCH_KEY_PREFIX, ServiceDirectories, session_service_directories

    if thread_seat:
        return ServiceDirectories(limitation="thread_turns_carry_no_grant: a review thread's turns carry "
                                             "no execution grant" if shape.access == "workspace_write" else "")
    home = seat_dir(data_root, task_id, operation_id)
    return session_service_directories(
        gateway, route_id, access=shape.access, mode=shape.mode, data_root=data_root, drive_root=data_root,
        task_id=task_id, key=f"{SEAT_SCRATCH_KEY_PREFIX}{home.name}", execution_root=area, holder=home,
        capabilities=capabilities)


def seat_usable_service(service: Any, gateway: Any) -> Any:
    """What the seat's words and its ``service_gap`` may name of ``service``. A remote engine's staged start maps only
    the granted roots (``remote_workspace.staged_request``: ``auxiliaryWritableRoots``, scratch first); a full seat's
    scratch is a folder of THIS computer with no mapping there, so the seat owns none and chooses its own
    (``UNOWNED_SCRATCH``), and that scratch's failed allocation (``scratch_unavailable``) costs it nothing. Nothing is
    made, sent or released differently; any other typed ``limitation``, a failed grant's included, stays."""
    from ouroboros.workspace_preflight import SCRATCH_UNAVAILABLE, preparation_failure

    if getattr(gateway, "stages_workspace", False) and not service.roots:
        unusable = preparation_failure(service.limitation) == SCRATCH_UNAVAILABLE
        return service._replace(scratch="", limitation="" if unusable else service.limitation)
    return service


# A writable seat's own note inside the environment facts every delegated run is given.
_ENVIRONMENT_NOTE = {"scratch": "in {scratch}, this run's disposable scratch, never inside this copy",
                     "outside": "outside this copy", "note": "{where}, since its changes are retained as evidence"}


def seat_environment_facts(area: str, source: Any, data_root: Any, service: Any = None, *,
                           remote: bool = False) -> str:
    """A writable seat's PROJECT ENVIRONMENT facts from its own frozen copy (#1775).

    Its copy's changes are retained as evidence (``review_checking``), so the facts say
    where an environment may live; a folder read in place has no copy to build in, so
    its seat hears only ``service``: the scratch the host made for it outside its folder. The
    body's documented recipe is named only for a frozen tree of the body. ``remote``: the seat
    runs on a remote engine's host; with no scratch, no local path of this computer is its fallback."""
    from ouroboros.workspace_preflight import (
        ENVIRONMENT_FACTS_HEADING,
        ServiceDirectories,
        session_environment_facts,
        session_service_facts,
    )

    kind, body, service = str(source.get("kind") or ""), False, service or ServiceDirectories()
    if kind not in ("git_tree", "directory"):  # a folder read in place: only what the seat may write outside
        return (ENVIRONMENT_FACTS_HEADING + session_service_facts(service, data_root, remote=remote).rstrip("\n")
                if service.scratch or service.limitation else "")
    if kind == "git_tree":
        try:
            from ouroboros.config import resolve_repo_dir
            from ouroboros.review_body_fact import BODY_TRUE, body_fact

            body = body_fact(source.get("root"), system_repo=resolve_repo_dir(), data_dir=data_root).body == BODY_TRUE
        except Exception:  # an unrecognized subject is foreign: a named recipe gap, never a guess
            body = False
    where = (_ENVIRONMENT_NOTE["scratch"].format(scratch=service.scratch) if service.scratch
             else _ENVIRONMENT_NOTE["outside"])
    return session_environment_facts(area, data_root=data_root, body=body, service=service, remote=remote,
                                     environment_note=_ENVIRONMENT_NOTE["note"].format(where=where))


def sent_review_output_schema(wire_request: Any) -> Optional[dict]:
    """The schema from the exact request, {} for a known omission, None for unknown."""
    if not isinstance(wire_request, dict) or not wire_request:
        return None
    schema = wire_request.get("outputSchema", {})
    return schema if isinstance(schema, dict) else None


def effective_route_carries_schema(gateway: Any, route_id: str) -> bool:
    """Ask for ``outputSchema`` only on a route that declares it and does not arm an interaction channel.

    The pinned route's live manifest (``GET /v2/harnesses``), not the agent-capability catalog, owns both facts.
    The engine rejects schemas on interactive routes (DT2.1-16). This is send preparation; only the run's
    ``outputConformance == "passed"`` establishes structured conformance afterwards.
    """
    try:
        for row in gateway.harnesses():
            if not isinstance(row, dict) or str(row.get("id") or "") != str(route_id):
                continue
            manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
            caps = manifest.get("capabilities") if isinstance(manifest.get("capabilities"), dict) else {}
            return bool(caps.get("json_schema_output")) and not bool(caps.get("interactive"))
    except Exception:
        logging.getLogger("review_execution").debug("harness manifest read failed", exc_info=True)
    return False


def review_calendar_bounds(request: Any, usage_meta: Dict[str, Any]) -> Dict[str, str | int]:
    """Use the same selected deadline and reserve for the slot clock and the remote first START."""
    from ouroboros.config import get_finalization_grace_sec

    deadline = str(getattr(request, "deadline_at", "") or "").strip()
    if not deadline and isinstance(usage_meta, dict):
        deadline = str(usage_meta.get("deadline_at") or "").strip()
    return {"deadline_at": deadline, "reserve_sec": get_finalization_grace_sec()}


def fresh_send_window(slot: Any, window: Optional[float]) -> Optional[float]:
    """A new remote session's slot window also ends with its author's task execution window (#4917).

    A review operation's own wait has an owner control and no execution clock, so inside it
    ``task_execution_window_sec`` falls back to the global lifetime, fresh, or to nothing. The operation keeps its
    author's frame (``author_frame``); a new send reads its live window at its slot's opening or capacity admission. A
    rejoin, a relay and a collection keep the window of the run they observe. Only a named engine starts a remote
    session (``execution_domain.seat_gateway``): leave owned, domain and API seats' clocks alone."""
    from ouroboros.model_wait import current_model_wait

    # A background review holds a frozen copy of the task frame, including the time already spent.
    author = getattr(current_model_wait(), "author_frame", None)
    if author is None or not getattr(slot, "engine", ""):
        return window
    left = author.execution_window_remaining()
    return window if left is None else left if window is None else min(window, left)


def first_start_closes_at(calendar: Dict[str, Any]) -> Optional[float]:
    """The instant a remote first START's recorded end never passes (``closes_at``): the calendar deadline less its
    reserve, and the task's execution end, measured once, as the review window first opens (#4917).

    ``task_execution_end_at`` reads the review's author frame, including an unbounded author. Measured before
    the checks and kept through capacity admission, the end moves with neither; pauses recorded after it never
    widen it. ``None``: no such end."""
    from ouroboros import deadline_utils as clock

    opened = clock.utc_now().timestamp()  # read first: a remainder read after it never ends past its true end
    ends = (clock.dispatch_window_end_ts(**calendar), clock.task_execution_end_at(opened))
    return min((end for end in ends if end is not None and math.isfinite(end)), default=None)


# The fresh session's wire window, opened on the same clock that selected it.
# ``prepare_review_session_request`` projects it onto ``maxSeconds``; replays and
# reconcile-only sends carry no override of their stored bodies (#3819, #4349).
# ``closes_at`` (epoch seconds, ``first_start_closes_at``): the calendar deadline less its reserve and the task's
# execution end, measured as the window opened, which a remote START's recorded end never passes, even when the
# calendar ran on while the window's clock stood (a Mac asleep).
_FIRST_START_WINDOW: ContextVar[Optional[tuple[Optional[float], float, Callable[[], float], Optional[float]]]] = ContextVar(
    "review_first_start_window", default=None,
)


@contextmanager
def review_first_start_window(window: Optional[float], opened_at: float, now: Callable[[], float], *,
                              closes_at: Optional[float] = None):
    """Keep the fresh send's absolute end even if admission refreshes its duration to None."""
    reading = (window, opened_at, now, closes_at)
    token = _FIRST_START_WINDOW.set(reading if window is not None or closes_at is not None else None)
    try:
        yield
    finally:
        _FIRST_START_WINDOW.reset(token)


SEAT_REGISTRATION_WAIT_SEC = 300.0


@contextmanager
def outwait_peers(state: Dict[str, Any]):
    """The seats of a wave start together and queue for the same registration locks, each held over a durable write:
    on a slow disk the last of them outlasts an ordinary start's wait and is sent nothing, while its peers answer for
    minutes. So a seat waits longer, counted from its first such lock (its own code copy, however long it took to
    write, spends none of it), until its start is on record (``state``). A seat with
    a window of its own keeps the ordinary wait: its request's limit is set before the last of these locks."""
    import time

    from ouroboros.delegate_custody_usage import registration_wait

    until: Optional[float] = None

    def left() -> float:
        nonlocal until
        if until is None:
            until = time.monotonic() + SEAT_REGISTRATION_WAIT_SEC
        started = state.get("pending_invocation_id") or state.get("delegated_run_id")
        return 0.0 if started or first_start_remaining() is not None else until - time.monotonic()
    with registration_wait(left):
        yield


def first_start_remaining() -> Optional[Fraction]:
    reading = _FIRST_START_WINDOW.get()
    if reading is None:
        return None
    window, opened_at, now, _closes_at = reading
    if window is None:
        return None
    # Preserve exact boundary arithmetic until converting to whole wire seconds.
    return Fraction(window) - (Fraction(now()) - Fraction(opened_at))


def strict_model_candidate(route: Any) -> bool:
    """G12 rejects strictModel for an empty model and for Auto. Both leave routing to the engine (#784)."""
    model = str(getattr(route, "model", "") or "").strip()
    return bool(model) and model.lower() != "auto"


def session_strict_model_request(request: Dict[str, Any], *, route: Any,
                                 capabilities: Any = None,
                                 capabilities_failed: bool = False) -> Dict[str, Any]:
    """Keep a named reviewer's model (#784). With the single harness pinned, G12's
    strictModel forbids harness switches and model fallback. Engines through 6.6.0
    do not declare this control and keep ordinary routing. Record that gap.
    Recovery replays the stored request, including a refused strict start."""
    if not strict_model_candidate(route):
        return {"requested": False, "submitted": None, "reason": "route_model_unpinned"}
    if capabilities_failed:
        reason = "capabilities_read_failed"
    elif not isinstance(capabilities, dict):
        reason = "capabilities_unavailable"
    elif (not isinstance(capabilities.get("runControlKeys"), list)
          or "strictModel" not in capabilities["runControlKeys"]):
        reason = "engine_capability_missing"
    else:
        request["strictModel"] = True
        reason = None
    return {"requested": True, "submitted": request.get("strictModel"), "reason": reason}


def _require_review_selector(gateway: Any, route: Any, request: Any = None, *, capabilities: Any = None) -> None:
    """The ordinary selector admission, with a review seat's typed refusal."""
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.subagents import family_admission, family_refusal_detail

    if code := family_admission(gateway, route.model, request, harness=route.route_id, capabilities=capabilities):
        raise ReviewRouteUnavailable(f"delegated review route unavailable: {code}. {family_refusal_detail(code)}",
                                     code=code)


def checked_review_catalog(catalog: Any, harness: str) -> dict:
    """One unambiguous harness row. Older engines can omit the list of tiers."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    rows = catalog.get("harnesses") if isinstance(catalog, dict) else None
    matches = [r for r in rows if isinstance(r, dict) and r.get("id") == harness] if isinstance(rows, list) else []
    tiers = matches[0].get("processingPreferences", []) if len(matches) == 1 else None
    if not isinstance(tiers, list) or not all(isinstance(tier, str) and tier.strip() for tier in tiers):
        raise ReviewRouteUnavailable(f"Cannot read the engine's processing options for {harness}. Nothing was sent.",
                                     code="review_capability_unread")
    return catalog


def review_route_capabilities(gateway: Any, route: Any, shape: Any, request: Any, *, check_headroom: bool) -> Optional[dict]:
    """One catalog per fresh run or turn. A replay only checks its recorded selector after lookup."""
    from ouroboros.subagent_route_health import context_run_capabilities

    if request is not None:
        _require_review_selector(gateway, route, request)
        return None
    # Even a later native turn needs the live input limits. Only window selectors
    # translate a failed read into their own typed admission refusal.
    catalog = (context_run_capabilities(gateway) if is_model_context_selector(route.route_id, route.model)
               else gateway.agent_capabilities())
    if not isinstance(catalog, dict) or not isinstance(catalog.get("harnesses"), list):
        catalog = {}  # None means "read it now" to the consumers below.
    if check_headroom:
        _require_route_headroom(gateway, route, shape, capabilities=catalog)
    else:
        _require_review_selector(gateway, route, request, capabilities=catalog)
    return checked_review_catalog(catalog, route.route_id)


def _require_route_headroom(gateway: Any, route: Any, shape: Any, *, capabilities: Any = None) -> None:
    """A fresh seat starts only on a route with headroom: a spent subscription window fails the slot
    typed, never a silent fallback onto metered API spend."""
    from ouroboros.gateways.claudexor import WINDOW_EXHAUSTED_CODES, ClaudexorSubscriptionWindowExhausted
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.subagents import family_refusal_detail, route_health

    unavailable, reset_at = route_health(gateway, route.route_id, shape, route_model=route.model,
                                         pinned_profile=str(getattr(route, "profile_id", "") or ""),
                                         capabilities=capabilities, for_dispatch=True)
    if unavailable in WINDOW_EXHAUSTED_CODES or reset_at:
        from ouroboros.subscription_census import note_limit_failure
        note_limit_failure(unavailable or "subscription_window_exhausted")  # a seat refused on a spent window: read again
        raise ClaudexorSubscriptionWindowExhausted(
            "delegated review route subscription window is exhausted"
            + (f" (resets {reset_at})" if reset_at else "")
            + "; this slot fails typed — never a silent fallback onto metered API spend",
            reset_at=reset_at, code=(unavailable or "subscription_window_exhausted"))
    if unavailable:
        detail = family_refusal_detail(unavailable)
        raise ReviewRouteUnavailable(f"delegated review route unavailable: {unavailable}"
                                     + (f". {detail}" if detail else ""), code=unavailable)


def prepare_review_processing(body: dict, *, preference: str | None, origin: dict | None,
                              engine: dict, capabilities: Any, facts: dict) -> None:
    """Negotiate a new run or turn on the serving engine. The proof stays in START custody."""
    from ouroboros.effort_evidence import session_processing_request

    source = origin if isinstance(origin, dict) else {}
    facts.pop("processing", None)
    harness = body.get("primaryHarness", "")
    if preference:
        from ouroboros.remote_placement import session_processing

        if session_processing(preference, harness, engine, chosen_on=source.get("processing_chosen_on"),
                              model=body.get("model") or "", profile_id=body.get("credentialProfileId") or "",
                              recipient=source.get("processing_recipient")) != preference:
            capabilities = None
    _, receipt = session_processing_request(body, route_id=harness, capabilities=capabilities, preference=preference)
    if receipt:
        facts["processing"] = receipt


def prepare_review_session_request(invocation: Any, route: Any, *,
                                   prompt: str, root: str, thread_id: str,
                                   schema_asked: bool, ephemeral: bool = False, shape: Any = None,
                                   execution: Optional[Dict[str, Any]] = None,
                                   instructions: str = "", input_limit: Optional[dict] = None,
                                   source_root: Any = None, delivery_facts: Optional[dict] = None,
                                   gateway: Any = None, capabilities: Optional[dict] = None,
                                   admitted_context: Optional[dict] = None, engine: Optional[dict] = None) -> Dict[str, Any]:
    """Fit a new request before payment, at staging for a remote copy. Writable seats
    name their private copy in execution and supply its instructions. Only the
    catalog just admitted by review_route_capabilities proves a context selector."""
    from ouroboros.effort_evidence import session_prompt_cache_ttl_request
    from ouroboros.execution_domain import recorded_ref
    from ouroboros.review_execution import ReviewRouteUnavailable, _CLAUDEXOR_MAX_SECONDS
    from ouroboros.subagents import delegated_run_shape
    shape = shape or delegated_run_shape(False, str(getattr(invocation, "access", "") or "readonly"))
    run_request = {
        "prompt": prompt,
        "instructions": instructions or invocation.instructions,
        "authPreference": "subscription",
        "mode": shape.mode,
        "access": shape.access,
        "scope": {"kind": "project", "root": root, **({"ephemeral": True} if ephemeral else {})},
        # A one-element explicit pool is the pin; primaryHarness is only preference.
        "harnesses": [route.route_id],
        "primaryHarness": route.route_id,
    }
    if execution:
        run_request["execution"] = dict(execution)
    if invocation.use_thread:
        run_request.update(_use_thread=True, _thread_id=thread_id)
    if route.model:
        run_request["model"] = route.model
    if route.effort:
        run_request["effort"] = route.effort
    if invocation.use_thread or getattr(route, "profile_id", ""):
        run_request["credentialProfileId"] = getattr(route, "profile_id", "") or None
    if schema_asked:
        run_request["outputSchema"] = invocation.output_schema
    facts = delivery_facts if delivery_facts is not None else invocation.source_delivery
    facts = facts if facts is not None else {}
    # Direct preparations may supply raw facts instead of the live admission.
    catalog, capabilities_failed = admitted_context if admitted_context is not None else capabilities, False
    if admitted_context is not None and input_limit is None and hasattr(gateway, "ask_input_limits"):
        input_limit = (gateway.ask_input_limits(capabilities=catalog) or {}).get(route.route_id)
    choice = getattr(invocation, "row_processing", None)
    preference = choice.get("processing_preference", "") if isinstance(choice, dict) else None
    if (strict_model_candidate(route) or preference) and catalog is None and gateway is not None:
        try:
            catalog = gateway.agent_capabilities()
        except Exception:
            catalog, capabilities_failed = {}, True
    if is_model_context_selector(route.route_id, route.model):
        if admitted_context is None:
            _require_review_selector(gateway, route, capabilities=catalog if isinstance(catalog, dict) else {})
        run_request["strictModel"] = True  # mandatory on an admitted context offer, not optional native strictness
        facts["strict_model"] = {"requested": True, "submitted": True, "reason": None}
    else:
        facts["strict_model"] = session_strict_model_request(
            run_request, route=route, capabilities=catalog, capabilities_failed=capabilities_failed)
    if preference and admitted_context is None:
        checked_review_catalog(catalog, route.route_id)
    facts["prompt_cache_ttl"] = session_prompt_cache_ttl_request(
        run_request, route_id=route.route_id, gateway=gateway, capabilities=catalog)
    prepare_review_processing(run_request, preference=preference, origin=choice, capabilities=catalog, facts=facts,
                              engine=recorded_ref(gateway) if engine is None else engine)
    remote = bool(getattr(gateway, "stages_workspace", False))
    remote_sources = getattr(invocation, "host_sources", None) if remote else None
    plan = getattr(invocation, "surface", None) == "plan_review"
    task, drive = invocation.task_id or "review", str(source_root or facts.get("data_root") or "")
    # Never write pages into the installer's folder. On a remote engine they travel beside the copy like results.
    installed = not plan and not (execution or {}).get("workspaceRoot") and packaged_body(root)
    if installed and remote and not remote_sources:
        from ouroboros.artifacts import task_artifact_dir_path

        remote_sources = {"_host_inputs": [], "_result_source": {
            "neutral": False, "task_id": task, "drive": drive, "store": str(task_artifact_dir_path(drive, task))}}
    if remote_sources:
        run_request["_host_inputs"] = copy.deepcopy(remote_sources["_host_inputs"])
        run_request["_result_source"] = dict(remote_sources["_result_source"])
    elif remote and not invocation.use_thread and (check := getattr(gateway, "check_start_workspace", None)):
        if not any(check(run_request)):
            run_request["_review_turn"] = {"task_id": task, "drive": drive}
    mapped = bool(remote_sources) or "_review_turn" in run_request
    if mapped:
        facts["first_send_basis"] = "remote_body_unobserved"
    limit = input_limit or facts.get("input_limit") or {}
    budget = limit.get("prompt_budget")
    bounded = type(budget) is int and budget >= 0
    if bounded:
        facts["input_limit"] = dict(limit)
        if mapped:
            run_request["_ordinary_ask_input"] = {"budget": budget, "review_result": True}
            for key in ("prompt_chars", "fits"):
                facts["input_limit"].pop(key, None)

    if gateway is not None:
        from ouroboros.claudexor_credit_dispatch import add_session_approval

        add_session_approval(gateway, run_request)  # freeze optional funding before clock and wire-body sizing

    def set_clock():
        # Charge preparation, including grant reads and paging, before measuring the final body.
        seconds = fresh_review_seconds(remote=remote)
        if seconds is None:
            seconds = invocation.timeout_sec
        elif "creditApproval" in run_request:
            # Leave a whole-second bucket for the post-freeze work; the final gate rereads the live clock.
            seconds = max(1, seconds - 1)
        if seconds is not None:  # no logical window: the engine's run clock stays off
            run_request["maxSeconds"] = bounded_seconds(seconds, default=1, maximum=_CLAUDEXOR_MAX_SECONDS)

    if mapped:
        set_clock()
    else:
        def fits():
            if bounded and _turn_chars(run_request) > budget:
                return False
            set_clock()
            return measure_local_start(run_request, facts, plan=plan) <= ENGINE_POST_BODY_BYTES

        if not fits():
            # Preserve the rows plan_dialogue laid out inside the reserved margin by paging instructions first.
            # A plan page stays in the task store or its managed copy (plan_work_copy), outside the project.
            kept = _kept_instruction_chars(shape.access != "readonly")
            laid_out = ((not bounded or len(prompt) + kept <= budget)
                        and session_post_bytes(prompt, kept) <= ENGINE_POST_BODY_BYTES)
            first = plan and (len(run_request["instructions"]) > kept or laid_out)
            for key in ("instructions", "prompt") if first else _page_order(run_request):
                run_request[key], source, _ = _page_turn_part(run_request, key, task, drive, local=plan or installed)
                facts.setdefault("turn_sources", {})[key] = source
                if fits():
                    break
            else:
                raise ReviewRouteUnavailable("Review source pointers exceed the transport limit", code="input_too_large")
            facts["original_prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if bounded:
            facts["input_limit"].update(prompt_chars=_turn_chars(run_request), fits=True)
    return run_request


def _review_author_stop(source, *, replay=False, propagate_busy=False):
    """Live intent (including retry aliases) and terminal cancellation on the actual sender's task."""
    from ouroboros.review_custody import review_stop_cause
    from ouroboros.review_operation import current_review_operation, operation_stop_state
    from ouroboros.tool_access_paths import canonical_data_root

    if not getattr(source, "task_id", ""):
        return ""
    from ouroboros.owner_pause import _member_coordinates

    _, tree, task = _member_coordinates(source)
    probe = {"propagate_busy": True} if propagate_busy else {}
    if cause := review_stop_cause(source, tree_root_id=tree if tree != task else "", **probe):
        return cause
    # A replay can share a wave with another task's decision. Never borrow that operation's cached Stop.
    operation = None if replay else current_review_operation()
    stopped = (operation.control(strict_current=True, **probe) if operation is not None
               else operation_stop_state(canonical_data_root(source), source.task_id, **probe))
    return {"cancelled": "stopped", "unknown": "stop_unreadable"}.get(stopped, stopped)


def _author_stop_now(source) -> str:
    """``_review_author_stop``'s question for a wait that repeats it: this task's own Stop or Wrap up (both are listed
    before anyone acts on them), Restart, a Stop above it and a settled cancellation. It opens no task document and
    waits for no busy store; what it cannot read ends nothing, and the send asks again, strictly."""
    from ouroboros.cancel_intents import active_intent
    from ouroboros.cancel_stop_observation import live_stop_reason
    from ouroboros.delegate_recovery import owner_restart_in_progress
    from ouroboros.owner_pause import _member_coordinates
    from ouroboros.store import acquisition_budget
    from ouroboros.tool_access_paths import canonical_data_root

    _, tree, task = _member_coordinates(source)
    if not task:
        return ""
    root = canonical_data_root(source)
    if active_intent(root, task) is not None:
        return "stopped"
    if owner_restart_in_progress(root):
        return "owner_restart"
    with acquisition_budget(0):
        return "stopped" if live_stop_reason(root, task, tree_root_id=tree) in ("cancelled", "task_cancelled") else ""


def require_replay_author(source, *, interrupted=False, propagate_busy=False):
    """Only this original author's confirmed Stop can explain a cancelled launch wait."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    cause = _review_author_stop(source, replay=True, propagate_busy=propagate_busy)
    if cause and (not interrupted or cause == "stopped"):
        raise ReviewRouteUnavailable("The owning task no longer admits this review start's replay.",
                                     code="review_replay_author_fenced")


def require_review_start_current(launch_source, *, continuing=False, replay_source=None, propagate_busy=False, interrupted=False):
    """At handoff or egress a selected successor uses its deciding task, a replay its original task."""
    if replay_source is not None:
        return require_replay_author(replay_source, interrupted=interrupted, propagate_busy=propagate_busy)
    cause = _review_author_stop(launch_source, replay=interrupted, propagate_busy=propagate_busy)
    if interrupted and cause != "stopped":
        return
    if cause:
        raise _start_refused(cause, continuing)


def _start_refused(cause: str, continuing: bool) -> Exception:
    from ouroboros.review_execution import ReviewRouteUnavailable

    if continuing:
        return ReviewRouteUnavailable("The deciding task no longer admits this continuation's send.",
                                      code="review_continuation_author_fenced")
    return ReviewRouteUnavailable(f"The owning task does not admit this review start ({cause}).", code=cause)


def continuation_window_ended() -> Exception:
    """Only a confirmed local closure can replace the original uncertainty about this start."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    reason = "this continuation's original review window ended before its recorded start was sent"
    refusal = ReviewRouteUnavailable(f"{reason}; a POST now could begin new work, so its outcome stays unknown and "
                                     "it is never re-posted", code="continuation_window_ended")
    refusal.if_unsent = (refusal.code, "The original review window ended. This continuation was never sent.")
    return refusal


def continuation_budget_refusal(admission: dict) -> Exception:
    """Keep the payer's fence and remedy even when the claim sender proves nothing left."""
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.tools.review_helpers import review_wave_binding_fence

    fence, remedy = review_wave_binding_fence(admission)
    unread = admission.get("reason") == "billing_authority_unavailable"
    reason = fence if unread else "known spend has reached the " + fence
    retry = f"To review again, {remedy} first."
    refusal = ReviewRouteUnavailable(
        f"{reason}, so this continuation's recorded start was not POSTed: its outcome stays unknown, its key and "
        f"bytes kept, and no collection re-posts it. {retry}",
        code="continuation_billing_authority_unavailable" if unread else "continuation_budget_insufficient")
    refusal.if_unsent = (refusal.code, f"{reason}. This continuation was never sent. {retry}")
    return refusal


def fresh_review_seconds(*, frozen: Optional[int] = None, remote: bool = False) -> Optional[int]:
    """Check the fresh slot's live window; a remote send can derive its cap from the retained end alone."""
    from ouroboros.review_execution import _deadline_exhausted_error

    remaining = first_start_remaining()
    if remaining is None and remote:
        from ouroboros.deadline_utils import utc_now

        reading = _FIRST_START_WINDOW.get()
        if reading is not None and reading[3] is not None:
            remaining = Fraction(reading[3]) - Fraction(utc_now().timestamp())
    if remaining is None:
        return None
    if remaining <= 0:
        raise _deadline_exhausted_error("review window ended before the start")
    seconds = math.ceil(remaining)
    if frozen is not None and frozen > seconds:
        raise _deadline_exhausted_error("the recorded review start no longer fits the remaining window")
    return seconds


def review_copy_watch(invocation: Any, launch_source: Any, data_root: Any, *, remote: bool = False,
                      end: Optional[float] = None) -> CopyWatch:
    """The code copy written for ``invocation``'s send ends with a Stop or Wrap up of the task that sends it, or with
    the time of that send: a first send's task deadline and the seat's own window, a continuation's ``end``
    (``time.monotonic()``). Each gives the answer it gives at the send."""
    import time

    from ouroboros.review_execution import ReviewRouteUnavailable, _deadline_exhausted_error
    from ouroboros.review_session_custody import _review_start_clock, continuation_send

    continuing = continuation_send(invocation)

    def control() -> str:
        with suppress(Exception):  # an unread Stop hides no ended time
            if cause := _author_stop_now(launch_source):
                return cause
        if end is not None and end <= time.monotonic():
            return "execution_deadline"
        try:
            if not continuing:
                _review_start_clock(invocation)  # by the calendar: a window's clock stands while the machine sleeps
            fresh_review_seconds(remote=remote)
        except ReviewRouteUnavailable:
            return "execution_deadline"
        return ""

    def refusal(watch: CopyWatch) -> Exception:
        if watch.ended != TIME_OVER:
            return _start_refused(watch.cause, continuing)
        if end is not None and end <= time.monotonic():
            return continuation_window_ended()
        return _deadline_exhausted_error("the review's time ran out while the reviewer's code copy was being written; "
                                         "its unfinished copy is kept, nothing was sent")

    return CopyWatch(f"{getattr(invocation, 'reviewer', '') or 'The reviewer'}'s code copy", data_root=data_root,
                     task_id=str(getattr(launch_source, "task_id", "") or ""), control=control,
                     progress=getattr(invocation, "progress", None), refusal=refusal)


def seat_checking(gateway: Any, invocation: Any, launch_source: Any, custody_drive: Any, *, root: str, route: Any,
                  shape: Any, use_thread: bool, facts: Dict[str, Any], delivery_facts: Dict[str, Any],
                  capabilities: Optional[dict] = None) -> Dict[str, Any]:
    """The private copy and binding of one writable seat's first start (``review_checking.session_checking``), named by
    its ``invocation``: a thread refreshes its own copy, a run gets a copy per operation."""
    from ouroboros.review_checking import session_checking

    remote = bool(getattr(gateway, "stages_workspace", False))
    return session_checking(
        gateway, custody_drive=custody_drive, task_id=invocation.task_id, operation_id=str(invocation.operation_id or ""),
        root=root, source=invocation.checking_source, shape=shape, route_id=route.route_id, facts=facts, capabilities=capabilities,
        thread_seat=f"{invocation.surface}:{invocation.slot_id}" if use_thread else "", thread_id=invocation.thread_id,
        delivery_facts=delivery_facts, watch=review_copy_watch(invocation, launch_source, custody_drive, remote=remote))


def review_poll_window(timeout_sec: Optional[float], generation_end: Optional[float], *, fresh_credit: bool) -> float:
    """Keep the first paid launch's slot clock through polling, and rejoin on its own existing clock."""
    import time

    fresh_left = first_start_remaining() if fresh_credit else None
    return min(math.inf if timeout_sec is None else float(timeout_sec),  # no window: observe until terminal
               math.inf if fresh_left is None else max(0.0, float(fresh_left)),
               math.inf if generation_end is None else max(0.0, generation_end - time.monotonic()))


def _turn_chars(body: Dict[str, Any]) -> int:
    """The engine's declared turn-text geometry, in Unicode scalars, not JSON bytes."""
    return len(str(body.get("prompt") or "")) + len(str(body.get("instructions") or ""))


def _page_order(request: Dict[str, Any]) -> list[str]:
    return sorted(("prompt", "instructions"), key=lambda key: len(request[key]), reverse=True)


def _page_turn_part(request, key, task_id, drive, *, store=None, local=False):
    """Page one turn part into exact task custody: a project view, else a loose task file read at the remote ``store``'s
    mapped path or, ``local``, at its absolute path on this computer, as sessions read the room snapshot (managed: at
    its copy where the work engine reads, ``plan_work_copy``, refused before any send when it cannot be placed)."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.tools.review_brief_coupling import BriefInputs, _store_review_source, paged_review_text

    workspace = (request.get("execution") or {}).get("workspaceRoot")
    original, delegated = request[key], store is None and not local
    raw = original.encode("utf-8")
    source = _store_review_source(Path(workspace or request["scope"]["root"]),
        BriefInputs(delegated=delegated, task_id=task_id, source_root=drive), raw,
        f"review-turn-{key}", private=bool(workspace), loose=not delegated)
    if not source.get("path"):
        raise ReviewRouteUnavailable(
            f"Oversized review {key} could not be delivered as a file: {source.get('error') or 'no source root'}",
            code="degraded_source_unreachable")
    if delegated:
        return paged_review_text(original, source, label=f"review {key}", delegated=True), source, ""
    path = str((Path(store) if store else task_artifact_dir_path(source["data_root"], task_id)) / source["path"])
    if local:
        name = Path(path).name
        try:
            placed = plan_work_copy(source["data_root"], task_id, workspace or request["scope"]["root"],
                                    {name: raw}).get(name)
        except PLAN_WORK_COPY_ERRORS as exc:
            raise ReviewRouteUnavailable(f"Oversized review {key} could not be placed where the work engine reads it: "
                                         f"{type(exc).__name__}: {exc}", code="degraded_source_unreachable") from exc
        if placed:
            path, source = placed, {**source, "work_copy": placed}
    reader = {"mapped_path": path} if store else {"file_path": path}
    return paged_review_text(original, source, label=f"review {key}", delegated=False, **reader), source, path


# The task-held session scratch (``session_scratch_owners/plan-sources``) that carries a Plan's sources into a managed
# deployment's work domain, beside a delegate's ``inputs-<invocation>`` (``delegate_readonly_inputs._work_delivery``).
PLAN_SOURCES_KEY = "plan-sources"
# What ``plan_work_copy`` raises when its bytes cannot be placed (``work_domain`` refusals, the executor's own refused
# start among them, unsettled or timed-out placements, a task id no drive holds); a Stop is not one of them.
PLAN_WORK_COPY_ERRORS = (OSError, ValueError, subprocess.TimeoutExpired)


def plan_work_copy(data_root: Any, task_id: str, execution: Any, members: Dict[str, bytes]) -> Dict[str, str]:
    """Under a managed deployment (``work_domain``), where a Plan session seat runs on the work engine and never
    reaches this computer's task store: each of ``members`` (file name to bytes) in one new folder inside the task's
    ``plan-sources`` session scratch under ``staging_root``, sent in one import, and each name's path there. ``{}``
    unmanaged: the session reads the task's own file. The scratch is the one a delegate's managed inputs use: made
    apart from ``execution`` (the seat's scope), held by the task's drive, retired with the task by the scratch release.
    A copy is never rewritten under a reader, and nothing goes into a project or a seat's copy. A start the executor
    refused before it ran (an unproven ``network: none`` among them) is ``WorkDomainRefused``; a Stop
    (``CommandAdmissionClosed``) and any other error pass as they are."""
    from ouroboros import work_domain

    if not members or not work_domain.managed():
        return {}
    from ouroboros.task_results import validate_task_id
    from ouroboros.tools.shell_process import CommandAdmissionClosed
    from ouroboros.workspace_preflight import (
        SESSION_SCRATCH_DIRNAME,
        _note_open_scratch,
        _owned_directory,
        _session_scratch,
    )

    task_id = validate_task_id(task_id)  # before any folder or note names it
    try:
        execution = work_domain.settle(execution)
        owner = _owned_directory(data_root, ("task_drives", task_id, SESSION_SCRATCH_DIRNAME, PLAN_SOURCES_KEY), execution)
        folder = _session_scratch(owner, execution)
        _note_open_scratch(data_root, task_id, PLAN_SOURCES_KEY, owner)
        stem = uuid.uuid4().hex[:16]
        work_domain.import_tree(folder, [(f"{stem}/{name}", data, 0o644) for name, data in members.items()])
    except RuntimeError as exc:
        if isinstance(exc, CommandAdmissionClosed) or getattr(exc, "process_not_started", None) is not True:
            raise
        raise work_domain.WorkDomainRefused(f"the work engine refused the copy before starting it: {exc}") from exc
    return {name: str(folder / stem / name) for name in members}


def _fit_remote_turn(gateway, invocation_id, original, facts, request, render):
    """Fit each path map with its pages and the fixed-width UTC millisecond deadline note_posting adds later."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_deadline_protocol import _iso
    from ouroboros.remote_engines import start_body
    from ouroboros.remote_stops import start_task_group
    from ouroboros.review_execution import _CLAUDEXOR_MAX_SECONDS

    request.update(start_task_group(gateway, request, invocation_id))
    turn = original.get("_result_source") or original["_review_turn"]
    store = turn["store"] if "_result_source" in original else None
    pages = {}
    first, second = _page_order(request)
    trials = ((), (first,), (second,), (first, second))
    for fields in trials:
        candidate = {**request, "_host_inputs": list(request.get("_host_inputs", ()))}
        for key in fields:
            if key not in pages:
                pages[key] = _page_turn_part(request, key, turn["task_id"], turn["drive"], store=store)
            candidate[key], source, path = pages[key]
            if store:
                candidate["_host_inputs"].append({"path": path, "root": store, "kind": "input", "type": "file",
                                                  "sha256": source["sha256"], "size": source["size"]})
        try:
            mapped, entries = render(candidate)
            # Freeze the same cap for START and the wire. first_start_slot still charges the spool to the deadline.
            if (seconds := fresh_review_seconds(remote=True)) is not None:
                mapped["maxSeconds"] = bounded_seconds(seconds, default=1, maximum=_CLAUDEXOR_MAX_SECONDS)
            body = start_body(mapped)
            body["deadline"] = {"at": _iso(0)}
            size = len(_post_body(body))
            if size > ENGINE_POST_BODY_BYTES:
                raise ClaudexorUnavailable("input_too_large", f"Mapped review POST needs {size} bytes, "
                                            f"limit {ENGINE_POST_BODY_BYTES}. Nothing was sent.")
        except ClaudexorUnavailable as exc:
            if exc.code != "input_too_large" or fields == trials[-1]:
                raise
            continue
        if "maxSeconds" in mapped:
            original["maxSeconds"] = mapped["maxSeconds"]
        if fields:
            facts["original_prompt_sha256"] = hashlib.sha256(original["prompt"].encode("utf-8")).hexdigest()
            facts["turn_sources"] = {key: pages[key][1] for key in fields}
            original.update({key: candidate[key] for key in fields})
            if store:
                original["_host_inputs"] = candidate["_host_inputs"]
        if "_ordinary_ask_input" in request:
            facts["input_limit"].update(prompt_chars=_turn_chars(mapped), fits=True)
        if original.pop("_review_turn", None):
            original.pop("_ordinary_ask_input", None)  # first map only, keep the usual continuation body
        return mapped, entries, bool(fields and not store)


def prepare_review_transfer(gateway, request, invocation_id, facts):
    """Hold a fresh remote seat's staged transfer through launch. Replays use the saved request."""
    if "_review_turn" not in request:
        if not request.get("_result_source") or any(gateway.check_start_workspace(request)):
            return nullcontext()  # No staged copy, or the gateway's workspace or evidence-copy path.
    from ouroboros.remote_workspace import prepare_staged_copy

    fit = partial(_fit_remote_turn, gateway, invocation_id, request, facts)
    return prepare_staged_copy(gateway, request, invocation_id, fit=fit)


def measure_first_send(facts: Dict[str, Any], body: Dict[str, Any]) -> None:
    """Measure the mapped JSON body by the same encoder as the gateway, not a claimed provider limit."""
    wire = _post_body(body)
    facts.update(first_send_chars=len(wire.decode("utf-8")), first_send_bytes=len(wire), first_send_basis="remote_http_body")
    limit = facts.get("input_limit")
    if isinstance(limit, dict) and type(limit.get("prompt_budget")) is int:
        size = _turn_chars(body)
        limit.update(prompt_chars=size, fits=size <= limit["prompt_budget"])


def review_rejoin_prompt(prompt: str, request: Any, facts: Dict[str, Any]) -> str:
    """Recognize the stored landing of a paged prompt only from the exact first input."""
    if facts.get("original_prompt_sha256") == hashlib.sha256(prompt.encode("utf-8")).hexdigest():
        return str((request or {}).get("prompt") or "")
    return prompt


def first_start_slot(gateway: Any) -> Dict[str, str]:
    """A remote first start's exact slot end for its START row (``generation_end_at``): the fresh window's own end,
    never its whole-second cap counted from a later receipt; the wall clock is read first, so it is never past that
    end. The end the window opened with (``closes_at``: the calendar deadline less its reserve, the task's execution
    end) caps it as well: a remainder that stood still while the Mac slept never adds the slept time to either. Its
    first send's bound (``staged_start_options``) and a continuation's original window
    (``review_continuation._window_end``) read this recorded instant. ``{}``: a local engine or no window. A lawful
    huge window (an execution budget of 1e308 s) ends past any date: it records no end of its own, so only a nearer
    end is recorded, never an overflow before the START. An end that has already come refuses the START here, before
    its row, its paid stamp or any POST (``deadline_exhausted``), as the remote engine would refuse its bound."""
    from datetime import datetime, timedelta, timezone

    from ouroboros import deadline_utils as clock

    if not getattr(gateway, "stages_workspace", False) or (reading := _FIRST_START_WINDOW.get()) is None:
        return {}
    now, remaining = clock.utc_now(), first_start_remaining()
    ends, epoch = [], datetime(1970, 1, 1, tzinfo=timezone.utc)
    for origin, seconds in ((now, remaining), (epoch, reading[3])):
        try:
            if seconds is not None:  # floored: a recorded end never passes the true one
                ends.append(origin + timedelta(microseconds=math.floor(seconds * 1_000_000)))
        except OverflowError:
            pass  # past the calendar's last date: any representable end is the earlier one
    if ends and min(ends) <= now:
        from ouroboros.review_execution import _deadline_exhausted_error

        raise _deadline_exhausted_error("review window ended before the start")
    return {"generation_end_at": min(ends).isoformat()} if ends else {}


def staged_start_options(gateway: Any, facts: Dict[str, Any], *, recovering: bool, prepared_transfer=None,
                         start: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Keep remote retry semantics. A seat with unobserved mapped size requests wire measurement. A first send
    names its absolute end beside the body (``bound_at``): the instant its START (``start``) recorded, a remote first
    start's slot end (``first_start_slot``) or an explicit continuation's narrowed window (``generation_end_at``).
    A replay names none: the permission its first send saved keeps that bound."""
    from ouroboros.deadline_utils import parse_deadline_ts

    if not getattr(gateway, "stages_workspace", False):
        return {}
    options = {"recovering": True} if recovering else {}
    if facts.get("first_send_basis") == "remote_body_unobserved":
        options["posting"] = lambda body: measure_first_send(facts, body)
    if prepared_transfer is not None:
        options["prepared_transfer"] = prepared_transfer
    if not recovering and (closes := parse_deadline_ts(str((start or {}).get("generation_end_at") or ""))) is not None:
        options["bound_at"] = closes.timestamp()
    return options
