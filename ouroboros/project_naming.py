"""SSOT for project naming (Cluster B, v6.40).

An LLM-first short title for a project card. Display consumers may use a lexical
fallback; automatic room creation asks for a model-only result:
  - ``gateway/projects.py`` turn-into-project conversion (reuses a proven name,
    or names inline from the accepted input);
  - ``ensure_project_scope`` (the agent self-creates + names a project);
  - ``admission_names`` (headless runs and chat promotion, no model call), also for the
    head a late answer or card press starts (``late_input_names``: by what it answers);
  - ``spawn_turn_namer`` (a direct Main turn, named once it starts working:
    the first non-addressing tool call triggers one bounded Light call, none when
    that call would share the turn's local model slot).

Doctrine:
  - P5 LLM-first: the model COINS the name; post-processing is purely lexical
    (first line, strip quotes, cap length) — never a keyword/regex semantic gate.
  - #4 self-DoS: the provider call goes through the per-model concurrency slot.
  - Fail-soft: the model call returns no title on failure. The card publisher may
    still use a display-only fallback; conversion never does.
"""

from __future__ import annotations

import contextvars
import logging
import pathlib
import threading
import time
from dataclasses import replace
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

log = logging.getLogger("ouroboros.project_naming")

CONTINUE_TITLE_PREFIX = "Continue: "


def _light_naming_route(explicit_local: Optional[bool], read: Optional[Callable[[str], Any]] = None) -> tuple[str, bool]:
    """The one ``(model, use_local)`` pair a naming call is sent with: the Light slot's route by its one rule
    (``route_choice.following_route``, as every Light call asks it), the lane replaced only by an explicit caller value.

    The pair is chosen once, from one read of the effective settings (a Settings save between two reads of the slot
    and its box could name a model for a lane neither saved configuration chose), and travels together with
    ``model_role="light"``. Nothing here swaps the model for another slot's credentialed one
    (``provider_models.resolve_credentialed_model``): the owner's text goes only where Light sends, and a selected Light
    without its key or address refuses before any send (``credential_refusal``), which leaves the name empty. ``read``
    is the calling scope's one reader (``live_route_scope``); without one it takes its own single reading."""
    from ouroboros.route_choice import following_route, live_reader

    model, routed_local = following_route("light", read=read if read is not None else live_reader())
    return model, routed_local if explicit_local is None else bool(explicit_local)


# Card display and automatic titles share this cap.
MAX_PROJECT_NAME = 60

_NAMING_PROMPT = (
    "Name this project from the owner's request below. Return EXACTLY one short "
    "human-readable title and nothing else. Use the SAME language as the request. "
    "2-6 words, at most 48 characters. No quotes, no trailing period, no emoji, no "
    "'Project:' prefix.\n\nOwner request:\n{request}"
)

# Lexical wrappers stripped from a model title (NOT a semantic filter).
_WRAP_CHARS = "\"'`«»“”‘’ \t"


def fallback_project_name(*candidates: object, max_len: int = MAX_PROJECT_NAME) -> str:
    """First non-empty candidate, whitespace-collapsed and capped. No LLM."""
    for raw in candidates:
        cleaned = " ".join(str(raw or "").split())
        if cleaned:
            if len(cleaned) > max_len:
                cleaned = cleaned[: max_len - 1].rstrip() + "…"
            return cleaned
    return ""


def clean_model_title(text: object, max_len: int = MAX_PROJECT_NAME) -> str:
    """Lexical cleanup of an LLM title — first non-empty line, strip wrapping
    quotes/backticks, drop a single trailing period, collapse whitespace, cap.
    This is NOT a semantic gate (P5): it never inspects the meaning, only the form."""
    raw = str(text or "")
    line = ""
    for candidate in raw.splitlines():
        if candidate.strip():
            line = candidate.strip()
            break
    line = line.strip(_WRAP_CHARS)
    if line.endswith("."):
        line = line[:-1]
    # Re-strip: a trailing quote can sit BEFORE the period (e.g. ``"Title".``).
    line = line.strip(_WRAP_CHARS)
    line = " ".join(line.split())
    if len(line) > max_len:
        line = line[: max_len - 1].rstrip() + "…"
    return line


def visible_model_title(msg: Any, usage: Any) -> str:
    """The title a model reply visibly carries, or "" when the reply is no usable answer.

    Reads the provider's own terminal facts (``reply_usability``: a refusal, filter or failed reply; a cut at the
    output limit) and only the reply's visible words: the round's one visible-text rule (``loop_messages``: no
    thinking, reasoning or Gemini ``thought`` part, whose marker may sit on an untyped part), and on a Responses reply
    that marks its phases only the ``final_answer`` text, never commentary. Lexical cleanup stays
    ``clean_model_title``'s."""
    from ouroboros._usage_response import (
        CONTENT_REFUSAL_FINISH_REASONS, OUTPUT_LIMIT_FINISH_REASONS, response_finish_reason, usage_reply_unfinished,
        usage_reply_usability,
    )
    from ouroboros.loop_messages import _visible_round_text
    from ouroboros.openai_responses_custody import final_answer_text

    if (not isinstance(msg, dict) or msg.get("refusal")
            or usage_reply_usability(usage, msg) != "usable" or usage_reply_unfinished(usage)):
        return ""
    if str(response_finish_reason(usage, msg)[1] or "").strip().lower() in OUTPUT_LIMIT_FINISH_REASONS | CONTENT_REFUSAL_FINISH_REASONS:
        return ""
    final = final_answer_text(msg)
    content = msg.get("content") if final is None else final
    if isinstance(content, list):
        content = [block for block in content if isinstance(block, dict) and not block.get("thought")]
    return clean_model_title(_visible_round_text(content))


def _naming_timeout_sec() -> float:
    """Operation ceiling for the naming LIGHT call. SSOT: config
    SETTINGS_DEFAULTS (no duplicated literal — the default IS the SSOT value)."""
    from ouroboros.config import runtime_setting

    from ouroboros.config import SETTINGS_DEFAULTS

    default = SETTINGS_DEFAULTS["OUROBOROS_PROJECT_NAMING_TIMEOUT_SEC"]
    try:
        return float(runtime_setting("OUROBOROS_PROJECT_NAMING_TIMEOUT_SEC", default))
    except (TypeError, ValueError):
        return float(default)


def _naming_async_timeout_sec() -> float:
    """Gateway HARD wait for the inline turn-into-project name. SSOT: config
    SETTINGS_DEFAULTS (no duplicated literal — the default IS the SSOT value)."""
    from ouroboros.config import runtime_setting

    from ouroboros.config import SETTINGS_DEFAULTS

    default = SETTINGS_DEFAULTS["OUROBOROS_PROJECT_NAMING_ASYNC_TIMEOUT_SEC"]
    try:
        return float(runtime_setting("OUROBOROS_PROJECT_NAMING_ASYNC_TIMEOUT_SEC", default))
    except (TypeError, ValueError):
        return float(default)


def _project_naming_usage_scope(drive_root: Optional[Any], task_id: str):
    """Bind a naming send to its task tree even from a daemon/gateway thread."""
    from ouroboros.config import runtime_setting

    from ouroboros.usage_accounting import UsageScope, current_usage_scope

    active = current_usage_scope()
    if active is not None:
        return replace(active, category="project_naming", source="project_naming")

    persisted: dict[str, Any] = {}
    try:
        if drive_root is not None and task_id:
            from ouroboros.task_results import load_task_result

            persisted = load_task_result(drive_root, task_id) or {}
    except Exception:
        log.debug("project naming task scope lookup failed", exc_info=True)
    metadata = persisted.get("metadata") if isinstance(persisted.get("metadata"), dict) else {}
    scoped_task_id = str(persisted.get("task_id") or metadata.get("task_id") or task_id or "project_naming")
    root_task_id = str(persisted.get("root_task_id") or metadata.get("root_task_id") or scoped_task_id)
    parent_task_id = str(persisted.get("parent_task_id") or metadata.get("parent_task_id") or "")
    budget_root = persisted.get("budget_drive_root") or metadata.get("budget_drive_root") or drive_root
    from ouroboros.settings_setup_contract import resolve_total_budget_usd

    global_limit = resolve_total_budget_usd()
    try:
        root_limit = float(runtime_setting("OUROBOROS_PER_TASK_COST_USD", "0") or 0)
    except (TypeError, ValueError):
        root_limit = 0.0
    return UsageScope(
        drive_root=budget_root,
        task_id=scoped_task_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        category="project_naming",
        source="project_naming",
        global_limit_usd=global_limit,
        root_limit_usd=root_limit if root_limit > 0 else None,
    )


def llm_project_name(
    owner_text: object,
    *,
    use_local: Optional[bool] = None,
    llm_client: Optional[Any] = None,
    drive_root: Optional[Any] = None,
    task_id: str = "",
    caller_deadline_ts: Optional[float] = None,
    single_attempt: bool = False,
    model: Optional[str] = None,
    selected: Optional[Tuple[str, bool, str, Any]] = None,
    outcome: Optional[dict] = None,
) -> str:
    """Bounded Light title, or no title on failure.

    ``use_local=None`` (the default) takes the Light slot's route as one pair (``_light_naming_route``: model and
    lane together, ``route_choice.following_route``), so a local-only / local-light deployment names with its
    configured local model instead of a remote provider; an explicit ``use_local`` replaces the lane alone.
    ``model`` (default the Light slot's) is a binding a caller already checked (``spawn_turn_namer``); it replaces
    the model alone, the lane still answering by the one rule. ``selected`` is that same caller's one scoped
    binding: ``(model, use_local, account, expected)`` captured together in its ``live_route_scope`` and reused
    here with no second route read for the selection — the account rides to the send as the pinned override and
    the expected connection meets the dispatch seam's own current guard (``expect_connection``), so a Settings
    save between the capture and the send refuses the moved connection rather than pairing one reading's model
    with another's account. The provider call is wrapped in the #4 per-model
    concurrency slot so a flurry of namers cannot storm one model's rate limit. One absolute deadline covers
    preparation, slot waiting and recovery; an earlier caller bound wins. Already-sent work retains settlement
    custody. When ``drive_root`` is given, the call runs through ``chat_observed`` for its forensic trace. The
    physical send is bound to a ``project_naming`` usage scope, which is the sole monetary authority for the attempt.

    ``outcome`` (the conversion's only; no other caller passes one) receives ``route_unavailable=True`` when the
    selected route's own typed refusal is why there is no title: ``llm_attempt.ConnectionUnavailable``, raised while the
    target resolves, so nothing was sent (a missing key, ``credential_refusal.CredentialMissing``, included). Never read
    from the error's words; an empty reply, a timeout and every other failure leave it unset.
    An Ollama address hold or a proven engine account refusal also marks the route unavailable. A guard that needs
    admission marks ``route_confirmation``; a recognized older Ollama marks ``route_upgrade``; a server engine not
    confirmed for Light's jobs (``remote_recipients.SEND_REFUSAL``, refused before upload) marks ``route_engine_scope``.
    An unfinished Ollama discovery, other engine refusals and unknown delivery keep the generic answer.
    """
    text = str(owner_text or "")
    if not text.strip():
        return ""
    try:
        from ouroboros.llm_routing import expect_connection, resolve_target, target_connection_identity
        from ouroboros.route_choice import live_route_scope

        if selected is not None:
            # The producer's one scoped binding: model, lane, account and the expected connection were
            # captured together in the caller's ``live_route_scope`` and travel to the send as read —
            # no second route read selects here. Dispatch keeps its own current guards over whatever the
            # document says then (``expect_connection`` over the resolved target; the account rides as
            # the pinned override), so a save between the capture and the send refuses the moved
            # connection instead of pairing readings.
            model, use_local, account, expected = selected
        else:
            with live_route_scope() as read:
                routed_model, use_local = _light_naming_route(use_local, read)
                model = model or routed_model
                # The account belongs to the same selection: ``llm_substitution.send_account`` re-reads the role's live
                # pin at dispatch when no override is passed, so a save between here and the send would pair this model
                # with another account. Empty Auto is passed as "" for the same reason.
                from ouroboros.model_slots import route_binding

                account = route_binding(model, use_local, "light")[2]
                # If the selected remote connection cannot be captured, do not start an unbound request.
                expected = None if use_local else target_connection_identity(resolve_target(model))
        deadline_ts = time.time() + _naming_timeout_sec()
        if caller_deadline_ts is not None:
            deadline_ts = min(deadline_ts, caller_deadline_ts)
        from ouroboros import model_concurrency
        from ouroboros.llm import LLMClient
        from ouroboros.llm_openai_compatible import SERVICE_EFFORT

        client = llm_client or LLMClient()
        # Conversion uses the full input or refuses; the optional card namer still discloses its head view.
        naming_input = text if single_attempt or len(text) <= 4000 else text[:4000] + " …[request truncated for naming]"
        chat_kwargs = dict(
            messages=[{"role": "user", "content": _NAMING_PROMPT.format(request=naming_input)}],
            model=model,
            model_role="light",
            tools=None,
            reasoning_effort=SERVICE_EFFORT,
            max_tokens=256,
            use_local=use_local,
            model_account_override=account,
            timeout=max(0.0, deadline_ts - time.time()),
            caller_deadline_ts=deadline_ts,
        )
        from contextlib import nullcontext

        from ouroboros.usage_accounting import physical_attempt_limit, usage_scope

        if single_attempt:
            chat_kwargs["wait_for_resources"] = False
        limit = physical_attempt_limit(1) if single_attempt else nullcontext()
        with model_concurrency.model_call_scope(model, use_local, deadline_ts=deadline_ts):
            with usage_scope(_project_naming_usage_scope(drive_root, task_id)), limit:
                with expect_connection(model, expected) if expected is not None else nullcontext():
                    if drive_root is not None:
                        from ouroboros.llm_observability import chat_observed

                        msg, _usage = chat_observed(
                            client,
                            drive_root=drive_root,
                            task_id=str(task_id or "project_naming"),
                            call_type="project_naming",
                            **chat_kwargs,
                        )
                    else:
                        msg, _usage = client.chat(**chat_kwargs)
        return visible_model_title(msg, _usage)
    except Exception as exc:
        from ouroboros.llm_attempt import ConnectionUnavailable
        from ouroboros.transport_custody import ProviderNotDispatched

        if outcome is not None and isinstance(exc, ConnectionUnavailable):
            outcome["route_unavailable"] = True
        elif outcome is not None and isinstance(exc, ProviderNotDispatched):
            # A full slot or a rejected request shape does not establish a connection problem.
            from ouroboros.llm_claudexor import ClaudexorModelNotDispatched
            from ouroboros.llm_ollama import OllamaUpgradeRequired
            from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
            from ouroboros.remote_recipients import SEND_REFUSAL

            if isinstance(exc, OllamaUpgradeRequired):
                outcome["route_upgrade"] = True
            elif isinstance(exc, UnidentifiedRouteWithheld):  # an unfinished discovery stays generic: it may settle
                flag = ("route_confirmation" if getattr(exc, "code", "") == "ollama_guard_consent"
                        else "route_unavailable")
                outcome[flag] = True
            elif isinstance(exc, ClaudexorModelNotDispatched) and exc.code == "model_account_unavailable":
                outcome["route_unavailable"] = True
            elif isinstance(exc, ClaudexorModelNotDispatched) and exc.code == SEND_REFUSAL:
                outcome["route_engine_scope"] = True
        log.debug("Light could not supply a project title", exc_info=True)
        return ""


async def llm_project_name_async(
    owner_text: object,
    *,
    timeout_sec: Optional[float] = None,
    use_local: Optional[bool] = None,
    llm_client: Optional[Any] = None,
    drive_root: Optional[Any] = None,
    task_id: str = "",
    outcome: Optional[dict] = None,
) -> str:
    """Name a conversion off the event loop: at most one Light send, full input, no fallback.

    The configured async timeout is further narrowed by the naming deadline; normal refusal,
    timeout and provider failure leave the title empty. Coroutine cancellation still propagates.
    ``outcome`` is ``llm_project_name``'s, filled only from a call that finished before the wait gave up: the worker
    keeps its own private record and hands it back with its result, so a refusal that lands after a timeout (the thread
    outlives ``wait_for``) never reaches the caller's dict, and the conversion tells an unavailable route from an answer
    that never came.
    """
    import asyncio

    if not str(owner_text or "").strip():
        return ""
    eff_timeout = _naming_async_timeout_sec() if timeout_sec is None else float(timeout_sec)
    # Capture both ceilings before scheduling: a delayed worker gets only what remains.
    deadline_ts = time.time() + min(eff_timeout, _naming_timeout_sec())

    def _name_once() -> tuple[str, dict]:
        recorded: dict = {}
        title = llm_project_name(
            owner_text,
            use_local=use_local,
            llm_client=llm_client,
            drive_root=drive_root,
            task_id=task_id,
            caller_deadline_ts=deadline_ts,
            single_attempt=True,
            **({} if outcome is None else {"outcome": recorded}),
        )
        return title, recorded

    try:
        title, recorded = await asyncio.wait_for(
            asyncio.to_thread(_name_once), timeout=max(0.0, deadline_ts - time.time()),
        )
    except Exception:
        log.debug("Inline project naming did not return a title", exc_info=True)
        return ""
    if outcome is not None:
        for flag in ("route_unavailable", "route_confirmation", "route_upgrade", "route_engine_scope"):
            if recorded.get(flag):
                outcome[flag] = True
    return title


def _refresh_root_cost_after_naming(drive_root: Any, task_id: str) -> None:
    """Refresh a terminal root projection after the naming attempt settles."""
    try:
        from types import SimpleNamespace

        from ouroboros.agent_task_pipeline import _set_root_post_task_checkpoint
        from ouroboros.task_results import load_task_result

        current = load_task_result(drive_root, task_id) or {}
        refreshed = {**current, "id": task_id, "budget_drive_root": str(drive_root)}
        _set_root_post_task_checkpoint(
            SimpleNamespace(drive_root=pathlib.Path(drive_root)), refreshed, "refresh",
        )
    except Exception:
        log.debug("project naming cost refresh failed for %s", task_id, exc_info=True)


def _slot_address(endpoint: str) -> str:
    """One spelling for a server's loopback names (``localhost``, ``127.0.0.1``, ``::1``; scheme, port and path kept),
    for the naming slot comparison alone: request-wire evidence keeps each exact address."""
    from urllib.parse import urlsplit, urlunsplit

    from ouroboros.server_window import host_address

    try:
        parts = urlsplit(endpoint)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return endpoint
    if host != "localhost" and str(host_address(host) or "") not in ("127.0.0.1", "::1"):
        return endpoint
    return urlunsplit((parts.scheme, f"127.0.0.1:{port}" if port else "127.0.0.1", parts.path, parts.query, ""))


def _local_engine_stated(model: str) -> bool:
    """Whether a local engine stated its own window for this route (capability evidence from ``server_metadata``:
    llama.cpp, vLLM, Ollama or LM Studio answering for itself), read from the record without a fetch; an owner's window
    acknowledgement keeps the statement beneath it (``server_window``). A gateway on a private address forwarding to a
    cloud model states none."""
    from ouroboros import capability_evidence as ce
    from ouroboros.llm_routing import resolve_target
    from ouroboros.server_window import SOURCE_SERVER_METADATA

    target = resolve_target(model)
    identity = target.get("capability_route") or target
    evidence = ce.probe(ce.canonical_evidence_root(), provider=target.get("provider", ""),
                        model=str(identity.get("model") or model), base_url=identity.get("base_url", ""),
                        allow_fetch=False, target=target, api_key=target.get("api_key", ""))
    return SOURCE_SERVER_METADATA in (evidence.source, (evidence.server_window or {}).get("source"))


def _light_shares_turn_slot(light: Tuple[str, bool], turn_lead: Optional[Dict[str, Any]]) -> bool:
    """Whether the Light naming call on ``light`` would queue on the local model the named turn runs on: one address
    (``llm_openai_compatible.local_endpoint``, loopback names as one, ``_slot_address``) that is the built-in model's,
    or a server whose local engine stated its own window (``_local_engine_stated``). A gateway on a private address
    forwarding to a cloud model shares no model slot, and its name keeps the call.

    The turn runs on the model it carries (``turn_lead``, ``route_choice.task_lead``: a Main chat's own choice),
    else on Main's route, which an empty Light slot follows too. A route that cannot be read keeps the call."""
    try:
        from ouroboros.llm_openai_compatible import local_endpoint
        from ouroboros.route_choice import following_route

        turn = (str(turn_lead["model"]), bool(turn_lead["use_local"])) if turn_lead else following_route("main")
        slot = _slot_address(local_endpoint(*light))
        if not slot or slot != _slot_address(local_endpoint(*turn)):
            return False
        return light[1] or turn[1] or _local_engine_stated(turn[0]) or _local_engine_stated(light[0])
    except Exception:
        log.debug("the naming slot check failed; the call is kept", exc_info=True)
        return False


def spawn_turn_namer(
    drive_root: Any, task_id: str, text: str, *, broadcast: Optional[Callable[[dict], None]] = None,
    fallback_candidates: Sequence[object] = (), turn_lead: Optional[Dict[str, Any]] = None,
) -> None:
    """Coin an LLM title for a direct turn that started working, in a DAEMON thread.

    A non-empty ``fallback_candidates`` entry means an admission display name
    already stands. A failed Light call leaves it alone, without model proof.

    Called once per Main turn from the first non-addressing tool-call frame (the
    seam that already stamps that frame as work: ``supervisor/log_addressing.py``),
    so a greeting that runs no tool costs no naming call while a turn that does
    real work gets a human title as its block becomes the task card. Writes the
    coined ``suggested_name`` onto the task result (turn-into-project then reuses
    it with zero extra call) and, via ``broadcast``, emits a ``task_named`` event so
    the live card shows the title. NEVER blocks the task. ``drive_root`` is captured at
    CALL time — NOT read from a mutable module global at thread-execution time — so a later
    context switch (or a test that swaps the supervisor drive) can't redirect this thread's
    write. Skips cleanly unless ``drive_root`` is a real directory (test safety: a stub /
    MagicMock drive must never materialise a stray path — chat_observed persists BEFORE the
    LLM call). Fail-soft.

    Light is not asked when its call would wait in, then hold, the local model slot the turn's next round needs:
    the model the turn carries (``turn_lead``), else Main's (``_light_shares_turn_slot``; council 28.11: a local 9B
    spent the name's whole budget reasoning and held the slot 6.2 s). That is decided here, before any thread starts,
    on the one scoped Light binding the call itself then uses: model, lane, account and the expected remote
    connection are captured together in this caller's ``live_route_scope``, and the worker thread sends on that
    binding without a second selection read, so the skip and the send answer one reading. A capture that cannot
    be read whole leaves the worker its own fresh selection, fail-soft as before. A standing name stays, else the
    request's first words name the turn (``fallback_project_name``), never over a name already saved."""
    from ouroboros.settings_integrity import copy_task_settings_context

    body = " ".join(str(text or "").split())
    if not body:
        return
    try:
        if not pathlib.Path(str(drive_root)).is_dir():
            return
    except (OSError, TypeError, ValueError):
        return

    deadline_ts = time.time() + _naming_timeout_sec()
    selected: Optional[Tuple[str, bool, str, Any]] = None
    asks_light = True  # a capture that failed whole keeps the call and the worker's fresh selection
    try:
        from ouroboros.llm_routing import resolve_target, target_connection_identity
        from ouroboros.model_slots import route_binding
        from ouroboros.route_choice import live_route_scope

        with live_route_scope() as read:  # one scoped reading: the skip decision and the send's binding
            light = _light_naming_route(None, read)
            # The account and the remote connection belong to the same selection as the model:
            # ``llm_substitution.send_account`` re-reads the role's live pin at dispatch when no override
            # is passed, and a request whose connection cannot be captured is never started unbound. All
            # four travel together, or the capture failed whole and the worker keeps its own fresh
            # selection.
            account = route_binding(light[0], light[1], "light")[2]
            expected = None if light[1] else target_connection_identity(resolve_target(light[0]))
            selected = (light[0], light[1], account, expected)
            asks_light = not _light_shares_turn_slot(light, turn_lead)
    except Exception:
        selected = None
    if not asks_light and any(fallback_candidates):
        return  # the admission display name already stands

    def _coined() -> Optional[str]:
        """Light's title ("" when it gave none), or None when the call outlived the naming window."""
        # Stop publishing after the naming window plus the existing settlement
        # slack. A physical call may outlive that wait; keep its late cost refresh.
        _result: list[str] = []
        _detached = threading.Event()
        _finished = threading.Event()
        _refresh_lock = threading.Lock()
        _refreshed = False

        def _refresh_detached_once() -> None:
            nonlocal _refreshed
            with _refresh_lock:
                if _refreshed:
                    return
                _refreshed = True
            _refresh_root_cost_after_naming(drive_root, task_id)

        def _call() -> None:
            try:
                _result.append(llm_project_name(
                    body, drive_root=drive_root, task_id=task_id, caller_deadline_ts=deadline_ts,
                    **({"selected": selected} if selected is not None else {}),
                ))
            except Exception:
                log.debug("turn namer inner call failed for %s", task_id, exc_info=True)
            finally:
                _finished.set()
                if _detached.is_set():
                    _refresh_detached_once()

        settings_context = contextvars.Context()
        copy_task_settings_context(settings_context)
        inner = threading.Thread(target=settings_context.run, args=(_call,), name=f"namer-call-{task_id}", daemon=True)
        inner.start()
        if not _finished.wait(timeout=max(0.0, deadline_ts + 30.0 - time.time())):
            _detached.set()
            # Close the race where settlement lands between wait() and
            # the detached marker. The once-guard covers both interleavings.
            if _finished.is_set():
                _refresh_detached_once()
            log.debug("turn namer exceeded its wall-clock bound for %s; skipped", task_id)
            return None
        inner.join()
        if not _result:
            log.debug("turn namer exceeded its wall-clock bound for %s; skipped", task_id)
            return None
        return _result[0]

    def _work() -> None:
        try:
            coined = _coined() if asks_light else ""
            if coined is None:
                return
            if not coined and any(fallback_candidates):
                _refresh_root_cost_after_naming(drive_root, task_id)
                return  # the admission display name already stands
            name = coined or fallback_project_name(body)
            if not name:
                return
            from ouroboros.task_results import (
                STATUS_RUNNING,
                load_task_result,
                write_task_result,
            )

            # Persist suggested_name as same-status ENRICHMENT, not a RUNNING transition: a
            # fast task may already be terminal (completed/failed/cancelled) by the time this
            # daemon finishes, and write_task_result's monotonic guard DROPS a regressing
            # RUNNING write — which would silently lose the name the convert path reuses.
            # Writing under the current on-disk status lets the monotonic guard's same-status
            # enrichment carry the field through (and a benign drop only in the rare race where
            # the status advanced past our read — acceptable for a best-effort title).
            current = load_task_result(drive_root, task_id) or {}
            status = str(current.get("status") or "") or STATUS_RUNNING
            written = {"kept": False}

            def _unless_adopted(existing: Dict[str, Any], fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
                """In the write itself: a Continue's adopted subject outranks this late cosmetic name, and a fallback
                never replaces a name already saved (a resumed turn's coined one)."""
                written["kept"] = not work_name_adopted(existing) and bool(
                    coined or not str(existing.get("suggested_name") or "").strip())
                return fields if written["kept"] else None

            stored = write_task_result(drive_root, task_id, status, suggested_name=name, model_coined_name=coined or None,
                                       _field_projector=_unless_adopted)
            # A cosmetic namer may settle concurrently with or after the ordinary
            # post-task worker.  The shared refresh/checkpoint critical section
            # linearizes both cases without marking an unfinished phase complete.
            _refresh_root_cost_after_naming(drive_root, task_id)
            if broadcast is not None and written["kept"] and stored.get("suggested_name") == name:
                try:
                    event = {"type": "task_named", "task_id": task_id, "suggested_name": name}
                    broadcast({**event, "model_coined": True} if coined == stored.get("model_coined_name") == name else event)
                except Exception:
                    log.debug("task_named broadcast failed for %s", task_id, exc_info=True)
        except Exception:
            log.debug("turn namer failed for %s", task_id, exc_info=True)

    try:
        settings_context = contextvars.Context()
        copy_task_settings_context(settings_context)
        threading.Thread(target=settings_context.run, args=(_work,), name=f"namer-{task_id}", daemon=True).start()
    except Exception:
        log.debug("turn namer thread spawn failed for %s", task_id, exc_info=True)


def summary_names_run(metadata: Any, task_contract: Any = None) -> bool:
    """An accepted closing sentence names a wake or an unbound schedule run.

    Completion admission already excludes children; an ordinary root's sentence is only its closing line.
    """
    from ouroboros.consciousness_authority import is_focus_wake, is_own_clock_wake
    from ouroboros.dialogue_provenance import presence_caller_binding
    from types import SimpleNamespace

    meta = metadata if isinstance(metadata, dict) else {}
    occurrence = meta.get("schedule_occurrence")
    binding = presence_caller_binding(SimpleNamespace(task_metadata=meta, task_contract=task_contract))
    return (is_own_clock_wake(meta) or is_focus_wake(meta)
            or (isinstance(occurrence, dict) and bool(str(occurrence.get("schedule_id") or "").strip())
                and bool(str(occurrence.get("token") or "").strip()) and binding is None))


def admission_names(body: Dict[str, Any], description: str) -> tuple:
    """The run's owner-facing name at admission: ``(title, suggested_name)``.

    A caller-supplied title is AUTHORSHIP — it fills both slots, exactly as a
    chat turn promoted into a task does. Without one, the request's first line is
    DERIVED for display only: it fills ``suggested_name`` (what the live card,
    history replay and the Project lifecycle row read) and leaves ``title``
    empty, so a truncated prompt never outranks a real name coined later. Lexical
    only — markdown is stripped before the first line is taken, then the shared
    title cleaner caps it at the project-name length (P5: no model call, and
    therefore no benchmark-visible cost for a scripted run).
    """
    from ouroboros.projects_registry import PROJECT_NAME_MAX
    from ouroboros.utils import strip_markdown

    explicit = clean_model_title(strip_markdown(str(body.get("title") or "")), max_len=PROJECT_NAME_MAX)
    if explicit:
        return explicit, explicit
    return "", clean_model_title(strip_markdown(description), max_len=PROJECT_NAME_MAX)


def captured_project_title(sources: Sequence[Dict[str, Any]]) -> tuple[str, str]:
    """An authored title or its producer's matched Light result; never a card preview. ``sources`` are the work's first
    verified episode's (``verified_work_episodes``), which a Continue's ``Continue: `` wrapper never is."""
    from ouroboros.projects_registry import PROJECT_NAME_MAX

    for row in sources:
        title = row.get("title")
        if isinstance(title, str) and title.strip() and len(title.strip()) <= PROJECT_NAME_MAX:
            return title.strip(), "explicit_task_title"
    for row in sources:
        title = row.get("model_coined_name")
        if (isinstance(title, str) and title.strip() and len(title) <= MAX_PROJECT_NAME
                and title == row.get("suggested_name")):
            return title, "stored_model_name"
    return "", ""


def captured_project_request(root, task_id: str, sources: Sequence[dict], origin: dict) -> str:
    """Name from the accepted opening only. Conversion never reads attachment contents or the episode brief."""
    import json

    from ouroboros.chat_uploads import stored_refs
    from ouroboros.api_continuation import API_REQUEST_FIELDS, accepted_api_opening
    from ouroboros.owner_continue import restore_original_opening

    for row in sources:
        if row.get("task_id") != task_id or row.get("parent_task_id") or "api_admission" not in row:
            continue
        api = accepted_api_opening(row, row.get("metadata") or {}, task_id, [])
        return json.dumps({key: api[key] for key in API_REQUEST_FIELDS if key in api}, ensure_ascii=False) if api else ""
    ref, text = origin.get("ref"), origin.get("text")
    if not ref or not text:
        return ""
    snapshot = origin.get("snapshot") or {}
    original = {"origin_message_ref": ref, "content": text}
    if not restore_original_opening(root, original, snapshot, None)[0]:
        return ""
    if original.get("placeholder_text"):
        files = [item["name"] for item in stored_refs(original.get("attachments"))
                 if item.get("name") and (item.get("upload") or item.get("sha256")) and not item.get("unavailable")]
        return f"{text}\nAttached filenames: {json.dumps(files, ensure_ascii=False)}" if files else ""
    for row in sources:
        meta = row.get("metadata") or {}
        if (meta.get("late_answer") is not None or meta.get("card_press") is not None
                ) and (row.get("origin_message_ref") or meta.get("origin_message_ref")) == ref:
            # Only the admitted top-level title can suppress a naming call.
            naming = late_input_names(root, {key: meta[key] for key in ("late_answer", "card_press") if key in meta}, text)
            return naming[1] if naming is not None else ""
    return text


def derived_run_name(task: Dict[str, Any]) -> str:
    """The name a listed run shows until its namer coins one: its stored ``suggested_name``, else
    ``admission_names`` over its request — the description a caller or a delegation wrote (a child's
    text opens with its role block), else the owner's own text. A Presence turn's text is its
    correspondent's words, never its name. "" when nothing names it."""
    stored = str(task.get("suggested_name") or "").strip()
    if stored or task.get("_presence_turn"):
        return stored
    request = task.get("description") or task.get("objective") or task.get("text") or ""
    return admission_names(task, str(request))[1]


def without_continue(name: Any) -> str:
    """``name`` without the host's own ``Continue: `` prefixes, however many; every reader of a work's name strips them
    here (the card's JavaScript pins the same prefix)."""
    name = str(name or "").lstrip()
    while name.startswith(CONTINUE_TITLE_PREFIX):
        name = name[len(CONTINUE_TITLE_PREFIX):].lstrip()
    return name.strip()


def has_model_coined_name(record: Dict[str, Any]) -> bool:
    """Only the namer's proof for this exact suggestion, not for one it replaced."""
    coined = record.get("model_coined_name")
    return isinstance(coined, str) and bool(coined.strip()) and coined == record.get("suggested_name")


def summary_stands_as_name(record: Dict[str, Any]) -> bool:
    """A run's display name is its own closing sentence and no author titled it: the equality the closing write
    leaves, its gist's first sentence (``task_finalization``), or the whole gist a one-sentence summary wrote before.
    Every root once took its sentence as its name, so the current producer's narrower rule proves less. A name its
    namer coined (``model_coined_name``, the same bytes) is that name, whatever the sentence says."""
    from ouroboros.text_sentences import first_sentence

    name, gist = str(record.get("suggested_name") or "").strip(), str(record.get("wake_summary") or "").strip()
    return (bool(name) and name in (gist, first_sentence(gist)) and not str(record.get("title") or "").strip()
            and not has_model_coined_name(record))


def summary_name_word(record: Dict[str, Any]) -> Dict[str, bool]:
    """``named_by_summary`` for a work's own carrier of its name and closing sentence: ``summary_stands_as_name``, read
    from the whole record before a projection shortens the gist or leaves the coined name behind; {} without both."""
    if not (str(record.get("suggested_name") or "").strip() and str(record.get("wake_summary") or "").strip()):
        return {}
    return {"named_by_summary": summary_stands_as_name(record)}


def _host_subject(record: Dict[str, Any]) -> str:
    """What the host itself calls an unnamed run: its wake's cause, its schedule, else its request's first line."""
    from ouroboros.task_finalization import wake_cause_title

    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return (wake_cause_title(metadata) or str(record.get("schedule_name") or metadata.get("schedule_name") or "").strip()
            or derived_run_name({**record, "suggested_name": ""}))


def work_shown_name(record: Optional[Dict[str, Any]]) -> str:
    """A work's name as its card shows it (coined, else authored); a sentence standing in for one gives way to its subject."""
    record = record if isinstance(record, dict) else {}
    if summary_stands_as_name(record):
        return without_continue(_host_subject(record))
    return without_continue(record.get("suggested_name")) or without_continue(record.get("title"))


def work_name_open(record: Dict[str, Any]) -> bool:
    """No author titled this work and its display name is empty or provably the host's own stand-in. A name the
    record cannot prove host-derived may be someone's choice, and stays."""
    if str(record.get("title") or "").strip() or has_model_coined_name(record):
        return False
    shown = str(record.get("suggested_name") or "").strip()
    return not shown or summary_stands_as_name(record) or shown == _host_subject(record)


def work_name_adopted(record: Dict[str, Any]) -> bool:
    """A Continue's author gave this work its subject: ``adopt_continued_work_name`` writes both slots with one name."""
    title = str(record.get("title") or "").strip()
    return bool(title) and title == str(record.get("suggested_name") or "").strip()


def continued_work_name(proposed: Any) -> str:
    """The name a Continue's author proposed as it would stand; "" when nothing is left of it."""
    from ouroboros.projects_registry import PROJECT_NAME_MAX
    from ouroboros.utils import strip_markdown

    return without_continue(clean_model_title(strip_markdown(str(proposed or "")), max_len=PROJECT_NAME_MAX))


def adopt_continued_work_name(txn: Any, work_id: str, name: str) -> tuple:
    """``(name, "")`` when the work's first record carries this name after this transaction, else ``("", why)``.

    The caller's own write commits or rolls back with it. Enriches that terminal record, both slots at once: ``title``
    is the first-writer mark, so a later Continue cannot rename it. Its status, outcome, sentence, attempt and clock
    are not written. Reads and writes that one address only."""
    from ouroboros.obligations import pending_drive_rule
    from ouroboros.task_results import require_writable_task_result_schema, stamp_task_result_schema
    from ouroboros.utils import utc_now_iso

    try:
        current = txn.load(work_id)
        if not current:
            return "", "the work's first record is missing"
        if not str(current.get("status") or "").strip() or str(current.get("task_id") or "") != work_id:
            raise ValueError("unbindable first record")
        require_writable_task_result_schema(current)
    except ValueError:
        log.debug("Naming work %s failed", work_id, exc_info=True)
        return "", "the work's first record could not be read or written"
    if str(current.get("title") or "") == name:  # the same name again (a retried call) is that name standing
        return name, ""
    if not work_name_open(current):
        return "", f"the work is already named {work_shown_name(current)!r}"
    updated = {**current, "title": name, "suggested_name": name, "updated_at": utc_now_iso()}
    updated.pop("own_time_title", None)  # the author's replacement is not the clock's default, even with the same words
    updated = stamp_task_result_schema(updated)
    txn.store_task(updated, pending_drive=pending_drive_rule(txn, current, updated), current=current)
    return name, ""


def late_input_names(root: Any, metadata: Dict[str, Any], owner_words: str) -> Optional[tuple]:
    """``(suggested_name, naming input)`` of the head a late answer or a press on a finished author's card
    starts, never its host frame: ``answered`` is what it answers (``owner_quiz.late_answer_name``,
    ``card_store.card_press_name``), the owner's words when that is empty. Derived as ``admission_names``
    derives: an authored ``metadata.title`` wins and needs no namer (naming input ``""``). Otherwise the one
    Main namer at first work (``spawn_turn_namer``) reads the answered text and the owner's words, with the
    admission name as its fallback; an input that later joins the head never renames it.
    None means no typed late-input provenance; a missing question does not discard accepted words.
    """
    from ouroboros.card_store import card_press_name
    from ouroboros.owner_quiz import late_answer_name

    answered = (late_answer_name(metadata["late_answer"]) if metadata.get("late_answer") is not None
                else card_press_name(root, metadata.get("card_press")))
    if answered is None:
        return None
    title, name = admission_names(metadata, answered or owner_words)
    return name, "" if title else "\n".join(part for part in (answered, owner_words) if part)
