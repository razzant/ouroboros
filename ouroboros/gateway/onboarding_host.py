"""The onboarding page route: one wizard host for every shell.

``GET /onboarding`` serves the selected complete setup page, else the builtin
wizard. ``?builtin=1`` explicitly opens recovery. Three consumers share it:

* the desktop launcher, which opens this URL in its main window where the
  owner's own interface at ``/`` shows no setup (``launcher_onboarding``);
* the blocking overlay of an already-running but unconfigured app, which
  frames this URL instead of an inlined ``srcdoc`` document;
* an ordinary browser / Docker / Linux-fallback owner, who can open it directly.

The route is deliberately SIDE-EFFECT-FREE. Provider-default normalization is
computed for display only and never persisted: on a genuinely fresh install the
first bytes of ``settings.json`` must be the owner's own onboarding save, which
is exactly what the fresh-install proofs (a new install's defaults, install
presets) are gated on.

``GET /api/onboarding/bootstrap`` is the same derivation as JSON for a client
that renders its own setup: the page's embedded bootstrap, byte for byte, plus
the readiness ``GET /api/onboarding`` answers with its status. Completing setup
stays ``POST /api/onboarding/complete``, the one atomic writer.

``GET /api/onboarding/complete?attempt=<id>`` reads back ONE completion attempt
whose answer the client lost. Readiness cannot say that: an older provider
already passes it. The settings document names the attempt its completion write
came from, and this process remembers how the runs it served ended
(``recorded_attempt``, around the writer's own commit boundary).

``/api/onboarding/restart`` is the one restart setup asks for by itself: a FIRST setup chose another Access than this
process runs. The completion offers it in its answer (``FIRST_ACCESS_HEADER``), and the readiness probe repeats the
offer beside its 204 for a page closed in the middle; it is one act, and gone for good once used or passed by.
"""

from __future__ import annotations

import functools
import json
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional

from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from ouroboros.gateway._helpers import json_error
from ouroboros.gateway.owner_settings import (
    CommitBoundary,
    SettingsDocumentBusy,
    SettingsDocumentUnreadable,
    _owner_settings_document,
    unsaved_error,
)
from ouroboros.onboarding_wizard import render_onboarding_html
from ouroboros.server_runtime import apply_runtime_provider_defaults, has_startup_ready_provider
from ouroboros.settings_setup_contract import ATTEMPT_ID_FIELD, ONBOARDING_ATTEMPT_KEY, parse_completion_attempt
from ouroboros.setup_bootstrap import build_setup_bootstrap

_NO_STORE = {"Cache-Control": "no-store"}
FIRST_ACCESS_HEADER = "X-Ouroboros-First-Access"


def _consciousness_control(request: Request) -> "tuple[bool | None, bool]":
    """``(enabled, first_state)``: the consciousness control as the state shows it, read without writing, and whether
    the next boot mints a first state (``state_initialization.first_state_pending``), the one case setup offers its
    Consciousness step. A state that exists but cannot be read, or whose control is unknown, is ``(None, False)``."""
    try:
        from ouroboros.gateway._helpers import request_drive_root
        from supervisor.state import control_value, read_state
        from supervisor.state_initialization import first_state_pending

        root = request_drive_root(request)
        if first_state_pending(root):  # before reading a copy a pending owner Reset sets aside
            return None, True
        known, value = control_value(read_state(root).projection(), "bg_consciousness_enabled")
        return (bool(value) if known else None), False
    except Exception:
        return None, False


def _live_setup(request: Request) -> tuple[dict, dict]:
    """The install's settings view and the web wizard bootstrap derived from it: the one
    derivation the page and its JSON projection share, computed and never persisted. Its Skills
    step is offered only where completion honors the starter ticks (``skill_starter.starter_choice_open``)."""
    from ouroboros.config import SETTINGS_PATH
    from ouroboros.gateway._helpers import request_drive_root
    from ouroboros.gateway.onboarding import _setup_read
    from ouroboros.skill_starter import starter_choice_open

    read, document = _setup_read()
    settings, _changed, _keys = apply_runtime_provider_defaults(read)
    enabled, first_state = _consciousness_control(request)
    return settings, build_setup_bootstrap(settings, "web", fresh_install=not SETTINGS_PATH.exists(),
                                           consciousness_enabled=enabled, consciousness_first_state=first_state,
                                           document=document,
                                           starter_choice=starter_choice_open(request_drive_root(request), settings))


def _due_setup(request: Request) -> Optional[dict]:
    """The wizard's bootstrap while this install still has to be set up, else None: a provider is ready, or the settings
    are there and were not read, and nothing is set up anew over them (the main page says why no work starts)."""
    try:
        settings, bootstrap = _live_setup(request)
    except SettingsDocumentUnreadable:
        return None
    return None if has_startup_ready_provider(settings) else bootstrap


def offer_first_restart(request: Request, access: str = "") -> Dict[str, str]:
    """A finished setup's word on its restart: into ``access`` when it was the FIRST and chose another Access than runs,
    ``""`` for any other. An interface of the owner's own at ``/`` keeps the restart card it knows."""
    served_ui = getattr(request.app.state, "served_ui", None)
    request.app.state.first_restart = access if served_ui is None or served_ui.selection.source == "builtin" else ""
    return first_restart_header(request)


def first_restart_header(request: Request) -> Dict[str, str]:
    """The offer as a header, ``{}`` once it is gone: it was used, the person opened the app without it (``DELETE``),
    Access was saved again, or any work was ever queued or begun in this process."""
    from ouroboros.gateway.settings import _has_running_agent_tasks
    from supervisor import active_activity, queue

    access = getattr(getattr(getattr(request, "app", None), "state", None), "first_restart", "")
    worked = _has_running_agent_tasks() or queue.QUEUE_SEQ_COUNTER_REF["value"] \
        or active_activity.get_direct_activity_registry().begun  # finished work counts too
    return {FIRST_ACCESS_HEADER: access} if access and not worked else {}


async def api_onboarding_restart(request: Request) -> Response:
    """``POST``: the offered restart, through the door Reset uses. ``204`` says that it was asked for; a changed
    ``boot.since`` in ``/api/health`` proves it. ``DELETE`` gives the offer up."""
    from ouroboros.server_control import request_owner_restart

    if request.method == "POST":
        if not first_restart_header(request):
            return json_error("No first setup is waiting for a restart.", 409, reason_code="setup_restart_not_due")
        if not request_owner_restart(request.app.state, require_consumer=True):
            return json_error("This server cannot restart itself.", 409, reason_code="setup_restart_unavailable")
    request.app.state.first_restart = ""
    return Response(status_code=204)


def _reset_interrupted_response(request: Any = None, *, settings_write: bool = False) -> Optional[JSONResponse]:
    """The held Reset's existing boot witness, as this surface's refusal; no setup or settings write may proceed."""
    from ouroboros.server_liveness import boot_document, reset_boot_failed

    boot = boot_document(None, getattr(getattr(request, "app", None), "state", None), jobs=False)
    if not reset_boot_failed(boot):
        return None
    if settings_write:
        return unsaved_error(boot["error"], 409, code="reset_interrupted", reason_code="reset_interrupted")
    return json_error(boot["error"], 409, reason_code="reset_interrupted")


async def api_onboarding(request: Request) -> Response:
    """The blocking first-run overlay — a pure READ (D-8).

    Normalization still runs, but only to shape what the wizard DISPLAYS. It is
    deliberately not persisted here: a GET must never be the first author of
    settings.json. Doing so created the file before the owner had answered
    anything, which (a) silently disqualified the fresh-install latch the
    install-time preset and the ``light`` safety default both depend on, and
    (b) made a page load the author of provider defaults the owner never saw.
    The save paths (POST /api/settings, POST /api/onboarding/complete) keep
    the same normalization and persist it.
    The settings view and the wizard body come from the one live Setup derivation
    that ``/onboarding`` and ``/api/onboarding/bootstrap`` serve, so this body shows
    the consciousness control as the state does too."""
    if (refusal := _reset_interrupted_response(request)) is not None:
        return refusal

    bootstrap = _due_setup(request)
    if bootstrap is not None:
        return HTMLResponse(render_onboarding_html(bootstrap))
    return Response(status_code=204, headers=first_restart_header(request))


async def read_onboarding_draft(request: Request) -> Dict[str, Any] | JSONResponse:
    """The wizard's POSTs share a held-Reset refusal and read an object before any setup work."""
    if (refusal := _reset_interrupted_response(request, settings_write=True)) is not None:
        return refusal
    try:
        body = await request.json()
    except Exception:
        body = None
    if not isinstance(body, dict):
        return unsaved_error("JSON body must be an object.", 400)
    return body


async def onboarding_page(_request: Request) -> Response:
    if _reset_interrupted_response(_request) is not None:
        return RedirectResponse("/", status_code=303)
    try:
        _settings, bootstrap = _live_setup(_request)
    except SettingsDocumentUnreadable:  # no page sets anything up over them, a selected one included
        return RedirectResponse("/", status_code=303)
    served_ui = getattr(_request.app.state, "served_ui", None)
    if served_ui is not None and _request.query_params.get("builtin") != "1":
        page = served_ui.custom_page("onboarding.html")
        if page is not None:
            return HTMLResponse(page, headers=_NO_STORE)
    head = served_ui.appearance_meta(_request.headers) if served_ui is not None else ""
    return HTMLResponse(render_onboarding_html(bootstrap, head), headers=_NO_STORE)


async def api_onboarding_bootstrap(_request: Request) -> JSONResponse:
    """``OnboardingBootstrapResponse``: readiness plus the wizard's bootstrap, written nowhere."""
    if (refusal := _reset_interrupted_response(_request)) is not None:
        return refusal
    try:
        settings, bootstrap = _live_setup(_request)
    except SettingsDocumentUnreadable as exc:
        return json_error(str(exc), 409, reason_code="settings_unreadable")
    return JSONResponse({"ready": has_startup_ready_provider(settings), "bootstrap": bootstrap}, headers=_NO_STORE)


class _AttemptRun:
    """One completion attempt this process ran: its commit boundary, then the envelope it ended with."""

    def __init__(self, boundary: CommitBoundary) -> None:
        self.boundary = boundary
        self.ended = False
        self.status = 0
        self.envelope: Dict[str, Any] = {}

    def end(self, response: JSONResponse) -> None:
        self.status = response.status_code
        self.envelope = json.loads(bytes(response.body) or b"{}")
        self.ended = True


# One entry per explicit Start or Retry; older ones only answer "not confirmed".
_RUNS_KEPT = 16
_runs: "OrderedDict[str, _AttemptRun]" = OrderedDict()
_runs_lock = threading.Lock()


def recorded_attempt(attempt_id: str, boundary: CommitBoundary, body: Callable) -> Callable:
    """``body``, one settings-writer episode, remembering how ``attempt_id`` ended — also
    after its caller stopped waiting (``settings_save_timeout``). Without an id, ``body``."""
    if not attempt_id:
        return body
    run = _AttemptRun(boundary)
    with _runs_lock:
        _runs.pop(attempt_id, None)
        _runs[attempt_id] = run
        while len(_runs) > _RUNS_KEPT:
            _runs.popitem(last=False)

    @functools.wraps(body)
    def episode(request: Request, payload: Any) -> JSONResponse:
        try:
            response = body(request, payload)
        except SettingsDocumentBusy as exc:  # raised before any write; the seam answers it the same way
            run.end(unsaved_error(str(exc), 503, code="settings_busy"))
            raise
        run.end(response)
        return response

    return episode


async def api_onboarding_attempt(request: Request) -> JSONResponse:
    """``OnboardingAttemptResponse``: what became of one completion attempt; writes nothing.

    ``saved`` is true only while the settings document holds THIS attempt's write, so a
    late earlier attempt, another tab or a later save cannot confirm it. The receipt is
    the attempt's own success envelope, present once its post-commit steps returned."""
    attempt_id, error = parse_completion_attempt({ATTEMPT_ID_FIELD: request.query_params.get("attempt", "")})
    if not attempt_id:
        return json_error(error or "attempt is required", 400)
    with _runs_lock:
        run = _runs.get(attempt_id)
    ended = run is not None and run.ended
    committed = run is not None and run.boundary.committed
    envelope = dict(run.envelope) if ended else {}
    failure = {key: envelope[key] for key in ("error", "code", "post_commit_failed") if envelope.get(key)}
    if str(_owner_settings_document().get(ONBOARDING_ATTEMPT_KEY) or "") != attempt_id:
        # Not the current settings: still running, never arrived, refused, or replaced since.
        answer = {"saved": False, **failure} if ended and not committed else {"saved": None}
    elif ended and run.status == 200:
        answer = {"saved": True, "receipt": envelope}
    else:  # stored; a post-commit step failed, is still running, or ran in an earlier process
        answer = {"saved": True, **(failure if committed else {})}
    offer = first_restart_header(request) if "receipt" in answer else {}
    return JSONResponse(answer, headers={**_NO_STORE, **offer})


__all__ = ["FIRST_ACCESS_HEADER", "api_onboarding", "api_onboarding_attempt", "api_onboarding_bootstrap", "api_onboarding_restart",
           "first_restart_header", "offer_first_restart", "onboarding_page", "recorded_attempt"]
