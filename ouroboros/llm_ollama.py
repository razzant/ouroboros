"""Native Ollama transport for positively identified compatible connections.

The saved provider/address/model identity stays unchanged. Discovery reads only
the same root on private endpoints (GET /api/version and /api/ps, POST /api/show
for the route's model), without redirects or inference. Passive lookups may reuse
a negative verdict; a generation cannot trust the version of a previous server:
every physical send has its own read (``_admit`` before a call's first send,
``limit_compatible_send`` for each later one, ``_load_window`` natively), and a
saved identity never stands in for it. A refused, redirected or missing read and
a complete answer in another shape state nothing; a busy, unreachable or cut-short
one withholds the send. What follows a read that states nothing belongs to
``llm_ollama_guard``. The sender owns its client through settlement, including a
late answer after Pause.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
from collections import OrderedDict
from threading import Lock
from urllib.parse import urlunsplit

import httpx

from ouroboros import llm_ollama_guard as guard
from ouroboros.deadline_utils import llm_transport_timeout_sec
from ouroboros.llm_attempt import ConnectionUnavailable
from ouroboros.llm_ollama_policy import (
    completed_load as _completed, contradicted_density, density_statement_key, explicit_load_window, fits_load,
    load_frontier, load_observation, load_statement,
    local_chat_model, optional_show_record, record_window, reply_context_for_current_server, settled_load, shown_manifest,
    stamp_refusal_load as _stamp_refusal, thinking_mode_from_show, tools_from_show, withdraw_density)
from ouroboros.llm_ollama_policy import native_target_key as _identity
from ouroboros.llm_ollama_wire import (  # noqa: F401 - error classes are this module's public names
    OllamaIntegrityError, OllamaRouteUnsettledError, Reply, image_context, names_go_template, native_error_body, ollama_exposure,
    payload_for, GUARD_SINCE, _supports_guard, _version_number, update_to)
from ouroboros.llm_stream import ProviderStreamError
from ouroboros.local_role_order import (
    OLLAMA, alternating_sent, alternating_sent_async, note_accepted, note_props, ordinary_accepted, role_order_refused,
    template_caution,
)
from ouroboros.net_transport import send_cut_scope
from ouroboros.physical_attempt_context import waited_admission
from ouroboros.server_window import ollama_load, ollama_model_maximum, ollama_proxy_evidence, private_host, server_root
from ouroboros.transport_custody import ProviderNotDispatched


def _client_options(target, no_proxy, timeout, *, async_client=False):
    """A client of the connection's own server. Its requests open their own connections, recorded where they open, so
    a send can be cut (``net_transport.cuttable_transport``; ``model_concurrency``) wherever this process reaches the
    server directly (``net_transport.reaches_directly``: ``no_proxy``, the one the send's check recorded on the target
    as ``ollama_probe_no_proxy``, which the queue reads too)."""
    from ouroboros.credential_refusal import require_key
    from ouroboros.net_transport import cuttable_transport, model_proxy_required, reaches_directly, verify_kwargs
    require_key(target)
    headers = dict(target.get("default_headers") or {})
    if str(target.get("api_key") or "").strip():
        headers["Authorization"] = "Bearer " + target["api_key"]
    trust_env = model_proxy_required() or not no_proxy
    direct = reaches_directly(target, no_proxy)
    return dict(headers=headers, trust_env=trust_env, follow_redirects=False, timeout=llm_transport_timeout_sec(timeout),
                **({"transport": cuttable_transport(async_client, trust_env=trust_env)} if direct else verify_kwargs()))


_rejected = OrderedDict()  # identity -> monotonic expiry of a "not Ollama" verdict
_identity_lock = Lock()
_REJECTION_TTL_SEC = 600.0
_REPLACED = {"protocol": "openai-compatible", "replaced": "ollama"}
_SHOW_FIELDS = {"details": dict, "model_info": dict, "capabilities": list, "modelfile": str, "template": str,
                "remote_host": str, "remote_model": str}
#: The ``/v1`` verdict a read left for the one physical send that follows it (``limit_compatible_send``).
_VERDICT = "route_verdict"
#: The accounting wait generation at preparation; a later wait entry expires the verdict.
_VERDICT_WAIT_GENERATION = "route_verdict_wait_generation"
log = logging.getLogger(__name__)


class OllamaProgramChanged(OllamaRouteUnsettledError):
    """A saved Ollama address now serves another program; its native route is retired."""
    code = "ollama_program_changed"


class PreparedConnectionUnavailable(ConnectionUnavailable, ProviderNotDispatched):
    """The connection of a prepared send, unavailable when read again for it (``_restate_consent``): the same refusal,
    with the receipt that releases an attempt its ledger already holds as dispatched."""


def _remember(target, record):
    from ouroboros import capability_evidence as ce
    if not guard.note_ollama(target, record["version"], record["source"]):  # a Settings Test keeps this much
        raise OllamaRouteUnsettledError("Ollama route evidence could not be saved; request not sent")
    if not target.get("settings_test"):
        identity, root = _identity(target), ce.canonical_evidence_root()
        previous = _REPLACED if target.get("route_notice") else target.get("ollama_record")
        if not ce._store_evidence(root, "native_protocols", identity, record, previous=previous):
            # Another discovery or refresh can publish the same model facts with a
            # different observation time. Adopt its saved row, not our unsaved date.
            # The unchanged prior row is not evidence of a successful refresh.
            held = (ce._read(root).get("native_protocols") or {}).get(identity)
            dates = {key: held[key] for key in ("shown_at", "tools_at") if key in held} if isinstance(held, dict) else {}
            shown_at = dates.get("shown_at")  # the same facts read a moment apart: either date (and its tools date)
            if not (shown_at and record.get("shown_at") and held != previous and held == {**record, **dates}):
                raise OllamaRouteUnsettledError("Ollama route evidence could not be saved; request not sent")
            record = held
        with _identity_lock:
            _rejected.pop(identity, None)
    target["ollama_record"] = record
    target.pop("route_notice", None)
    target.pop("replacement_serving_window", None)


def _known(target, identity):
    from ouroboros import capability_evidence as ce
    data = ce._read(ce.canonical_evidence_root())
    record = data.get("native_protocols", {}).get(identity, {})
    target.pop("ollama_record", None)
    target.pop("ollama_density_record", None)
    target.pop("ollama_sizing_record", None)
    target.pop("ollama_sizing_digest", None)
    target.pop("route_notice", None)
    if record.get("protocol") != "ollama":
        if record.get("replaced") == "ollama":
            target["route_notice"] = _replacement_notice(target)
        return False
    target["ollama_record"] = record
    withdrawn = (data.get("main_windows", {}).get(identity.removeprefix("ollama:")) or {}).get("ollama_density_withdrawn")
    if withdrawn and withdrawn == density_statement_key(record):
        target["ollama_sizing_record"] = {}  # the native policy remains available, only its cached density is cold
    with _identity_lock:
        _rejected.pop(identity, None)
    return True


def _rejected_now(identity):
    with _identity_lock:
        return _rejected.get(identity, 0) > time.monotonic()


def _reject(identity):
    with _identity_lock:
        _rejected[identity] = time.monotonic() + _REJECTION_TTL_SEC
        _rejected.move_to_end(identity)
        if len(_rejected) > 128:
            _rejected.popitem(last=False)


def forget_rejection(target, error=None):
    """A failed compatible send may mean the program behind the address changed: discover again next time.
    The caution an admitted send of the call carried still reaches the round, whatever the outcome; beside the
    words of a later send it withheld (``route_caution_used``), never in their place."""
    if isinstance(target, dict) and _discoverable(target):
        with _identity_lock:
            _rejected.pop(_identity(target), None)
        if error is not None and target.get("route_caution"):
            used = target["route_caution"], target.get("route_caution_key", "")
            if getattr(error, "route_caution", None):
                error.route_caution_used = used
            else:
                error.route_caution, error.route_caution_key = used


def route_notices(target, tools=None):
    """The route facts an answered ``/v1`` send carries in its usage: the owner-facing words and, with a caution, the
    route it was minted for (``llm_ollama_guard.unidentified``). A send that offered ``tools`` to a server whose own
    ``/props`` says the template takes none carries that, said once per route (``local_role_order.note_props``)."""
    facts = {key: target[key] for key in ("route_notice", "route_caution", "route_caution_key") if target.get(key)}
    if tools and target.get("template_caution") and "route_caution" not in facts:
        facts["route_caution"], facts["route_caution_key"] = target["template_caution"]
    return facts


def _discoverable(target):
    return target.get("provider") == "openai-compatible" and private_host(target.get("base_url"))


def _url(target, path):
    """Where this metadata read goes: the server root of the base URL (a trailing ``/v1`` is the client's own,
    never the server's root) with the native path, the base URL's query VERBATIM after it and its userinfo in
    the authority, while the words show neither (``llm_ollama_guard.shown_address``).

    The compatible send names the same connection: the SDK client of this route composes each request path
    before the same query bytes (``net_transport.openai_client_class``; the stock SDK folds the path into the
    query) and carries the same userinfo. The query token a gateway routes on travels intact and the path
    keeps the base's own prefix, so on a query- or path-routed gateway the read identifies the same tenant
    that then receives the history. The path is transport-normalized (``httpx.URL`` resolves dot segments
    before the request leaves)."""
    base = httpx.URL(str(target["base_url"]).strip())
    head, separator, query = base.raw_path.decode("ascii", "replace").partition("?")
    netloc = base.netloc.decode("ascii", "replace")
    userinfo = base.userinfo.decode("ascii", "replace")
    return urlunsplit((base.scheme, userinfo + "@" + netloc if userinfo else netloc, server_root(head) + path,
                       query if separator else "", ""))


def ollama_chat_url(target):
    """The native chat destination, shared by the sender and its model slot."""
    return _url(target, "/api/chat")


def _address(target):
    """The server the words name; its path prefix stays out (``llm_ollama_guard.shown_address``)."""
    return guard.shown_address(target["base_url"])


def _set_verdict(target, verdict):
    """The ``/v1`` verdict of the read made just now and its accounting wait generation."""
    from ouroboros._usage_wait import presend_wait_generation

    target[_VERDICT], target[_VERDICT_WAIT_GENERATION] = verdict, presend_wait_generation()


def _pop_verdict(target, default=None):
    target.pop(_VERDICT_WAIT_GENERATION, None)
    return target.pop(_VERDICT, default)


def _document(response, method, path):
    """One metadata reply. A refusal, a redirect that is not followed, an unsupported path and a complete
    answer in another program's shape state nothing (``None``); a busy server or a cut-short reply raises."""
    status = response.status_code
    if status == 404 and path == "/api/show":
        try:
            value = response.json()
        except ValueError:
            return None
        if isinstance(value, dict) and isinstance(value.get("error"), str):
            return value
    if 300 <= status < 400 or status in (401, 403, 404, 405, 501):
        return None
    if status in (408, 429) or status >= 500:
        raise ValueError
    try:
        value = response.json()
    except ValueError:
        if response.content.lstrip()[:1] in (b"{", b"["):
            raise  # a JSON document that began and did not finish
        return None
    if status != 200 or not isinstance(value, dict) or not value or value.get("error") is not None:
        return None
    return value


class OllamaUpgradeRequired(OllamaRouteUnsettledError):
    code, kind, retryable = "ollama_guard_unavailable", "bad_request", False
    route_withheld = True  # nothing was sent: its upgrade sentence is the owner's way out (``loop_transport.note_withheld_route``)

    def __init__(self, message: str):
        super().__init__(message)
        self.route_caution = message


def _metadata(target, path, body=None):
    from ouroboros.transport_custody import is_loopback_base_url
    method = "POST" if body is not None else "GET"
    if admit := waited_admission():
        admit()  # after a wait, the caller's word comes before every read; the sender asks again before the chat
    try:
        response = yield method, path, body
    except httpx.HTTPError as cause:
        error = OllamaRouteUnsettledError(
            f"Could not reach {_address(target)} for its {path} metadata; model request not sent")
        known_native = (target.get("ollama_record") or {}).get("protocol") == "ollama"
        if known_native or not is_loopback_base_url(target["base_url"]):
            error.kind = "transport_unavailable"
        else:
            error.kind = "provider_error"
        error.probe_reason = "Timed out" if isinstance(cause, httpx.TimeoutException) else "Could not reach provider"
        raise error from None
    try:
        return response.status_code, _document(response, method, path)
    except ValueError:
        error = OllamaRouteUnsettledError(
            f"Could not read the {path} metadata of {_address(target)} (HTTP {response.status_code}); "
            "model request not sent")
        error.status_code = response.status_code
        from ouroboros.failure_classification import parse_retry_after_header
        error.retry_after_sec = parse_retry_after_header(response.headers)
        raise error from None


def _model_record(shown, digest, version, model):
    """One record of the model's facts from ``/api/show`` of ``model``. ``template_source``: the template Ollama chose:
    only a GGUF's Jinja one may refuse a turn order (``llm_ollama_wire.GGUF_TEMPLATE``); a Go template joins turns itself.
    ``digest``: the loaded runner's (``/api/ps``), what the record is fresh for; ``selected``: the manifest ``show``
    selected, the identity of its ``tools`` statement (``llm_ollama_policy.shown_manifest``); ``local_model``: a chat
    model that runs on this server, loaded or not (``llm_ollama_policy.local_chat_model``), the one statement that makes
    the route a local engine (``model_concurrency.stated_local_engine``); a record saved without it is not current.
    ``cloud_proxy`` records only affirmative proxy evidence for advice, without retaining its host or model name."""
    from ouroboros.utils import utc_now_iso
    source = {"template_source": shown["template_source"]} if isinstance((shown or {}).get("template_source"), str) else {}
    return {"protocol": "ollama", "version": version, "source": "/api/version+/api/ps+/api/show",
            **({"thinking_mode": thinking_mode_from_show(shown), "maximum": ollama_model_maximum(shown),
                "tools": tools_from_show(shown, model), "selected": shown_manifest(shown), "digest": digest,
                "local_model": local_chat_model(shown, model), "cloud_proxy": ollama_proxy_evidence(shown) is True,
                "shown_at": utc_now_iso(), **source}
               if shown is not None else {})}


def _missing_model(doc, target):
    name = re.escape(target["resolved_model"])
    return bool(re.fullmatch(rf"""model ['"]{name}['"] not found(?:, try pulling it first)?""",
                             str((doc or {}).get("error", ""))))


def _show(target):
    status, shown = yield from _metadata(target, "/api/show", {"model": target["resolved_model"]})
    if status == 404 and _missing_model(shown, target):
        return True, None
    return bool(status == 200 and shown and any(isinstance(shown.get(key), kind) and shown[key]
                                                for key, kind in _SHOW_FIELDS.items())), shown


def _other_program(target):
    """Another program's own documented metadata names it; an error or a missing path names nothing. Each program read
    passes ``local_role_order.note_props`` (llama.cpp's ``/props``; ``None`` for another program, whose read retires a
    statement it never made); a send's admission reads it anyway, a Settings Test or a lookahead keeps nothing."""
    from ouroboros.server_window import PROGRAM_DOCUMENTS, READERS, wanted_ids
    target.pop("replacement_serving_window", None)
    for name, path, shaped in PROGRAM_DOCUMENTS:
        status, doc = yield from _metadata(target, path)
        if status == 200 and shaped(doc):
            if not (target.get("settings_test") or target.get("lookahead")):
                note_props(target, doc if name == "llama.cpp" else None)
                if target.get("ollama_record") or target.get("route_notice"):
                    target["replacement_serving_window"] = next(
                        (read(doc, wanted_ids(target["resolved_model"])) for _, route, read in READERS if route == path), 0)
            return name
    return ""


def _current_version(target):
    _, doc = yield from _metadata(target, "/api/version")
    version = _version_number(doc)
    if version and not _supports_guard(version):
        # A semver alone is not a program identity. /show also identifies an
        # older installation whose /ps endpoint is missing or unavailable.
        recognized, _ = yield from _show(target)
        if recognized:
            guard.note_ollama(target, version, "/api/version+/api/show")
            _note_check(target, "ollama", version=version)
            raise OllamaUpgradeRequired(
                f"Ollama {version} can silently truncate history. Upgrade to {GUARD_SINCE} or later.")
        _, ps = yield from _metadata(target, "/api/ps")
        if target.get("ollama_record") or isinstance((ps or {}).get("models"), list):
            raise OllamaRouteUnsettledError("Conflicting Ollama metadata; model request not sent")
        return ""
    if not version and target.get("ollama_record"):
        if doc is None:
            _, ps = yield from _metadata(target, "/api/ps")
            if ps is None:
                # Silence is no replacement: only another program's own answer retires the native route.
                if program := (yield from _other_program(target)):
                    _note_check(target, program)
                    _set_verdict(target, ("", ""))  # the replacement's own read admits its /v1 send
                    raise OllamaProgramChanged(_retire(target))
                _note_check(target, "")
                raise guard.held(_address(target))  # this connection read Ollama here
        raise OllamaRouteUnsettledError("Could not confirm the current Ollama version; request not sent")
    return version


def _discover(target):
    """``True`` for a supported Ollama. ``None`` when its version and model list answered but the model's own
    metadata did not: signs without proof. ``False`` when nothing names it."""
    version = yield from _current_version(target)
    if not version:
        return False
    _, ps = yield from _metadata(target, "/api/ps")
    if not isinstance((ps or {}).get("models"), list):
        return False
    recognized, shown = yield from _show(target)
    if not recognized:
        return None
    load = ollama_load(ps, {target["resolved_model"]})
    record = _model_record(shown, load.get("digest"), version, target["resolved_model"])
    _remember(target, record)
    target["ollama_sizing_record"] = record  # this discovery did read the tag, even if not loaded
    return True


def _admit(target):
    """This send's own read decides its protocol: ``True`` native Ollama, ``False`` ``/v1``.

    Signs of Ollama without its proof withhold the send, whatever else answers. Another identified program
    takes ordinary ``/v1``. A read that names nothing is withheld where Ollama was seen at the address;
    elsewhere it needs the connection's admission and carries a caution (``llm_ollama_guard.unidentified``).
    A ``/v1`` verdict decides only the physical send that follows this read (``limit_compatible_send``)."""
    target.pop(_VERDICT, None)
    target.pop("template_caution", None)  # a statement of this read only (``note_props``), as a queue wait reads again
    found = yield from _discover(target)
    if found is None:
        raise OllamaRouteUnsettledError("Conflicting Ollama metadata; model request not sent")
    program = "ollama" if found else (yield from _other_program(target))
    _note_check(target, program, version=(target.get("ollama_record") or {}).get("version", "") if found else "")
    if not found:
        # Another program named itself: no caution. Else the connection's admission, with its caution and route,
        # or what withholds the send (``llm_ollama_guard.unidentified`` raises it).
        _set_verdict(target, ("", "") if program else guard.unidentified(target, _address(target)))
    return bool(found)


def _note_check(target, program, **observed):
    """What this connection's own check identified, for Settings; a Test keeps it only on the draft send.
    Ollama's own read retires another program's statement (``note_props``); a lookahead keeps nothing."""
    if target.get("settings_test"):
        target["_test_observed_program"] = program
        return
    guard.note_check(target, program or guard.UNIDENTIFIED, **observed)
    if program == "ollama" and not target.get("lookahead"):
        note_props(target, None)


def _load_window(target, requested, *, sizing_only=False, leave=False, refresh_locality=False):
    """Return (bounded num_ctx, observed load); only a live read of the tag can permit omission or refresh a cut."""
    from ouroboros.capability_evidence import _CONFIRMED_TTL_SEC
    from ouroboros.context_window import _window_age
    record = target.get("ollama_record") or {}
    version = yield from _current_version(target)
    if not version:
        raise OllamaRouteUnsettledError("Could not confirm the current Ollama version; request not sent")
    target["ollama_load_frontier"], withdrawn = load_frontier(target)
    _, ps = yield from _metadata(target, "/api/ps")
    if not isinstance((ps or {}).get("models"), list):
        raise OllamaRouteUnsettledError("Could not confirm the current Ollama model list; request not sent")
    _note_check(target, "ollama", version=version)  # this read found Ollama again, also after a check that did not
    same_version = record.get("version") == version
    loaded, digest = load_observation(ps, target)
    conflict = contradicted_density(target, loaded, digest)
    if conflict:
        withdraw_density(target, conflict)
    retired = conflict or (withdrawn and withdrawn == density_statement_key(record))
    if sizing_only:
        target.pop("ollama_density_record", None)
        target["ollama_sizing_digest"] = digest  # a forecast can reject stale /show facts without another read
        if retired:
            target.setdefault("ollama_sizing_record", {})  # a fresh discovery still owns its own /show
    else:
        target.pop("ollama_sizing_digest", None)  # the send has read its own load; no earlier sizing observation governs
        target.pop("ollama_sizing_record", None)
    if sizing_only and not requested and same_version:
        return 0, loaded
    fresh = bool(record.get("shown_at") and _window_age(record["shown_at"]) < _CONFIRMED_TTL_SEC)
    current = bool(same_version and digest and record.get("digest") == digest and fresh and "local_model" in record)
    # Read leave after /ps: the old runner can still be loaded after a tag is repulled or the owner edits Fallback.
    # A failed optional read proves neither absent tools nor locality; a complete reply can restate the policy.
    extra = current and ((record.get("tools", False) is False and _leave(leave)) or
                         (refresh_locality and target.get("ollama_local_model", record.get("local_model")) is True))
    target["ollama_tools_read"] = False
    if not current or extra:
        target["ollama_local_model"] = None
        try:
            recognized, shown = yield from _show(target)
            if not recognized and not extra:
                raise OllamaRouteUnsettledError("Ollama returned invalid model metadata; request not sent")
            updated = _model_record(shown, digest, version, target["resolved_model"]) if recognized else None
            target["ollama_local_model"] = (updated or {}).get("local_model")  # this send's own answer, saved or not
            if extra and recognized:
                updated = {**optional_show_record(record, updated, shown),
                           **({"cloud_proxy": updated["cloud_proxy"]} if shown else {})}
            if recognized and record and (any(record.get(key) != updated.get(key) for key in (
                    "version", "digest", "maximum", "thinking_mode", "template_source", "tools", "selected",
                    "local_model", "cloud_proxy"))
                           or "tools" in updated and "tools" not in record
                           or bool(shown) != bool(record.get("shown_at")) or shown is not None and not fresh):
                _remember(target, updated)
        except OllamaRouteUnsettledError:
            if not extra:
                raise
            recognized = False
        if recognized:
            record = updated if shown is not None else {**updated, "local_model": None}
            target["ollama_tools_read"] = True
        else:
            record = {**record, "tools": None, "local_model": None}  # neither omission nor density is confirmed
    window = explicit_load_window(requested, record.get("maximum"))
    if window is None:
        error = OllamaRouteUnsettledError(
            "Ollama did not state the selected model's context maximum. Pull the model or use Auto in Settings.")
        error.code, error.kind, error.retryable = "ollama_window_unavailable", "bad_request", False
        error.presend_guidance = str(error)
        raise error
    target["ollama_thinking_mode"], target["ollama_tools"] = record.get("thinking_mode"), record.get("tools")
    target["ollama_selected"] = record.get("selected", "")
    if not sizing_only:
        # A retired /show can still supply wire policy. Only a new tag read can attest its tokenizer.
        target["ollama_density_record"] = ({**record, "local_model": None}
                                           if retired and not target["ollama_tools_read"] else record)
    elif target["ollama_tools_read"]:
        target["ollama_sizing_record"] = record
    return window, loaded


def _drive(steps, read):
    try:
        step = next(steps)
        while True:
            try:
                response = read(*step)
            except httpx.HTTPError as error:
                step = steps.throw(error)
            else:
                step = steps.send(response)
    except StopIteration as done:
        return done.value


async def _drive_async(steps, read):
    # Advancing the shared metadata protocol can publish under a cross-process
    # store lock. Join each step before releasing its client on cancellation.
    from ouroboros._usage_wait import presend_off_loop

    def advance(value):
        try:
            step = steps.throw(value) if isinstance(value, httpx.HTTPError) else steps.send(value)
        except StopIteration as done:
            return True, done.value
        return False, step

    value = None
    while True:
        done, step = await presend_off_loop(advance, value)
        if done:
            return step
        try:
            value = await read(*step)
        except httpx.HTTPError as error:
            value = error


def _gate(target, *, before_send, no_proxy=False):
    """``True``/``False`` when memory decides without a network read, else ``None``."""
    if not _discoverable(target) or not (target.get("api_key") or target.get("keyless")):
        return False
    if before_send:
        target["ollama_probe_no_proxy"] = no_proxy
    identity = _identity(target)
    known = _known(target, identity)
    if before_send and (known or target.get("route_notice")):
        # A native route saved before addresses were kept, or one retired since: Ollama was read here.
        guard.note_ollama(target, "", "saved native route")
    if known:
        return True
    return False if not target.get("settings_test") and not before_send and _rejected_now(identity) else None


def _discovery_result(target, found):
    if found or target.get("settings_test"):
        return bool(found)
    # Another worker may have identified this route while our metadata read was in flight.
    identity = _identity(target)
    _reject(identity)
    return _known(target, identity)


def is_ollama(target, no_proxy=False, *, before_send=False):
    known = _gate(target, before_send=before_send, no_proxy=no_proxy)
    if known is not None:
        return known
    with httpx.Client(**_client_options(target, no_proxy, 2.0)) as client:
        found = _drive((_admit if before_send else _discover)(target), _metadata_reader(client, target))
    return _discovery_result(target, found)


async def is_ollama_async(target, no_proxy=False, *, before_send=False):
    if not _discoverable(target):
        return False
    from ouroboros._usage_wait import presend_off_loop
    known = await presend_off_loop(_gate, target, before_send=before_send, no_proxy=no_proxy)
    if known is not None:
        return known
    async with httpx.AsyncClient(**_client_options(target, no_proxy, 2.0, async_client=True)) as client:
        found = await _drive_async((_admit if before_send else _discover)(target), _metadata_reader(client, target))
    return await presend_off_loop(_discovery_result, target, found)


def _replacement_notice(target):
    return (f"The program at {_address(target)} no longer answers as Ollama. This connection now uses "
            "OpenAI-compatible /v1. Its native protection against truncating the input is unavailable.")


def _retire(target):
    from ouroboros import capability_evidence as ce
    from ouroboros.llm_ollama_policy import forget_load
    notice = _replacement_notice(target)
    target.pop("ollama_density_record", None)
    if target.get("settings_test"):
        target.pop("ollama_record", None)
        return notice
    identity, root = _identity(target), ce.canonical_evidence_root()
    try:
        with ce._store_transaction(root):
            data = ce._load(root)
            held = data.setdefault("native_protocols", {}).get(identity)
            if held and held.get("protocol") == "ollama" and held != target.get("ollama_record"):
                raise OllamaRouteUnsettledError("Ollama metadata changed during discovery; request not sent")
            if not held or held.get("protocol") == "ollama":
                data["native_protocols"][identity] = _REPLACED
                forget_load(data, target)
                if not ce._save(root, data):
                    raise OSError("could not save the replacement")
    except (OSError, TimeoutError) as exc:
        raise OllamaRouteUnsettledError("Could not retire the prior Ollama window; request not sent") from exc
    _reject(identity)
    target.pop("ollama_record", None)
    target.pop("requested_load_window", None)
    target["route_notice"] = notice
    log.warning("%s", notice)
    return notice


def _http_error(response):
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        # The shared reader consumes the adapter-normalized body; the original
        # response bytes and exact provider sentence remain available.
        error.args = (f"HTTP {response.status_code} from Ollama chat at {guard.shown_address(str(response.url))}",)
        error.status_code = response.status_code
        try:
            error.body = response.json()
            if response.status_code == 400:
                typed = native_error_body(error.body)
                # Accounting keeps the received envelope; the shared reader keeps this typed reading of it.
                error.adapter_typed_body = typed is not error.body
                error.body = typed
        except ValueError:
            error.body = {}
        from ouroboros._usage_response import provider_answer
        error.provider_message = provider_answer(error).innermost()[1] or response.text
        raise


def _read_window(client, target, manual=False):  # no cut: a closing /ps holds no engine
    if manual:
        target["ollama_closing_frontier"], _ = load_frontier(target)
    try:
        with send_cut_scope(None):
            response = client.get(_url(target, "/api/ps"), timeout=2.0)
        window, digest = load_observation(_document(response, "GET", "/api/ps"), target)
    except (httpx.HTTPError, ValueError):
        return None
    if conflict := contradicted_density(target, window, digest):
        withdraw_density(target, conflict)
    return window


async def _read_window_async(client, target, manual=False):
    from ouroboros._usage_wait import presend_off_loop
    if manual:
        target["ollama_closing_frontier"], _ = await presend_off_loop(load_frontier, target)
    try:
        with send_cut_scope(None):
            response = await client.get(_url(target, "/api/ps"), timeout=2.0)
        window, digest = load_observation(_document(response, "GET", "/api/ps"), target)
    except (httpx.HTTPError, ValueError):
        return None
    if conflict := contradicted_density(target, window, digest):
        await presend_off_loop(withdraw_density, target, conflict)
    return window


def _prepare(target, messages, tools, reasoning_effort, max_tokens, tool_choice, temperature, stream, response_format,
             window=0, alternating=None, tools_optional=False, *, loaded=None):
    from dataclasses import replace
    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS
    from ouroboros.llm_attempt import _attempt_request, _finalized_physical_candidate, bound_reply_allowance
    from ouroboros.send_clock import alternating_layout, joined_tail_layout, stamp_clock_note
    from ouroboros.usage_accounting import (
        bind_physical_attempt_context, current_physical_attempt_context, current_physical_attempt_predicate,
    )

    context = current_physical_attempt_context()
    raised = max_tokens > MAIN_REPLY_CEILING_TOKENS and context is not None
    image_urls = []  # each copy reads the leave as it is built; a statement this call did not read withholds none
    target.pop("tools_refused", None)
    payload = payload_for(target, messages, tools, reasoning_effort, max_tokens, tool_choice, temperature, stream=stream,
                          response_format=response_format, window=window, image_urls=image_urls, alternating=alternating,
                          tools_optional=target.get("ollama_tools_read", False) and _leave(tools_optional), defer_reply=raised)
    payload = stamp_clock_note(payload, alternating=alternating_layout(target), joined=joined_tail_layout(target),
                               fresh_source=True)  # a fresh copy
    images = image_context(payload, image_urls)
    bounded = None
    if raised:
        from ouroboros.context_fit import bounded_prompt_tokens_for_payload

        price = {**(images or payload), "max_tokens": max_tokens}
        bounded = bounded_prompt_tokens_for_payload(price, 0)
        sizing = reply_context_for_current_server(context, target, serving_window=window or loaded, native=True)
        with bind_physical_attempt_context(sizing, candidate_predicate=current_physical_attempt_predicate()):
            payload["options"]["num_predict"] = bound_reply_allowance(
                target, price, projected_input=True, prompt_tokens_bounded=bounded,
                serving_window=window or loaded)["max_tokens"]
    payload = _finalized_physical_candidate(target, payload, "ollama/chat")
    target = {**target, "requested_reasoning_effort": reasoning_effort}
    request = _attempt_request(target, payload, image_context=images, prompt_tokens_bounded=bounded,
                               source="provider_test" if target.get("settings_test") else None)
    # The canonical sealed candidate is native JSON. Accounting still reserves
    # the actual native output allowance instead of interpreting absent max_tokens as zero.
    effort = dict(request.effort)
    if "think" in payload:
        effort.update(sent={"think": payload["think"]}, sent_state="explicit")
    request = replace(request, max_completion_tokens=payload["options"]["num_predict"], effort=effort,
                      prompt_count_basis="evaluated" if request.prompt_count_basis else "")
    return payload, request


def prospective_request(target, messages, tools, effort, max_tokens, stream, *, requested, tools_optional=False):
    """Price the same native wire the next generation would send (its catalogue withheld alike, ``payload_for``),
    with no generation or load; its admission read keeps no route fact (``_other_program``), the send's own does."""
    from ouroboros.utils import transport_no_proxy
    target["lookahead"] = True
    no_proxy = transport_no_proxy()
    if not is_ollama(target, no_proxy, before_send=True):
        return None
    with httpx.Client(**_client_options(target, no_proxy, 2.0)) as client:
        try:
            window, loaded = _drive(_load_window(target, requested, leave=tools_optional and bool(tools)),
                                    _metadata_reader(client, target))
        except OllamaProgramChanged:
            return None
    from dataclasses import replace
    from ouroboros.send_clock import alternating_layout
    from ouroboros.tools.vision_media import omit_unmapped_originals
    # The native send's own copy (``_chat_remote``): an original this read found no native form for is priced as its
    # note, read from the bound target's history as the send reads it; pricing records nothing, the send its own.
    messages = omit_unmapped_originals(messages, "native Ollama chat", target, record=False)
    args = messages, tools, effort, max_tokens, "auto", None, stream, None, window
    request = _prepare(target, *args, tools_optional=tools_optional, loaded=loaded)[1]  # same catalogue as the send
    if names_go_template(target):  # a named Go template joins turns itself: its ordinary form is the one admitted
        return replace(request, alternate_clock_free_sha256=None)
    if not request.candidate_image_digests and "pieces" not in (request.sealed_layout or {}).get("local_notice", {}):
        return request
    # With an image both turn orders are this candidate's forms (the alternating copy pairs each image with the text
    # before it, which the native rows do not tell apart afterwards), and a paged copy's other form is a strict
    # template's one notice, made from the messages as that send makes it: the fresh send's identity may be either
    other = _prepare(dict(target), *args, alternating=not alternating_layout(target), tools_optional=tools_optional,
                     loaded=loaded)[1]
    return replace(request, alternate_clock_free_sha256=other.candidate_clock_free_sha256 or other.candidate_raw_sha256)


def _result(response, target, payload):
    from ouroboros._usage_response import preserve_round_finish
    from ouroboros._usage_settlement import settled_cost_facts
    from ouroboros.llm_attempt import attach_processing_receipt
    from ouroboros.llm_local import split_message_reasoning
    msg = response["choices"][0]["message"]
    split_message_reasoning(msg)
    usage = dict(response["usage"])
    usage.pop("_density_route_confirmed", None)  # consumed by physical settlement
    usage.update(response_finish_reason=response["choices"][0]["finish_reason"],
                 cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                 resolved_model=target.get("usage_model") or target["resolved_model"],
                 reported_model=response.get("model"), provider=target["provider"],
                 cost=None, cost_final=False)
    if "_stream_receipt" in response:
        usage["stream_receipt"] = response["_stream_receipt"]
    usage.pop("wire_layout", None)  # host-owned: the shape this call's payload took (``llm_ollama_wire.payload_for``)
    if isinstance(target.get("wire_layout"), dict):
        usage["wire_layout"] = dict(target["wire_layout"])
        withheld = target["wire_layout"].get("tools_withheld")
        if withheld:  # said once per route and model (``local_role_order``)
            usage["route_caution"], usage["route_caution_key"] = template_caution(
                OLLAMA, target, withheld["digest"] or withheld["model"], history=withheld["tool_history"])
    attach_processing_receipt(target, usage)
    usage.update(settled_cost_facts(usage))  # the amount its attempt row's pinned tariff settled, as the ledger has it
    preserve_round_finish(usage, msg, value=response.get("done_reason"), present="done_reason" in response)
    ordinary_accepted(target, "ollama/chat", payload, response)  # a strict route's record ends (``local_role_order``)
    return msg, usage


def _metadata_reader(client, target):
    def read(method, path, body):
        return client.request(method, _url(target, path), timeout=2.0, **({"json": body} if body is not None else {}))
    return read


def limit_compatible_send(target, send, resolve=None, *, request=None):
    """Admit one physical ``/v1`` send to a private compatible connection by its own decision, after its model slot.

    The read its call made just before preparing it (``_admit``) decides its first send; a retry and a send whose
    slot waited read again (``_read_verdict``), with the consent its connection holds then: ``resolve``, the
    route's own resolver, reads it again first, so a consent withdrawn meanwhile admits nothing and a connection
    that no longer serves this send refuses it before the address it was prepared for is asked anything. A send whose
    accounting waited (ledger contention, ``_usage_wait``) after the verdict's read re-reads too: the verdict
    expires with the wait it did not survive. A smaller or first-known replacement buffer must still hold the
    sealed above-Auto ``request``; an incompatible copy is withheld, never resized here. A Settings Test keeps
    the form it checks. What withholds a send raises before it; what admits it stays with the call (``_admitted``).
    A connection no read decides (a public one) only takes its slot."""
    from ouroboros._usage_wait import presend_wait_generation
    from ouroboros.model_concurrency import limit_physical_send

    if "ollama_probe_no_proxy" not in target:
        return limit_physical_send(target, send)
    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS
    raised = request is not None and request.max_completion_tokens > MAIN_REPLY_CEILING_TOKENS
    prepared_window = target.get("replacement_serving_window")
    prepared_generation = target.pop(_VERDICT_WAIT_GENERATION, None)
    prepared = _pop_verdict(target)  # made for this send, never for a later one

    def take_prepared(waited):
        nonlocal prepared
        verdict, prepared = prepared, None
        return verdict if not waited and prepared_generation == presend_wait_generation() else None

    def decide():  # a read beside the send's chat: the send's cut never reaches it
        with send_cut_scope(None):
            verdict = _read_verdict(target, resolve)
            window = target.get("replacement_serving_window")
            if (raised and window and (not prepared_window or window < prepared_window)
                    and not fits_load(request, window)):
                raise OllamaRouteUnsettledError(
                    f"The server's current {window}-token context window does not fit the prepared request; request not sent")
            return verdict

    async def prepare_async(waited):
        from ouroboros._usage_wait import presend_read_off_loop
        verdict = take_prepared(waited) or await presend_read_off_loop(decide)

        async def admitted_send():  # can publish the caution only after the final admission check
            _admitted(target, verdict)
            return await send()

        return admitted_send

    def prepare_sync(waited):
        verdict = take_prepared(waited) or decide()

        def admitted_send():
            _admitted(target, verdict)
            return send()

        return admitted_send

    return limit_physical_send(target, send, prepare_send=prepare_async if inspect.iscoroutinefunction(send)
                               else prepare_sync)


def _read_verdict(target, resolve):
    """The read of a physical send no earlier read was made for: raises what withholds it, else its ``/v1`` verdict."""
    if resolve is not None and not target.get("settings_test"):
        _restate_consent(target, resolve)
    with httpx.Client(**_client_options(target, target["ollama_probe_no_proxy"], 2.0)) as client:
        reader = _metadata_reader(client, target)
        if _known(target, _identity(target)):
            try:
                _drive(_load_window(target, 0, sizing_only=True), reader)
            except OllamaProgramChanged:  # the replacement named itself (``_current_version``)
                return _pop_verdict(target, ("", ""))
        elif not _drive(_admit(target), reader):
            return _pop_verdict(target)
    raise OllamaRouteUnsettledError("This /v1 request now needs Ollama native chat; request not sent")


def _admitted(target, verdict):
    """The decision that admits this physical send: ``(caution, route)``, empty for a program that named itself.
    The call keeps the caution of its first send that was told one (the route at its first use), whatever later
    sends find."""
    words, route = verdict
    if words and not target.get("route_caution"):
        target["route_caution"], target["route_caution_key"] = words, route


def _restate_consent(target, resolve):
    """The connection's consent as Settings hold it now, read by the name the send was made for: a routing pin
    admits that spelling only, ``@default`` included. A connection removed or disabled meanwhile, or no longer the
    pin's recipient, refuses the send; a resolver that fails otherwise states no consent."""
    try:
        consent = resolve(target["capability_route"]["model"]).get(guard.CONSENT_FIELD)
    except ProviderNotDispatched:  # ``credential_refusal.CredentialMissing`` carries its own receipt
        raise
    except ConnectionUnavailable as refused:
        raise PreparedConnectionUnavailable(refused.connection, refused.reason) from refused
    except Exception:
        consent = None
    if consent:
        target[guard.CONSENT_FIELD] = consent
    else:
        target.pop(guard.CONSENT_FIELD, None)


def _leave(reader):  # the caller's leave (``tools_optional``): a bool, or the loop's reader called now
    return reader() if callable(reader) else bool(reader)


def _native_send(target, send, no_proxy, requested, window, previous_load, request):
    """The physical sender of one prepared request, ``send(load)`` in its model's queue (``limit_physical_send``),
    ``load`` the Auto load it goes out under. A queue wait reads the route again and any change holds the request but
    the one its own attempt made: cold when prepared, the model that attempt loaded before it gave way
    (``YieldedToOwnerTurn``) goes again under that load if it fits and the same manifest is named again."""
    from ouroboros.density_identity import target_scope
    from ouroboros.model_concurrency import limit_physical_send
    thinking, manifest = target.get("ollama_thinking_mode"), target.get("ollama_selected", "")
    prepared_digest = target["ollama_density_record"].get("digest")
    withheld = "tools_withheld" in (target.get("wire_layout") or {})
    load, sent = previous_load, False
    density_confirmed = bool(request.density_scope)

    def confirm():  # /ps can still name the old runner; refresh locality before the queue binds a cut
        nonlocal load, density_confirmed
        with send_cut_scope(None), httpx.Client(**_client_options(target, no_proxy, 2.0)) as client:
            selected, loaded = _drive(_load_window(target, requested, refresh_locality=not withheld), _metadata_reader(client, target))
        own = sent and load == 0 and loaded and target.get("ollama_selected") == manifest != "" and fits_load(request, loaded)
        if selected != window or target.get("ollama_thinking_mode") != thinking or not window and load != loaded and not own:
            raise OllamaRouteUnsettledError("The model load changed while waiting; prepared request not sent")
        load = loaded
        # A stable window and even a matching selected manifest do not erase a changed loaded digest.
        current_digest = target["ollama_density_record"].get("digest")
        density_confirmed = bool(request.density_scope and target_scope(target) == request.density_scope
                                 and not (prepared_digest and current_digest and prepared_digest != current_digest))

    def start_send():
        nonlocal sent
        sent = True
        return send(load)

    def observed(response):
        response["usage"]["_density_route_confirmed"] = density_confirmed
        return response

    def dispatch():
        return observed(start_send())

    async def dispatch_async():
        return observed(await start_send())

    return limit_physical_send(target, dispatch_async if inspect.iscoroutinefunction(send) else dispatch, after_wait=confirm)


def _check_leave(leave):
    if not _leave(leave):
        raise OllamaRouteUnsettledError("A route changed while waiting; prepared request not sent")


def _send_load_sequence(target, requested, window, previous_load, leave, withheld):
    """Publish only the observed load, before confirming the exact tag of a withheld copy."""
    from ouroboros.llm_attempt import require_physical_dispatch_window

    if withheld:
        _check_leave(leave)
    sequence, previous, manual_plan = target["ollama_load_frontier"]
    if target.get("settings_test"):
        sequence = None
    elif not window or window == previous_load:
        sequence = record_window(target, previous_load, requested=requested, read_sequence=sequence, replay=not requested,
                                 previous=previous if requested else ..., manual_plan=manual_plan if requested else ...)
    require_physical_dispatch_window()
    return sequence


class _WithheldCatalogueExpired(OllamaRouteUnsettledError):
    """This copy never reached /api/chat. A rebuild must earn omission anew from its own fresh evidence."""

    def can_rebuild(self):
        from ouroboros.transport_custody import single_physical_send_active
        return not single_physical_send_active() and getattr(getattr(self, "physical_attempt_capture", None), "state", None) == "released"


def _confirm_catalogue(target, leave, withheld):
    """Confirm omission after all writes, off the generation's cut. One failed read can be renewed, never assumed."""
    from ouroboros.llm_attempt import require_physical_dispatch_window
    from ouroboros.transport_custody import single_physical_send_active

    for may_reread in (True, False):
        try:
            recognized, shown = yield from _show(target)
            break
        except OllamaRouteUnsettledError:
            if not may_reread or single_physical_send_active():
                recognized, shown = False, None
                break
            require_physical_dispatch_window()
            _check_leave(leave)
    require_physical_dispatch_window()
    _check_leave(leave)
    digest = shown_manifest(shown) if recognized and tools_from_show(shown, target["resolved_model"]) is False else None
    if digest is None or digest != withheld["digest"]:
        raise _WithheldCatalogueExpired("Ollama tool support changed or could not be confirmed; prepared request not sent")
    if admit := waited_admission():
        admit()  # its caller's word after this last read too; the POST reads Stop again (``physical_dispatch_timeout``)


def _build_copy(target, args, requested, leave, *, alternating=None, full=False):
    window, load = yield from _load_window(target, requested, leave=leave, refresh_locality=full)
    if alternating and names_go_template(target):
        raise OllamaRouteUnsettledError("Ollama's template changed before the alternating repair; request not sent")
    payload, request = _prepare(target, *args, window, alternating=alternating, tools_optional=leave, loaded=load)
    return payload, request, window, load


def chat_ollama(target, messages, tools, reasoning_effort, max_tokens, tool_choice, temperature=None, *,
                no_proxy=False, timeout=None, stream=False, response_format=None, model_role="", window=0,
                tools_optional=False):
    from ouroboros.deadline_utils import physical_dispatch_timeout
    from ouroboros.llm_attempt import _candidate_before_dispatch, _execute_candidate
    from ouroboros._usage_wait import close_after_model_send
    client = httpx.Client(**_client_options(target, no_proxy, timeout))
    read, requested = _metadata_reader(client, target), window
    args = messages, tools, reasoning_effort, max_tokens, tool_choice, temperature, stream, response_format
    leave = tools_optional if tools and tool_choice == "auto" else False
    try:
        payload, request, window, previous_load = _drive(_build_copy(target, args, requested, leave), read)
        def send(load):  # ``load``: the Auto load this attempt goes out under (``_native_send``)
            from ouroboros.deadline_utils import accepted_stream_window, arm_stream_watchdog
            from ouroboros.llm_attempt import PhysicalDispatchInterrupted

            withheld = (target.get("wire_layout") or {}).get("tools_withheld")
            sequence = _send_load_sequence(target, requested, window, load, leave, withheld)
            if withheld:
                with send_cut_scope(None):
                    _drive(_confirm_catalogue(target, leave, withheld), read)
            reply = Reply(withheld=bool(withheld))
            try:
                with reply.stream(ndjson=stream) as feed:
                    with client.stream("POST", ollama_chat_url(target), json=payload,
                                       timeout=physical_dispatch_timeout(llm_transport_timeout_sec(timeout))) as response:
                        if response.status_code >= 300:
                            response.read()
                            _http_error(response)
                        interrupted, cancel_timers, reason = arm_stream_watchdog(response.close)
                        try:
                            if reason:
                                raise PhysicalDispatchInterrupted(reason)
                            for chunk in response.iter_bytes():
                                _rem, reason = accepted_stream_window()
                                if reason:
                                    raise PhysicalDispatchInterrupted(reason)
                                if feed(chunk):
                                    break
                        except BaseException as exc:
                            if interrupted and reply.assembled is None and not isinstance(exc, PhysicalDispatchInterrupted):
                                raise PhysicalDispatchInterrupted(interrupted[0]) from None
                            raise
                        finally:
                            cancel_timers()
            except (httpx.HTTPStatusError, ProviderStreamError) as error:
                if getattr(error, "status_code", None) == 400:
                    _stamp_refusal(error, target, requested, window, load, _read_window(client, target, window and window != load and sequence is not None), sequence)
                raise
            loaded, current = settled_load(target, requested, window, load, _read_window(client, target, window and window != load and sequence is not None), sequence)
            return _completed(reply.assembled, payload, loaded, load_statement(target, current))

        def dispatch():
            sender = _native_send(target, send, no_proxy, requested, window, previous_load, request)
            return _execute_candidate(request, sender, _candidate_before_dispatch(payload, request, exposure=ollama_exposure))

        def execute(alternating=None):
            nonlocal payload, request, window, previous_load
            try:
                return dispatch()
            except _WithheldCatalogueExpired as exc:
                if not exc.can_rebuild():
                    raise
            payload, request, window, previous_load = _drive(
                _build_copy(target, args, requested, leave, alternating=alternating, full=True), read)
            return dispatch()

        try:
            response = execute()
        except Exception as error:  # a Jinja template from a GGUF may refuse the turn order (``local_role_order``)
            if names_go_template(target) or not role_order_refused(target, payload, error):
                raise
            payload, request, window, previous_load = _drive(_build_copy(target, args, requested, leave, alternating=True), read)
            response = alternating_sent(target, error, lambda: execute(True), payload)
    finally:
        try:
            close_after_model_send(client)
        except httpx.RequestError:
            log.debug("Ollama client close failed after the send ended", exc_info=True)
    note_accepted(target, payload, response)  # the copy answered disproves the route's display facts
    return _result(response, target, payload)


async def chat_ollama_async(target, messages, tools, reasoning_effort, max_tokens, tool_choice, temperature=None, *,
                            no_proxy=False, timeout=None, stream=False, response_format=None, model_role="", window=0,
                            tools_optional=False):
    from ouroboros.deadline_utils import physical_dispatch_timeout
    from ouroboros.llm_attempt import _candidate_before_dispatch, _execute_candidate_async
    from ouroboros._usage_wait import aclose_after_model_send, presend_gate, presend_off_loop
    client = httpx.AsyncClient(**_client_options(target, no_proxy, timeout, async_client=True))
    read, requested = _metadata_reader(client, target), window
    args = messages, tools, reasoning_effort, max_tokens, tool_choice, temperature, stream, response_format
    leave = tools_optional if tools and tool_choice == "auto" else False
    try:
        payload, request, window, previous_load = await _drive_async(_build_copy(target, args, requested, leave), read)
        async def send(load):  # as ``chat_ollama``
            from ouroboros.deadline_utils import next_stream_chunk_async

            withheld = (target.get("wire_layout") or {}).get("tools_withheld")
            with presend_gate(), send_cut_scope(None):
                sequence = await presend_off_loop(_send_load_sequence, target, requested, window, load, leave, withheld)
                if withheld:
                    await _drive_async(_confirm_catalogue(target, leave, withheld), read)
            reply = Reply(withheld=bool(withheld))
            try:
                with reply.stream(ndjson=stream) as feed:
                    async with client.stream("POST", ollama_chat_url(target), json=payload,
                                             timeout=physical_dispatch_timeout(llm_transport_timeout_sec(timeout))) as response:
                        if response.status_code >= 300:
                            await response.aread()
                            _http_error(response)
                        aiter = response.aiter_bytes().__aiter__()
                        while True:
                            ok, chunk = await next_stream_chunk_async(aiter)
                            if not ok or feed(chunk):
                                break
            except (httpx.HTTPStatusError, ProviderStreamError) as error:
                if getattr(error, "status_code", None) == 400:
                    loaded = await _read_window_async(client, target, window and window != load and sequence is not None)
                    await presend_off_loop(_stamp_refusal, error, target, requested, window, load, loaded, sequence)
                raise
            except asyncio.CancelledError:
                # The caller's cancellation can overtake a complete, valid terminal
                # reply: buffered before EOF (nonstream) or already framed while the
                # response closes (NDJSON). The wire settled and retained exactly that
                # paid answer; return it so the joined sender's accounting keeps it,
                # while model_send_async still hands the cancellation to its caller.
                # A partial byte prefix stays under unknown-outcome custody.
                if reply.assembled is None:
                    raise
                current = sequence if not window or window == load else None
                return _completed(reply.assembled, payload, None, load_statement(target, current))
            try:
                loaded = await _read_window_async(client, target, window and window != load and sequence is not None)
                loaded, current = await presend_off_loop(settled_load, target, requested, window, load, loaded, sequence)
            except asyncio.CancelledError:
                # model_send_async still propagates its receiver's cancellation;
                # the joined sender must return the already completed paid answer.
                loaded, current = None, sequence if not window or window == load else None
            return _completed(reply.assembled, payload, loaded, load_statement(target, current))

        def dispatch():
            return _execute_candidate_async(request, _native_send(target, send, no_proxy, requested, window, previous_load,
                                                                  request),
                                            _candidate_before_dispatch(payload, request, exposure=ollama_exposure))

        async def execute(alternating=None):
            nonlocal payload, request, window, previous_load
            try:
                return await dispatch()
            except _WithheldCatalogueExpired as exc:
                if not exc.can_rebuild():
                    raise
            payload, request, window, previous_load = await _drive_async(
                _build_copy(target, args, requested, leave, alternating=alternating, full=True), read)
            return await dispatch()

        try:
            response = await execute()
        except Exception as error:  # as ``chat_ollama``
            if names_go_template(target) or not role_order_refused(target, payload, error):
                raise
            payload, request, window, previous_load = await _drive_async(
                _build_copy(target, args, requested, leave, alternating=True), read)
            response = await alternating_sent_async(target, error, lambda: execute(True), payload)
    finally:
        try:
            await aclose_after_model_send(client)
        except httpx.RequestError:
            log.debug("Ollama client close failed after the send ended", exc_info=True)
    await asyncio.to_thread(note_accepted, target, payload, response)  # as ``chat_ollama``, off the event loop
    return _result(response, target, payload)
