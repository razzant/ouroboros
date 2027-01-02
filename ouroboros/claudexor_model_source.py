"""Claude Code as a model source of the engine Ouroboros starts (Claudexor #859).

One owner setting decides whether the next owned engine start offers the ``claude`` model source: Claudexor reads
``CLAUDEXOR_CLAUDE_MODEL_SOURCE`` once, at its own start. The variable reaches the engine only from that setting:
``carry`` drops any inherited value. A saved value wins either way; the operator's launch variable seeds an unset
choice. A mirrored value or a task's old snapshot must not turn the source on. A failed read starts the engine
without the source and says so (``start_fact``). A running engine keeps its choice until Restart Claudexor or the
next start (``settings_scales``: ``next_task_engine``).

The transport's helpers for this source are here too (``llm_claudexor``). What its adapter cannot carry exactly is
refused before anything is uploaded, in the engine's own code and context; what it leaves to its caller, the JSON
types of a call's arguments, is checked call by call before the tool runs (``leaves_argument_types``). It reuses a
conversation only up to the row its caller names, and the changing context apart from it only in the system part, so a
request names that row, how many system rows stand before that context and how long the entries live, each where the
engine offers it (``with_cache_options``, ``system_placement``, ``cache_choices``).
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, NamedTuple, Optional

log = logging.getLogger(__name__)
KEY = "OUROBOROS_CLAUDE_MODEL_SOURCE"
ENGINE_ENV = "CLAUDEXOR_CLAUDE_MODEL_SOURCE"
SOURCE_ID = "claude"  # the model source id the engine publishes (``claudexor::claude=<model>`` routes)
SETTING_UNREADABLE = "settings_unreadable"
# What the installed program makes of these options, by Claudexor #886 with #860 on 26 December 2026. Their opt-in stand
# test ran Claude Code 2.1.355 (the first version either boundary is offered for; ``promptCacheTtl`` is offered to earlier
# ones too), 2.1.357 and 2.1.358 against a local imitator of the provider. With both boundaries a request carries exactly four cache marks, the most the provider takes;
# a row is one content block, and a picture or a file adds two (``_REACH_BLOCKS``). Not yet seen live: of two requests
# with the same system rows and another history, the second must read those rows from the cache. Run that test again for
# each new Claude Code: a fifth mark gets the whole request refused, and a wrong count of blocks loses the stored history.
_PREFIX, _LIFETIME, _SHARED = _CACHE_OPTIONS = (  # as ``supportedOptions`` lists them
    "cachePrefixMessages", "promptCacheTtl", "cacheSystemMessages")
CACHE_OPTIONS_KEY = "cache_options"  # on a call's target: the ones its engine offers for its model
_OFFERED_BY_KEY = "_offered_by"  # there: the build that listed them (``claudexor_metadata.reached_build``), if any did
_MARKED_ROWS_KEY = "_marked_rows"  # the round's scratch there: the wire rows its last ``cachePrefixMessages`` counted
_LAID_OUT_KEY = "_laid_out"  # and the rows through the changing context, with their ``wire_layout``
SPLIT, UNSPLIT = "split", "unsplit"  # the two forms of a start (``ModelTurnState.layouts``)
_ASK_AGAIN_SEC, _ASK_TIMEOUT_SEC = 300.0, 30.0
_REACH_BLOCKS = 19  # how many content blocks back from a boundary the provider still finds an earlier entry
# connection -> (engine build, {model id: its cache options}): that build's last whole list, less what any row read since
# no longer offers. Only an answer writes here.
_OFFERED: Dict[str, tuple] = {}
_ASKED: Dict[str, float] = {}  # connection -> when it was last asked or last answered


def carry(env: MutableMapping[str, str]) -> Optional[str]:
    """Give the engine the variable exactly when the owner's setting is on; never pass an inherited value.

    Answers ``None`` when the setting was read, else why the variable was withheld."""
    from ouroboros import config, settings_integrity as settings

    env.pop(ENGINE_ENV, None)
    try:
        with settings.settings_read_environ(settings.process_settings_environ()):
            enabled = config.flag_value(config.load_settings(strict=True).get(KEY))
    except (settings.SettingsDocumentUnknown, settings.SettingsIntegrityError):
        log.warning("Claudexor starts without Claude Code models: could not read %s", KEY)
        return SETTING_UNREADABLE
    if enabled:
        env[ENGINE_ENV] = "on"
    return None


def start_fact(env: MutableMapping[str, str], refused: Optional[str]) -> Dict[str, Any]:
    """What this start gave the engine, for its status: ``given`` and, when the setting could not be read, why."""
    return {"given": env.get(ENGINE_ENV) == "on", **({"refused": refused} if refused else {})}


def unavailable_words(source: Any, said: str, told: str = "") -> str:
    """A ``model_source_unavailable`` refusal in the owner's words: the engine's own sentence names Claudexor's
    settings, while the owner turns Claude Code on here. ``source`` is the refused route's; a refusal before any
    route names none, and then the door is offered as a condition. ``told``, what the refusal already tells the owner
    (``explain_unoffered``), stands in place of both."""
    known = str(source or "")
    who = "Claude Code" if known else "If it is Claude Code"
    door = "" if known and known != SOURCE_ID else (
        f" {who}: turn it on in Settings › Accounts and keys › Claude Code, then Restart Claudexor.")
    words = told or f"Claudexor does not offer this model source now.{door}"
    return f"{words} ({said})"


def explain_unoffered(error: Any, source: Any, server: Optional[Mapping[str, Any]]) -> Any:
    """``error``, with the owner's next step (``loop_transport``: ``presend_guidance``) when the engine's receipt proves
    that it offers no Claude Code and generated nothing. That receipt names no route: ``source`` is the one the request
    asked for, and ``server`` the bound server engine's ref (``None``: this computer's engine, the only one Settings
    turns the source on in). The engine accepted the request (its operation ID is confirmed), so ``engine_accepted``
    keeps every surface from saying it was not sent."""
    if source != SOURCE_ID or error.code != "model_source_unavailable" or not error.dispatch_not_started:
        return error
    who, step = "Claudexor", (
        "To use it, make sure “Claude Code as a Main model source” is on in Settings › Accounts and keys › Claude Code "
        "and press Restart Claudexor there; the choice applies when Claudexor next starts. Or choose another model.")
    if server:
        who = f"The server engine {server.get('connection')!r}"
        step = "Choose another model, or turn this source on where that engine runs."
    error.presend_guidance = (
        f"{who} accepted the request but does not offer Claude Code now, so the model did not start an answer. {step}")
    error.engine_accepted = True
    return error


# Claudexor #931 (2026-12-31, after 6.12.1): Claude Code's apiError and errorCode (None if absent), then the
# fallback wording. Checked with synthetic receipt pairs only. Recheck both receipts against the engine's
# response to a dropped connection. An unrecognised pair keeps the ordinary failure class.
UNANSWERED = {
    "connection_reset": ("connection_failed", "ECONNRESET", "a connection reset"),
    "connection_refused": ("connection_failed", "ECONNREFUSED", "a refused connection"),
    "host_not_found": ("connection_failed", "ENOTFOUND", "a failed DNS lookup"),
    "connection_failed": ("connection_failed", None, "a connection failure"),
    "no_response": ("no_response", None, "the API gave no response to the last request"),
}


def _at(row: Any, *path: str) -> Any:
    for key in path:
        row = row.get(key) if isinstance(row, Mapping) else None
    return row


def explain_unanswered(error: Any, source: Any, detail: Any, result: Any) -> Any:
    """``error``, marked with the reason Claude Code gave for a request that got no answer. The mark is for the owner's
    Fallback rows alone (``unanswered_words``): class, repeat and price are read from the same facts as without it.

    The engine tells it twice, in the operation's receipt (``detail``) and in its body (``result``). Both must name the
    ``source`` this call asked, give the same typed reason and agree on how far the request came: nothing is known of a
    reply, or generation had begun. Account identifiers are optional, but must agree when both report them."""
    dispatch_route, result_route = _at(detail, "dispatch", "route"), _at(result, "route")
    generation = _at(result, "problem", "context", "failure", "generation")
    if ((_at(detail, "dispatch", "state"), _at(result, "outcome"), generation) not in (
            ("unknown", "unknown", "unknown"), ("response_received", "incomplete", "started"))
            or _at(detail, "state") != "interrupted"
            or "message" not in result or result["message"] is not None  # only its own ``null`` says there is no message
            or not (source == _at(dispatch_route, "source") == _at(result_route, "source") == SOURCE_ID)):
        return error
    for key in ("credentialProfileId", "accountFingerprint"):
        sent, reported = dispatch_route.get(key), result_route.get(key)
        if sent and reported and sent != reported:
            return error
    for kind, (api_error, error_code, _words) in UNANSWERED.items():
        said = {"terminalReason": "api_error", "apiError": api_error, "errorCode": error_code,
                "failure": {"cause": "transport_unknown", "scope": "unknown", "generation": generation},
                "httpStatus": None, "requestDelivery": None}  # beside a status or a proof of delivery it is another failure
        if all(_at(row, "problem", "code") == "transport_unknown" and _at(row, "problem", "retryable") is False
               and ((flag := _at(row, "problem", "context", "generationStarted")) is None or flag is (generation == "started"))
               and all(_at(row, "problem", "context", key) == value for key, value in said.items())
               for row in (detail, result)):
            error.unanswered_display_kind = kind
    return error


def unanswered_words(failure: Mapping[str, Any]) -> str:
    """`` after …``: the reason a failure row is marked with, in the owner's words; "" for a row without one."""
    kind = failure.get("unanswered_display_kind")
    return f" after {UNANSWERED[kind][2]}" if isinstance(kind, str) and kind in UNANSWERED else ""


def _refused(code: str, said: str, context: Dict[str, Any], role: Any = "") -> Exception:
    """A refusal of this side of the wire: nothing was uploaded, no operation exists, and the owner reads why
    (``loop_transport``: ``presend_guidance``)."""
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

    said += "; the request was not sent."
    error = ClaudexorModelNotDispatched({"code": code, "message": said, "context": context}, model_role=str(role or ""))
    error.presend_guidance = said
    return error


def refuse_unkept_choice(parameters: Mapping[str, Any], tools: Any, source: str) -> None:
    """Refuse an explicit choice Claude Code's adapter cannot keep; none is dropped or loosened.

    ``temperature`` (zero included) and ``serviceTier`` have no place on its wire. A function's ``strict: true`` binds a
    call to that function's own schema, and the adapter's one fixed reply schema binds none, so it stands only where no
    function is offered (``tool_choice`` ``"none"``). A host's ``default_temperature`` is a hint and never gets here."""
    if source != SOURCE_ID:
        return
    role = parameters.get("model_role")
    for name, wire in (("temperature", "temperature"), ("service_tier", "serviceTier")):
        if parameters.get(name) not in (None, ""):
            raise _refused("unsupported_parameter", f"Claude Code through Claudexor does not support {wire}",
                           {"parameter": wire}, role)
    for tool in (tools or ()) if parameters.get("tool_choice", "auto") != "none" else ():
        function = (tool or {}).get("function") or {}
        if function.get("strict") is True:
            raise _refused("unsupported_parameter", f"Function \"{function.get('name')}\" declares strict:true, and Claude "
                           "Code through Claudexor cannot hold a call to a function's own schema",
                           {"parameter": "strict", "functionName": str(function.get("name") or "")}, role)


def replayable_continuation(message: MutableMapping[str, Any], source: str, index: int) -> Any:
    """The turn's ``nativeContinuation`` a request to ``source`` carries, removed from the send copy where it cannot go.

    Claude Code replays no native turn: its own turns carry none and #859 refuses any historical one (a Codex turn's).
    A turn with its own words or tool calls goes without it, as the engine asks. A turn that is only native payload has
    nothing to go in its place, so the request is refused here; the history keeps it for the route that wrote it."""
    native = message.get("nativeContinuation")
    if source != SOURCE_ID or native is None:
        return native
    from ouroboros.llm_messages import _has_canonical_turn_content

    if not _has_canonical_turn_content(message):
        raise _refused("invalid_continuation", f"Message {index} holds only another model route's native reply, which "
                       "Claude Code cannot replay", {"messageIndex": index, "format": str(
                           (native.get("format") if isinstance(native, dict) else "") or "")})
    del message["nativeContinuation"]
    return None


def with_cache_options(target: Dict[str, Any]) -> Dict[str, Any]:
    """``target`` with the cache options the engine offers for its model, one answer for every attempt of the call.

    A name the catalog does not list (``opus`` beside a row ``opus[1m]``, a typed model id) has the options every
    listed model has: Claude Code offers them by its installed version, not by model. Without evidence it has none."""
    if target.get("source") != SOURCE_ID or CACHE_OPTIONS_KEY in target:
        return target
    build, rows = _offered_options(str(target.get("connection") or "")) or (None, {})
    own = rows.get(target.get("resolved_model"))
    listed = list(rows.values()) if own is None else [own]
    return {**target, CACHE_OPTIONS_KEY: [name for name in _CACHE_OPTIONS if listed and all(name in row for row in listed)],
            _OFFERED_BY_KEY: build if rows else None}


def catalog_with_cache_options(connection: str, gateway: Any, read: Callable[[], dict]) -> dict:
    """Read the selected Claude catalog through ``gateway``, remembering options only for the engine that answered.

    That engine is the one this gateway's own handshake found: a restart since it was opened, or while it is
    answering, cannot attach the old program's options to the new engine's build.
    """
    from ouroboros.gateways.claudexor_metadata import reached_build

    catalog = read()
    remember_cache_options(connection, reached_build(gateway), catalog)
    return catalog


def remember_cache_options(connection: str, build: Any, catalog: Mapping[str, Any]) -> None:
    """Share only the installed Claude CLI's wire options from a selected model catalog, never a login's limits.

    A row's options come from that program version. For a typed name absent from the picker the common options
    of a complete list apply. Invalid or missing rows cannot turn a partial intersection into permission: such a list
    gives nothing, and its readable rows only take away from the last whole one of the same build. A row that one did
    not have counts among them with no more than they had in common.
    """
    from ouroboros.gateways.claudexor_metadata import serving_build

    if not build or build != serving_build(connection):
        return
    rows: Dict[str, set] = {}
    whole = isinstance(catalog, Mapping) and catalog.get("source") == SOURCE_ID and isinstance(catalog.get("models"), list)
    for row in catalog["models"] if whole else ():
        model, options = (row.get("id"), row.get("supportedOptions")) if isinstance(row, dict) else (None, None)
        if not isinstance(model, str) or not model.strip() or not isinstance(options, list) or not all(
                isinstance(name, str) for name in options):
            whole = False
            continue
        offered = set(_CACHE_OPTIONS).intersection(options)
        rows[model] = rows.get(model, offered) & offered
    if not (whole and rows):
        listed_by, listed = _OFFERED.get(connection) or (None, {})
        kept = listed if listed_by == build else {}
        common = set.intersection(*kept.values()) if kept else set()
        rows = {**kept, **{model: kept.get(model, common) & offered for model, offered in rows.items()}} if kept else {}
    _ASKED[connection] = time.monotonic()
    _OFFERED[connection] = (build, rows)


def _remembered(connection: str) -> Optional[tuple]:
    """This connection's kept entry, only while the build that gave it serves."""
    from ouroboros.gateways.claudexor_metadata import serving_build

    entry = _OFFERED.get(connection)
    return entry if entry and entry[0] == serving_build(connection) else None


def _offered_options(connection: str) -> Optional[tuple]:
    """Reuse the fit's catalog. Calls without a fit can ask one selected catalog, never the all-accounts view.

    Without a selector, Auto need not try every account to find an alias. The regular fit refreshes the options
    on every fresh read; otherwise they are asked for again in time, since the CLI can change without an engine upgrade.
    Only an answer changes them. An engine busy for longer than the question waits has withdrawn nothing, and a request
    without them writes its whole conversation anew. No request is refused for an old list of the same build: at each
    launch of the CLI the engine itself looks at the installed version and leaves out a cache boundary which that version
    cannot take, and the lifetime is only a variable in the program's environment.
    """
    from ouroboros import llm_claudexor as transport
    from ouroboros.context_timing import timed
    from ouroboros.gateways.claudexor import ClaudexorUnavailable, account_catalog_supported
    from ouroboros.gateways.claudexor_metadata import reached_build
    from ouroboros.llm_capability_policy import read_optional_operations

    if (kept := _remembered(connection)) is None or time.monotonic() - _ASKED[connection] >= _ASK_AGAIN_SEC:
        _ASKED[connection] = time.monotonic()  # before any answer: beside a kept list no other call waits for a silent engine
        try:
            gateway = transport.metadata_gateway(connection, timeout_sec=_ASK_TIMEOUT_SEC)
            try:  # an operation catalog nobody could read (``[]``) is no older engine's: it is asked again
                if reached_build(gateway) and (operations := read_optional_operations(gateway.operations)):
                    catalog_with_cache_options(connection, gateway, lambda: (
                        timed("claudexor.cache_options", gateway.list_source_models, SOURCE_ID, timeout_sec=_ASK_TIMEOUT_SEC)
                        if account_catalog_supported(operations, "/v2/model-sources/:id/models") else {}))
            finally:
                gateway.close()
        except (ClaudexorUnavailable, TimeoutError, OSError, ValueError) as exc:
            log.debug("Claude Code cache options unavailable (%s)", type(exc).__name__)
        kept = _remembered(connection)
    return kept


def _form(slot: Any, target: Mapping[str, Any]) -> Optional[str]:
    """The form this start's first answer settled on the target's connection (``remember_layout``), if any did."""
    return (getattr(slot, "layouts", None) or {}).get(str(target.get("connection") or ""))


def system_placement(slot: Any, target: Mapping[str, Any]) -> str:
    """Where a request carries the changing context (``llm_messages.split_leading_system_prefix``): as the last system
    row, which Claude Code caches apart from the rules before it and from the conversation after it, where its engine
    offers that; else, and for every other source, before the task.

    Either move writes the context and the conversation anew, so on each connection a start keeps the form of its first
    answer (``remember_layout``), whatever the catalog says later: an engine that withdrew the option gets the same rows
    without it."""
    if target.get("source") != SOURCE_ID:
        return "before_task"
    form = _form(slot, target)
    split = form == SPLIT if form else _SHARED in (target.get(CACHE_OPTIONS_KEY) or ())
    return "in_system" if split else "before_task"


def remember_layout(slot: Any, target: Mapping[str, Any], result: Any) -> None:
    """The first answer a start accepted on a connection, one cut short too, settles its form there
    (``system_placement``). A result the call rejects never comes here; of the others the receipt the transport already
    wrote says which one was accepted (``claudexor_model_recovery.operation_receipt``): words or a tool call, never a
    refusal alone or an empty reply, whose round is asked again."""
    layout, seen = target.get("wire_layout"), getattr(result, "model_observation", None)
    if slot is not None and target.get("source") == SOURCE_ID and layout and seen and seen[1].get("outcome") == "accepted":
        slot.layouts.setdefault(str(target.get("connection") or ""), SPLIT if "shared_system_rows" in layout else UNSPLIT)


def refuse_replaced_engine(target: Mapping[str, Any], payload: Mapping[str, Any], gateway: Any) -> None:
    """An engine refuses the whole request for an option it does not know, so cache options one build listed are not
    uploaded to another. Nothing is sent there: the request is built again for the engine that serves now, by the call
    itself (``build_again``) or by Main's next preparation. One that proves no build may be the same: the two older
    options of a request already built go to it, ``cacheSystemMessages`` never does. The next request has none of the
    three, since a list is kept and lent only for a proven build (``_remembered``). Both the engine this gateway reached
    and the one a later handshake found there count: another call may have met the new one while this one was admitted."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.gateways.claudexor_metadata import reached_build

    carried = set(_CACHE_OPTIONS).intersection(payload.get("options") or ())
    for build in (reached_build(gateway), reached_build(gateway, now=True)) if carried else ():
        if build != target.get(_OFFERED_BY_KEY) and (build or _SHARED in carried):
            raise ClaudexorUnavailable("daemon_descriptor_changed", "The engine that offered this request's options was "
                                       "replaced before the upload; nothing was sent.")


def build_again(given: Dict[str, Any], messages: list, tools: Any, parameters: Mapping[str, Any], payload: Mapping[str, Any],
                refused: Any, left_sec: float, *, later: bool) -> tuple:
    """``(target, payload, parameters)`` of a call's first request, built for the engine that replaced the one it was built
    for (``refuse_replaced_engine``), or ``refused`` raised where it is not built again.

    Once in a call, inside the loop that owns its redos: nothing was sent, so none is spent and none is given back. It has
    the time its caller left it. A ``later`` request repeats what an earlier attempt settled, and one of a caller with a
    turn (``model_turn_state``) was fitted and priced by it: Main prepares its round anew itself. The account stays the
    one the first build chose, which spent the exclusion of a failed one."""
    from ouroboros import llm_claudexor as transport

    if (later or refused.code != "daemon_descriptor_changed" or refused.physical_attempt_capture.state != "released"
            or parameters.get("model_turn_state") is not None or left_sec <= 0
            or transport.single_physical_send_active() or transport._redo_allowed({})):
        raise refused from None
    parameters = {**parameters, "timeout": left_sec}
    target = transport.prepare_processing_target(given)
    return target, {**transport._request(target, messages, tools, parameters), "account": payload["account"]}, parameters


def _closes_history(message: Mapping[str, Any]) -> bool:
    """Whether the caller marked this whole row as the end of a prefix it repeats: on the row itself
    (``context_fit.seal_task_transcript``) or on its last block. After a mark on an earlier block the row goes on
    changing, and the system rows ahead of the history are reused without any."""
    content = message.get("content")
    last = content[-1] if isinstance(content, list) and content else None
    marks = [holder.get("cache_control") for holder in (message, last) if isinstance(holder, dict)]
    return message.get("role") not in ("system", "developer") and any(
        isinstance(mark, dict) and mark.get("type") == "ephemeral" for mark in marks)


def _keep_layout(target: MutableMapping[str, Any], prepared: List[Dict[str, Any]]) -> None:
    """A copy asked again from the round's own stripped rows has no blocks left to cut: it keeps their ``wire_layout``
    while it repeats them, byte for byte, through the changing context: the last system row, or the row right behind."""
    rows, kept = target.get(_LAID_OUT_KEY) or ([], None)
    if layout := target.get("wire_layout"):
        through = sum(row.get("role") == "system" for row in prepared) + ("shared_system_rows" not in layout)
        target[_LAID_OUT_KEY] = (prepared[:through], layout)
    elif rows and prepared[:len(rows)] == rows:
        target["wire_layout"] = kept


def cache_choices(target: MutableMapping[str, Any], prepared: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The cache options of one request, each only where its engine offers it (``with_cache_options``).

    ``cachePrefixMessages`` counts the rows as they go out, system ones included, up to the last one that closes a
    marked prefix, so it is read before the send copy loses its marks. The round's facts, clock and answer follow that
    row and change with every step. Rows without a mark name no prefix; the program then still writes an entry, at the
    end of its request, which no later request can read. Only a copy rebuilt from the round's own stripped rows (a
    substitution's re-request) keeps the count while it repeats them. ``cacheSystemMessages`` counts the system rows
    ahead of the changing context where that is the last one (``system_placement``). ``promptCacheTtl`` is the owner's
    setting, prefix or no prefix; its ``default`` sends nothing."""
    offered, choices = target.get(CACHE_OPTIONS_KEY) or (), {}
    if target.get("source") == SOURCE_ID:
        _keep_layout(target, prepared)
    if _SHARED in offered and (shared := (target.get("wire_layout") or {}).get("shared_system_rows")):
        choices[_SHARED] = shared
    if _PREFIX in offered:
        kept = target.get(_MARKED_ROWS_KEY) or []
        count = max((at for at, message in enumerate(prepared, 1) if _closes_history(message)), default=0)
        if count or (kept and prepared[:len(kept)] == kept):
            choices[_PREFIX] = count = count or len(kept)
            target[_MARKED_ROWS_KEY] = prepared[:count]
    if _LIFETIME in offered:
        from ouroboros.config import resolve_prompt_cache_ttl

        if (ttl := resolve_prompt_cache_ttl()) != "default":
            choices[_LIFETIME] = ttl
    return choices


def _rows_digest(rows: List[Dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


def keep_within_reach(slot: Any, payload: Mapping[str, Any]) -> None:
    """Move this request's boundary back to where the provider still finds the entry of the last answered one.

    From a boundary it looks back over ``_REACH_BLOCKS`` content blocks and no further: a round of many tool results
    put the next boundary past them, and the whole history was written again. A row is one block and each picture or file
    in it adds two (the engine's ``recordBlocks``). The rows behind the boundary are written once more by each request
    until a later boundary, which moves on from here, takes them in. A row that alone is longer than the reach, a
    rewritten history and a caller without a slot leave the boundary at the newest row."""
    options, rows = payload["options"], payload["messages"]
    end, (at, digest) = options.get(_PREFIX) or 0, getattr(slot, "boundary", None) or (0, "")
    start, room = at, _REACH_BLOCKS
    while at < end:
        content = rows[at].get("content")
        room -= 1 + 2 * sum(isinstance(part, dict) and part.get("type") in (
            "image_url", "input_image", "file", "input_file") for part in (content if isinstance(content, list) else ()))
        if room < 0:
            break
        at += 1
    if start < at < end and _rows_digest(rows[:start]) == digest:
        options[_PREFIX] = at


def remember_boundary(slot: Any, payload: Mapping[str, Any], result: Mapping[str, Any]) -> None:
    """An answered request left an entry at its boundary: ``slot`` holds the place and a digest of the rows up to it,
    through rounds on another model and a kept cold sleep (``start_lease``)."""
    end = payload["options"].get(_PREFIX)
    if slot is not None and end and result.get("outcome") == "completed":
        slot.boundary = (end, _rows_digest(payload["messages"][:end]))


def refused_by_size(result: Mapping[str, Any]) -> bool:
    """Whether a started Claude Code step without a reply is its typed ``context_overflow`` (outcome ``incomplete``):
    its CLI compacted a conversation that did not fit and answered the shortened one, which the adapter withholds, or a
    later request of that launch was too long. It is the same refusal of this request's size as one made before
    generation. The result itself names its source (``route.source``), so a recovered one reads as the live one did."""
    route, problem = result.get("route"), result.get("problem")
    context = problem.get("context") if isinstance(problem, dict) else None
    failure = context.get("failure") if isinstance(context, dict) else None
    return (result.get("outcome") == "incomplete" and result.get("message") is None
            and isinstance(route, dict) and route.get("source") == SOURCE_ID
            and isinstance(failure, dict) and failure.get("cause") == "context_overflow")


class BegunReply(NamedTuple):
    """What Claude Code counted as the input of the one reply a refused launch showed, what that reply had grown to, and the
    window and the longest reply it stated beside them (0: none)."""
    input: int
    wrote: int
    window: int
    longest: int = 0


def begun_reply(result: Mapping[str, Any]) -> Optional[BegunReply]:
    """The one reading of a size refusal after a reply had begun: the retry, its size and the facts row all use it.

    A launch can hold several provider replies. Its input and its output are then sums, and nothing says which reply a
    part of them belongs to. So both counts stand only where the whole input is that of the first reply, of the model
    that answered, and the engine told of no other reply and no repeated request: it writes ``providerResponses`` beside
    the problem only when there was one, and an engine that never does states no first input either. Else nothing is
    known of the reply, and the refusal goes the ordinary way."""
    from ouroboros.claudexor_model_recovery import stated_limits

    limits, usage, route = stated_limits(result), result.get("usage"), result.get("route")
    if (limits is None or not isinstance(usage, dict) or not refused_by_size(result)
            or "providerResponses" in result["problem"]["context"]):
        return None
    counted, wrote = limits.get("firstInputTokens"), usage.get("output_tokens")
    answered = str(route.get("model") or limits["model"]).removesuffix("[1m]")
    if (result.get("modelMismatch") or answered != limits["model"].removesuffix("[1m]") or counted is None
            or counted != usage.get("input_tokens") or type(wrote) is not int or wrote <= 0):
        return None
    return BegunReply(counted, wrote, limits["contextWindow"] or 0, limits["maxOutputTokens"] or 0)


REPLY_CUT, REPLY_LOST = "its reply was cut off where the window ended", "its whole reply was lost"
LOST_REPLY_WORDS = ("The model's whole reply was lost: its input of {0.input:,} tokens and the {0.wrote:,} it wrote fit the "
                    "stated window of {0.window:,} together.")


def reply_end(begun: Any) -> str:
    """How that reply ended, by its two counts and the window stated beside them; "" where one is missing. A reply that ran
    out of room fills that window. One that fits it had room to end, so what was refused is a further request of the same
    launch: most likely the model had answered in plain text and was asked for the structured call. One as long as the
    model writes at most (``longest``) may have stopped there, before a refused request to go on: nothing says how it ended."""
    if begun is None or not begun.window:
        return ""
    if begun.input + begun.wrote >= begun.window:
        return REPLY_CUT
    return "" if 0 < begun.longest <= begun.wrote else REPLY_LOST


RESENT_ROUND_KEY = "_reply_resent_round"  # in the work's usage: the round whose lost reply was asked for once more


def resend_lost_reply(invocation: Any, error: Any, repaired: set) -> bool:
    """Whether the same request goes once more after a whole reply was lost (``reply_end``).

    It fits, and the provider holds its beginning at the mark it carries: any smaller view would write the whole
    conversation there again. It goes unchanged, its account preference included, so a final answer admitted at a price
    is still the admitted one. Once in a round, whose later calls share the caller's slot, also after a Pause and its
    Resume; the next loss is an ordinary size refusal, which the caller answers with less."""
    from ouroboros import llm_claudexor as transport

    round_id = getattr(transport.current_physical_attempt_context(), "round_id", "")
    usage = getattr(invocation.model_turn_state, "usage", {})
    if (reply_end(error.begun_reply) != REPLY_LOST or "reply" in repaired or (round_id and usage.get(RESENT_ROUND_KEY) == round_id)
            or transport._redo_allowed({})):  # the deadline and the caller's sends; a pinned sign-in is asked again as any other
        return False
    repaired.add("reply")
    if round_id:
        usage[RESENT_ROUND_KEY] = round_id
    transport._note_reissued(invocation, "reply_lost")
    return True


def replied_row(source: str, rows: Any) -> Mapping[str, Any] | None:
    """The exact catalog row whose limits this sign-in's last Claude Code reply stated (its own ``limitsObservation``:
    the answering ``model`` and ``observedAt``); None where none did, and for every other source.

    This source names no account, so the sign-in's name and that date are all that vouches for the row's numbers: enough
    to size a request on that sign-in, never an account's identity. The engine forgets them at a sign-in change, a program
    change or its own restart, and no host record outlives that (``capability_evidence`` reuses no row without a
    fingerprint)."""
    return next((row for row in rows if isinstance(mark := row.get("limitsObservation"), Mapping)
                 and mark.get("model") and mark.get("observedAt")), None) if source == SOURCE_ID else None


def leaves_argument_types(provider: Any, route: Any) -> bool:
    """Whether the route that answered a reply leaves the JSON types of its calls' arguments to the caller.

    Claude Code's adapter does and ordinary dispatch checks none: ``"false"`` for a boolean would reach the handler and
    read as true. ``provider`` is the host's record of who served that one reply and ``route`` the engine's receipt of
    it, so a fallback, a changed route, the model in Settings or a route another provider's body names decides nothing.
    Each such call is held to its own tool (``arg_feedback.argument_type_refusal``)."""
    return provider == "claudexor" and isinstance(route, Mapping) and route.get("source") == SOURCE_ID
