"""Claude Code as a model source of the engine Ouroboros starts (Claudexor #859).

One owner setting decides whether the next owned engine start offers the ``claude`` model source: Claudexor reads
``CLAUDEXOR_CLAUDE_MODEL_SOURCE`` once, at its own start. The variable reaches the engine only from that setting:
``carry`` drops any inherited value. A saved value wins either way; the operator's launch variable seeds an unset
choice. A mirrored value or a task's old snapshot must not turn the source on. A failed read starts the engine
without the source and says so (``start_fact``). A running engine keeps its choice until Restart Claudexor or the
next start (``settings_scales``: ``next_task_engine``).

The transport's helpers for this source are here too (``llm_claudexor``). What its adapter cannot carry exactly is
refused before anything is uploaded, in the engine's own code and context; what it leaves to its caller, the JSON
types of a call's arguments, is checked call by call before the tool runs (``leaves_argument_types``).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, MutableMapping, Optional

log = logging.getLogger(__name__)
KEY = "OUROBOROS_CLAUDE_MODEL_SOURCE"
ENGINE_ENV = "CLAUDEXOR_CLAUDE_MODEL_SOURCE"
SOURCE_ID = "claude"  # the model source id the engine publishes (``claudexor::claude=<model>`` routes)
SETTING_UNREADABLE = "settings_unreadable"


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


def leaves_argument_types(provider: Any, route: Any) -> bool:
    """Whether the route that answered a reply leaves the JSON types of its calls' arguments to the caller.

    Claude Code's adapter does and ordinary dispatch checks none: ``"false"`` for a boolean would reach the handler and
    read as true. ``provider`` is the host's record of who served that one reply and ``route`` the engine's receipt of
    it, so a fallback, a changed route, the model in Settings or a route another provider's body names decides nothing.
    Each such call is held to its own tool (``arg_feedback.argument_type_refusal``)."""
    return provider == "claudexor" and isinstance(route, Mapping) and route.get("source") == SOURCE_ID
