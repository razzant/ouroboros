"""Turn order a strict chat template accepts, on the person's own model.

Strict templates (old Mistral GGUF copies such as Mistral Small 3.2 at bartowski, the 2512 GGUFs of Ministral 3,
Devstral 2 and Small 4, Mistral Nemo; llama-cpp-python's ``Jinja2ChatFormatter`` running one) raise "conversation
roles must alternate" when Main sends two user turns in a row (its task, then the host clock line) or a user turn
right after tool results, and the server refuses the request before generation (400 or 500). Accepting templates
take the ordinary copy, which keeps its bytes. Nothing here reads a model's name or an error's prose (BIBLE P5): a
refusal before generation of a copy with that shape, read from its status, its structured error fields and the output
it carries (never usage that counts the prompt alone), earns the same call ONE more send of the copy whose turns
alternate (``llm_messages.alternating_turns``), the host's own repair (``llm_attempt.grant_host_repair_send``). A
second refusal teaches nothing and the first error goes out as it would have, an HTTP 200 error body naming no status
included, unless the alternating copy is past the window or its send began its answer: that send's own error then
goes out with its receipt (``role_order_unlearned``, ``body_refusal``). The built-in model decides before sending, by
its exact counts of both copies, made by one serving process (``llm_local``). An old unresolved round's ordinary
explicit Resume (``LegacyResumeSend.prefer_alternating``) has no repair, so the two lanes that repair send it that
copy first and it teaches nothing (#4774). Letters and timeout repeats keep their own shape rules.

One small record per route remembers a success of the alternating copy, so a strict route's next calls send that
copy first (``alternating_route``, read for wire projection and paging, never canonical history): its key is
the handler, the address and the route's exact model; its value ``(expiry, confirmed)``, ten minutes from the
confirmation, never renewed by use. A typed 4xx answered by the alternating copy, or the built-in model's two exact
counts, confirm at once; a 5xx or a stream's error frame (a runner's crash answers so too) leaves a provisional record,
read only where no repair send can follow (a one-send scope), and a second such pair confirms it. An accepted
ordinary send whose turns the alternation would change deletes it (``ordinary_accepted``). Council S4, five seats,
two rounds, 5 of 5 (04.12.2026).

What the person needs to know about such a route is kept apart, for Settings › Models alone (``route_notes``): that its
server refuses the ordinary copy and Ouroboros rebuilds it (``turns``, written where the record is
confirmed), and that its chat template takes no tools
(``tools``), by the evidence its kind of server gives: a tool call and its result refused in both copies (``refusal``;
it also reaches the loop typed, ``exchange_refused``), llama.cpp's own ``/props`` (``server``, ``note_props``), the
built-in model's prompt rendered alike with and without them (``count``, ``llm_local``); native Ollama's statement is
its own record's (``native_protocols``), shown from there. No send reads these facts and they never read the record: the
decision stays the record above, and on native Ollama the send's own ``/api/show`` (``llm_ollama_wire.payload_for``). A statement or a
measurement is said in the chat once per route and served model (``template_caution``); a lone refusal has its words
in the turn's reply.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from contextlib import contextmanager
from threading import Lock
from typing import Any, Dict, List, NoReturn, Optional, Tuple

from ouroboros.llm_messages import ALTERNATING_TURNS_KEY, NOTE_ROWS_KEY, alternating_turns
from ouroboros.send_clock import alternating_layout

_TERM_SEC = 600.0  # as ``llm_ollama``'s "not Ollama" verdict: a model swapped behind one address and name is sent
# the ordinary copy again at the latest one term after the confirmation
_records: Dict[Tuple[str, str, str], Tuple[float, bool]] = {}  # (handler, address, model) -> (expiry, confirmed)
_records_lock = Lock()
# No refusal of the template: auth, payment, a missing route or method, a proxy, a timeout, a conflict, a size, a
# media type, a rate limit, a server that implements no such request, a gateway.
_NOT_TEMPLATE_REFUSALS = frozenset({401, 402, 403, 404, 405, 407, 408, 409, 413, 415, 425, 429, 501, 502, 503, 504})
# Structured fields that name another cause, never prose: the reply budget a refusal names as its ``error.param``,
# and the documented types of a limit of the account or the server (``error.type`` or ``code``).
_REPLY_BUDGET_PARAMS = frozenset({"max_tokens", "max_completion_tokens", "max_output_tokens", "num_predict"})
_OTHER_CAUSE_TYPES = frozenset({"rate_limit_error", "rate_limit_exceeded", "insufficient_quota", "authentication_error",
                                "invalid_api_key", "permission_error", "billing_error", "model_not_found",
                                "not_found_error", "overloaded_error", "timeout_error"})
#: The display facts' namespace in ``capability_evidence.json``, one row per route as Settings › Models names it
#: (``fact_key``), each fact dated (``seen``) with the server's kind (``path``); ``tools`` also names its evidence
#: (``source``): ``refusal`` here, which an answered tool exchange disproves (``note_accepted``); a server's statement
#: or a measurement is another writer's, changed only by its own kind of evidence or another served identity. A row
#: goes when its route disproves it, past the GC retention and past the row cap, at this namespace's own write.
ROUTE_FACTS = "template_routes"
REFUSAL, SERVER, OLLAMA, COUNT = "refusal", "server", "ollama", "count"
#: Words only: a refused catalogue that the Fallback list takes (``template_caution``); never a fact source. A call
#: that walks no list (the forced final, ``loop_forced_finalization``, sets ``NO_WALK``) is told what happened instead.
ROUTED, REFUSED = "ollama_routed", "ollama_refused"
NO_WALK: contextvars.ContextVar[bool] = contextvars.ContextVar("ollama_refusal_walks_no_list", default=False)
_FACT_ROWS = 64
#: What the chat is told once per route and served model of a template that takes no tools, by its evidence: the words
#: name what the server stated or what Ouroboros measured, then the step that exists on that kind of server.
_CAUTIONS = {
    SERVER: ("The server at {address} reports that the chat template of {model} does not include tool definitions. "
             "Expect conversation only on this route. For tools, use a model or build whose chat template supports them."),
    OLLAMA: ("Ollama at {address} reports that {model} supports chat without tools, so Ouroboros sent this turn without "
             "tools. For tools on this route, choose an Ollama model or tag that lists tool support."),
    COUNT: ("Adding tools did not change the prompt for the request Ouroboros checked with this model file. For tasks "
            "that need tools, choose a file with a tool-capable chat template."),
    # The catalogue went as before (other configured routes take the round, ``loop_routes.catalogue_optional``).
    ROUTED: ("Ollama at {address} reports that {model} supports chat without tools, so its turns go to the Fallback "
             "models while they are set. For tools on this route, choose an Ollama model or tag that lists tool support."),
    REFUSED: ("Ollama reports that this model supports chat without tools. This request included tools and Ollama "
              "refused it."),
}
#: Added once to the words of a catalogue withheld from a send that carries earlier tool calls or results.
_HISTORY = " This template may skip earlier tool calls and their results."
#: The turn's words after the server's own sentence when that refusal was typed (``loop_transport``): only what was
#: seen, since a template with working tools also refuses an exchange it cannot read (a tool-call id of another length).
TOOL_EXCHANGE_WORDS = (" This server refused the conversation with its previous tool exchange. Its chat template may be "
                       "unable to read these messages.")
log = logging.getLogger(__name__)


def _key(target: Dict[str, Any], handler: str) -> Optional[Tuple[str, str, str]]:
    """``(handler, normalized address, the route's exact model)``, each part named, else no key and no record."""
    from ouroboros.request_wire_contract import normalize_endpoint

    address = target.get("local_dispatch_base_url") or target.get("base_url")
    key = (handler, normalize_endpoint(address) if address else "", str(target.get("resolved_model") or ""))
    return key if all(key) else None


def _record(key: Optional[Tuple[str, str, str]]) -> Optional[bool]:
    """The live record's ``confirmed`` (an expired one goes), else None."""
    with _records_lock:
        expiry, confirmed = _records.get(key, (0.0, False))
        if expiry <= time.monotonic():
            _records.pop(key, None)
            return None
        return confirmed


def alternating_route(target: Dict[str, Any], handler: str) -> bool:
    """Whether this call's first copy is the alternating one: a confirmed record, or a provisional one where no repair
    send can follow (``transport_custody.single_physical_send_active``); on a lane that repairs after a refusal, an old
    round's one Resume send too (``LegacyResumeSend``), whose refusal would hold its round (#4774)."""
    from ouroboros.transport_custody import LegacyResumeSend, single_physical_send_active, single_send_claim

    confirmed = _record(_key(target, handler))
    return (bool(confirmed) or confirmed is not None and single_physical_send_active()
            or handler != "local" and isinstance(claim := single_send_claim(), LegacyResumeSend)
            and claim.prefer_alternating)


def remember_alternating(target: Dict[str, Any], handler: str, refusal: Optional[BaseException] = None) -> None:
    """A success of the alternating copy after ``refusal`` (None: the built-in model's two counts): a typed 4xx
    confirms at once; a 5xx or a stream's error frame leaves a provisional record, or confirms one already there."""
    key, definite = _key(target, handler), _definite(refusal)
    if key is not None:
        with _records_lock:  # one step: a confirmed record is never made provisional and keeps its own term
            (expiry, confirmed), now = _records.get(key, (0.0, False)), time.monotonic()
            live = expiry > now
            for gone in [route for route, (end, _state) in _records.items() if end <= now]:  # expired routes go
                del _records[gone]
            if not (live and confirmed):
                _records[key] = (now + _TERM_SEC, definite or live)
    if definite or key is not None and live:  # a confirming pair: the dated display fact (``route_notes``)
        _keep_fact(target, "turns", {})


@contextmanager
def walking_no_list() -> Any:
    """A call that walks no list (the forced final): Ollama's refused catalogue is told as what happened (``REFUSED``)."""
    token = NO_WALK.set(True)
    try:
        yield
    finally:
        NO_WALK.reset(token)


def _definite(refusal: Optional[BaseException]) -> bool:
    """A typed 4xx (None: the built-in model's two counts); a 5xx or a stream's error frame is ambiguous: a template's
    refusal and a runner's crash answer alike."""
    from ouroboros.llm_stream import ProviderStreamError

    status = _status(refusal)
    return refusal is None or not isinstance(refusal, ProviderStreamError) and type(status) is int and status < 500


def ordinary_accepted(target: Dict[str, Any], handler: str, sent: Any, response: Any) -> None:
    """An accepted ordinary send (``response`` no error body, no error finish) of turns the alternation would
    change: the server takes them, so the route's record goes. A copy already alternating proves nothing."""
    from ouroboros._usage_response import _plain, _response_failed

    rows = sent.get("messages") if isinstance(sent, dict) else None
    if ((key := _key(target, handler)) in _records and not alternating_layout(target) and isinstance(rows, list)
            and not _response_failed(_plain(response)) and alternating_turns(rows)[0] is not rows):
        with _records_lock:
            _records.pop(key, None)


def _status(error: Any) -> Any:
    return getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)


def _states_size(error: BaseException) -> bool:
    """Whether the shared size recognition reads a window in ``error``: a size refusal, or a reply too large for
    the window (``size_refusal.from_exception``: vLLM's reply-alone sentence), each answered by a smaller request."""
    from ouroboros import size_refusal
    from ouroboros.llm_attempt import is_size_refusal

    return is_size_refusal(error, any_status=True) or size_refusal.from_exception(error) is not None


def _output(body: Any) -> bool:
    """Whether a received body (an answer, an error body, a stream's frame) carries the model's output: text, a call
    or reasoning (``choices``, ``output``, ``content``, native Ollama's ``message``), a count of output above zero
    (completion or output tokens, native Ollama's ``eval_count``, reasoning at the top level or in either details
    mapping), a
    declared cost (one total, a BYOK part, or positive prices that disagree: ``_refusal_price``). Never usage that
    counts input alone: a template refuses after the server counted the prompt."""
    from ouroboros._usage_response import _OUTPUT_TOKEN_DETAIL_FIELDS, _refusal_price

    if not isinstance(body, dict):
        return False
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    counts = [usage.get("completion_tokens"), usage.get("output_tokens"), body.get("eval_count"),
              *(source.get("reasoning_tokens") for source in (usage, *map(usage.get, _OUTPUT_TOKEN_DETAIL_FIELDS))
                if isinstance(source, dict))]
    price = _refusal_price(usage, body.get("total_cost_usd"))
    said = [choice.get("message") or choice.get("delta") for choice in body.get("choices") or () if isinstance(choice, dict)]
    return (any(type(count) in (int, float) and count > 0 for count in counts) or bool(body.get("output") or body.get("content"))
            or any(isinstance(row, dict) and any(value for key, value in row.items() if key != "role")
                   for row in (*said, body.get("message"))) or bool(price.total or price.disagreement or any(price.byok_parts)))


def _generated(error: BaseException) -> bool:
    """Whether the refused attempt shows generation: the receipt's output facts, the stream's frames before its error,
    the received body or its error object (``_output``). Not ``_usage_response.refusal_conflicts``'s billing rules:
    a template refusal's capture is unresolved, its usage counts the prompt, and a stream frame names a code its HTTP
    200 does not, so they would hold every template refusal for work."""
    from ouroboros._usage_response import refusal_failure_payload

    receipt = getattr(error, "stream_receipt", None)
    receipt = receipt if isinstance(receipt, dict) else {}
    if receipt.get("model_output_received") or receipt.get("refusal_prior_work") or receipt.get("generation_conflict"):
        return True
    prior = getattr(error, "stream_prior_usage", None)
    body = refusal_failure_payload(error)
    inner = body.get("error") if isinstance(body, dict) else None
    frames = prior if prior is not None else ({"usage": getattr(error, "stream_usage", None)},)
    return any(_output(frame) for frame in (body, inner, *frames))


def _framed(error: BaseException) -> bool:
    """A stream's own error frame, before any output."""
    from ouroboros.llm_stream import ProviderStreamError

    receipt = getattr(error, "stream_receipt", None)
    return isinstance(error, ProviderStreamError) and isinstance(receipt, dict) and receipt.get(
        "model_output_received") is False


def _refused_without_output(error: BaseException) -> bool:
    """A refusal this send's own facts settle before any output: the server's status, or a stream's error frame
    before output, and nothing the attempt generated. Never an interrupted stream, a timeout, an abandoned receiver
    or an outcome unknown."""
    if (getattr(error, "explicit_timeout", False) or getattr(error, "receiver_abandoned", False)
            or getattr(error, "code", "") == "model_outcome_unknown" or _generated(error)):
        return False
    framed = _framed(error)
    if getattr(error, "stream_incomplete", False) and not framed:
        return False
    status = _status(error)  # an HTTP 200 whose body is an error (``body_refusal``) may name no status
    return type(status) is int and (framed or 400 <= status < 600) or getattr(error, "response_body_error", False)


def _other_cause(error: BaseException) -> bool:
    """Whether the error's structured fields name a cause the turn order is not: the reply budget (``error.param``),
    a typed limit of the account or server (``error.type``/``code``), or an inner status no template refusal has
    (``code``/``status_code``, a 429 inside an HTTP 400), in an HTTP 200 stream frame too."""
    from ouroboros._usage_response import refusal_failure_payload

    body = refusal_failure_payload(error)
    inner = body.get("error", body) if isinstance(body, dict) else None
    return isinstance(inner, dict) and (
        isinstance(inner.get("param"), str) and inner["param"] in _REPLY_BUDGET_PARAMS
        or any(isinstance(inner.get(key), str) and inner[key] in _OTHER_CAUSE_TYPES for key in ("type", "code"))
        or any(type(inner.get(key)) is int and inner[key] in _NOT_TEMPLATE_REFUSALS for key in ("code", "status_code")))


def refused_before_generation(error: BaseException) -> bool:
    """A server's refusal the template may have made, read from the error's typed facts and never its words: the
    server's own answer with an HTTP 4xx or 5xx no other cause names by its status or structured fields, or a
    stream's own error frame before any output (``stream_receipt``), with nothing generated. Never a size or
    reply-budget refusal, a policy, processing or typed rate refusal, a timeout, an abandoned receiver, a stream that
    ended without its error frame or one whose answer began."""
    from ouroboros.llm_attempt import _is_provider_policy_refusal
    from ouroboros.transport_custody import is_processing_refusal

    if (_is_provider_policy_refusal(error) or is_processing_refusal(error) or _states_size(error)
            or not _refused_without_output(error) or _other_cause(error)):
        return False
    status = _status(error)
    return _framed(error) and status == 200 or (type(status) is int and 400 <= status < 600
                                                and status not in _NOT_TEMPLATE_REFUSALS)


def role_order_refused(target: Dict[str, Any], sent: Any, error: BaseException) -> bool:
    """Whether ``error`` answers the ordinary copy ``sent`` (the physical body, clock line included) of a local
    route with a turn order the alternating copy changes, so ONE more send of that copy is due; that send is
    then claimed as the host's own repair, and False if the caller's bound has no send left for it. A strict
    one-send scope (``transport_custody.single_physical_send``: a letter, a timeout repeat, a Resume) gets none; its
    refusal is marked ``role_order_unrepaired``, so a letter's round goes on with the plain request
    (``loop_llm_call``)."""
    from ouroboros.llm_attempt import grant_host_repair_send, physical_attempt_headroom
    from ouroboros.llm_openai_compatible import local_server_route
    from ouroboros.transport_custody import single_physical_send_active

    messages = sent.get("messages") if isinstance(sent, dict) else None
    if (alternating_layout(target) or not local_server_route(target)
            or not isinstance(messages, list) or not refused_before_generation(error)
            or alternating_turns(messages)[0] is messages):
        return False
    if single_physical_send_active():
        error.role_order_unrepaired = True  # a one-send scope's refusal: a letter's plain request follows it
        return False
    grant_host_repair_send()
    headroom = physical_attempt_headroom()
    return headroom is None or headroom > 0


def role_order_retry(target: Dict[str, Any], sent: Any, candidate: Dict[str, Any],
                     error: BaseException) -> Optional[Dict[str, Any]]:
    """The alternating copy for the one more send ``role_order_refused`` grants, its fact on the per-call target,
    else None. Built from the refused send's registered wire source with the repairs already applied to it kept
    (``request_wire_recovery.rebind_registered_source``), else from the ladder's ``candidate``; joined at the stage
    a recorded route's send joins it (the send copy's rows), its line stamped as on a copy just built (``fresh_source``: the
    person's quote of a line stays text), which the send then refreshes."""
    from ouroboros.request_wire_recovery import rebind_registered_source
    from ouroboros.send_clock import joined_tail_layout, split_clock_note, stamp_clock_note

    if not role_order_refused(target, sent, error):
        return None
    facts, joined, notices = [], joined_tail_layout(target), []  # the refused copy's line, wherever its form put it
    layout = target.get("wire_layout") or {}
    paged, notes = layout.get("notice"), layout.get(NOTE_ROWS_KEY) or ()  # the refused copy's notes, from its end

    def alternate(payload: Dict[str, Any]) -> Dict[str, Any]:
        from ouroboros.local_request_pages import one_notice_rows

        clock_free = split_clock_note(payload, joined=joined)[1]
        rows = list(clock_free.get("messages") or [])
        if (single := one_notice_rows(rows, paged)) is not None:  # a paged copy's other form is its one notice's
            rows = single[0]
            notices.append(single[1])
        messages, fact = alternating_turns(rows, notes)  # each note a turn of its own, as a strict build keeps it
        facts.append(fact)
        return stamp_clock_note({**clock_free, "messages": messages}, alternating=fact, fresh_source=True)

    retry = rebind_registered_source(sent, alternate)
    retry = alternate(candidate) if retry is None else retry
    target["wire_layout"] = {**(target.get("wire_layout") or {}), ALTERNATING_TURNS_KEY: facts[-1],
                             **({"notice": {**notices[-1], **{key: paged[key] for key in ("stable_blocks",) if key in paged}}}
                                if notices else {})}
    return retry


def role_order_unlearned(target: Dict[str, Any], first: BaseException, second: BaseException,
                         sent: Any = None) -> NoReturn:
    """The alternating copy's send failed: no record, the target keeps no alternating fact. The first refusal goes
    out as it would have, the second as its cause, only when the second is a refusal confirmed before generation;
    a second that states a size (the copy the template takes, or its reply, is past the window: ``_states_size``)
    goes out itself, the one fact a smaller request can answer, and so does one whose send began its answer, was
    interrupted or ended unknown: its own receipt then says what no same-request retry may repeat. ``sent``: the
    alternating copy that was refused, whose tool exchange may type the first (``exchange_refused``)."""
    layout = target.get("wire_layout")
    if isinstance(layout, dict):
        layout.pop(ALTERNATING_TURNS_KEY, None)
        if not layout:
            target.pop("wire_layout", None)
    if _states_size(second) or not _refused_without_output(second):
        raise second
    exchange_refused(target, first, sent, second)
    raise first from second


def body_refusal(response: Any, error: Dict[str, Any]) -> BaseException:
    """An HTTP 200 whose body is an error (``error``, the provider body error) as the exception a refusal is, for
    ``role_order_unlearned``: the alternating copy's second refusal in another form, with that send's own receipt.
    A body that carries output goes out itself (``_generated``), typed as a verdict no same-request retry repeats."""
    from ouroboros._usage_response import _plain
    from ouroboros.usage_accounting import last_physical_attempt_capture

    refused = RuntimeError(str(error.get("message") or "The server answered with an error"))
    refused.status_code, refused.body = error.get("status_code", error.get("code")), _plain(response)
    refused.response, refused.response_body_error = response, True
    refused.physical_attempt_capture = last_physical_attempt_capture()  # the second send's, settled with this body
    refused.stream_rejected = _generated(refused)  # ``loop_llm_call.classify_llm_exception``: no same-request repeat
    return refused


def alternating_sent(target: Dict[str, Any], refusal: BaseException, execute: Any, sent: Any = None) -> Any:
    """``execute()``'s send of the alternating copy ``sent``, once: its success is the route's record on native
    Ollama (``refusal`` decides which: ``remember_alternating``); its failure goes out as ``role_order_unlearned``
    says. An accounting refusal (no send, a precondition) is its own."""
    from ouroboros.usage_accounting import UsageAccountingError

    try:
        response = execute()
    except UsageAccountingError:
        raise
    except Exception as second:
        role_order_unlearned(target, refusal, second, sent)
    remember_alternating(target, "ollama/chat", refusal)
    return response


async def alternating_sent_async(target: Dict[str, Any], refusal: BaseException, execute: Any,
                                 sent: Any = None) -> Any:
    """``alternating_sent`` for a coroutine ``execute``; the store's file work runs off the event loop."""
    from ouroboros.usage_accounting import UsageAccountingError

    try:
        response = await execute()
    except UsageAccountingError:
        raise
    except Exception as second:
        await asyncio.to_thread(role_order_unlearned, target, refusal, second, sent)
    await asyncio.to_thread(remember_alternating, target, "ollama/chat", refusal)
    return response


def tool_rows(messages: List[Any]) -> bool:
    """Whether a copy carries an earlier tool call or its result."""
    return any(isinstance(row, dict) and (row.get("role") == "tool" or row.get("tool_calls")) for row in messages)


def _text_only(messages: List[Any]) -> bool:
    """No image or other non-text part anywhere in the copy (a native Ollama row's ``images`` included): a server
    without vision refuses that as surely as a template without tools refuses the exchange."""
    return not any(isinstance(row, dict) and (row.get("images") or isinstance(row.get("content"), list) and any(
        not isinstance(part, dict) or part.get("type") != "text" for part in row["content"])) for row in messages)


def exchange_refused(target: Dict[str, Any], error: BaseException, sent: Any, second: Any = None) -> None:
    """Both forms a strict template could take were refused before generation (``second``: the alternating copy's
    refusal; on the built-in model its formatter refused both counts and ``error`` is the send's own) while the copy
    ``sent`` carried a tool call or result in text only: ``error``, the server's own answer, is typed for the loop
    (``tool_exchange_refused``: its words, no repeat of the same request) and the route keeps the fact ``tools``, at
    once where both refusals are a typed 4xx (or the built-in model's counts). A 5xx or a stream frame keeps its class
    and repeats: ``tool_exchange_settle`` does both only where the call ends with it (``loop_llm_call``). Any other
    refusal (an image in the copy, a size, a timeout, a copy without a tool exchange) stays as it is."""
    messages = sent.get("messages") if isinstance(sent, dict) else None
    if (isinstance(messages, list) and tool_rows(messages) and _text_only(messages)
            and refused_before_generation(error if second is None else second)):
        def settle() -> None:
            if (_facts(fact_key(_route_of(target))).get("tools") or {}).get("source", REFUSAL) == REFUSAL:
                _keep_fact(target, "tools", {"source": REFUSAL}, over=REFUSAL)  # a statement or a measurement is better
        if second is None or _definite(error) and _definite(second):
            error.tool_exchange_refused = True
            settle()
        else:
            error.tool_exchange_settle = settle


def _path(target: Dict[str, Any]) -> str:
    """The server the person runs: the built-in model, native Ollama, or another OpenAI-compatible one."""
    if str(target.get("provider") or "").strip().lower() == "local":
        return "built_in"
    return "ollama" if (target.get("ollama_record") or {}).get("protocol") == "ollama" else "server"


def fact_key(route: Dict[str, Any], settings: Optional[Dict[str, Any]] = None) -> str:
    """A route as Settings › Models names it: the built-in model by its artifact, the file it serves or else the one
    its settings name (``settings``, else the runtime's; ``local_artifact_key``, as its maximum is bound), any other
    route by the saved provider, endpoint and model (a send's ``capability_route``, the Models preview's route);
    "" when unknown."""
    from ouroboros.capability_evidence import route_fingerprint

    if route.get("use_local") or str(route.get("provider") or "").strip().lower() == "local":
        try:
            from ouroboros.config import runtime_settings
            from ouroboros.local_model import get_manager, local_artifact_key

            served = get_manager().serving_artifact()
            saved = {} if served else settings if settings is not None else runtime_settings()
            artifact = (local_artifact_key(model_path=served["model_path"]) if served else
                        local_artifact_key(saved.get("LOCAL_MODEL_SOURCE"), saved.get("LOCAL_MODEL_FILENAME")))
        except Exception:
            artifact = ""
        return route_fingerprint(provider="local", model=artifact) if artifact else ""
    return route_fingerprint(provider=str(route["provider"]), base_url=str(route.get("base_url") or ""),
                             model=str(route.get("model") or "")) if route.get("provider") else ""


def _route_of(target: Dict[str, Any]) -> Dict[str, Any]:
    return target if _path(target) == "built_in" else (target.get("capability_route") or {})


def _facts(key: str, root: Any = None) -> Dict[str, Any]:
    """The route's held facts in the store at ``root`` (the canonical one by default), from its shared snapshot (a
    parse per file version, no lock); {} unread."""
    from ouroboros import capability_evidence as ce

    try:
        rows = ce._read(root if root is not None else ce.canonical_evidence_root()).get(ROUTE_FACTS) if key else None
    except Exception:  # no store to read (an unusable data root): no fact
        return {}
    row = rows.get(key) if isinstance(rows, dict) else None
    return row if isinstance(row, dict) else {}


def _fresh(held: Any, value: Dict[str, Any]) -> bool:
    """``held`` says ``value`` and is younger than half a confirmed observation's TTL (as an Ollama window record is
    kept, ``llm_ollama_policy``): seen again, it keeps its date and its write takes no lock."""
    from ouroboros import capability_evidence as ce

    return (isinstance(held, dict) and {name: item for name, item in held.items() if name != "seen"} == value
            and ce._age_seconds(str(held.get("seen") or "")) < ce._CONFIRMED_TTL_SEC / 2)


def _keep_fact(target: Dict[str, Any], fact: str, value: Optional[Dict[str, Any]] = None, *,
               over: str = "") -> None:
    """Set this route's ``fact`` (``value``, dated and named by its path), or clear it (None); best effort, as an
    observation's write is: a busy or failed store leaves the file as it was, and no send fails here. The same fact
    seen again while fresh is left as it is (``_fresh``). ``over``: only over a fact of that source (or none), compared
    under the store's lock, so a stronger kind of evidence written meanwhile stays."""
    from ouroboros import capability_evidence as ce
    from ouroboros.retention import get_gc_retention_days
    from ouroboros.utils import utc_now_iso

    try:
        key = fact_key(_route_of(target))
        held = _facts(key).get(fact)
        if not key or (held is None if value is None else _fresh(held, {**value, "path": _path(target)})):
            return
        root, kept = ce.canonical_evidence_root(), get_gc_retention_days() * 86400.0
        with ce._store_transaction(root):
            data = ce._load(root)
            held = data.get(ROUTE_FACTS) if isinstance(data.get(ROUTE_FACTS), dict) else {}
            row = dict(held.get(key)) if isinstance(held.get(key), dict) else {}
            if over and (row.get(fact) or {}).get("source", over) != over:
                return
            row.pop(fact, None)
            if value is not None:
                row[fact] = {**value, "path": _path(target), "seen": utc_now_iso()}
            rows = {name: other for name, other in held.items() if name != key and isinstance(other, dict) and min(
                (ce._age_seconds(str(item.get("seen") or "")) for item in other.values() if isinstance(item, dict)),
                default=float("inf")) <= kept}
            data[ROUTE_FACTS] = dict(list({**rows, **({key: row} if row else {})}.items())[-_FACT_ROWS:])
            ce._save(root, data)
    except Exception:
        log.debug("route fact %s not kept", fact, exc_info=True)


def route_notes(route: Dict[str, Any], *, drive_root: Any = None, settings: Optional[Dict[str, Any]] = None,
                native: Any = None) -> List[Dict[str, Any]]:
    """Settings › Models' facts of a resolved route in the store at ``drive_root`` under ``settings`` (the preview's
    own, ``ResponseLimitPreview.route_notes``): ``fact`` (``turns`` or ``tools``) with its ``path``, ``seen`` and, for
    ``tools``, ``source``; none past the GC retention. ``native``: the route's native Ollama record, the one its send
    reads (``native_protocols``), whose statement that the model takes no tools is shown, dated by its ``shown_at``, in
    place of a refusal. A read never moves a date and reads no network."""
    from ouroboros import capability_evidence as ce
    from ouroboros.retention import get_gc_retention_days

    row, kept = _facts(fact_key(route, settings), drive_root), get_gc_retention_days() * 86400.0
    if isinstance(native, dict) and native.get("protocol") == "ollama" and native.get("tools") is False:
        seen = native.get("tools_at") or native.get("shown_at")  # its own read; an older record: its window's read
        row = {**row, "tools": {"path": "ollama", "source": OLLAMA, "seen": seen}}
    return [{"fact": name, **row[name]} for name in ("turns", "tools")
            if isinstance(row.get(name), dict) and ce._age_seconds(str(row[name].get("seen") or "")) <= kept]


def template_caution(source: str, target: Dict[str, Any], identity: str = "", *,
                     history: bool = False) -> Tuple[str, str]:
    """``(words, route)`` the chat is told once of a template that takes no tools (``loop_transport.note_route_caution``,
    ``llm_ollama_guard.caution_told``): the route is a digest of the evidence, the route as Models names it and the
    served model's ``identity`` (the manifest Ollama's ``show`` selected, else the tag; llama.cpp's file and build),
    so another model is told again. ``history``: the send carried earlier tool calls or results (``_HISTORY``)."""
    import hashlib
    import json

    from ouroboros.llm_ollama_guard import shown_address

    route = hashlib.sha256(json.dumps([source, fact_key(_route_of(target)), identity]).encode()).hexdigest()[:24]
    address = shown_address(str(target["base_url"])) if target.get("base_url") else ""
    words = _CAUTIONS[source].format(address=address, model=target.get("resolved_model") or "")
    return words + (_HISTORY if history else ""), "template:" + route


def note_props(target: Dict[str, Any], doc: Any) -> None:
    """llama.cpp's own ``/props``, read by a send's admission (``llm_ollama._other_program``; no read of its own): a
    template it states takes no tools is kept for the route (``server``, which a refusal never overwrites) with what
    the chat is told once (``template_caution``, carried by an answered send that offered tools,
    ``llm_ollama.route_notices``); any other verified pair, another served file or build under the alias, or another
    program (``doc`` None) clears that statement and its words to be told; a refusal's evidence stays. A document that
    states nothing changes nothing (``server_window.props_tools``)."""
    from ouroboros.server_window import props_tools, wanted_ids

    served = {**target, "ollama_record": None}  # llama.cpp, also where it replaced a native Ollama just now
    route = _route_of(served)
    tools, identity = props_tools(doc, wanted_ids(str(route.get("model") or target.get("resolved_model") or "")))
    if tools is False:  # the admission dropped an earlier read's words (``llm_ollama._admit``)
        _keep_fact(served, "tools", {"source": SERVER, "identity": identity})
        target["template_caution"] = template_caution(SERVER, served, identity)
    elif doc is None or identity:
        held = _facts(fact_key(route)).get("tools") or {}
        if doc is None or tools or held.get("identity") != identity:  # another program, file or build, or tools
            target.pop("template_caution", None)
            if held.get("source") == SERVER:
                _keep_fact(served, "tools", over=SERVER)  # a refusal written meanwhile stays


def note_render(target: Dict[str, Any], same: Optional[bool]) -> None:
    """The built-in model's control render (``llm_local``): adding the request's tools left its rendered prompt as it
    was (``True``: the file keeps ``count``) or changed it (``False``: a held ``count`` goes); ``None`` says nothing."""
    if same:
        _keep_fact(target, "tools", {"source": COUNT})
    elif same is False and (_facts(fact_key(_route_of(target))).get("tools") or {}).get("source") == COUNT:
        _keep_fact(target, "tools")


def note_accepted(target: Dict[str, Any], sent: Any, response: Any) -> None:
    """A copy this local route answered (``response`` no error body, no error finish, as ``ordinary_accepted``)
    disproves its facts: an ordinary copy whose turns the alternating copy would change, ``turns``; one carrying the
    catalogue and a tool call or result, a ``tools`` fact a refusal made (one a statement or a measurement made stays:
    a template that drops the catalogue answers such a copy too). A route that holds none reads the snapshot only."""
    from ouroboros._usage_response import _plain, _response_failed
    from ouroboros.llm_openai_compatible import local_server_route

    messages = sent.get("messages") if isinstance(sent, dict) else None
    if not isinstance(messages, list) or not local_server_route(target) or _response_failed(_plain(response)):
        return
    held = _facts(fact_key(_route_of(target)))
    if "turns" in held and not alternating_layout(target) and alternating_turns(messages)[0] is not messages:
        _keep_fact(target, "turns")
    if (held.get("tools") or {}).get("source") == REFUSAL and sent.get("tools") and tool_rows(messages):
        _keep_fact(target, "tools", over=REFUSAL)


async def note_accepted_async(target: Dict[str, Any], sent: Any, response: Any) -> None:
    """``note_accepted`` on an event loop: a local route's store work runs in a thread; any other route suspends nothing."""
    from ouroboros.llm_openai_compatible import local_server_route

    if local_server_route(target):
        await asyncio.to_thread(note_accepted, target, sent, response)
