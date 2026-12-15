"""Which model wrote the answer my human reads, from the one call that answer was accepted from.

The accepted answer need not come from the last call: it can be a draft an earlier round wrote and a later one
selected, a fallback's reply, a forced call's or one kept across a pause. So each offer an answer can be accepted from
carries the ``llm_call_id`` of the reply that wrote it (``_answer_calls``: the kept answer of one version, the latest
held prose, a refused finish's draft, a staged finish's literal), a selection takes the call of the offer it names, and
the accepting exit puts that one id on ``usage["answer_call_id"]``. Not a search for equal words among the calls:
two models can write the same answer, and only the accepted one is its author.
The call's own row (``usage["llm_call_refs"]``) then confirms it: the model that reply named for itself
(``api_reply_model``) and the digests of the words it offered. A requested, routed or priced model never stands in.
No recorded call, a row that did not write exactly these words (a repaired diagram, a host sentence) or a reply that
named no model: unattributed.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterator, List

ANSWER_CALL_KEY = "answer_call_id"  # usage: the call the delivered answer was accepted from, set by every accepting exit
_ANSWER_TOOLS = ("finish_task", "presence_finish")
_LOCAL_PATH = re.compile(r"^(?:[/~\\]|\.{1,2}[/\\]|[A-Za-z]:[/\\]|file:)|\\")


def _digest(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", "surrogatepass")).hexdigest()


def public_model_name(value: Any) -> str:
    """A model's name as it may be shown: bounded, printable, secret-free, and for a server that names its model by
    a file on its disk only the file's own name. ``''`` for anything else."""
    from ouroboros._usage_response import _bounded_response_metadata_label

    name = _bounded_response_metadata_label(value) or ""
    if _LOCAL_PATH.search(name):
        name = re.split(r"[/\\]", name.rstrip("/\\"))[-1]
    return "" if name.lower() == "unknown" else name


def _request_answer(arguments: Any) -> str:
    """The literal answer of one completion request, given as its arguments or their JSON text."""
    if isinstance(arguments, str):
        from ouroboros.observability import strip_protocol_fence  # a fenced request is still the request

        arguments = strip_protocol_fence(arguments)
        if not arguments.startswith("{"):
            return ""
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return ""
    answer = arguments.get("answer") if isinstance(arguments, dict) else None
    return answer if isinstance(answer, str) else ""


def _offered_texts(message: Dict[str, Any]) -> Iterator[str]:
    """The words one reply offered as an answer: its text, and the literal answer of its completion request."""
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(block["text"] for block in content
                          if isinstance(block, dict) and isinstance(block.get("text"), str))
    if isinstance(content, str):
        yield content
        yield _request_answer(content)  # a forced reply may write the request as text
    calls = message.get("tool_calls")
    if not isinstance(calls, (list, tuple)):
        return
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if isinstance(function, dict) and function.get("name") in _ANSWER_TOOLS:
            yield _request_answer(function.get("arguments"))


def reply_attribution(message: Any, usage: Dict[str, Any]) -> Dict[str, Any]:
    """The call row's fields for one reply: ``answer_digests`` and the ``answer_model`` it named (``''``: none)."""
    from ouroboros.review_execution_projection import api_reply_model

    digests: List[str] = []
    for text in _offered_texts(message) if isinstance(message, dict) else ():
        if text.strip() and (digest := _digest(text)) not in digests:
            digests.append(digest)
    return {"answer_model": public_model_name(api_reply_model(usage)), "answer_digests": digests} if digests else {}


def note_answer_call(ctx: Any, offer: str, version: Any, call_id: Any = None) -> None:
    """``offer`` (``kept``, ``held``, ``draft`` or ``literal``) of this ``version`` was written by the reply
    ``call_id`` (default: the one being handled). It rides the saved ``delivery`` map (``owner_wait``), never the saved
    candidate or request, whose fields an earlier build reads strictly. Replaced whole: a caller may restore it."""
    from ouroboros.mermaid_repair import authoring_step

    ctx._answer_calls = {**(getattr(ctx, "_answer_calls", None) or {}),
                         offer: [version, str(authoring_step(ctx) if call_id is None else call_id)]}


def noted_answer_call(ctx: Any, offer: str, version: Any) -> str:
    """The call that wrote ``offer``; ``''`` when none is recorded for this very version of it."""
    saved = (getattr(ctx, "_answer_calls", None) or {}).get(offer)
    return str(saved[1]) if isinstance(saved, (list, tuple)) and len(saved) == 2 and saved[0] == version else ""


def selected_answer_call(ctx: Any, request: Any, *, kept: Any = None, draft: bool = False, literal: Any = None) -> str:
    """The call that wrote what ``request`` selects, read before the choice replaces it, in the resolver's own order
    (``loop_completion_schema``): a ``literal`` is its own call's (given, else the one noted at staging), a hash names
    the refused ``draft``, the ``kept`` answer, then the latest held prose, whoever selected it."""
    named = None if not isinstance(request, dict) or "answer" in request else request.get("answer_sha256")
    if named is None:
        return noted_answer_call(ctx, "literal", "") if literal is None else str(literal)
    if not draft and kept is not None and named == kept.content_sha256:
        return noted_answer_call(ctx, "kept", kept.revision)
    return noted_answer_call(ctx, "draft" if draft else "held", named)


def accept_answer_call(ctx: Any, usage: Dict[str, Any], candidate: Any) -> None:
    """An accepting exit delivers ``candidate``: its call, or none, replaces whatever an earlier exit left."""
    call_id = candidate is not None and noted_answer_call(ctx, "kept", getattr(candidate, "revision", None))
    if call_id:
        usage[ANSWER_CALL_KEY] = call_id
    else:
        usage.pop(ANSWER_CALL_KEY, None)


def sent_effort(facts: Any) -> str:
    """The level one physical attempt actually sent (``llm_attempt.effort_request_facts``), ``''`` where it sent none
    (the vendor's default) or its row holds no such fact. What was asked for, or recommended, never stands in."""
    sent = facts.get("sent") if isinstance(facts, dict) else None
    for key in ("reasoning_effort", "options.reasoningEffort", "output_config.effort", "reasoning", "extra_body.reasoning"):
        value = sent.get(key) if isinstance(sent, dict) else None
        value = value.get("effort") if isinstance(value, dict) else value
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return ""


def reply_authorship(usage: Dict[str, Any], text: Any) -> Dict[str, str]:
    """The task record's fact about its final: the accepted call, the model its reply named and the digest of the words
    it wrote, with the effort that call sent where its row records one; ``{}`` unless that one call's row confirms both."""
    call_id, rows = usage.get(ANSWER_CALL_KEY), usage.get("llm_call_refs")
    if not call_id or not isinstance(text, str) or not text.strip():
        return {}
    own = [row for row in (rows if isinstance(rows, list) else ())
           if isinstance(row, dict) and row.get("llm_call_id") == call_id]
    digest = _digest(text)
    if len(own) != 1 or digest not in (own[0].get("answer_digests") or ()) or not own[0].get("answer_model"):
        return {}
    effort = sent_effort(own[0].get("effort"))
    return {"model": str(own[0]["answer_model"]), "llm_call_id": str(call_id), "text_sha256": digest,
            **({"effort": effort} if effort else {})}


def stored_reply_model(stored: Dict[str, Any]) -> str:
    """The model of a stored result, only while the record still holds the model's own words that fact was written for
    (a later attempt, a host notice or a recovery may have replaced them beside an older fact)."""
    fact, text = stored.get("reply_authorship"), stored.get("result")
    if (stored.get("terminal_origin") != "model_final" or not isinstance(fact, dict) or not isinstance(text, str)
            or fact.get("text_sha256") != _digest(text)):
        return ""
    return str(fact.get("model") or "")


def stored_reply_basis(stored: Dict[str, Any]) -> str:
    """``"auto"`` where Auto chose the model of a stored result whose model is still told (``stored_reply_model``)."""
    fact = stored.get("reply_authorship")
    return "auto" if stored_reply_model(stored) and isinstance(fact, dict) and fact.get("basis") == "auto" else ""
