"""Model routing wire (PluginAPI 2.8): the router request and answer, and the shapes of the host model/source calls.

A model router (``PluginAPI.register_model_router``) chooses among the options the host offers for one work. The host
composes its request (``MODEL_ROUTE_SCHEMA``) from that work's own sources, as far as the owner's routing policy lets
the router read (``ouroboros/work_sources.py``):

- ``rules``: the owner's routing rules, verbatim; ``room``: ``{kind, name}``; ``model``: the configured evaluator
  for the router's ``ask_model``, ``{name, context_tokens}`` (its evidenced context window as an int, or ``None``).
- ``work``: ``{text, ts, truncated, reply_to, reply_excerpt, attachments}``: the work's own words (empty for a
  wordless press), the ref of its verified Reply or opening decision (or ``None``), the sender's selected words
  (``str`` or ``None``; separate from the full target and only when that authored message is readable), and
  ``[{ref, name, mime, size}]`` attachments (``ref`` ``None`` when their text is not readable).
  For a promoted assignment, ``objective_truncated`` describes the cut of ``objective`` independently of ``text``;
  ``objective_available`` means the full objective is inline or readable via ``objective_ref``. Without source
  access a cut objective has no ref and is unavailable. With attachment access ``later_attachments`` carries
  verified files addressed to this work after its opening, including file-only input; this leaves ``attachments``
  as the opening files. A later file shares its act's ``after_order`` when the host can place it.
- ``conversation``: ``{rows: [{ref, author, ts, text, truncated}], next}``; rows are in stored page order and ``next``
  is the earlier page ref. A linked target included outside the page has ``out_of_page: true`` and no position in it.
  An ordinary row's optional ``has_reply: true`` identifies a recorded Reply; it conveys neither target nor visibility.
  A decision's timeline row has ``refs: [ref]`` and a truncated answer preview in ``text``. Its ref reads both fields.
- ``decisions``: ``[{ref, author, ts, question, answer, truncated, opening}]``: the owner's answers that bear on the work.
  ``opening: true`` marks the work's own verified answer, including its comment if any. The work's attachments can
  accompany it. A plain Reply to a past decision leaves ``opening: false``. A Reply to a published question without
  a confirmed answer links a ``question`` source with its offered terms and contributes no decision. Card sources
  require decision reads. ``corrections`` carries authored owner words separately, without card or mail renderings.
  Corrections, decisions and later files share an optional ``after_order`` (1..N) over their distinct, verified
  later acts. Opening, earlier and unplaced acts have no ordinal. Use it instead of timestamps or list positions.
  ``read_source("work").sources`` carries the same source projection. An addressed card delivered only to the
  mailbox can be known as later without a comparable chat position.
- ``options``: ``[{id, name, model, local, available, reason}]`` and ``default``, the id the host considers when
  the router abstains. ``available`` means the recipient is confirmed in this policy snapshot and the option is
  not known to require payment at a reached budget limit. The host checks again at dispatch.

Fields are additive: a router ignores what it does not know. A truncated text, a page's ``next`` and every ``ref``
continue through ``PluginAPI.read_source`` (``"work"`` is the work itself). A truncated memory summary has a separate
``summary_ref`` (``kind: "memory_summary"``); the note's ``ref`` reads only its body. For ``kind: "decision"``, concatenate the
``text`` slices, then decode a JSON object with the two masked strings ``question`` (published terms) and ``answer``
(recorded choice and any comment). The decision page can also carry ``after_opening: true`` and its existing
``after_order``, or an ``after_slot`` for a decision first found on demand: the count of captured ordered acts
before it. Slot k is between acts k and k+1 (slot 0 comes first); decisions in one slot have no relative order.
Reading a ``message`` can yield a single verified Reply target in ``refs`` and
optional masked ``reply_excerpt`` (the recorded selection from that target). Read the target separately and use
its ``kind``. The message read never follows another hop. Unavailable targets, including MultiBrain letter parts,
supply no ref or excerpt.
A router that lacks what it needs abstains rather than guessing.
The answer is ``{"option": <an offered, available id>, "reason": <short text>}`` or
``None`` (abstain). Every refusal of the host's calls is a ``HostCallError`` with a ``code`` from ``HOST_CALL_CODES``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, TypedDict

from ouroboros.contracts.plugin_api import HOST_CALL_CODES, HostCallError

MODEL_ROUTE_SCHEMA = "ouroboros.model_route/1"
ROUTER_TIMEOUT_MAX_SEC = 300
REASON_MAX_CHARS = 1000
# One host call's arguments or answer as JSON, the same bound in both execution modes.
HOST_CALL_MAX_BYTES = 16 * 1024 * 1024
MESSAGE_ROLES = frozenset({"system", "user", "assistant"})


class RouteOption(TypedDict):
    id: str
    name: str
    model: str
    local: bool
    available: bool
    reason: str


class ModelRouteAnswer(TypedDict):
    option: str
    reason: str


class AskModelResult(TypedDict):
    text: str
    model: str
    truncated: bool
    usage: Dict[str, Optional[float]]


class SourcePage(TypedDict):
    ref: str
    kind: str
    author: str
    ts: str
    text: str
    complete: bool
    next: Optional[int]
    refs: List[str]


class ModelRouterRow(TypedDict):
    id: str
    title: str
    description: str
    available: bool
    reason: str


class ModelToolRow(TypedDict):
    skill: str
    title: str


def check_route_request(request: Any) -> Dict[str, Any]:
    """The request a router may receive: an ``ouroboros.model_route/1`` object whose ``options`` carry distinct ids and
    whose ``default`` is one of them. Anything else is ``invalid`` (the host composed it wrongly)."""
    if not isinstance(request, Mapping) or request.get("schema") != MODEL_ROUTE_SCHEMA:
        raise HostCallError("invalid", f"a router request is an {MODEL_ROUTE_SCHEMA} object")
    options = request.get("options")
    if not isinstance(options, list) or not all(isinstance(o, Mapping) and isinstance(o.get("id"), str)
                                                and o["id"] for o in options):
        raise HostCallError("invalid", "a router request offers options with string ids")
    ids = [option["id"] for option in options]
    if len(set(ids)) != len(ids) or request.get("default") not in ids:
        raise HostCallError("invalid", "a router request offers distinct option ids and names one as default")
    return dict(request)


def route_answer(answer: Any, request: Mapping[str, Any]) -> Optional[ModelRouteAnswer]:
    """A router's answer checked against its request: ``None`` (abstain) or ``{option, reason}`` naming an offered,
    available option with a short reason. Anything else is ``invalid``; nothing is repaired or cut."""
    if answer is None:
        return None
    if not isinstance(answer, Mapping) or set(answer) - {"option", "reason"}:
        raise HostCallError("invalid", "a router answers None or {\"option\", \"reason\"}")
    option, reason = answer.get("option"), answer.get("reason", "")
    if not isinstance(reason, str) or len(reason) > REASON_MAX_CHARS:
        raise HostCallError("invalid", f"a router's reason is text of at most {REASON_MAX_CHARS} characters")
    offered = {o["id"]: o for o in request.get("options") or () if isinstance(o, Mapping)}
    if not isinstance(option, str) or option not in offered:
        raise HostCallError("invalid", "a router answers with an option its request offered")
    if offered[option].get("available") is not True:
        raise HostCallError("invalid", f"option {option!r} is not available now")
    return {"option": option, "reason": reason}


def check_messages(messages: Any) -> List[Dict[str, str]]:
    """``ask_model``'s messages: a non-empty list of ``{"role", "content"}`` with a known role and text content."""
    if not isinstance(messages, (list, tuple)) or not messages:
        raise HostCallError("invalid", "messages is a non-empty list")
    checked = []
    for message in messages:
        if (not isinstance(message, Mapping) or set(message) != {"role", "content"}
                or message.get("role") not in MESSAGE_ROLES or not isinstance(message.get("content"), str)):
            raise HostCallError("invalid", "each message is {\"role\": system|user|assistant, \"content\": text}")
        checked.append({"role": message["role"], "content": message["content"]})
    return checked


def check_positive(value: Any, name: str, *, integer: bool = False) -> Optional[float]:
    """An optional positive limit (``max_tokens``, ``timeout_sec``, ``limit``); ``None`` means the host's own."""
    if value is None:
        return None
    numeric = isinstance(value, int) if integer else isinstance(value, (int, float)) and math.isfinite(value)
    if isinstance(value, bool) or not numeric or value <= 0:
        raise HostCallError("invalid", f"{name} is a positive {'integer' if integer else 'number'} or None")
    return value


def source_page(page: Any) -> SourcePage:
    """A source reader's page with the contract's fields checked; a malformed page is the host's own ``failed``. A
    kind's further fields pass through (a conversation page's ``previous``, the ref of the page before it)."""
    keys = ("ref", "kind", "author", "ts", "text", "complete", "next", "refs")
    if not isinstance(page, Mapping) or any(key not in page for key in keys):
        raise HostCallError("failed", "the source reader returned an incomplete page")
    nxt, refs = page["next"], page["refs"]
    if (not all(isinstance(page[key], str) for key in ("ref", "kind", "author", "ts", "text"))
            or not isinstance(page["complete"], bool)
            or not (nxt is None or (isinstance(nxt, int) and not isinstance(nxt, bool)))
            or not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs)):
        raise HostCallError("failed", "the source reader returned a malformed page")
    return {**page, "refs": list(refs)}  # type: ignore[return-value]


__all__ = [
    "AskModelResult", "HOST_CALL_CODES", "HOST_CALL_MAX_BYTES", "HostCallError", "MESSAGE_ROLES",
    "MODEL_ROUTE_SCHEMA", "ModelRouteAnswer", "ModelRouterRow", "ModelToolRow", "REASON_MAX_CHARS",
    "ROUTER_TIMEOUT_MAX_SEC", "RouteOption", "SourcePage", "check_messages", "check_positive",
    "check_route_request", "route_answer", "source_page",
]
