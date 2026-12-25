"""An accepted task API admission is Continue's source: the request its door saved, never owner words.

The opening is copied by value from the predecessor's record and chained by value into a Continue of a Continue;
``owner_continue`` collects it beside its other openings and renders it in the successor's work order. A letter's
root keeps the agent author its door recorded (``peer_letters.opening_author``), so that work order quotes the
letter under its linked Ouroboros (``peer_letters.continued_letter_lines``).

Only a host-stamped successor inherits opening evidence. A promoted Place root carries its own captured event,
not the drafting task's other context. None of these records gives the successor a live speaker.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from ouroboros.peer_letters import is_letter_root, opening_author, quoted_letter

API_OPENING = "api_request"
# The request words the API door saved on the root (``gateway/tasks._complete_api_task_admission``).
API_REQUEST_FIELDS = ("description", "context", "expected_output", "constraints")
# How the Safety check reads either carried opening: context for the check, never owner words or a live request.
CARRIED_OPENING = "continued_opening"
START_FRAME = "the place event recorded on the promoted work (continuation.owner_sources.start.occasion)"


def _api_request(fields: Mapping[str, Any], metadata: Mapping[str, Any], task_id: str) -> dict:
    surface = metadata.get("client_surface") if isinstance(metadata.get("client_surface"), dict) else {}
    return {"source": API_OPENING, "task_id": task_id, "channel": surface.get("channel"),
            **{key: fields[key] for key in API_REQUEST_FIELDS if isinstance(fields.get(key), str) and fields[key]},
            **opening_author(metadata)}  # only a linked Ouroboros's letter keeps an attested agent author


def initial_api_occasion(ctx: Any) -> dict:
    """The opening contract already in the running API root; no task/room read and no owner attribution."""
    metadata = getattr(ctx, "task_metadata", None) or {}
    contract = getattr(ctx, "task_contract", None)
    author = metadata.get("objective_author")
    if not (isinstance(author, dict) and author.get("kind") == "task_api" and isinstance(contract, Mapping)):
        return {}
    api = _api_request({**contract, "description": contract.get("objective")}, metadata, getattr(ctx, "task_id", ""))
    if not valid_api(api):
        return {}
    letter = api.pop("author", None)
    return {**api, **({"letter_author": letter} if letter else {})}


def api_opening_rows(opening: dict, rows: list[dict], *, metadata: Mapping[str, Any]) -> list[dict]:
    """Give the API description once. Keep file facts, pictures and any unrecognized framing intact."""
    from ouroboros.workspace_admission import opening_additions

    description = opening["description"]
    # Only the actual letter root gets the host's quoted-letter projection. Match every character of its body;
    # leave an unrecognized opening intact rather than stripping caller text on the strength of frame markers.
    letter_body = (f"\n\n[LETTER]\n{quoted_letter(description)}\n[/LETTER]"
                   if opening.get("letter_author") and is_letter_root(metadata, opening["task_id"]) else "")
    result = [opening]
    for row in rows:
        content = row.get("content")
        if row.get("source") != "initial_text":
            result.append(row)
            continue
        if content == description:
            continue
        parts = content if isinstance(content, list) else None
        first = parts[0] if parts and isinstance(parts[0], Mapping) else {}
        text = first.get("text") if first.get("type") == "text" else content
        if (letter_body and isinstance(text, str) and text.startswith("[OBJECTIVE_AUTHOR]")
                and text.endswith(" [/OBJECTIVE_AUTHOR]" + letter_body)):
            frame = text[:-len(letter_body)]
            row = {**row, "content": [{**first, "text": frame}, *parts[1:]] if parts else frame,
                   "host_frame": "Historical opening frame, including the sender's declared chain; only the letter "
                                 "body is shown once at occasion.sources[0].description. Use current link facts, "
                                 "not permission wording in this opening frame."}
        elif isinstance(text, str) and (addition := opening_additions(description, text)):
            extra, location = addition
            content = [{**first, "text": extra}, *parts[1:]] if parts else extra
            row = {**row, "content": content, **location}
        result.append(row)
    return result


def accepted_api_opening(result: Dict[str, Any], metadata: Dict[str, Any], task_id: str,
                         gaps: List[str]) -> Optional[Dict[str, Any]]:
    """The request the API door saved with its accepted receipt, copied by value, or a named gap. The words are its
    caller's under the channel it declared (``client_surface``, the door's one stamp of it); the receipt marks the
    opening, it proves no caller identity. Its inputs are the work's declared inputs
    (``owner_continue.declared_inputs``)."""
    receipt = result.get("api_admission")
    opening = _api_request(result, metadata, task_id)
    if not (isinstance(receipt, dict) and receipt.get("status") == "accepted" and valid_api(opening)):
        gaps.append("api_request_unreadable")
        return None
    return opening


def valid_api(api: Any) -> bool:
    """An API opening exactly as ``accepted_api_opening`` builds it (also its chained copy)."""
    return (isinstance(api, dict) and api.get("source") == API_OPENING
            and all(isinstance(api.get(key), str) and api[key].strip() for key in ("task_id", "channel", "description"))
            and all(isinstance(api.get(key, ""), str) for key in API_REQUEST_FIELDS))


def drafted_place_opening(metadata: Mapping[str, Any]) -> dict:
    """A Continue keeps the promoted request, or its known gap, without taking over the route."""
    from copy import deepcopy
    from ouroboros.presence_message_facts import captured_occasion, unverified_place_capture

    if occasion := captured_occasion(metadata):
        return {"occasion": deepcopy(occasion)}
    return {"place_capture_gap": True} if unverified_place_capture(metadata) else {}


def valid_occasion(occasion: Any) -> bool:
    """A captured event as ``captured_occasion`` builds it (``presence_message_facts``), the one a start may carry;
    none is valid, a malformed one is not."""
    if occasion in (None, {}):
        return True
    event = occasion.get("event") if isinstance(occasion, dict) else None
    return (isinstance(event, dict)
            and all(isinstance(event.get(key), str) and event[key].strip() for key in ("source_event_id", "conversation_key")))


def successor_sources(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    """Only the host can stamp objective_author. Older API requests could set continuation themselves."""
    author, chain = metadata.get("objective_author"), metadata.get("continuation")
    if (isinstance(author, Mapping) and author.get("kind") == "continuation" and isinstance(chain, Mapping)
            and isinstance(predecessor := chain.get("predecessor_task_id"), str) and predecessor.strip()
            and author.get("predecessor_task_id") == predecessor and isinstance(chain.get("owner_sources"), Mapping)):
        return chain["owner_sources"]
    return {}


def continued_opening_occasion(metadata: Mapping[str, Any], notes=()) -> dict:
    """The row the Safety check reads for what a Continue carries that is neither a live event nor owner words: the
    saved request of an API-admitted root, or the captured event a drafted start holds; ``{}`` without either."""
    owners = successor_sources(metadata)
    if isinstance((api := owners.get("api")), dict) and valid_api(api):
        return {"source": CARRIED_OPENING, "kind": API_OPENING, "task_id": api["task_id"], "channel": api["channel"],
                **({"letter_author": api["author"]} if api.get("author") else {}),
                **{key: api[key] for key in API_REQUEST_FIELDS if api.get(key)}}
    from ouroboros.presence_message_facts import place_capture_gap, place_occasion

    start = owners.get("start")
    if not isinstance(start, Mapping):
        return {}
    if start.get("place_capture_gap") is True:
        return place_capture_gap()
    occasion = start.get("occasion")
    if not occasion or not valid_occasion(occasion):
        return {}

    return {**place_occasion(dict(occasion), metadata, notes), "source": CARRIED_OPENING, "kind": "drafted_occasion",
            "host_frame": START_FRAME}
