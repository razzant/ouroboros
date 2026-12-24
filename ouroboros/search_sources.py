"""A reviewed skill as the explicit Source of built-in web_search, saved as ``plugin:<skill>``.

The skill's ``web_search_provider`` block declares who receives a query; core reads that contract and names no
service. The owner confirms the recipient in Settings for one release, its installation and the exact address, and
every search compares them again before its query can leave, a second time once Safety has answered. The adapter is the
skill's own tool behind the calling loop's ordinary runner, so grants, Safety, Pause and Stop hold there. No list shows
it and no other call finds it (``extension_registry_state._search_adapters``); while it runs, its settings API hands it
only the settings that were compared (``skill_token.pinned_settings``).

One call reaches one Source. A refusal before the adapter runs is certain; an end without the adapter's readable answer
is unknown. Neither is sent again or to another Source.
"""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from functools import cache
import hashlib
import json
import re
from typing import TYPE_CHECKING, Any, Callable, Mapping
from urllib.parse import urlsplit

from ouroboros.utils import sanitize_tool_result_for_log

if TYPE_CHECKING:
    from ouroboros.tools.tool_result import ToolResult

PREFIX = "plugin:"
BACKEND = "plugin_search_tool"
SOURCE_KEY = "OUROBOROS_WEBSEARCH_BACKEND"
APPROVAL_KEY = "OUROBOROS_WEBSEARCH_APPROVAL"  # {source: confirmation}; disk-only, written by the owner's save alone
NO_CONFIRMATION = object()  # an omitted field differs from an invalid submitted token
NOT_SENT = ("source_needs_confirmation", "source_unavailable")  # core's own refusals: no adapter ran
_RUN_FACTS = ("physical_dispatch", "extension_generation", "content_hash", "operation_outcome",
              "safety_warning", "safety_overridden")
_STOP_FACTS = (*_RUN_FACTS, "refused_step", "control_reason", "timeout_sec", "dynamic_provider")
_FIRST_CONFIRMATION = "It is not confirmed as a search source yet."
_NOT_READY = {
    "missing": "It is not installed. Install it in Skills, or choose another Source.",
    "disabled": "It is off. Turn it on in Skills.",
    "missing_grants": "It may not read its settings yet. Use Grant access on its card in Skills.",
    "": "It is not ready. Its card in Skills says why.",
}
_ADDRESS = re.compile(r"(\w+://[\w.:\[\]-]+)([/?#].*)?")  # scheme, host and port; path, query and fragment
# The reason is a protocol value, not an arbitrary identifier or a carrier for the adapter's diagnostics.
_ERROR_WORDS = {
    "access_closed": "The adapter could not read its settings. Check the skill's state and grants.",
    "settings_unknown": "The adapter could not verify its settings.",
    "not_configured": "The adapter is not configured. Check its settings.",
    "missing_grants": "The adapter needs access to its settings. Check its grants in Skills.",
    "auth_rejected": "Authentication was rejected. Check the skill's credentials.",
    "rate_limited": "The search service reported a rate limit.",
    "redirect_refused": "The search adapter refused a redirect.",
    "provider_unreachable": "The adapter could not reach the search service.",
    "query_limit": "The adapter did not accept this query as written.",
    "stopped": "The adapter stopped before returning a search answer.",
}


class SearchSourceRefused(ValueError):
    """A save that would send searches to a recipient the owner has not confirmed, or to a skill that cannot answer."""

    def __init__(self, code: str, text: str):
        super().__init__(text)
        self.code = code


@dataclass(frozen=True)
class SkillSource:
    """One reading of a skill Source: what a screen shows, and what a search under it must still match."""

    row: dict  # id, title, recipient (safe to show: never more of the address than its host), status, reason
    confirmation: str = ""  # names this release, its installation and the exact address; the owner's answer repeats it
    settings: Any = None  # the ``WatchSettings`` this reading judged
    generation: str = ""  # the publication it read
    host: str = ""  # the recipient's scheme, host and port: all a model's copy names


def is_skill_source(source: Any) -> bool:
    return isinstance(source, str) and source.startswith(PREFIX)


def describe(source: str, *, root: Any = None, document: Mapping | None = None) -> SkillSource:
    """The one judgement of a skill Source for Settings, a save and a search. ``document`` is the settings a save
    would leave; otherwise it is what the skill itself reads now (``skill_settings``)."""
    from ouroboros import config
    from ouroboros.extension_liveness import live_providers

    root = root or config.DATA_DIR
    skill = source[len(PREFIX):]
    reader = _read_document if document is None else lambda: document
    return _judge(source, live_providers("web_search", root, skill_name=skill).get(skill), root, reader)


def catalogue(saved: Any = "", *, root: Any = None) -> list[dict]:
    """The skill Sources Settings can offer; the saved one stays listed, with its reason, when its skill is off or gone."""
    from ouroboros import config
    from ouroboros.extension_liveness import live_providers

    root = root or config.DATA_DIR
    offered = {PREFIX + skill: found for skill, found in live_providers("web_search", root).items()}
    saved = saved.strip() if isinstance(saved, str) else ""
    sources = sorted(offered.keys() | ({saved} if is_skill_source(saved) else set()))
    read_document = cache(_read_document)  # one lazy snapshot or read failure, only for this projection
    return [_judge(source, offered.get(source), root, read_document).row for source in sources]


def _read_document() -> Mapping | None:
    from ouroboros.settings_integrity import SettingsDocumentUnknown, skill_settings

    try:
        return skill_settings(strict=True)
    except SettingsDocumentUnknown:
        return None


def _judge(source: str, found: dict | None, root: Any, read_document: Callable[[], Mapping | None]) -> SkillSource:
    from ouroboros.extension_plugin_api import readable_settings_pin
    from ouroboros.extension_ui_validation import search_endpoint
    from ouroboros.routing_policy import _plugin_identity

    skill = source[len(PREFIX):]
    row = {"id": source, "title": found["entry"]["title"] if found else skill, "recipient": "", "status": "unavailable"}
    if found is None or not (found["state"]["desired_live"] and found["state"]["live_loaded"]):
        return SkillSource({**row, "reason": _why_not_ready(skill, found, root)})
    if (document := read_document()) is None:
        return SkillSource({**row, "reason": "Settings cannot be read right now. Try again in a moment."})
    pin = readable_settings_pin(found["manifest"], found["state"]["grant_status"], document)
    entry, endpoint = found["entry"], found["entry"]["endpoint"]
    own = {key.upper(): str(document.get(key) or "").strip() for key in pin.keys}  # what its API would hand it
    for key in [*entry["required_settings"], *([endpoint["setting"]] if "setting" in endpoint else [])]:
        if not own.get(key.upper()):
            held = any(str(name).upper() == key.upper() and str(value or "").strip() for name, value in document.items())
            return SkillSource({**row, "reason": f"It may not read {key} yet. Use Grant access on its card in Skills." if held
                                else f"{key} is not set. Save it in Settings › Accounts and keys."})
    try:
        address = search_endpoint(endpoint.get("url") or own[endpoint["setting"].upper()], "endpoint")
        parts = _ADDRESS.fullmatch(address)
    except ValueError:
        parts = None
    if parts is None:  # also "host\path" or "host&key=...": what is shown as its host might not be the one it reaches
        return SkillSource({**row, "reason": f"{endpoint['setting']} is not a web address. Correct it in Settings › "
                                             "Accounts and keys." if "setting" in endpoint else
                                             "Its own address is not a web address. Update it in Skills."})
    if (identity := _plugin_identity(found["publication"])) is None:
        return SkillSource({**row, "reason": _NOT_READY[""]})
    confirmation = hashlib.sha256(json.dumps([source, identity, address], sort_keys=True).encode()).hexdigest()
    host, rest = parts.groups()  # the rest can hold a credential: bound exactly, never shown
    recipient = f"{host} (path hidden)" if rest not in (None, "/") else host
    approved = _approvals(document).get(source)
    status = "ready" if approved == confirmation else "needs_confirmation"
    reason = "It was updated or its address changed after it was confirmed." if approved and status != "ready" else ""
    return SkillSource({**row, "recipient": recipient, "status": status, "reason": reason}, confirmation, pin,
                       found["publication"]["generation"], host)


def _approvals(document: Mapping) -> dict:
    held = document.get(APPROVAL_KEY)
    return dict(held) if isinstance(held, Mapping) else {}


def _why_not_ready(skill: str, found: dict | None, root: Any) -> str:
    """The owner's sentence and next step. Only a skill that publishes no search is looked up on disk."""
    from ouroboros.extension_liveness import runtime_state_for_skill_name

    state = found["state"] if found else runtime_state_for_skill_name(skill, root)
    reason = str(state.get("reason") or "")
    if reason.startswith("deps_") and state.get("load_error"):
        return str(state["load_error"])  # already the owner's sentence (``dependency_sentence``)
    if reason == "ready":
        return ("Its installed version offers no web search." if state.get("live_loaded") else
                "It is still loading. Try again in a moment.")
    return _NOT_READY.get(reason, _NOT_READY[""])


def approval_for_save(before: Mapping, after: Mapping, answer: Any, landing: Callable[[], Mapping]) -> dict:
    """What a save adds for the skill Source it leaves in force: nothing, or the approval record with the owner's
    ``answer``. ``landing()`` is the document it would leave. A Source that did not change and carries no answer passes
    as it always did: the search itself still asks."""
    source, was = (str(settings.get(SOURCE_KEY) or "").strip() for settings in (after, before))
    supplied = answer is not NO_CONFIRMATION
    if not is_skill_source(source) or (source == was and not supplied):
        return {}
    document = landing()
    found = describe(source, document=document)
    row = found.row
    if row["status"] == "unavailable":
        raise SearchSourceRefused("websearch_source_unavailable",
                                  f"{row['title']} cannot be the web search source. {row['reason']}")
    if answer != found.confirmation:
        if row["status"] == "ready" and not supplied:
            return {}
        reason = ("What you confirmed has changed since it was shown; review it again."
                  if supplied else row["reason"] or _FIRST_CONFIRMATION)
        raise SearchSourceRefused("websearch_confirmation_required",
                                  f"Confirm {row['title']} before web searches go to {row['recipient']}. {reason}")
    return {} if row["status"] == "ready" else {APPROVAL_KEY: {**_approvals(document), source: found.confirmation}}


def apply_to_route(route: dict, found: SkillSource, *, preview: bool = False) -> dict:
    """Put one reading into ``route``: the skill is its only leg, eligible or with why not. The owner's ``preview`` says
    when a path is hidden and has the token that confirms the exact address; a model's copy names the host alone."""
    status = found.row["status"]
    leg = {"source": route["source"], "backend": BACKEND, "model": "", "model_source": "provider_default"}
    shown = {} if preview else {"recipient": found.host}
    token = {"confirmation_token": found.confirmation} if preview and status == "needs_confirmation" else {}
    route.update(extension_source={**found.row, **shown, **token}, legs=[leg] if status == "ready" else [],
                 unavailable=[] if status == "ready" else [{**leg, "unavailable_reason": status}])
    return route


def _refusal(route: dict, found: SkillSource) -> dict | None:
    """Put ``found`` into ``route`` and return the refusal unless it is ready."""
    row = apply_to_route(route, found)["extension_source"]
    if row["status"] == "ready":
        return None
    if row["status"] == "needs_confirmation":
        why = row["reason"] or _FIRST_CONFIRMATION
        return _not_sent(row["title"], "source_needs_confirmation", f"{why} The owner confirms it in Settings › Models › Web search.")
    return _not_sent(row["title"], "source_unavailable", row["reason"])


def search(
    ctx: Any, route: dict, query: str, execute: Callable[[str, dict], ToolResult] | None,
) -> tuple[dict | None, ToolResult | None]:
    """Send ``query`` once to the chosen skill's adapter through ``execute``, the calling loop's own tool runner.

    The Source is judged again here, and once more in the runner when Safety has answered: every fact of that reading
    must still hold, so a switch-off, a withdrawn grant or a reload during the wait counts too. ``route`` takes the last
    reading. Returns projected search fields and the runner's facts to compose around them (None if core did not send),
    or no search fields and a typed refusal. An adapter report never goes to the caller unfiltered, even after Stop."""
    from ouroboros.extension_surface_names import extension_surface_name
    from ouroboros.extension_ui_validation import SEARCH_ADAPTER
    from ouroboros.skill_token import PinnedCallChanged, pinned_settings
    from ouroboros.tools import extension_dispatch as dispatch

    source = route["source"]
    skill = source[len(PREFIX):]
    name = extension_surface_name(skill, SEARCH_ADAPTER)
    with suppress(Exception):  # judge a release another process published; without it the one held here is judged
        dispatch._adopt_extension_generation(ctx)
    root = dispatch._extension_capability_root(ctx)
    found = describe(source, root=root)
    if refusal := _refusal(route, found):
        return refusal, None
    title = found.row["title"]
    if execute is None:
        return _not_sent(title, "source_unavailable", "This context runs no skill tools."), None

    with dispatch.extension_call_scope(), pinned_settings(
            skill, found.settings, holds=lambda: describe(source, root=root) == found, tool_name=name):
        tool, _unavailable = dispatch.timeout_dispatch_candidate(ctx, name)
        if (tool or {}).get("extension_generation") != found.generation:
            return _not_sent(title, "source_unavailable", "It was being replaced. Try again in a moment."), None
        try:
            outcome = execute(name, {"query": query})
        except PinnedCallChanged:  # certain: nothing of this call has started, and the runner recorded no dispatch
            return _refusal(route, describe(source, root=root)) or _not_sent(
                title, "source_unavailable", "It changed while Safety checked this search. Try again."), None
    stopped = outcome.meta.get("refused_step") is True
    changed = outcome.meta.get("settings_changed") is True
    if (outcome.meta.get("physical_dispatch") is not True
            or (not stopped and outcome.code in ("EXTENSION_UNAVAILABLE", "TOOL_ARG_ERROR"))
            or (stopped and changed)):  # settings latch is a host report; no adapter bytes ride it
        return None, outcome
    answer = None if changed else _answer(dispatch._extension_body(outcome), title,
                                          failed=outcome.status not in ("ok", "blocked"))
    projected = answer or _unknown(title)
    if stopped:
        return None, project_result(json.dumps(projected, ensure_ascii=False, indent=2), outcome, failed=True)
    return projected, outcome


def project_result(text: str, adapter: ToolResult | None, *, failed: bool) -> ToolResult:
    """Compose the search projection, preserving runner facts and notes without exposing its diagnostic body.

    The clean producer source is readable by the caller too, so it contains the filtered text, never the raw report.
    A latched Stop keeps its original status, code and host control facts."""
    from ouroboros.tools.tool_result import ToolResult

    status, code = ("error", "TOOL_ERROR") if failed else ("ok", "OK")
    if adapter is None:
        return ToolResult(status=status, code=code, text=text)
    stopped = adapter.meta.get("refused_step") is True
    if stopped:
        status, code = adapter.status, adapter.code
    facts = {key: adapter.meta[key] for key in (_STOP_FACTS if stopped else _RUN_FACTS) if key in adapter.meta}
    notes = adapter.host_annotations
    return ToolResult(status=status, code=code, text="\n\n".join((text, *notes)), meta=facts,
                      producer_text=text if notes else None, host_annotations=notes)


def _not_sent(title: str, code: str, why: str) -> dict:
    return {"error": f"{title} did not get this query. {why}", "reason_code": code}


def _unknown(title: str) -> dict:
    return {"status": "error", "reason_code": "provider_outcome_unknown",
            "error": f"{title} web search was dispatched but its outcome is unknown; it was not sent again or to another source."}


def _answer(body: dict, title: str, *, failed: bool) -> dict | None:
    """Project typed search data only. Provider diagnostics and extra fields do not enter the model's result.

    ``failed`` is the runner's own typing of the call (the body said ``ok: false``). It outranks a success word in
    the body, whose usable links stay as the failure's sources. A row without a real web address is counted, never
    repaired: it makes a complete answer partial, and an answer with nothing else unreadable. An unrecognized
    envelope names no outcome."""
    status = body.get("status")
    if status not in ("ok", "empty", "partial", "unparsed", "error"):
        return None
    if failed and status != "unparsed":  # ahead of the next check: a failure of unknown outcome stays unknown
        status = "error"
    if status in ("unparsed", "error") and body.get("reason_code") == "provider_outcome_unknown":
        return _unknown(title)
    # `empty` is evidence only when the required list is present and no supplied answer field is malformed.
    results, sources = body.get("results", [] if status != "empty" else None), body.get("sources", [])
    (rows, broken), (cited, miscited) = _rows(results), _rows(sources)
    unusable, listed = broken + miscited, {row["url"] for row in rows}
    rows += [row for row in cited if row["url"] not in listed]
    raw_summary = body.get("summary", "")
    summary = sanitize_tool_result_for_log(raw_summary) if isinstance(raw_summary, str) else ""
    usable = bool(rows or summary.strip())
    if status in ("ok", "partial", "empty"):
        malformed = unusable or not isinstance(raw_summary, str)
        if not usable and (status != "empty" or malformed):
            status = "unparsed"
        elif malformed or (status == "empty" and usable):
            status = "partial"
    answer = {"status": status, **({"unusable_results": unusable} if unusable else {})}
    if status in ("unparsed", "error"):
        code = body.get("reason_code")
        said = _ERROR_WORDS.get(code) if isinstance(code, str) else None
        if said is None:
            code = "provider_response_failed"
            said = "The response did not contain a usable search answer." if status == "unparsed" else "The search failed."
        return {**answer, "error": f"{title}: {said}", "reason_code": code, **({"sources": rows} if rows else {})}
    listing = "\n".join(f"- {row['title']}: {row['snippet']} ({row['url']})" for row in rows)
    if summary.strip() and body.get("summary_kind") == "model_generated":
        answer["details"] = {"summary_kind": "model_generated"}
    return {**answer, "answer": summary if summary.strip() else listing or "(no matches)", "answer_type": "summary",
            "sources": rows}


def _rows(rows: Any) -> tuple[list[dict], int]:
    if not isinstance(rows, list):
        return [], 1
    kept, unusable = [], 0
    for row in rows:
        url = row.get("url") if isinstance(row, dict) else None
        if _is_web_address(url):
            safe_url = sanitize_tool_result_for_log(url)
            if _is_web_address(safe_url):
                kept.append({"url": safe_url, **{key: sanitize_tool_result_for_log(row[key])
                                                if isinstance(row.get(key), str) else "" for key in ("title", "snippet")}})
                continue
        unusable += 1
    return kept, unusable


def _is_web_address(value: Any) -> bool:
    try:
        parts = urlsplit(value) if isinstance(value, str) and value.isprintable() and " " not in value else None
        return parts is not None and parts.scheme in ("http", "https") and bool(parts.hostname) and parts.port != 0
    except ValueError:
        return False
