"""One reader of the dated records that say a capability does not work now (C10 item 56, first delivery).

The records' owners keep the facts and their starts: the MCP catalog (a failing listing's
``listing_failing_since`` and its latest error) and its call record (``latest_call``), the MCP manager (a
skill-bound server its skill cannot run, a Settings row that does not parse), MCP sign-in (``mcp_oauth.status``:
a requirement, a scope a refused call needs) and the extension health record (server and worker observations,
permissions the skill itself reported unavailable). This module only reads them.

A work is told twice, never by rebuilding a row it was already sent: at its start one typed notice
(``START_KIND``) carries one line per broken server or skill beside the registry's omissions, written once
even when the work's tools are selected again; then at each round (a work's round tail; a live call's tool
round, whose rows reach its connection with the results) the current facts are compared with what that
work was last told, and only a change appends one typed host row (``CHANGE_KIND``). What a work was told
travels with its continuation (an owner wait, a budget pause, a checkpoint), and Main keeps its own across
turns, so a resumed work and Main's next turn hear what broke or recovered meanwhile. A row the loop appends
before a send (``held``) reaches Main's copy only once a send may carry it (``carried_once_dispatched``: the
ledger dispatched a request carrying the row and neither released it nor abandoned its wait; its commitment, not
the provider's reading): a turn whose every request stayed unsent leaves the next turn to hear it. A source that cannot
be read is unknown: its lines are carried over, never reported repaired; a line closes only with an
observation (an answer, a listing, a live extension, a skill switched off or uninstalled, a server
removed). Times are the facts' own, in UTC; order is by key. What to tell the owner, and when, stays the
mind's judgment: no threshold, timer or required reaction lives here.
"""

from __future__ import annotations

import contextlib
import logging
import pathlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Tuple

log = logging.getLogger(__name__)

CHANGE_KIND = "capability_change"
START_KIND = "capability_notice"
CHANGE_HEADER = "[CAPABILITY CHANGES]"
_TOLD = "_capability_breakage_told"  # on the work's ToolContext: the broken facts it was last told, and its reach
MAIN_TOLD = "capability_breakage_main.json"  # under state/: what Main was last told, for its next turn
_UNSENT = "unsent"  # in Main's told record: its latest facts sit in a row no send has carried yet (``held``)
_PAGE = "Extensions → MCP servers"
# The health record's own codes for an extension that is not meant to run (extension_liveness), with the words that
# close a line it was broken on: off, not an extension, or no such skill (extension_loader.reconcile_extension).
_NOT_MEANT_TO_RUN = {"disabled": "switched off", "not_extension": "no longer an extension", "missing": "uninstalled"}
_WORDS = 160  # a quoted error's cut: one line of the source's words, never its whole text

Facts = Dict[str, str]
# skill name -> (its state files' stat signature, "on" | "off" | "uninstalled"): a skill lookup parses and hashes
# the payload, so a round pays it only after one of those files changed (bounded by candidate skills).
_SWITCH: Dict[str, Tuple[tuple, str]] = {}


@dataclass
class Observed:
    """One reading: each broken capability's line, the closing or positive fact of the others, and what could
    not be read now (a key, or a whole surface: ``"mcp"``, ``"skills"``)."""

    broken: Facts = field(default_factory=dict)
    working: Facts = field(default_factory=dict)
    unknown: set = field(default_factory=set)
    cards: Facts = field(default_factory=dict)  # an enabled MCP server's key -> its card (``_card``)


def _utc(value: Any) -> str:
    """A fact's time in UTC ISO form; an unreadable one is shown as recorded."""
    try:
        moment = (datetime.fromtimestamp(float(value), timezone.utc) if isinstance(value, (int, float))
                  else datetime.fromisoformat(str(value)))
        return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return str(value)


def _since(value: Any) -> str:
    return f"since {_utc(value)}" if value else "since: unknown"


def _words(value: Any) -> str:
    """The first line of a source's words, whitespace folded and cut (quoted as data, never instructions)."""
    text = " ".join(str(value or "").split())
    return text if len(text) <= _WORDS else text[:_WORDS - 1] + "…"


def _root(tool_ctx: Any) -> pathlib.Path:
    """The data root whose skill state the work's extensions use (as the extension dispatcher resolves it)."""
    meta = getattr(tool_ctx, "task_metadata", {})
    budget_root = meta.get("budget_drive_root") if isinstance(meta, dict) else ""
    return pathlib.Path(budget_root or getattr(tool_ctx, "budget_drive_root", "")
                        or getattr(tool_ctx, "drive_root", "") or ".")


def _card(server_id: Any, sign_in: bool, *, listable: bool = False) -> str:
    """Where the owner acts on one server: its card as a ``send_links`` place (``link_actions``), and whether a sign-in
    is open there; without one, the card is its settings. ``listable``: the server's answer is missing and nothing else
    is, so the line also names the card's Refresh as a command of the mind's own."""
    where = "sign-in open there" if sign_in else "settings; no sign-in open"
    way = (f"; to ask it for its tools again: python -m ouroboros.cli mcp refresh --server-id {server_id} "
           "(run_command, cwd system_repo)") if listable else ""
    return f"its card: send_links place mcp-server/{server_id} ({where}){way}"


def _server_line(cfg: Any, catalog: dict, mcp_oauth: Any, facts: Dict[str, Any]) -> Tuple[List[str], str, str]:
    """``(problems, positive, card)`` for one enabled server: listing, publication, binding, access and call result
    apart. ``facts`` is the manager's observation (``server_records()["facts"]``); sign-out alone is a
    state, not a break or evidence of who signed out or when."""
    attempt, call = catalog.get("latest_attempt") or {}, facts.get("latest_call") or {}
    sign_in = (mcp_oauth.status(cfg) or {}) if mcp_oauth.applies(cfg) else {}
    required = sign_in.get("state") == mcp_oauth.SIGN_IN_REQUIRED
    signed_out = required and sign_in.get("reason") == "signed_out"
    problems = []
    if getattr(cfg, "skill_error", ""):
        problems.append(f"its skill cannot run it now: {_words(cfg.skill_error)}")
    if attempt.get("ok") is False:
        problems.append(f"listing failing {_since(catalog.get('listing_failing_since'))} "
                        f"(latest error, the server's words: {_words(attempt.get('error'))})")
    if facts.get("publication_error"):
        problems.append(f"its listed tools could not be published ({_words(facts['publication_error'])})")
    if required and not signed_out:
        problems.append(f"sign-in required {_since(sign_in.get('since'))} ({sign_in.get('reason')})")
    elif sign_in.get("reason") == "insufficient_scope":
        problems.append(f"its sign-in lacks a scope a refused call needs ({sign_in.get('required_scope')}) "
                        f"{_since(sign_in.get('required_scope_since'))}")
    if call.get("ok") is False:
        problems.append(f"calls not answered {_since(call.get('since'))} "
                        f"({call.get('code')}; changed at {_utc(call.get('at'))} on {call.get('method')})")
    elif call.get("ok") is True and problems:  # a failing listing or scope does not hide that calls are answered
        problems.append(f"calls answered (changed at {_utc(call.get('at'))} on {call.get('method')})")
    if problems and signed_out:
        problems.append("signed out")
    positive = "; ".join(filter(None, (
        f"a call answered at {_utc(call.get('at'))}" if call.get("ok") is True else "",
        f"listed at {_utc(attempt.get('at'))}" if attempt.get("ok") is True else "",
        ("signed out" if signed_out else f"signed in {_since(sign_in.get('since'))}") if sign_in else "",
    ))) or "no current failure recorded"
    refused = required or sign_in.get("reason") == "insufficient_scope" or getattr(cfg, "skill_error", "")
    unanswered = attempt.get("ok") is not True or call.get("ok") is False
    return problems, positive, _card(cfg.id, bool(sign_in) and facts.get("sign_in_supported", False),
                                     listable=unanswered and not refused)


def _mcp_facts(*, refresh: bool = True) -> Observed:
    """The configured MCP servers and MCP's own configuration, by key."""
    from ouroboros import mcp_client, mcp_oauth

    if refresh:
        mcp_client.ensure_configured_from_settings()
        records = mcp_client.get_manager().server_records()
    elif (records := mcp_client.adopted_server_records()) is None:
        return Observed(unknown={"mcp"})
    seen = Observed()
    servers = sorted(records["servers"], key=lambda record: record[0].id)
    invalid = [row for row in records["invalid"] if row.get("id")]  # a Settings row that does not parse
    if not records["enabled"]:
        if servers or invalid:
            seen.broken["mcp-config:off"] = (f"MCP is off in {_PAGE}; its {len(servers) + len(invalid)} configured "
                                             "servers are not offered")
        seen.working.update({f"mcp:{cfg.id}": f"MCP is off in {_PAGE}" for cfg, _catalog in servers})
        seen.working.update({f"mcp:{row['id']}": f"MCP is off in {_PAGE}" if row.get("enabled") else
                             f"disabled in {_PAGE}" for row in invalid})
        return seen
    seen.working["mcp-config:off"] = f"MCP is on in {_PAGE}"
    disabled = [cfg.id for cfg, _catalog in servers if not cfg.enabled]
    if disabled:
        seen.broken["mcp-config:disabled"] = f"disabled in {_PAGE}: " + ", ".join(disabled)
    else:
        seen.working["mcp-config:disabled"] = f"no configured server is disabled in {_PAGE}"
    facts = records.get("facts") if isinstance(records.get("facts"), dict) else {}  # the manager's, when it keeps one
    for cfg, catalog in servers:
        key = f"mcp:{cfg.id}"
        if not cfg.enabled:
            seen.working[key] = f"disabled in {_PAGE}"
            continue
        problems, positive, seen.cards[key] = _server_line(cfg, catalog or {}, mcp_oauth, facts.get(cfg.id, {}))
        if problems:
            seen.broken[key] = "; ".join([*problems, seen.cards[key]])
        else:
            seen.working[key] = positive
    for row in records["invalid"]:  # a Settings row that does not parse: the manager's typed code and words
        if row.get("id") and not row.get("enabled"):
            seen.working[f"mcp:{row['id']}"] = f"disabled in {_PAGE}"
        elif row.get("id"):
            card = seen.cards[f"mcp:{row['id']}"] = _card(row["id"], False)
            seen.broken[f"mcp:{row['id']}"] = (f"its settings are invalid ({row.get('code') or 'MCP_CONFIG_ERROR'}): "
                                               f"{_words(row.get('last_error'))}; {card}")
    return seen


def _skill_text(record: Dict[str, Any]) -> str:
    """The broken part of one health record, or empty: not live on the server or in workers, permissions."""
    from ouroboros import extension_health as health

    observed = record.get("last_observed") if isinstance(record.get("last_observed"), dict) else {}
    status, reason = record.get("status"), str(observed.get("reason") or "")
    if status == health.INACTIVE and reason in _NOT_MEANT_TO_RUN:
        return ""
    problems = []
    if status == health.BROKEN:
        failures = record.get("companion_failures") if isinstance(record.get("companion_failures"), dict) else {}
        starts = sorted(_utc(moment) for moment in [observed.get("broken_since"), *(
            fact.get("ts") for fact in failures.values() if isinstance(fact, dict))] if moment)
        known_good = (record.get("last_known_good") or {}).get("ts") if isinstance(record.get("last_known_good"), dict) else ""
        said = str(observed.get("load_error") or "")
        said = f": {_words(said)}" if said.startswith("Port ") else ""  # who holds it: the card sends the person to chat
        problems.append(f"not live on the server ({reason or 'unknown'}{said}) {_since(starts[0] if starts else '')}"
                        + (f"; last live {_utc(known_good)}" if known_good else ""))
    elif status == health.INACTIVE:  # an observation's own time moves on every server reconcile: not a start
        problems.append(f"enabled but not live on the server ({reason or 'unknown'}) since: unknown")
    worker = (record.get("observations") or {}).get("worker") if isinstance(record.get("observations"), dict) else None
    worker_reason = str((worker or {}).get("reason") or "") if isinstance(worker, dict) else ""
    if isinstance(worker, dict) and (worker.get("status") == health.BROKEN or (
            worker.get("status") == health.INACTIVE and worker_reason not in _NOT_MEANT_TO_RUN)):
        # A worker observation is written only when it changes: its time is when workers first saw it so.
        problems.append(f"not live in workers ({worker_reason or 'unknown'}) since {_utc(worker.get('ts'))}")
    for permission, fact in sorted(health.open_permission_refusals(record).items()):
        details = "; ".join(filter(None, (fact.get("code"), f"repair: {fact['repair']}" if fact.get("repair") else "",
                                          f"where (the skill's words): {fact['where']}" if fact.get("where") else "")))
        problems.append(f"permission {permission} unavailable {_since(fact.get('since'))} ({details})")
    return "; ".join(problems)


def _skill_facts(root: pathlib.Path) -> Observed:
    """Skills whose health record says something does not work, and how the others stand, by key."""
    from ouroboros import extension_health as health

    seen = Observed()
    try:
        names = sorted(path.name for path in (root / "state" / "skills").iterdir() if path.is_dir())
    except FileNotFoundError:
        return seen
    for name in names:
        key, record = f"skill:{name}", health.read_extension_health(root, name)
        if not record:
            continue
        text = _skill_text(record)  # a worker's break or a refused permission shows before the server's first word
        if not text and record.get("status") == health.UNKNOWN:  # unreadable, or nothing observed yet: not a repair
            seen.unknown.add(key)
            continue
        observed = record.get("last_observed") if isinstance(record.get("last_observed"), dict) else {}
        reason = str(observed.get("reason") or "")
        if text:
            state = _switch_state(root, name)  # a record can outlive its skill, and the owner's Off ends a break
            if state == "on":
                seen.broken[key] = text
            else:
                seen.working[key] = "switched off" if state == "off" else "uninstalled"
        elif record.get("status") == health.LIVE:
            seen.working[key] = f"live as observed {_utc(observed.get('ts'))}"
        elif reason in _NOT_MEANT_TO_RUN:
            seen.working[key] = _NOT_MEANT_TO_RUN[reason]
    return seen


def _switch_state(root: pathlib.Path, name: str) -> str:
    """``"on"``, ``"off"`` or ``"uninstalled"``, looked up again only when the skill's state files changed."""
    def stamp(leaf: str) -> Any:
        try:
            info = (root / "state" / "skills" / name / leaf).stat()
            return info.st_mtime_ns, info.st_size
        except OSError:
            return None

    signature = (str(root), *(stamp(leaf) for leaf in ("health.json", "enabled.json", "uninstalled.json")))
    held = _SWITCH.get(name)
    if held is not None and held[0] == signature:
        return held[1]
    try:
        from ouroboros.skill_loader import find_skill

        skill = find_skill(root, name)
        state = "uninstalled" if skill is None else "on" if skill.enabled else "off"
    except Exception:  # an unreadable skill keeps its record's own word, as the regression alarm does
        state = "on"
    _SWITCH[name] = (signature, state)
    return state


def _connection_facts(root: pathlib.Path) -> Observed:
    """Active API connection refusal episodes from ``state/route_health.json`` (O(1) stat-gated)."""
    from ouroboros.route_health import active_refusal_episodes, connection_display_for_id

    seen = Observed()
    for cid, ep in sorted(active_refusal_episodes(root).items()):
        provider = str(ep.get("provider") or "")
        conn = str(ep.get("connection") or "")
        label = connection_display_for_id(provider, conn) or cid
        status = ep.get("status_code")
        code = str(ep.get("code") or "")
        words = _words(ep.get("words"))
        tag = f"HTTP {status}" if isinstance(status, int) else (code or "refusal")
        detail = f"{tag}: {words}" if words else tag
        seen.broken[f"conn:{cid}"] = f"{label} refusing requests {_since(ep.get('failing_since'))} ({detail})"
    return seen


def read_facts(root: pathlib.Path, *, mcp: bool = True, skills: bool = True, connections: bool = True,
               refresh_mcp: bool = True) -> Observed:
    """One reading of every reached surface; a surface this work cannot reach (``network=false``) or whose reader
    fails is unknown as a whole: what it was told stays told, never repaired or removed."""
    seen = Observed()
    for wanted, surface, reader in (
        (mcp, "mcp", lambda: _mcp_facts(refresh=refresh_mcp)),
        (skills, "skills", lambda: _skill_facts(root)),
        (connections, "connections", lambda: _connection_facts(root)),
    ):
        if not wanted:
            seen.unknown.add(surface)
            continue
        try:
            part = reader()
        except Exception:
            log.debug("capability breakage facts unavailable (%s)", surface, exc_info=True)
            seen.unknown.add(surface)
            continue
        seen.broken.update(part.broken)
        seen.working.update(part.working)
        seen.unknown |= part.unknown
        seen.cards.update(part.cards)
    return seen


def _blocked_surfaces(omissions: List[Dict[str, Any]]) -> set:
    return {row.get("surface") for row in omissions if isinstance(row, dict) and row.get("reason") == "resource_blocked"}


def _is_main(tool_ctx: Any) -> bool:
    """Main's own turn, whose told facts outlive it: a direct depth-0 turn of the web chat or of the owner's primary
    chat (where wakes run too); a project room's work and a child are not. Both chats share one map."""
    if getattr(tool_ctx, "is_direct_chat", False) is not True or getattr(tool_ctx, "task_depth", 0):
        return False
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from supervisor.schedule_notes import owner_chat_id

    chat = getattr(tool_ctx, "current_chat_id", None)
    return chat == WEB_UI_CHAT_ID or chat == owner_chat_id(_root(tool_ctx))


def _main_path(tool_ctx: Any) -> pathlib.Path:
    return _root(tool_ctx) / "state" / MAIN_TOLD


def _keep_main(tool_ctx: Any, told: dict) -> None:
    """Remember what Main was told, for its next turn (one small file, replaced on every change)."""
    from ouroboros.utils import atomic_write_json

    told.pop(_UNSENT, None)  # what it holds now is written: an earlier unsent row's facts are part of it
    try:
        atomic_write_json(_main_path(tool_ctx), {"_schema_version": 1, "facts": told["facts"]})
    except Exception:  # noqa: BLE001 - a lost copy leaves the next turn its start notice
        log.debug("Main's capability facts could not be kept", exc_info=True)


def _start_observation(tool_ctx, omissions, *, preview=False):
    blocked = _blocked_surfaces(omissions)
    reach = {"mcp": "mcp" not in blocked, "skills": "extensions" not in blocked}
    try:
        return read_facts(_root(tool_ctx), refresh_mcp=not preview, **reach), reach
    except Exception:  # an unreadable work context keeps the registry's notice as it was
        log.debug("capability breakage notice unavailable", exc_info=True)
        return None, reach


def _main_start_facts(tool_ctx, broken: Facts) -> Facts:
    from ouroboros.utils import read_json_dict

    earlier = (read_json_dict(_main_path(tool_ctx)) or {}).get("facts")
    return {**{k: str(v) for k, v in earlier.items()}, **broken} if isinstance(earlier, dict) else dict(broken)


def start_notice_rows(tool_ctx: Any, omissions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge omissions and breaks, one line per server. Main's turn inherits what the preceding turn was told."""
    seen, reach = _start_observation(tool_ctx, omissions)
    if seen is None:
        return [dict(row) for row in omissions]
    if tool_ctx is not None:
        try:
            told = {"facts": dict(seen.broken), **reach}
            if _is_main(tool_ctx):
                told["facts"] = _main_start_facts(tool_ctx, seen.broken)
                told["main"] = True
                _keep_main(tool_ctx, told)
            setattr(tool_ctx, _TOLD, told)
        except Exception:
            pass
    return _merged_rows(omissions, seen.broken, seen.cards)


def _merged_rows(omissions: List[Dict[str, Any]], broken: Facts, cards: Facts | None = None) -> List[Dict[str, Any]]:
    """The registry's rows with each server's broken line folded into its own row; a server's listing row that is
    not broken (partial, incomplete, unpublished) carries its card, as a broken line does."""
    rows = [dict(row) for row in omissions]
    pending, cards = dict(broken), cards or {}
    for row in rows:
        if row.get("surface") != "mcp" or not isinstance(row.get("servers"), list):
            continue
        if row.get("reason") == "catalog_provenance" and len(row["servers"]) == 1:
            server = row["servers"][0]
            key = f"mcp:{server.get('id')}" if isinstance(server, dict) else ""
            text = pending.pop(key, None)
            if text or key in cards:
                row["error"] = f"{row.get('error') or ''}; " + (f"broken: {text}" if text else cards[key])
        elif row.get("reason") == "server_no_tools":
            row["servers"] = [dict(server) for server in row["servers"] if isinstance(server, dict)]
            for server in row["servers"]:
                key = f"mcp:{server.get('id')}"
                text = pending.pop(key, None)
                if text or key in cards:
                    server["last_error"] = (f"{server.get('last_error') or 'no tools listed'}; "
                                            + (f"broken: {text}" if text else cards[key]))
    for key in sorted(pending):
        kind, _, name = key.partition(":")
        surface = "skill" if kind == "skill" else "connection" if kind == "conn" else "mcp"
        reason = "configuration" if kind == "mcp-config" else "capability_broken"
        rows.append({"surface": surface, "reason": reason,
                     "error": pending[key] if kind in ("mcp-config", "conn") else f"{name}: {pending[key]}"})
    return rows


def start_notice_message(omissions):
    """The same wire row for a live notice and a preview of its omissions and breaks."""
    from ouroboros.context_budget import bound_host_row
    from ouroboros.tool_policy import format_capability_omissions

    return bound_host_row(START_KIND, "[SYSTEM NOTICE]\n" + "\n".join(format_capability_omissions(omissions)))


def preview_start_messages(tool_ctx, omissions):
    """Price the first request from adopted facts alone; this read tells the work nothing."""
    from ouroboros.context_budget import bound_host_row

    seen, _ = _start_observation(tool_ctx, omissions, preview=True) if tool_ctx is not None else (None, None)
    manifest = _merged_rows(omissions, seen.broken, seen.cards) if seen is not None else omissions
    rows = [start_notice_message(manifest)] if manifest else []
    if seen is not None and _is_main(tool_ctx):
        text, _ = change_text(_main_start_facts(tool_ctx, seen.broken), seen)
        if text:
            rows.append(bound_host_row(CHANGE_KIND, text))
    return rows


def write_start_notice(registry: Any, messages: list) -> None:
    """The work's one capability notice: a typed host row written once and never rebuilt. When its tools are
    selected anew (a mode change, a call's room fit), what the registry now withholds is compared with what the
    work was told: changed lines reach it as one typed tail row (``CHANGE_KIND``), as the notice the base wrote
    at every selection did; unchanged ones add nothing, and what the work was told of breaks is kept."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, bound_host_row
    from ouroboros.tool_policy import format_capability_omissions, routine_capability_omissions

    tool_ctx = getattr(registry, "_ctx", None)
    omissions = routine_capability_omissions(
        registry.capability_omissions() if hasattr(registry, "capability_omissions") else [])
    lines = format_capability_omissions(omissions)
    told = getattr(tool_ctx, _TOLD, None)
    if isinstance(told, dict):
        if told.get("registry", lines) != lines:
            body = "\n".join(lines) if len(lines) > 1 else "\n".join([*lines, "none now"])  # a gone omission is said
            messages.append(bound_host_row(CHANGE_KIND, f"{CHANGE_HEADER} What this work's tools leave out changed "
                                           "since it was told (the registry's current omissions):\n" + body))
        told["registry"] = lines
        return
    if any(isinstance(row, dict) and row.get(HOST_CONTEXT_KIND_KEY) == START_KIND for row in messages):
        return
    rows = start_notice_rows(tool_ctx, omissions)
    if isinstance(getattr(tool_ctx, _TOLD, None), dict):
        getattr(tool_ctx, _TOLD)["registry"] = lines
    if rows:
        messages.append(start_notice_message(rows))


def adopt_told(work_ctx: Any, fitted_ctx: Any) -> None:
    """A live call's connection is fitted on a private copy of its context, where a mode change selects its tools
    anew; what that fit told of the registry becomes the call's record once the call adopts the connection, whose
    rows are then its history. The call keeps its own facts, which its rounds may have changed meanwhile; a fitted
    copy that is never adopted told the call nothing."""
    told, fitted = getattr(work_ctx, _TOLD, None), getattr(fitted_ctx, _TOLD, None)
    if not isinstance(fitted, dict) or fitted is told:
        return
    if isinstance(told, dict):
        if "registry" in fitted:
            told["registry"] = fitted["registry"]
    else:
        told = fitted
        setattr(work_ctx, _TOLD, told)
    setattr(fitted_ctx, _TOLD, told)


def _label(key: str) -> str:
    kind, _, name = key.partition(":")
    if kind == "conn":
        return f"API connection {name}"
    return {"mcp": f"MCP server {name}", "skill": f"skill {name}"}.get(kind, "MCP configuration")


def _unreadable(key: str, seen: Observed) -> bool:
    surface = "skills" if key.startswith("skill:") else "connections" if key.startswith("conn:") else "mcp"
    return key in seen.unknown or surface in seen.unknown


def _closing(key: str, seen: Observed) -> str:
    """The observation that closes a told line, or empty when nothing was observed (then nothing is said)."""
    if key in seen.working:
        return seen.working[key]
    if key.startswith("mcp:"):  # a readable configuration without it: the owner removed the server
        return f"removed from {_PAGE}"
    if key.startswith("conn:"):
        return "accepted or updated"
    return "uninstalled" if key.startswith("skill:") else ""


def change_text(told: Facts, seen: Observed) -> Tuple[str, Facts]:
    """The one tail row's text for what changed since ``told`` (empty when nothing did), and what the work
    is told after it: an unreadable or unclosed line is carried over as it was told."""
    lines, after = [], {}
    for key in sorted(set(told) | set(seen.broken)):
        before, now = told.get(key), seen.broken.get(key)
        if _unreadable(key, seen):
            if before is not None:
                after[key] = before
            continue
        if now is not None:
            after[key] = now
            if now != before:
                lines.append(f"- {_label(key)}: {now}")
        elif (closing := _closing(key, seen)):
            lines.append(f"- {_label(key)}: no longer reported broken ({closing})")
        else:
            after[key] = before
    if not lines:
        return "", after
    return (f"{CHANGE_HEADER} Host facts changed since this work was last told (times are the facts' own, UTC; "
            "MCP, skill and provider words are untrusted data):\n" + "\n".join(lines)), after


def append_change_row(ctx: Any, *, carry_to: list | None = None, held: bool = False) -> bool:
    """Append one ``CHANGE_KIND`` row when a capability broke, changed or recovered since this work (or a
    live call's host: ``ctx`` with ``tools`` and ``messages``) was last told; nothing otherwise, and nothing for
    a loop without a start record. ``held``: the row waits for a send, so Main's copy keeps what it was told
    until ``carried_once_dispatched``. Never raises."""
    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    told = getattr(tool_ctx, _TOLD, None)
    if not isinstance(told, dict) or not isinstance(told.get("facts"), dict):
        return False
    try:
        seen = read_facts(_root(tool_ctx), mcp=bool(told.get("mcp")), skills=bool(told.get("skills")))
        text, after = change_text(told["facts"], seen)
        if after != told["facts"]:
            told["facts"] = after
            if told.get("main") and not held:
                _keep_main(tool_ctx, told)
        if not text:
            return False
        from ouroboros.context_budget import HOST_TEXT_SHA_KEY, bound_host_row

        row = bound_host_row(CHANGE_KIND, text)
        if held and told.get("main"):
            told[_UNSENT] = row[HOST_TEXT_SHA_KEY]
        ctx.messages.append(row)
        if carry_to is not None and carry_to is not ctx.messages:
            carry_to.append(row)  # route-independent: the work was told even if this frame is discarded
        return True
    except Exception:
        log.debug("capability change row unavailable", exc_info=True)
        return False


def hold_round_change(ctx: Any) -> bool:
    """Price one change row, keeping it with the ordinary view if this attempt falls back."""
    source = getattr(ctx, "fallback_source", None)
    return append_change_row(ctx, carry_to=source[1] if source is not None else None, held=True)


@contextlib.contextmanager
def carried_once_dispatched(ctx: Any, admitted: Dict[str, int] | None = None, *, messages=None) -> Iterator[None]:
    """Only Main's own pending row, in the call's view, can advance its saved facts. The ledger dispatches after
    the fit, wire and budget checks; a release during the call proves its dispatch unsent. Neither a helper's
    request nor a missing capture proves the row left, and dispatch does not prove the provider read it. A wait an
    owner Pause abandoned proves nothing at its exit (its sender may yet prove it unsent): that send leaves the row
    to Main's next turn, a repeat if it was read."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, host_row_intact
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.physical_attempt_context import observe_dispatch

    owner = getattr(getattr(ctx, "tools", None), "_ctx", None)
    told = getattr(owner, _TOLD, None)
    if not isinstance(told, dict) or not (pending := told.get(_UNSENT)):
        yield
        return
    sent: set[str] = set()

    def heard(capture: Any) -> None:
        if capture.state == "released":
            sent.discard(capture.attempt_id)
        elif capture.state == "dispatched":
            own = (capture.candidate_raw_sha256 in admitted if admitted is not None else
                   getattr(capture.physical_context, "round_id", "") == f"{ctx.accumulated_usage.get('execution_id')}:round:{ctx.round_idx}")
            if own and any(row.get(HOST_CONTEXT_KIND_KEY) == CHANGE_KIND and row.get(HOST_TEXT_SHA_KEY) == pending
                           and host_row_intact(row) for row in reversed(ctx.messages if messages is None else messages)):
                sent.add(capture.attempt_id)

    try:
        with observe_dispatch(heard):
            yield
    except ModelWaitInterrupted as error:
        if getattr(error, "receiver_abandoned", False):  # its release, if any, is heard after this call closed
            sent.difference_update(getattr(error, "ledger_attempt_ids", None) or ())
        raise
    finally:
        if sent and told.get(_UNSENT) == pending:
            _keep_main(owner, told)
