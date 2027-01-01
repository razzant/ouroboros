"""Health and the live census of turns, queued work, helpers, holds and owner decisions."""

from __future__ import annotations

import asyncio
import logging
import os
import pathlib
import re
import time
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ouroboros import get_version
from ouroboros.gateway._helpers import json_exception, request_drive_root
from ouroboros.launch_roots import packaged_body, packaged_commit
from ouroboros.post_task_checkpoint import post_task_synthesis_is_open, post_task_synthesis_is_terminal
from ouroboros.task_store import TaskDocumentDecodeError

log = logging.getLogger(__name__)
_OBJECT_NAME = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")  # a whole SHA-1 or SHA-256 name as Git writes it
_REF_NAME = re.compile(r"refs(?:/(?!\.)(?:(?!\.\.|@\{)[^\x00-\x20\x7f~^:?*\[\\/])+(?<!\.lock))+(?<!\.)")
_PER_WORKTREE = re.compile(r"refs/(?:bisect|worktree|rewritten)/")  # Git keeps these in each worktree's own directory
_ABSENT = (FileNotFoundError, NotADirectoryError, IsADirectoryError)  # no file of that name at the read


def _state_attr(request: Request, name: str, default: Any = None) -> Any:
    state = getattr(request.app, "state", None)
    return getattr(state, name, default) if state is not None else default


def _git_checkout_identity(repo_dir: Any) -> tuple:
    """(branch|None, sha) of the git checkout at ``repo_dir`` by stdlib file reads, no ``git`` subprocess on the poll
    path: a worktree pointer, loose then packed refs (a per-worktree name in the worktree's own directory, where Git
    keeps it), bounded symbolic links by name under ``refs/``.
    A detached HEAD has no branch; anything but a whole object name, or an unreadable layout, is ``""``, never invented.
    An installed package has no checkout: the commit its installer recorded, if any."""
    if packaged_body(repo_dir):
        return None, packaged_commit(repo_dir)
    try:
        gitpath = pathlib.Path(repo_dir) / ".git"
        if gitpath.is_file():
            pointer = gitpath.read_text(encoding="utf-8").strip()
            if not pointer.startswith("gitdir:"):
                return None, ""
            gitdir = (gitpath.parent / pointer.split(":", 1)[1].strip()).resolve()
        elif gitpath.is_dir():
            gitdir = gitpath
        else:
            return None, ""
        head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):  # as Git reads it: "ref:", any blanks, the name
            return None, head if _OBJECT_NAME.fullmatch(head) else ""
        ref = head[4:].strip()
        branch = ref.removeprefix("refs/heads/") if _REF_NAME.fullmatch(ref) else None
        common = gitdir / "commondir"
        commondir = (gitdir / common.read_text(encoding="utf-8").strip()).resolve() if common.is_file() else gitdir
        for _link in range(4):  # Git resolves at most five refs, HEAD included
            store = gitdir if _PER_WORKTREE.match(ref) else commondir
            value = _stored_ref(store, ref) if _REF_NAME.fullmatch(ref) else ""
            if not value.startswith("ref:"):
                return branch, value if _OBJECT_NAME.fullmatch(value) else ""
            ref = value[4:].strip()
        return branch, ""
    except Exception:
        return None, ""


def _stored_ref(gitdir: pathlib.Path, ref: str) -> str:
    """``ref``'s stored value in ``gitdir``: its loose file (an object name or ``ref: <target>``), else its packed line,
    or ``""``. A loose file gone at the read is its packed line (``git pack-refs`` writes that before pruning the file);
    any other failed read raises."""
    try:
        return (gitdir / ref).read_text(encoding="utf-8").strip()
    except _ABSENT:
        pass
    try:
        lines = (gitdir / "packed-refs").read_text(encoding="utf-8").splitlines()
    except _ABSENT:
        return ""
    rows = (line.strip().partition(" ") for line in lines)  # "<object name> <ref>", besides "#" and "^" lines
    return next((name for name, _, named in rows if named == ref and not name.startswith(("#", "^"))), "")


def _runtime_repo_identity(st: Dict[str, Any], checkout: Optional[tuple] = None) -> tuple:
    """(branch, sha) for ``/api/state``: the commit on disk in the core checkout (``REPO_DIR``; detached: no branch).
    The supervisor's recorded pair can lag a moved checkout (an unmanaged start never re-stamps it), so it is served
    only when the checkout names no whole commit, and then whole: never one field from each; nothing is invented.
    A pair recorded by a checkout that used this data before never names an installed package."""
    from ouroboros.config import REPO_DIR

    checkout_branch, checkout_sha = checkout or _git_checkout_identity(REPO_DIR)
    if checkout_sha or not st.get("current_sha") or packaged_body(REPO_DIR):
        return checkout_branch, checkout_sha
    return st.get("current_branch") or None, str(st["current_sha"])


def _evolution_state_public(evolution_state: Dict[str, Any]) -> Dict[str, Any]:
    """ABI-3 projection boundary for ``/api/state``.

    Campaign history rows are durable supervisor state: a row written by an
    older release still carries the retired ``cost_usd`` spelling. Resolve the
    pair deprecated-wins and emit the honest name only — copy-on-write, since
    the snapshot dict aliases shared supervisor campaign state.
    """
    campaign = evolution_state.get("campaign") if isinstance(evolution_state, dict) else None
    if not isinstance(campaign, dict) or not isinstance(campaign.get("history"), list):
        return evolution_state
    from ouroboros.cost_projection import with_cost_aliases

    history = [
        with_cost_aliases(row) if isinstance(row, dict) else row
        for row in campaign["history"]
    ]
    return {**evolution_state, "campaign": {**campaign, "history": history}}


def _live_boot(request: Request, jobs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The ``boot`` object without a store read: this process's phases and steps (``server_liveness.BOOT``), the
    supervisor latches the server attached to the app, and the store's named-job rows as the state publication
    last read them (``state_publication.published_jobs``; ``{}`` before its first production)."""
    from ouroboros.gateway.state_publication import published_jobs
    from ouroboros.server_liveness import boot_document

    app_state = getattr(request.app, "state", None)
    boot = boot_document(None, app_state, jobs=False)
    boot["jobs"] = dict(jobs) if jobs is not None else published_jobs(app_state)
    return boot


async def api_health(request: Request) -> JSONResponse:
    """Answers 200 as soon as the socket serves, during boot too; ``boot`` carries the phase. Liveness only: no
    executor hop and no store read, so a busy interpreter answers it as soon as the loop runs."""
    from ouroboros.gateway.schema import GATEWAY_ABI_VERSION

    runtime_version = get_version()
    app_version = os.environ.get("OUROBOROS_APP_VERSION", "").strip()  # the launcher's stamp: "" without one
    boot = _live_boot(request)
    from supervisor.inline_carrier import inline_executors_fact

    return JSONResponse({
        "status": "ok",
        # legacy field for backward compatibility
        "version": runtime_version,
        "runtime_version": runtime_version,
        "app_version": app_version,
        # The wire-contract carrier a client checks before relying on GET /api/contract.
        "abi_version": GATEWAY_ABI_VERSION,
        "boot": boot,
        # Owner decision 2A: the turns this process ran on its own threads (a degraded carrier, a live
        # call), in memory, additive.
        "inline_executors": inline_executors_fact(),
    })


async def api_contract(_request: Request) -> JSONResponse:
    """``GatewayContractResponse``: the gateway ABI derived from the endpoint and envelope indexes."""
    from ouroboros.gateway.schema import contract_document

    return JSONResponse(contract_document(), headers={"Cache-Control": "no-store"})


def _served_ui_state(request: Request, revision: Optional[str] = None) -> Dict[str, str]:
    """This generation's applied main interface, the builtin one with its published ``revision``. The lifespan attaches
    the server's ServedUI; before that (or in an app assembled without one) the routes still serve the builtin default."""
    served_ui = _state_attr(request, "served_ui")
    state = served_ui.selection.state() if served_ui is not None else {"source": "builtin"}
    return {**state, "revision": revision} if revision is not None and state["source"] == "builtin" else state


def _builtin_dir(request: Request) -> Any:
    """The ``web/`` directory ServedUI pinned as the builtin interface, as configured (no file read on the loop);
    ``None`` in an app without a ServedUI. ``state_publication.checkout_identities`` attributes it to its checkout."""
    return getattr(_state_attr(request, "served_ui"), "builtin_dir", None)


def _describe_bg(request: Request) -> Callable[[bool], dict[str, Any]] | None:
    return _state_attr(request, "describe_bg_consciousness_state")


async def api_consciousness(request: Request) -> JSONResponse:
    """The Dashboard's read-only status, spend by cause, place labels and recent wakes; with ``?switch=on|off``,
    what that turn would change, read at the press (``consciousness_view.read_switch_preview``).
    ``localized=1`` uses the install's translation memory for ordinary preview sentences."""
    to = request.query_params.get("switch")
    if to in ("on", "off"):
        from ouroboros.consciousness_view import read_switch_preview
        state_line = _state_attr(request, "describe_bg_consciousness_state")  # its live wake and own tasks, if any
        running = await asyncio.to_thread(state_line, True) if state_line and to == "off" else None
        options = {"localized": True} if request.query_params.get("localized") == "1" else {}
        preview = await asyncio.to_thread(read_switch_preview, request_drive_root(request), to, running, **options)
        return JSONResponse(preview, headers={"Cache-Control": "no-store"})
    describe = _state_attr(request, "describe_consciousness")
    if describe is None:
        return JSONResponse({"status": "unavailable", "recent_wakes": []}, status_code=503,
                            headers={"Cache-Control": "no-store"})
    return JSONResponse(await asyncio.to_thread(describe), headers={"Cache-Control": "no-store"})


def _state_costs(drive_root, configured_limit):
    """Share the display wait across totals, Evolution's fallback and its at-limit classification."""
    from ouroboros.usage_accounting import usage_writer_snapshot
    from ouroboros.usage_days import month_of
    from ouroboros.usage_store import published_display_reads
    from supervisor import state as supervisor_state
    from supervisor.queue import get_evolution_status_snapshot

    with published_display_reads():
        available = True
        try:
            # Only scalar accounting and physical_calls go on the wire; skip grouped axes and roots.
            read = usage_writer_snapshot(drive_root, allow_stale=True, limit_usd=configured_limit, month=True)
            breakdown = {key: value for key, value in read.items() if not str(key).startswith("_")}
            accounting = dict(breakdown) if configured_limit is None else read["_usage_projection"]
            month = read.get("_month")
        except Exception:
            log.exception("Physical-attempt accounting unavailable for /api/state")
            available, breakdown, accounting, month = False, {}, {}, month_of(None)
        # Evolution uses the supervisor's ledger, so reuse only a successful read of that same root.
        budget_projection = None
        if available and configured_limit is not None:
            try:
                if pathlib.Path(supervisor_state.DRIVE_ROOT).resolve() == pathlib.Path(drive_root).resolve():
                    budget_projection = accounting
            except (OSError, RuntimeError, TypeError, ValueError):
                pass
        evolution = (get_evolution_status_snapshot() if budget_projection is None
                     else get_evolution_status_snapshot(budget_projection=budget_projection))
    return available, breakdown, {**accounting, "month": month}, _evolution_state_public(evolution)


def _state_snapshot(request: Request, direct: Optional[tuple] = None, checkout: Optional[tuple] = None,
                    authors: Optional[dict] = None, folder_waits: Optional[dict] = None,
                    model_catalog: Optional[tuple] = None) -> Dict[str, Any]:
    """Collect every heavy synchronous input for ``/api/state`` in the publisher's executor job after its probe.

    Reuse the probe's observations, including the live extension model catalog; callers without a probe read them here.
    """
    from ouroboros.tools.github import github_token_from_env_or_settings
    from ouroboros.config import load_settings
    from ouroboros.composer_cognition import main_chat_choice, main_cognition
    from ouroboros.gateway.work_projection import WorkBindings
    from ouroboros.model_slots import processing_tiers
    from ouroboros.route_choice import configured_references, live_route_scope
    from ouroboros.routing_policy import public_settings as model_routing_settings
    from ouroboros.subagent_runtime import subagents_availability
    from ouroboros.settings_setup_contract import resolve_total_budget_usd
    from ouroboros.server_liveness import job_facts
    from supervisor.state import control_value, load_state
    from supervisor.workers import PENDING, RUNNING

    settings = load_settings()
    with live_route_scope():
        main_route = configured_references()["main"]
        main_pair = main_route["model"], main_route["use_local"]
        main_chat = main_chat_choice(settings, withheld=True, main=main_pair)
        tiers = processing_tiers(settings, main_pair)
    st = load_state()
    bg_known, bg_value = control_value(st, "bg_consciousness_enabled")
    bg_enabled = bool(bg_value) if bg_known else None  # unknown is never shown as off (#1307)
    # The wire's unbounded 0 comes from None; a resolved 0.0 is a finite zero allowance.
    configured_limit = resolve_total_budget_usd()
    drive_root = request_drive_root(request)
    jobs = job_facts(drive_root)  # one indexed read that never waits: the published ``boot.jobs``
    accounting_available, breakdown, accounting, evolution_state = _state_costs(drive_root, configured_limit)
    evolution_pause_unconfirmed = evolution_state.pop("_pause_unconfirmed", False)
    # Compatibility header/bar shows the dispatch authority's own number: KNOWN
    # spend (settled: confirmed + estimated, #1487). Reservations and unresolved
    # upper bounds stay separately visible in the accounting block.
    spent = float(accounting.get("settled_usd") or 0.0) if accounting_available else None
    activity_availability = {"complete": True, "explained": False}  # what each means: ``_gap``
    task_bindings = WorkBindings(drive_root)
    if direct is None:
        direct_turns = _direct_turns_snapshot_safe(availability=activity_availability)
    else:
        direct_turns = list(direct[0])
        if direct[1] is not True:  # the probe's own reading, which its key holds
            _gap(activity_availability, explained=True)
    decision_owners, work_facts, park_limits = [], {}, []
    question_reads = {}  # the census's part of what ``main_decisions_snapshot`` completes
    observed_at = time.time()
    room = accounting.get("remaining_known_usd")  # None: no limit, or not known now
    activities = _chat_activities_snapshot_safe(
        drive_root, task_bindings, direct_turns=direct_turns, availability=activity_availability, authors=authors,
        decision_owners=decision_owners, work_facts=work_facts, park_clock=(observed_at, park_limits),
        folder_waits=folder_waits, spent={str(drive_root): None if room is None else room <= 0},
        question_reads=question_reads,
    )
    accounting["month"]["waiting"] = sum(bool((row.get("stop") or {}).get("returns_on")) for row in decision_owners)
    panic_recovery, panic_complete = _panic_recovery(decision_owners, work_facts)
    # A Close that a damaged record withholds (``_expired_parks``) waits for a write, not for another read.
    close_unconfirmed = any(facts.get("close_unconfirmed") is True for facts in work_facts.values())
    census_complete = activity_availability["complete"] and not activity_availability["explained"]
    from ouroboros.gateway.main_decisions import main_decisions_snapshot
    from ouroboros.gateway.state_publication import checkout_identities
    # A failed selection affects the whole batch. An isolated placement gap leaves the
    # independent question and action reader free to prove the rooms it needs.
    bindings_complete = not task_bindings.failed
    verdicts = {}  # what this one measurement decided of each row's owner action (its address and availability)
    recovery_rooms = {row["task_id"]: {} for row in panic_recovery}
    decisions = main_decisions_snapshot(drive_root, decision_owners, task_bindings, activities_complete=census_complete,
                                       bindings_complete=bindings_complete, verdicts=verdicts,
                                       question_reads=question_reads,
                                       recovery_rooms=recovery_rooms, expired=frozenset(
                                           tid for tid, facts in work_facts.items() if facts.get("deadline_expired")))
    for row in panic_recovery:
        row.update(recovery_rooms[row["task_id"]])
    from ouroboros.gateway.work_projection import works_snapshot
    publication = {}
    works = works_snapshot(drive_root, decision_owners, work_facts, complete=census_complete,
                           bindings=task_bindings, publication=publication,
                           questions=decisions["current_questions"], verdicts=verdicts)
    # Browse includes every pin and every listable room waiting for the owner. Its revision
    # can invalidate an open list, but activity order says nothing about message dates.
    # A malformed neighbour can withhold the strict action map. Borrow only labels
    # for known pairs, never a decision, from the page's independent display read.
    actors = []
    if {"reason": "project_registry_unavailable"} in decisions["main_attention_gaps"]:
        from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
        from ouroboros.gateway.work_projection import durable_binding

        # At Main's number only a move, not a folder lease, names the legacy Project.
        actors = [(r, (r["project_id"], r["chat_id"])) for r in activities
                  if isinstance(r.get("project_id"), str) and type(r.get("chat_id")) is int
                  and r["activity_id"] not in task_bindings.unplaced
                  and (r["chat_id"] > WEB_UI_CHAT_ID or r["chat_id"] == WEB_UI_CHAT_ID
                       and durable_binding(r, r["activity_id"], task_bindings))]
        publication["addressed_names"] = dict.fromkeys(pair for _, pair in actors)
    try:
        from ouroboros.project_pages import project_page

        waiting = [int(chat) for chat, room in (works.get("rooms") or {}).items()
                   if room.get("amber") and str(chat).isdigit()]
        page = project_page(drive_root, mode="browse", keep=waiting, main_route=main_pair, publication=publication)
        projects, project_listable_count = page["projects"], page["total"]
        messages_revision = page["catalog_revision"] if page["basis"] == "message" else None
        for row, pair in actors:
            if name := publication["addressed_names"][pair]:
                row["project_name"] = name
    except Exception:
        log.debug("Project page unavailable", exc_info=True)
        projects, messages_revision, project_listable_count = [], None, None
    from ouroboros.gateway.ui_preferences import main_room_revision

    main_visible_revision = main_room_revision(drive_root)
    core, builtin = checkout if checkout is not None else checkout_identities(_builtin_dir(request))  # off the loop
    return {
        "st": st,
        "runtime_identity": _runtime_repo_identity(st, core),
        "builtin_revision": builtin[1][:8] if builtin else None,
        "jobs": jobs,
        # Prefer the spelling the paused-send read actually used over alternate control-path spellings.
        "roots": [*publication.get("roots", ()), *(str(facts["budget_drive_root"]) for facts in work_facts.values()
                                                   if isinstance(facts, dict) and facts.get("budget_drive_root"))],
        "member_run_activity": publication.get("runs", {}),
        "pending_count": len(PENDING),
        "running_count": len(RUNNING),
        "limit": configured_limit or 0.0,
        "accounting_available": accounting_available,
        "accounting": accounting,
        "breakdown": breakdown,
        "spent": spent,
        "evolution_state": evolution_state,
        # The alarm's snapshot reads the usage ledger (a cross-process lock): computed HERE,
        # on the worker thread with the rest of the snapshot, never on the event loop.
        "bg_state": (_describe_bg(request)(bg_enabled) if _describe_bg(request) else {}),
        "github_token_configured": bool(github_token_from_env_or_settings()),
        "subagents_mode": main_cognition(settings)["subagents_mode"],
        "subagents_availability": subagents_availability(settings),
        "main_route": main_route,
        "computers": _computers(),
        "processing_tiers": tiers,
        # The page reads the choice and whether a saved tier is withheld; the destination stays with the host.
        "main_chat": main_chat,
        "model_routing": model_routing_settings(settings, catalog=model_catalog),
        # The recipient each shown route's original goes to, as an opaque word the page returns at Send
        # (``vision_media_recipient.recipient_witnesses``; ``composer_cognition.accepted_web_choices`` compares it).
        **_media_recipients(main_route, main_chat, projects),
        "projects": projects,
        "project_messages_revision": messages_revision,
        "project_listable_count": project_listable_count,
        "main_visible_revision": main_visible_revision,
        # A carried Presence turn is a census row of its own kind (CLIENT_CONTRACT), never the owner's direct turn.
        "active_direct_turns": [{key: value for key, value in row.items() if key != "model_routing_result"}
                                for row in direct_turns if row.get("kind") != "presence"],
        "active_chat_activities": activities,
        "active_chat_activities_complete": census_complete,
        # A failed Evolution or question read does not become reusable just because the independent census succeeded.
        "census_reusable": (publication.get("reusable", False) and activity_availability["complete"]
                            and not question_reads.get("unread")
                            and (project_listable_count is not None or bool(projects)) and main_visible_revision is not None
                            and publication.get("project_activity_read", False)
                            and not close_unconfirmed and accounting_available and not evolution_pause_unconfirmed
                            and evolution_state.get("cost_accounting_status") != "unavailable"),
        "park_clock_range": (max((limit for limit in park_limits if limit <= observed_at), default=None),
                             min((limit for limit in park_limits if limit > observed_at), default=None)),
        "panic_recovery": panic_recovery,
        "panic_recovery_complete": panic_complete and census_complete,
        **decisions,
        **works,
    }


def _media_recipients(main_route: Any, main_chat: Any, projects: Any) -> Dict[str, Any]:
    """The witness of each route a composer may show (Main's and every room's own model), and the account it names
    beside Main's, from one settings reading: what a window shows and what it returns at Send never tell of two
    accounts. ``main_account`` is None, and nothing is witnessed, when unreadable."""
    try:
        from ouroboros.model_slots import route_binding
        from ouroboros.route_choice import live_route_scope
        from ouroboros.tools.vision_media_recipient import recipient_witnesses

        rooms = [row.get("model_choice") for row in projects if isinstance(row, dict)] if isinstance(projects, list) else []
        chosen = [choice for choice in [(main_chat or {}).get("model_choice"), *rooms]
                  if isinstance(choice, dict) and choice.get("kind") == "model"]
        with live_route_scope():
            return {"media_recipients": recipient_witnesses([main_route, *chosen]),
                    "main_account": route_binding(main_route["model"], main_route["use_local"], "main")[2]}
    except Exception:
        log.warning("media recipient witnesses unavailable", exc_info=True)
        return {"media_recipients": {}, "main_account": None}


def _computers() -> Optional[Dict[str, Any]]:
    """Where new sessions start (``remote_placement.state_view``); None when unreadable, never "this computer"."""
    from ouroboros.remote_placement import state_view

    try:
        return state_view()
    except Exception:
        log.warning("Computers projection unavailable", exc_info=True)
        return None


def _gap(availability: Any, *, explained: bool = False) -> None:
    """A census gap, never an absence. Where the availability has ``explained`` (``/api/state``), that marks a gap
    the data explains, one a write the revision covers ends (a turn not written yet, an authority read as invalid):
    the publication may serve it again. ``complete`` there means no read failed and no gap is unexplained, not a whole
    list (#4788). Any other availability keeps ``complete`` alone, False for every gap."""
    if availability is not None and explained and "explained" in availability:
        availability["explained"] = True
    elif availability is not None:
        availability["complete"] = False


def _direct_turns_snapshot_safe(*, availability=None, lane_rows=None) -> list:
    """The inline executors' registered actors plus the conversation lane's RUNNING turns (one shape): an inline
    executor's turn is both, and is listed once, as its live actor (its own phase and model wait)."""
    try:
        from supervisor.active_activity import get_direct_activity_registry
        from supervisor.conversation_lane import lane_turn_rows

        registry = get_direct_activity_registry()
        rows = registry.snapshot() if availability is None else registry.snapshot(availability=availability)
        listed = {row.get("activity_id"): row for row in rows}
        lane = lane_turn_rows() if lane_rows is None else lane_rows
        for row in lane:
            actor = listed.get(row.get("activity_id"))
            if actor is None:
                rows.append(row)
            elif (row.get("processing") and actor.get("task_attempt", row.get("task_attempt")) == row.get("task_attempt")
                  and (not actor.get("lead") or actor["lead"] == row["lead"])):
                # The registry supplies the inline phase and waits. Only the lane has the card's payer token.
                actor.update(lead=row["lead"], processing=row["processing"])
        return rows
    except Exception:
        _gap(availability)
        return []


def _epoch_or_zero(value: Any) -> float:
    """Epoch seconds from a float or an ISO-8601 string (queued_at); else 0.0."""
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        pass
    try:
        from datetime import datetime

        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _answer_stored(synthesis: Any) -> bool:
    """A post-answer checkpoint state; the pre-answer cost ``refresh`` pseudo-status is not one."""
    return post_task_synthesis_is_open(synthesis) or post_task_synthesis_is_terminal(synthesis)


# Exact root/task path -> stat-keyed outcome, finalizing and question display facts. Sized for a
# census that includes running children (the Main decision owners): a smaller bound evicts the
# census on every poll and re-reads each document twice.
_FINALIZING_MEMO: Dict[tuple, tuple] = {}
_FINALIZING_MEMO_MAX = 1024


def _task_hot_facts(drive_root: Any, task_id: str) -> dict:
    """What a task's hot row holds, read without its body (inside the census's batched snapshot, without a
    transaction): ``status``, the post-task phase (``late_phase``, ``finalizing``) and the owner wait's
    ``state``/``reason``. ``{}`` is an absent row; a read that could not answer is ``{"unavailable": True}``."""
    from ouroboros.store_hot_facts import read

    try:
        hot = read(drive_root, task_id)
    except Exception:
        return {"unavailable": True}
    if not hot:
        return {}
    synthesis = str(hot.get("post_task_synthesis") or "")
    return {"status": hot.get("status"), "late_phase": synthesis, "finalizing": post_task_synthesis_is_open(synthesis),
            "owner_wait": {key: hot[column] for key, column in (("state", "owner_wait_state"),
                                                                ("reason", "owner_wait_reason")) if hot.get(column)}}


def _task_activity_facts(drive_root: Any, task_id: str) -> dict:
    """Read the phase and card from each hot snapshot. Reuse the other facts of this census row
    only at the signed document's (write_seq, updated_at), including the model-wait handoffs,
    the waited question's own publication witness and the latest Resume attempt.
    An absent task returns ``{}``. Retry ``unavailable`` at the same revision unless ``invalid`` proves
    damage to the stored record itself."""
    from ouroboros.project_dialogue import question_for_display
    from ouroboros.presence_owner_contact import private_main_contact
    from ouroboros.task_store import read_document
    from ouroboros.store_hot_facts import read, read_invalid
    from ouroboros.task_activity_facts import card_facts, recorded_wake_title
    from ouroboros.task_results import _admit_stored

    memo_id = (str(pathlib.Path(drive_root).resolve()), task_id)
    try:
        hot = read(drive_root, task_id)
        key = (hot["write_seq"], hot["updated_at"]) if hot else None
    except Exception:
        _FINALIZING_MEMO.pop(memo_id, None)
        return {"unavailable": True, "invalid": read_invalid(drive_root, task_id, {})}
    if key is None:
        _FINALIZING_MEMO.pop(memo_id, None)
        return {}
    memo = _FINALIZING_MEMO.get(memo_id)
    if memo is not None and memo[0] == key:
        return _with_hot(memo[1], hot)
    try:
        data, key = read_document(drive_root, task_id, signed=True)
    except TaskDocumentDecodeError:
        return {"unavailable": True, "invalid": True}
    except Exception:
        return {"unavailable": True}
    try:
        _admit_stored(data if isinstance(data, dict) else {}, task_id, strict=True, noun="task result authority")
    except ValueError:
        return {"unavailable": True, "invalid": True}
    checkpoint = data.get("root_phase_checkpoint")
    synthesis = str(checkpoint.get("post_task_synthesis") or "") if isinstance(checkpoint, dict) else ""
    wait = data.get("owner_wait") if isinstance(data.get("owner_wait"), dict) else {}
    quizzes = data.get("owner_quiz") if isinstance(data.get("owner_quiz"), dict) else {}
    from ouroboros.owner_quiz import wait_for_display
    wait = wait_for_display(wait, quizzes)  # select the card and wait facts from the same snapshot
    quiz_id = wait.get("quiz_id")
    quiz = question_for_display(quizzes.get(quiz_id)) if isinstance(quiz_id, str) else None
    if quiz is None or quiz.get("quiz_id") != quiz_id:
        quiz = {}
    # History's outcome axes: a failed answer can still have open post-task work.
    from ouroboros.outcomes import normalize_outcome_axes

    display = {key: data[key] for key in ("status", "reason_code", "timeout_retry_from", "original_task_id",
                                          "delegated_runs_unreconciled", "terminal_origin") if key in data}
    if isinstance(data.get("model_waits"), dict):
        from ouroboros.deployment_policy import served_waits

        display["model_waits"] = served_waits(data["model_waits"])
    display["outcome_axes"] = normalize_outcome_axes(data)  # strict admission above requires a status
    for name in ("cancel_origin", "finalization_recovery"):  # the stop and the adopted answer the status fold reads beside the axes
        if isinstance(data.get(name), dict):
            display[name] = dict(data[name])
    if synthesis:
        display["root_phase_checkpoint"] = {"post_task_synthesis": synthesis}
    if _answer_stored(synthesis):
        # Activity names the answered root beside its late work's controls when no card does.
        from ouroboros.projects_registry import task_presentation_name
        from ouroboros.terminal_time import terminal_time_fact

        # The executor's own terminal fact or nothing: neither generic ts nor a cancel is an answer time.
        answered = terminal_time_fact(data)
        display["late_work"] = {"title": task_presentation_name(data), "answered_at": (answered["occurred_at"] if answered["source"] == "executor_terminal" else None) or ""}
    facts = {"card": card_facts(data), "display": display, "resume_attempt": data.get("resume_attempt"),
             "attempt": _stored_attempt(data, task_id),
             "recorded_wake_title": recorded_wake_title(data if data.get("task_id") == task_id else {**data, "task_id": task_id}, task_id),
             # An answered root's census row carries only its own routing identity.
             "row": {key: data[key] for key in ("chat_id", "project_id", "_is_direct_chat", "queued_at")
                     if key in data},
             "owner_wait": {key: wait[key] for key in ("quiz_id", "state", "resume_reason", "reason")
                            if key in wait},
             "wait_unavailable": not isinstance(data.get("owner_wait"), (dict, type(None))),
             "private": private_main_contact(quiz, task_id),
             # The census pointer is the same complete row history and the live delivery carry
             # (project_dialogue.project_question_pointer): display fields ride along.
             "quiz": {key: quiz[key] for key in ("quiz_id", "state", "asked_at", "wait_for_answer", "question",
                                                 "options", "option_details", "stake", "assumption",
                                                 "recommended_index", "answered_index", "comment", "wait_ended_at",
                                                 "host_facts", "materials", "closed_reason", "closed_at",
                                                 "closed_by_task_id", "closed_actor", "closed_request_id", "delivery",
                                                 "secret_request", "secret_outcome", "secret_save",
                                                 "publication_chat_id", "publication_evidence") if key in quiz}}
    if quiz.get("attachments"):  # a Telegram Reply's files as its card states them
        from ouroboros.chat_uploads import answer_files

        facts["quiz"]["attachments"] = answer_files(quiz["attachments"])  # never the stored refs: no id, path or link
    if len(_FINALIZING_MEMO) >= _FINALIZING_MEMO_MAX:
        _FINALIZING_MEMO.clear()
    _FINALIZING_MEMO[memo_id] = (key, facts)
    return _with_hot(facts, hot)


def _stored_attempt(data: dict, task_id: str) -> dict:
    """The physical attempt a census row's document is of, whether its own Standard retry was answered (the work's one
    host fact, ``terminal_projection.standard_retry_for_attempt``), and whether it is an unsettled first direct or
    Presence launch (its owner's stamp: 0), the one attempt a parked queue row that lost its owner may show as its 1."""
    from ouroboros.project_completion_facts import recorded_attempt
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.terminal_projection import standard_retry_for_attempt
    from ouroboros.terminal_time import first_launch_continued

    row = {**data, "task_id": task_id}
    attempt = recorded_attempt(row)
    return {"attempt": attempt, "standard_retry": standard_retry_for_attempt(row, attempt),
            "first_launch": attempt == 0 and str(data.get("status") or "").lower() not in SETTLED_STATUSES
            and first_launch_continued(task_id, data.get("execution_owner"), 1)}


def _own_attempt(activity: dict, facts: dict, queue_actor, work_facts) -> None:
    """A census row's physical attempt and its Standard retry, from its stored document (``_stored_attempt``), as its
    root's ``processing`` (when it has one) and its own member state say them. A queue actor's own attempt wins: its
    document of another attempt (a crash retry's 2, a Resume not yet written, an older document) proves nothing for
    it. Only a parked row that lost its owner (a moved Presence turn rebuilt for its queue) shows its document's first
    launch 0 as its queue's 1. No lead is needed and nothing is read beyond the census's own document."""
    from ouroboros.terminal_time import captured_task_attempt

    stored = facts.get("attempt") or {}
    physical, retried = stored.get("attempt"), stored.get("standard_retry") is True
    if queue_actor:
        task, ordinal = queue_actor
        live = captured_task_attempt(task, ordinal)
        if live is not None and live != physical and not (
                live == 1 and stored.get("first_launch") and not task.get("_execution_owner")):
            physical, retried = live, False
    if type(physical) is not int or physical < 0:
        return
    own = {"task_attempt": physical, **({"standard_retry": True} if retried else {})}
    if isinstance(activity.get("processing"), dict):
        activity["processing"] = {**activity["processing"], **own}
    task_id = str(activity.get("activity_id") or "")
    if work_facts is not None and task_id in work_facts:
        work_facts[task_id].update(own)


def _with_hot(facts: dict, hot: dict) -> dict:
    """The hot row this poll read over a copy of the memoized body facts: its post-task phase, and its card (a
    row-only card write moves no document signature, so the memo alone would show a stale card)."""
    from ouroboros.store_task_cards import row_values

    synthesis = str(hot.get("post_task_synthesis") or "")
    return {**facts, "finalizing": post_task_synthesis_is_open(synthesis), "late_phase": synthesis,
            "card": {**facts["card"], **row_values(hot)}}


def _managed_task_finalizing(drive_root: Any, task_id: str) -> bool:
    return _task_hot_facts(drive_root, task_id).get("finalizing") is True


def _pending_resume_available(q: Any, task: dict, *, owner_paused: bool) -> bool:
    """Present the current release rule; root custody still owns member selection."""
    from ouroboros.work_stop import continuation_refusal, current_stop
    from ouroboros.owner_pause import root_actor
    from supervisor.events_budget import live_root_resume_grant
    from supervisor.queue_transitions import budget_pause_fact

    stop = current_stop(task, {"budget": q.BUDGET_ROOT_FENCES})
    if owner_paused or not (stop.get("release") in {"resume", "owner"} or continuation_refusal(task)):
        return False
    task_id = str(task.get("id") or "")
    root_id = str(task.get("root_task_id") or task_id)
    result_root = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
    if root_actor(result_root, root_id, task_id, strict=True):
        return True
    fence = q.BUDGET_ROOT_FENCES.get(root_id) or {}
    root_parked = fence.get("status") in {"active", "paused"} or any(
        row.get("id") == root_id and budget_pause_fact(row, q.BUDGET_ROOT_FENCES) is not None for row in q.PENDING)
    return not root_parked and not live_root_resume_grant(q, root_id, result_root)


def _finishing_reviews(drive_root: Any, row: Dict[str, Any], task_id: str) -> bool:
    """Whether review work the owner's Pause lets finish still runs, as its census recorded it.
    The census names tasks and model sends alike, so it is never a reviewer count."""
    try:
        from ouroboros.owner_pause import read_fence

        fence = read_fence(pathlib.Path(row.get("budget_drive_root") or drive_root),
                           str(row.get("root_task_id") or task_id))
        return fence.get("state") == "paused" and bool(fence.get("finishing_reviews"))
    except Exception:
        return False


def _raw_work_facts(row: dict, *, pending: bool = False, view: dict | None = None) -> dict:
    """Census omissions, including a pending row's own Panic hold, not a composed stop overlay."""
    from ouroboros.usage_origin import payer_root

    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    continuation = metadata.get("continuation") if isinstance(metadata.get("continuation"), dict) else {}
    facts = {key: row[key] for key in ("_budget_pause_hold", "_budget_pause", "_working_recovery", "title", "suggested_name", "focus",
                                        "root_task_id", "parent_task_id", "original_task_id", "budget_drive_root", "owner_wait",
                                        "_presence_turn", "silence_attention", "lane_wait", "connection_wait") if row.get(key)}
    if not facts.get("budget_drive_root") and (payer := payer_root(row)):
        facts["model_payer_root"] = payer  # model display only; controls keep their original source
    if (view or {}).get("archive_root_actor"):
        facts["archive_root_actor"] = True  # the first classifier already checked the retry chain
    if pending:
        from ouroboros.work_stop import hold_fact, panic_hold_id, record_policy
        from supervisor.evolution_lifecycle import waits_for_checkout

        if waits_for_checkout(row):
            facts["checkout_wait"] = True
        if (hold := hold_fact(row)) and record_policy(hold)["cause"] == "panic":
            facts["panic_hold_id"] = panic_hold_id(row)  # empty identity is a coverage gap
    edges = {key: continuation[key] for key in ("predecessor_task_id", "work_id", "work_name") if continuation.get(key)}
    attempt = row.get("_queue_attempt", row.get("_attempt"))
    from ouroboros.project_placement import convertible_to_project

    return {**facts, **{k: v for k in ("source", "client_message_id", "reply_to", "origin_message_ref") if (v := row.get(k) or metadata.get(k))}, "convertible_to_project": convertible_to_project(row, bound=bool(row.get("project_id"))), **({"queue_attempt": attempt} if type(attempt) is int and attempt >= 0 else {}), **({"continuation": edges} if edges else {})}


def _ended_tail(drive_root: Any, root_id: str) -> tuple:
    """``(live, stoppable)`` of what an ended root's tree left, by the work's own run typing (``work_status.run_tail``
    over its open runs, with ``work_projection.unconfirmed_stops``, as the work's tails are typed): ``live`` only when a
    run is typed live, never for a run nobody can confirm, an unbound start or unreadable custody; ``stoppable`` while
    custody holds an open run of this tree (an unbound start, accepted or not, is no Stop target). One tree-scoped read."""
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.delegate_custody_current import tree_closure
    from ouroboros.gateway import work_status as ws
    from ouroboros.gateway.work_projection import unconfirmed_stops
    from ouroboros.task_results import load_task_result

    try:
        closure = tree_closure(pathlib.Path(drive_root), root_id)
        runs = [run for run in closure["unfinished"].values() if not run.settled]
    except Exception:
        return False, True  # unknown custody runs nothing it can prove; the Stop door reads it again itself
    for run in runs:
        task_id = str(run.task_id or "")
        start_state = getattr(run, "resume_start_state", None)
        if run.terminal_state or start_state in TERMINAL_STATES or not task_id:
            continue
        try:
            owner = load_task_result(pathlib.Path(drive_root), task_id)
        except Exception:
            owner = None  # an unreadable owner proves no failure: the run reads live, as on its tail
        stops = unconfirmed_stops(drive_root, task_id, owner)
        if ws.run_tail(run.source, owner, stop_unknown=stops is None or str(run.run_id) in stops,
                       start_state=start_state) == ("run", "live"):
            return True, True
    return False, bool(runs)


def _answered_root_phase(drive_root: Any, root_id: str, facts: dict, reviews: Any, members: bool, *, synthesis=None) -> tuple:
    """``(phase, work facts)`` of an answered root under the owner's Pause; ``"unknown"`` when its hot row or fence
    cannot be read, ``""`` when no row shows it.

    The fence's own census is the truth of "Paused": reviewers already launched finish separately and never keep the
    tree Pausing. With no member left, what they left holds a requested Pause: a run typed live is the Pause settling
    (``running``); anything else (a run nobody can confirm, an unbound start) is ``tail_unknown``, never running and
    never a settled Pause, with ``nothing_to_stop`` when custody has nothing the cascade can reach. Without this row an accepted
    Pause over an ended root would show nowhere.
    """
    from ouroboros.post_task_checkpoint import post_task_synthesis_in_flight
    from ouroboros.work_stop import owner_fence_state

    state = owner_fence_state(drive_root, {"root_task_id": root_id}, root_id)
    if state == "unknown" or facts.get("unavailable"):
        return "unknown", {}
    if state == "paused":
        return "budget_paused", {}
    in_flight = post_task_synthesis_in_flight(drive_root, root_id) if synthesis is None else root_id in synthesis
    if facts.get("finalizing") or in_flight or reviews(sent_only=True):
        return "budget_pausing", {"running": True} if in_flight else {}
    if reviews() or members:  # an unsent review operation deferred until Resume, or its parked members
        return "budget_paused", {}
    if state != "requested":
        return "", {}
    live, stoppable = _ended_tail(drive_root, root_id)
    if live:
        return "budget_pausing", {"running": True}
    return "budget_paused", {"tail_unknown": True, **({} if stoppable else {"nothing_to_stop": True})}


def _activity_pause_cause(row: dict, fence: dict) -> str:
    """Explain a parked census row from its existing typed control, never its phase name."""
    from ouroboros.work_stop import stop_presentation

    root_id = str(row.get("root_task_id") or row.get("id") or "")
    return stop_presentation(row, {"budget": {root_id: fence}})["pause_cause"]


def _direct_activity_pause_projection(drive_root: Any, row: dict, availability: Any) -> dict:
    """Project a direct actor's saved warm Pause without changing its registry.

    A requested fence alone cannot say the author reached its boundary. The
    existing owner-wait record supplies that fact; the settled root fence then
    supplies Paused and the separate review count, just as for managed tasks.
    """
    from ouroboros.store_hot_facts import read, read_invalid
    from ouroboros.work_stop import owner_fence_state, parked_stop_view

    activity = dict(row)
    task_id = str(row.get("activity_id") or "")
    state = owner_fence_state(drive_root, row, task_id)
    if state == "unknown":  # explained (``_gap``) only by an authority read as invalid (``read_invalid``)
        activity["phase"] = "unknown"
        _gap(availability, explained=read_invalid(drive_root, task_id, row))
    elif state in {"requested", "paused"}:
        try:
            own = read(row.get("budget_drive_root") or drive_root, task_id) or {}
        except Exception:
            own = {}
        if own.get("owner_wait_state") == "waiting" and own.get("owner_wait_reason") == "owner_pause":
            view = parked_stop_view(drive_root, row, task_id, {})
            activity.update(phase="budget_paused", live=False, stop=view["stop"],
                            refusal=view["refusal"], pause_cause=view["pause_cause"], pause_reason=view["reason"]["text"])
            if state == "paused" and (finishing := _finishing_reviews(drive_root, row, task_id)):
                activity["finishing_reviews"] = finishing
    return activity


_LINEAGE_FIELDS = ("root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")


def _owner_inputs(row):
    """Owner census inputs, never a task's prompt, controls or model buffers."""
    fields = (*_LINEAGE_FIELDS, "id", "chat_id", "project_id", "queued_at", "started_at", "_attempt",
              "_is_direct_chat", "_presence_turn", "execution_owner")
    result = {key: row[key] for key in fields if key in row}
    if isinstance(meta := row.get("metadata"), dict):
        result["metadata"] = {key: meta[key] for key in (*_LINEAGE_FIELDS, "execution_transport") if key in meta}
    return result


def copy_activity_inputs(drive_root, *, direct_turns=None, availability=None, owners_only=False, note_waits=False,
                         authors=None, folder_waits=None):
    """Copy census inputs. ``owners_only`` (a history page's) samples Q first and opens stores after its release."""
    from ouroboros.lead_fact import running_route_inputs
    from ouroboros.post_task_checkpoint import post_task_model_waits
    from supervisor import queue as queue_mod
    from supervisor.owner_pause_control import warm_paused_member
    from supervisor.task_model_wait import connection_wait

    direct_rows = direct_turns
    if not owners_only:  # ordinary in-server census keeps its existing read order
        direct_rows = direct_turns if direct_turns is not None else _direct_turns_snapshot_safe(availability=availability)
        presence_rows = _presence_turns_snapshot_safe(drive_root, availability=availability, authors=authors,
                                                      listed={row.get("activity_id") for row in direct_rows})
    lane_rows = []
    try:
        with queue_mod._queue_lock:
            from supervisor.queue_publication import note_lane_waits

            if owners_only and direct_rows is None:
                from supervisor.conversation_lane import lane_turn_rows

                lane_rows = lane_turn_rows(queue_held=True)
            # Who keeps a queued root's lane now, noted as the tick notes it (a claim between ticks moves the revision).
            waits = note_lane_waits() if note_waits and not owners_only else {}
            pending_rows = [_owner_inputs(task) if owners_only else dict(task, lane_wait=waits.get(str(task.get("id") or "")))
                            for task in queue_mod.PENDING]
            fence_rows = {str(key): dict(value) for key, value in queue_mod.BUDGET_ROOT_FENCES.items()
                          if isinstance(value, dict)}
            running_rows = [
                (str(task_id), (_owner_inputs(meta.get("task") or {}) if owners_only else {**(meta.get("task") or {}), "_attempt": int(meta.get("attempt")
                    or (meta.get("task") or {}).get("_attempt") or 1),
                    "model_activity": (meta.get("active_llm_call") or {}).get("model_activity"),
                    "_queue_attempt": meta.get("attempt"),  # unlike _attempt above, never defaulted
                    "context_attempt": meta.get("context_attempt"), **running_route_inputs(meta),
                    "turn_phase": meta.get("turn_phase"), "_census_carrier": "worker" if meta.get(
                        "worker_id") is not None else "",
                    "_placement_folder_wait": (dict(meta.get("_placement_folder_wait") or {}) if folder_waits is None
                                               else folder_waits.get((str(task_id), meta.get("attempt")))),
                    "owner_wait": dict(meta.get("owner_wait") or {}),
                    # The live silence fact is the RUNNING row's, never its task's (silence_attention.observe).
                    "silence_attention": dict(meta.get("silence_attention") or {}),
                    "connection_wait": connection_wait(meta),
                    "_owner_pause_warm": warm_paused_member(meta)}) if isinstance(meta, dict) else {},
                 _epoch_or_zero(meta.get("started_at")) if isinstance(meta, dict) else 0.0)
                for task_id, meta in queue_mod.RUNNING.items()]
    except Exception:
        _gap(availability)
        pending_rows, fence_rows, running_rows = [], {}, []
    if owners_only:  # direct handles and Presence may consult their stores; Q is already released
        if direct_rows is None:
            direct_rows = _direct_turns_snapshot_safe(availability=availability, lane_rows=lane_rows)
        presence_rows = _presence_turns_snapshot_safe(drive_root, availability=availability, authors=authors,
                                                      listed={row.get("activity_id") for row in direct_rows})
    try:
        late_owners = [(owner.task_id, _owner_inputs(owner.task) if owners_only else owner.task, owner.attempt,
                        {} if owners_only else owner.snapshot()["model_waits"]) for owner in post_task_model_waits(drive_root)]
    except Exception:
        _gap(availability)
        late_owners = []
    if owners_only:
        activity_keys = ("activity_id", "chat_id", "project_id", "project_name", "parent_task_id", "root_task_id",
                         "kind", "phase", "executor", "cancelable", "presence_pause")
        direct_rows = [{key: row[key] for key in activity_keys if key in row} for row in direct_rows]
        presence_rows = [(tid, _owner_inputs(row)) for tid, row in presence_rows]
        fence_rows = {tid: {"cause": row.get("cause")} for tid, row in fence_rows.items()}
    return direct_rows, pending_rows, fence_rows, running_rows, late_owners, presence_rows


def _chat_activities_snapshot_safe(drive_root: Any, task_bindings: Any = None, *, direct_turns=None, availability=None,
                                  decision_owners=None, owners_only: bool = False, question_details: bool = True,
                                  work_facts=None, park_clock=None, copied=None, synthesis=None, authors=None,
                                  folder_waits=None, spent=None, question_reads=None) -> list:
    """Copy live owners first, then read their control/phase facts in one store transaction. ``spent``: whether a
    payer's limit is reached, as the caller has already read it. ``question_reads``: see ``_row_details``."""
    from ouroboros.store_hot_facts import snapshot

    direct_rows, pending_rows, fence_rows, running_rows, late_owners, presence_rows = copied if copied is not None else (
        copy_activity_inputs(drive_root, direct_turns=direct_turns, availability=availability,
                             owners_only=owners_only, note_waits=work_facts is not None, authors=authors,
                             folder_waits=folder_waits))
    if not owners_only:
        from supervisor.month_return import told_when

        pending_rows = told_when(pending_rows, spent)
    owners = [(str(row.get("activity_id") or ""), row) for row in direct_rows]
    owners += [(str(row.get("id") or ""), row) for row in pending_rows]
    owners += [(tid, row) for tid, row, _started in running_rows]
    owners += [(tid, row) for tid, row, _attempt, _waits in late_owners]
    owners += [(tid, {}) for tid in fence_rows]
    owners += presence_rows
    from ouroboros.gateway.work_projection import WorkBindings

    if isinstance(task_bindings, WorkBindings):
        # Use this very copy, outside Q. A second queue look could name a different set of actors.
        task_bindings.include(key for tid, row in owners
                              for key in (tid, row.get("parent_task_id"), row.get("root_task_id")))
        if task_bindings.failed:
            _gap(availability)
    requests = []
    for tid, row in owners:
        root = row.get("budget_drive_root") or drive_root
        requests.extend(((drive_root, tid), (root, tid), (root, str(row.get("root_task_id") or tid))))
    with nullcontext() if owners_only else snapshot(requests):  # which work is current needs no per-row control facts
        return _chat_activities_snapshot(drive_root, task_bindings, direct_rows, pending_rows, fence_rows,
                                         running_rows, late_owners, availability, decision_owners, owners_only,
                                         question_details, work_facts, presence_rows, park_clock, synthesis=synthesis,
                                         question_reads=question_reads)


def _presence_turns_snapshot_safe(drive_root: Any, *, availability=None, listed=frozenset(), authors=None) -> list:
    """``(task_id, row)`` of each live inline Presence turn of ``authors`` (``resolved_presence_turns``): owners no
    queue map or direct registry holds. One whose room or facts this read cannot know is a gap, never an absence,
    unless the census lists it (``listed``: a carried turn's lane row; its author starts in its carrier). In a whole
    reading it wrote nothing yet: its first write, or its end in the revision's ``authors``, ends the gap (``_gap``)."""
    from ouroboros.conversation_lease import resolved_presence_turns

    observed = resolved_presence_turns(drive_root, authors)
    rows = [(fact["task_id"], fact["row"]) for fact in observed["roots"] if fact["row"]]
    unknown = [fact for fact in observed["roots"] if not fact["row"] and fact["task_id"] not in listed]
    if not observed["complete"] or unknown:
        _gap(availability, explained=observed["complete"])
    return rows


def _moved_text_pausable(bindings: dict, task_id: Any, *, started: bool, executor: str = "", metadata: Any = None) -> bool:
    """A moved text Presence turn takes its Project's lifecycle (#2566): started (its stack is what Pause and Restart
    save), bound to a Project it was not born in, never a live call (its ``inline_call`` carrier or its
    ``execution_transport``). The work's own fact, through a warm Pause too; ``work_status.controls_for`` gates each action."""
    from ouroboros.gateway.work_projection import durable_binding
    from ouroboros.task_carrier import is_live_call

    binding = durable_binding({}, task_id, bindings)  # Only the turn's own move opens Pause.
    return bool(started and binding and binding.get("project_id")
                and not is_live_call({"execution_owner": {"executor": executor}, "metadata": metadata}))


def _mark_carried_presence(drive_root: Any, activities: list, bindings: dict, work_facts: Any, owners_only: bool) -> None:
    """Every Presence activity the conversation lane carries (its lane row among the direct rows): that RUNNING row is
    the Stop door's target from admission (``cancelable``), its work says a recorded Stop until the Stop takes it
    (``cancel_pending``), as an in-process author's does, and a moved text turn says so (``presence_pause``)."""
    from ouroboros.cancel_intents import cancel_pending

    for activity in activities:
        if activity.get("kind") != "presence":
            continue
        task_id = str(activity.get("activity_id") or "")
        activity["cancelable"] = True
        if _moved_text_pausable(bindings, task_id, started=activity.get("phase") != "preparing",
                                executor=str(activity.get("executor") or "")):
            activity["presence_pause"] = True
        if work_facts is not None and not owners_only:
            work_facts.setdefault(task_id, {}).update({"running": True, "cancel_pending": bool(cancel_pending(drive_root, task_id))})


def _panic_recovery(activities, work_facts):
    """Use own holds before room/root filters; verified room fields are joined separately."""
    rows, complete = [], True
    for activity in activities:
        task_id = activity["activity_id"]
        facts = work_facts.get(task_id) or {}
        if "panic_hold_id" not in facts:
            continue
        close = activity.get("close_expired")
        if facts.get("deadline_expired") and not close:  # Main's deadline row (Stop), never a Resume choice
            complete = complete and not facts.get("close_unconfirmed")  # nothing confirmed its Close either way
            continue
        token = facts["panic_hold_id"]
        if not token:
            complete = False  # a known Panic hold without durable occurrence identity
            continue
        rows.append({"task_id": task_id, "panic_hold_id": token,
                     **({"close_expired": close} if close else {}),
                     "task_name": str(activity.get("task_name") or activity.get("suggested_name")
                                      or facts.get("title") or task_id),
                     **({"root_task_id": activity["root_task_id"]} if activity.get("root_task_id") else {})})
    rows.sort(key=lambda row: bool(row.get("root_task_id") and row["root_task_id"] != row["task_id"]))
    return rows, complete


def _census_is_root(task_id: str, row: Dict[str, Any], availability: Any) -> bool:
    from ouroboros.task_results import resolve_task_lineage

    try:
        return bool(resolve_task_lineage(
            task_id,
            metadata=row.get("metadata"),
            root_task_id=row.get("root_task_id"),
            parent_task_id=row.get("parent_task_id"),
            delegation_role=row.get("delegation_role"),
            original_task_id=row.get("original_task_id"),
            timeout_retry_from=row.get("timeout_retry_from"),
        )["is_root_task"])
    except Exception:
        _gap(availability, explained=True)  # pure over the copied row: the same row answers the same
        return False

def _expired_parks(drive_root, activities, parks, park_clock, work_facts) -> None:
    """Past the row's own hard deadline every Resume refuses ``deadline_passed``: it says Deadline expired and keeps the
    Stop the census granted. A queued park or answered root (``late``) may carry exactly ``expired_park_close.observe``'s
    Close offer; neither a warm park (its worker owns its settlement) nor a row whose control was not read (``unread``:
    only its copied deadline is known) gets one. A Close the reading could neither offer nor withhold for a confirmed
    reason is ``close_unconfirmed``, never a whole Panic list (#4788): ``True`` is read again, ``"damaged"`` is a stored
    record's own defect and stands until a write."""
    from supervisor import queue
    from supervisor.expired_park_close import observe

    by_id = {str(activity.get("activity_id") or ""): activity for activity in activities}
    closures: Dict[Any, Any] = {}  # this publication's memo: one custody read per tree, one queue copy
    for task_id, mode in parks.items():
        late, door = mode == "late", mode in {"pending", "late"}
        damaged = False
        try:  # the door reads the live queue of this same data root; any other root has no door here
            same = door and pathlib.Path(queue.DRIVE_ROOT).resolve() == pathlib.Path(drive_root).resolve()
            seen = observe(queue, task_id, late=late, now=park_clock[0], closures=closures) if same else {}
        except Exception as exc:
            log.debug("The expired park of %s was not observed; its Close is withheld", task_id, exc_info=True)
            damaged = isinstance(exc, TaskDocumentDecodeError)
            seen = {"unread": True}
        if (seen.get("unread") or seen.get("unconfirmed")) and work_facts is not None:
            work_facts.setdefault(task_id, {})["close_unconfirmed"] = "damaged" if damaged else True
        if late:  # an answered root's deadline lives on its own record, which only the door reads
            if seen.get("limit") is not None:
                park_clock[1].append(seen["limit"])
            if seen.get("limit") is None or seen["limit"] > park_clock[0]:
                continue
        activity = by_id.get(task_id)
        if activity is None:
            continue
        activity["can_resume"] = False
        if seen.get("offer"):
            activity["close_expired"] = seen["offer"]
        elif work_facts is not None:
            work_facts.setdefault(task_id, {})["deadline_expired"] = True


def _fold_running_direct_row(act: Optional[dict], row: Dict[str, Any], work_facts: Any, task_id: str) -> None:
    """Fold RUNNING route/tier facts, executor and queue custody onto an already-listed direct activity row."""
    from ouroboros.usage_origin import payer_root

    if act is not None:
        from ouroboros.lead_fact import lead_processing_fields
        from ouroboros.task_carrier import carrier_executor, is_live_call

        if not act.get("executor") and (executor := carrier_executor(row)):
            act["executor"] = executor
        if act.get("presence_pause") and is_live_call(row):
            act.pop("presence_pause", None)
        if route_facts := lead_processing_fields(row.get("lead"), row):
            act.update(route_facts)
        if act.get("phase") == "preparing" and (hold := row.get("_placement_folder_wait")):
            act["project_admission_hold"] = hold  # only the live census; no queue/recovery or wait-tool authority
    if work_facts is not None:
        entry = work_facts.setdefault(task_id, {})
        entry["queue_custodied"] = True
        if act and act.get("phase") in {"budget_paused", "budget_pausing"} and (payer := payer_root(row)):
            entry["model_payer_root"] = payer
        if type(attempt := row.get("_queue_attempt")) is int and attempt >= 0:
            entry["queue_attempt"] = attempt  # observed RUNNING ordinal, not the physical attempt or a display default
        if row.get("_presence_turn"):
            entry["_presence_turn"] = True
        entry.update({key: row[key] for key in ("silence_attention", "connection_wait") if row.get(key)})  # RUNNING's own


def _chat_activities_snapshot(drive_root, task_bindings, direct_rows, pending_rows, fence_rows,
                              running_rows, late_owners, availability, decision_owners, owners_only,
                              question_details=True, work_facts=None, presence_rows=(), park_clock=None, *, synthesis=None,
                              question_reads=None) -> list:
    """Combine direct turns, managed roots and live inline Presence in one list.

    Leave ``active_direct_turns`` unchanged for compatibility. Managed phases come from
    ``queue_control`` and the actor's post-task checkpoint.

    The actors' own bindings place activities in their current rooms after conversion,
    leaving source rows in their original chats. ``origin_bound`` only gates conversion. A post-task
    wait uses the task row's own ``_is_direct_chat``, so an answered direct turn stays direct.

    ``owners_only`` gives room history the same owners and rooms without per-row phase, pause
    or question reads. ``question_details=False`` skips optional Project/question detail but keeps
    phases, fences, waits and current result facts. ``work_facts`` gives the work projection each
    row's omitted queue data (``_raw_work_facts``). Read failures leave gaps, not exceptions.
    """
    activities = [dict(row) if owners_only else _direct_activity_pause_projection(drive_root, row, availability)
                  for row in direct_rows]
    by_id = {str(row.get("activity_id") or ""): row for row in activities if row.get("activity_id")}
    census_ids = set(by_id)
    if work_facts is not None and not owners_only:
        # Affirmative queue custody is stamped below only for rows present in PENDING/RUNNING.
        for tid in census_ids:
            work_facts.setdefault(tid, {})["queue_custodied"] = False
    bindings = task_bindings if task_bindings is not None else {}
    _mark_carried_presence(drive_root, activities, bindings, work_facts, owners_only)
    parks: Dict[str, str] = {}  # past the hard deadline (pending, warm) or answered roots (late): the door offers Close
    try:
        def _activity(task_id: str, row: Dict[str, Any], phase: str, started_at: float, *, root: bool = True,
                      can_resume: bool = False, owner_resumed: bool = False, live: bool = False,
                      view: Optional[dict] = None, park: str = "") -> Dict[str, Any]:
            from ouroboros.project_admission import project_hold_fact
            from ouroboros.project_naming import derived_run_name
            from ouroboros.store_hot_facts import read_invalid
            from ouroboros.task_activity_facts import card_facts
            from ouroboros.work_stop import parked_stop_view
            from ouroboros.lead_fact import lead_processing_fields

            # The census wire uses 0 for a missing address. Only an explicit 0 proves a hidden action.
            if question_reads is not None and row.get("project_id") and row.get("chat_id") is None:
                question_reads.setdefault("unaddressed", set()).add(task_id)
            if phase == "unknown":  # explained (``_gap``) only by an authority read as invalid (``read_invalid``)
                _gap(availability, explained=read_invalid(drive_root, task_id, row))
            if phase in {"budget_paused", "budget_pausing"}:
                # A queue row's view comes with its control (``queue_control``); an answered root's is read here.
                view = view or parked_stop_view(drive_root, row, task_id, {} if owner_resumed else fence_rows.get(
                    str(row.get("root_task_id") or task_id), {}), owner_resumed=owner_resumed)
                if phase == "budget_pausing" and not live:
                    phase = "budget_paused"
            facts = (work_facts or {}).get(task_id, {})
            panic = "panic_hold_id" in facts  # a pending member's own hold, regardless of its composed stop
            inspect_park = not owner_resumed and (park and phase == "budget_paused" or park == "unread") \
                and (park == "late" or not (view or {}).get("waiting"))  # a wait releases itself, no Resume
            if park_clock is not None and (panic or inspect_park):
                from ouroboros.deadline_utils import task_deadline

                try:
                    if park == "late":  # an answered root's hard limit lives on the door's own record
                        parks[task_id] = park
                    elif (deadline := task_deadline(row)) is not None:
                        limit = deadline.timestamp()
                        park_clock[1].append(limit)
                        if limit <= park_clock[0]:
                            if panic:  # known from the copied row even if a later read aborts the Close pass
                                facts["deadline_expired"] = True
                                can_resume = False
                            if inspect_park:
                                parks[task_id] = park
                except Exception:
                    log.debug("Parked deadline control unavailable for %s", task_id, exc_info=True)
            return {
                "activity_id": task_id,
                **(lead_processing_fields(row.get("lead"), row, queued=phase == "queued") if root and not owners_only else {}),
                "detached": card_facts(row)["detached"],
                "chat_id": int(row.get("chat_id") or 0),
                "project_id": str(row.get("project_id") or ""),
                "client_message_id": "",
                # A moved Presence turn's saved work is the queue's, never a direct owner chat (its origin flag stays).
                "kind": "direct_chat" if row.get("_is_direct_chat") and not row.get("_presence_turn") else "managed_task",
                "phase": phase,
                **({"suggested_name": name} if (name := derived_run_name(row)) else {}),
                # Cancel stops a lineage-resolved root (``ChatOutbound.cancelable``); Resume is the
                # parked row's own release rule (``work_stop.current_stop``).
                "can_resume": bool(can_resume), "cancelable": bool(root),
                **({"pause_cause": view["pause_cause"], "pause_reason": view["reason"]["text"], "stop": view["stop"], "refusal": view["refusal"],
                    "live": live} if view else {}),
                **({"finishing_reviews": finishing} if phase == "budget_paused" and (
                    finishing := _finishing_reviews(drive_root, row, task_id)) else {}),
                "started_at": started_at,
                "task_attempt": int(row.get("_attempt") or 1),
                **{key: row[key] for key in ("timeout_retry_from", "original_task_id") if row.get(key)},
                # Children belong to the work and decision projections; only roots enter the public census.
                **({} if root else {key: row[key] for key in ("parent_task_id", "root_task_id", "delegation_role")
                                    if row.get(key)}),
                **({"model_waits": row["model_waits"]} if row.get("model_waits") else {}),
                **({"model_activity": row["model_activity"]} if row.get("model_activity")
                   and row["model_activity"].get("task_attempt") == int(row.get("_attempt") or 1) else {}),
                **({"context_attempt": row["context_attempt"]} if isinstance(row.get("context_attempt"), dict)
                   and row["context_attempt"].get("task_attempt") == int(row.get("_attempt") or 1) else {}),
                # The pooled worker and start step belong to this member's own RUNNING row.
                **({"carrier": row["_census_carrier"]} if row.get("_census_carrier") else {}),
                **({"turn_phase": str(row["turn_phase"])} if row.get("turn_phase") else {}),
                **({"project_admission_hold": project_hold_fact(row)}
                   if row.get("_project_admission_restore_hold") else {}),
            }

        from ouroboros.work_stop import archive_source_state, owner_fence_state, queue_control

        registries = SimpleNamespace(PENDING=pending_rows, BUDGET_ROOT_FENCES=fence_rows, DRIVE_ROOT=drive_root,
                                     RUNNING={task_id: {"task": row} for task_id, row, _started in running_rows})
        active_roots = set()  # logical roots represented by the current physical queue actors
        for row in pending_rows:
            task_id = str(row.get("id") or "")
            if task_id:
                root = _census_is_root(task_id, row, availability)
                if root:
                    census_ids.add(task_id)
                    active_roots.add(str(row.get("root_task_id") or task_id))
                if owners_only:
                    activities.append(_activity(task_id, row, "queued", _epoch_or_zero(row.get("queued_at")), root=root))
                    continue
                try:
                    control = queue_control(drive_root, row, fence_rows)  # the mind's readers read it alike
                    phase, interrupted, view = control["phase"], control["owner_resumed"], control["view"]
                    resume = interrupted or (phase in {"budget_paused", "budget_pausing"} and _pending_resume_available(
                        registries, row, owner_paused=(fence_rows.get(str(row.get("root_task_id") or task_id)) or {}).get(
                            "cause") == "owner_pause" or owner_fence_state(drive_root, row, task_id) == "paused"))
                    resume = resume and archive_source_state(row) != "waiting"  # its source is not saved yet
                except Exception:
                    log.debug("Pending-activity controls unavailable for %s", task_id, exc_info=True)
                    phase, interrupted, view, resume = "unknown", False, None, False
                if work_facts is not None:
                    work_facts[task_id] = {**_raw_work_facts(row, pending=True, view=view), "queue_custodied": True}
                activities.append(_activity(task_id, row, phase, _epoch_or_zero(row.get("queued_at")), root=root,
                                            can_resume=resume, owner_resumed=interrupted, view=view,
                                            park={"budget_paused": "pending", "unknown": "unread"}.get(phase, "")))
        from ouroboros.post_task_checkpoint import post_task_synthesis_in_flight
        from ouroboros.gateway.work_projection import tree_review_reads
        from ouroboros.store_hot_facts import read_invalid
        for task_id, row, started_at in running_rows:
            if task_id in census_ids:  # a conversation turn the lane carries is already its own direct row,
                if not owners_only:
                    _fold_running_direct_row(by_id.get(task_id), row, work_facts, task_id)
                continue
            if task_id:
                root = _census_is_root(task_id, row, availability)
                if root:
                    census_ids.add(task_id)
                    active_roots.add(str(row.get("root_task_id") or task_id))
                if owners_only:
                    activities.append(_activity(task_id, row, "working", started_at, root=root))
                    continue
                control = queue_control(drive_root, row, fence_rows, running=True)
                phase = control["phase"]
                if phase == "running":
                    phase = "finalizing" if _managed_task_finalizing(drive_root, task_id) else "working"
                activities.append(_activity(task_id, row, phase, started_at, root=root,
                                            live=not row.get("_owner_pause_warm"), view=control["view"],
                                            park="warm" if row.get("_owner_pause_warm") else ""))
                if work_facts is not None:  # whether a settling Pause's member still executes, or waits parked warm
                    warm = {"owner_pause_warm": True} if row.get("_owner_pause_warm") else {}
                    work_facts[task_id] = {**_raw_work_facts(row, view=control["view"]), "running": not warm,
                                           "queue_custodied": True, **warm}
        for task_id, row in presence_rows:
            # A live inline Presence turn is a root no queue map or registry holds: it is listed at its own room
            # (the binding loop below re-homes a moved one) with the one door it has, Stop (``work_status``),
            # which only its first durable write opens: until then it is preparing and not cancelable. A recorded
            # Stop stays pending until its runner's next stop check, however long a model round holds it: its work
            # says so (``cancel_pending``, a work fact; the census row keeps the frozen contract's shape).
            if task_id not in census_ids:
                census_ids.add(task_id)
                started = bool(row.get("execution_owner"))
                pausable = _moved_text_pausable(bindings, task_id, started=started, metadata=row.get("metadata"))
                activities.append({**_activity(task_id, row, "working" if started else "preparing",
                                               _epoch_or_zero(row.get("started_at"))),
                                   "kind": "presence", "cancelable": started, **({"presence_pause": True} if pausable else {})})
                if work_facts is not None:
                    from ouroboros.cancel_intents import cancel_pending

                    work_facts[task_id] = {**_raw_work_facts(row), "running": True, "queue_custodied": False,
                                           "cancel_pending": bool(started and not owners_only
                                                                  and cancel_pending(drive_root, task_id))}
        visible = {row["activity_id"]: row for row in activities}
        phase_read_failed = False
        for root_id, latch in fence_rows.items():
            # A paused root stays Done while its upkeep ends and unsent review preparation waits for Resume.
            if latch.get("cause") != "owner_pause" or root_id in visible:
                continue
            facts = _task_hot_facts(drive_root, root_id)  # the body only for a root shown below (its row)
            members = any(str(item.get("root_task_id") or "") == root_id for item in pending_rows) or any(
                str(item.get("root_task_id") or "") == root_id for _tid, item, _at in running_rows)
            try:
                reviews = tree_review_reads(drive_root, root_id)  # the tree census's review questions, one read
                if root_id in active_roots and not (
                        facts.get("unavailable") or facts.get("finalizing")
                        or (post_task_synthesis_in_flight(drive_root, root_id) if synthesis is None
                            else root_id in synthesis) or reviews()):
                    continue  # the logical fence alone is no second actor; genuine late work stays
                phase, extra = _answered_root_phase(drive_root, root_id, facts, reviews, members, synthesis=synthesis)
            except Exception as exc:
                # A second read of the root cannot explain a failed review or fence observation.
                log.debug("Answered root phase unavailable for %s", root_id, exc_info=True)
                damaged = isinstance(exc, TaskDocumentDecodeError)
                phase_read_failed |= not damaged
                _gap(availability, explained=damaged)
                continue
            if not phase or phase == "unknown":
                if phase == "unknown":  # its row or fence was not read, which no damage of its body explains
                    _gap(availability, explained=read_invalid(drive_root, root_id, {}))
                continue
            stored = _task_activity_facts(drive_root, root_id)
            if question_reads is not None and stored.get("unavailable") and not stored.get("invalid"):
                question_reads["unread"] = True
            row = dict(stored.get("row") or {})
            visible[root_id] = _activity(root_id, row, phase, _epoch_or_zero(row.get("queued_at")),
                                         live=bool(extra.get("running")), park="late" if not extra else "")
            if work_facts is not None and extra:  # its late work still runs, or only what nobody can confirm holds it
                work_facts[root_id] = {**_raw_work_facts(row), **extra}
            census_ids.add(root_id)
            activities.append(visible[root_id])
        for task_id, task, attempt, waits in late_owners:
            census_ids.add(task_id)
            if work_facts is not None:
                work_facts.setdefault(task_id, _raw_work_facts(task))
            if task_id in visible:
                # A Pause ending the late phase stays "pausing", never back to finalizing.
                pausing = visible[task_id]["phase"] in {"budget_pausing", "budget_paused"}
                visible[task_id].update(model_waits=waits, task_attempt=attempt,
                                              **({} if pausing else {"phase": "finalizing"}))
            else:
                row = {**task, "model_waits": waits}
                activities.append(_activity(task_id, row, "finalizing", _epoch_or_zero(row.get("queued_at")),
                                            root=_census_is_root(task_id, task, availability)))
        if park_clock is not None and parks:
            if phase_read_failed:  # Keep copied deadlines without offering Close. Late deadlines need their own read.
                parks = {tid: "unread" if mode == "pending" else mode for tid, mode in parks.items()}
            _expired_parks(drive_root, activities, parks, park_clock, work_facts)
    except Exception:
        _gap(availability)
        log.debug("Managed-activity snapshot unavailable for /api/state", exc_info=True)
    # Bindings are already the gateway's {project_id, chat_id} projection.
    # Apply them to every copied activity before resolving Project questions.
    # A DURABLE binding re-homes a converted card; an origin-bound one is a
    # convert-gate fact only (#902) — that task was never bound, and its chat
    # rows are still where it was started, so moving its live card into the
    # project room would strand the card from its own history.
    from ouroboros.gateway.work_projection import WorkBindings, durable_binding

    owners_by_id = {row["activity_id"]: row for row in activities}
    for activity in activities:
        task_id = activity["activity_id"]
        binding = durable_binding(activity, task_id, bindings)
        if isinstance(bindings, WorkBindings) and task_id in bindings.unplaced:
            _gap(availability)
            continue  # Keep the actor and its controls, without borrowing another owner's room.
        if binding is None and not activity.get("project_id"):
            binding = next((owners_by_id[key] for key in (activity.get("parent_task_id"), activity.get("root_task_id"))
                if key in owners_by_id and owners_by_id[key].get("project_id")), None)
        if isinstance(binding, dict) and not binding.get("origin_bound"):
            for key in ("chat_id", "project_id", "project_name"):
                if binding.get(key):
                    activity[key] = binding[key]
    if owners_only:
        return [row for row in activities if row.get("activity_id") in census_ids]
    queue_actors = {str(row.get("id") or ""): (row, row.get("_attempt")) for row in pending_rows}
    queue_actors.update({tid: (row, row.get("_queue_attempt")) for tid, row, _ in running_rows})
    _row_details(drive_root, activities, queue_actors, question_details, work_facts, question_reads)
    if decision_owners is not None:
        decision_owners.extend(activities)  # waits belong to their emitting owner, including children
    return [row for row in activities if row.get("activity_id") in census_ids]


def _row_details(drive_root: Any, activities: list, queue_actors: dict, question_details: bool, work_facts: Any,
                 question_reads: dict | None) -> None:
    """Keep the work and wait facts even without a room. The state publisher joins them to its
    questions and actions after SQLite. Standalone censuses finish the rows here."""
    from ouroboros.gateway.main_decisions import activity_questions
    from ouroboros.project_dialogue import owner_wait_projection
    from ouroboros.task_activity_facts import merge_activity_display

    details = []
    for activity in activities:
        task_id = activity.get("activity_id")
        actor = queue_actors.get(task_id)
        try:
            facts = _task_activity_facts(drive_root, str(task_id or ""))
            merge_activity_display(activity, facts, actor)
            _own_attempt(activity, facts, actor, work_facts)
            if not question_details:
                continue
            wait, quiz = facts.get("owner_wait", {}), facts.get("quiz", {})
            if quiz_id := wait.get("quiz_id"):
                activity["owner_wait"] = {**owner_wait_projection(quiz_id, wait, quiz), "quiz_id": str(quiz_id),
                                          "quiz_state": quiz.get("state", "unknown")}
        except Exception:
            log.debug("Required-question activity detail unavailable", exc_info=True)
            facts = {"unavailable": True}
        if facts.get("unavailable") or facts.get("wait_unavailable"):
            activity["required_question_unavailable"] = True
        if facts.get("unavailable") and not facts.get("invalid") and question_reads is not None:
            question_reads["unread"] = True
        if question_details:
            details.append((activity, facts))
    if details and question_reads is None:
        activity_questions(drive_root, details)
    elif details:
        question_reads["details"] = details


def current_work_in_room(drive_root: Any, task_bindings: Any, matches: Callable[[Any, dict], bool], *, copied=None) -> list:
    """Census roots a recent history page addresses as current work of its room.

    An answered root whose late work alone remains (the answer stays; its upkeep or a
    deferred review is still open) is not current conversation: its card stays beside
    its delivered answer and Activity offers that work's controls, so it is never
    re-addressed at the end of a page that no longer holds its own rows. Only this room's
    owners pay for their facts: the census of every room's work stays with ``/api/state``."""
    from ouroboros.gateway.history_live import LIVE

    live = LIVE.get()
    synthesis = None if live is None else {tid for path, tid in live["synthesis"] if path == str(pathlib.Path(drive_root).resolve())}
    in_room = [str(row["activity_id"]) for row in _chat_activities_snapshot_safe(
                   drive_root, task_bindings, owners_only=True, copied=copied, synthesis=synthesis)
               if row.get("activity_id") and row.get("chat_id") is not None
               and matches(row["chat_id"], {**row, "task_id": row["activity_id"]})]
    return [task_id for task_id in in_room if not _answer_stored(_task_hot_facts(drive_root, task_id).get("late_phase"))]


def _production(request: Request, direct: Optional[tuple], checkout: Optional[tuple], authors: Any,
                folder_waits: dict, model_catalog: tuple) -> Dict[str, Any]:
    """One census and one page, independent of which reader asked first."""
    from ouroboros.gateway.state_addresses import placement_revision
    from ouroboros.gateway.state_publication import produced_fields

    try:
        placement = placement_revision(request_drive_root(request))  # before the census, never ahead of its evidence
    except Exception:
        log.debug("Placement revision unavailable", exc_info=True)
        placement = None
    snap = _state_snapshot(request, direct=direct, checkout=checkout, authors=authors,
                           folder_waits=folder_waits, model_catalog=model_catalog)
    compact = {"view": "compact", "placement_revision": placement,
               "project_messages_revision": snap["project_messages_revision"],
               "project_listable_count": snap["project_listable_count"]}
    kept = ("roots", "jobs", "member_run_activity",
            "panic_recovery_complete", "census_reusable", "park_clock_range", "builtin_revision")
    return {"fields": produced_fields(snap), "compact": compact, **{name: snap[name] for name in kept}}


async def api_state(request: Request) -> Response:
    """``StateResponse``, never stored: an open page compares ``served_ui.revision``, an older one ``sha``, to spot a new build.

    Both views share the same census. Only older readers ask for the full reservation set
    and bindings map. A matching ``bindings_since`` suppresses just that map."""
    from ouroboros.gateway.state_publication import AGE_HEADER, GENERATION_HEADER, live_fields, publisher, response_body

    try:
        ready = _state_attr(request, "supervisor_ready_event")
        supervisor_error = _state_attr(request, "get_supervisor_error")
        compact = request.query_params.get("view") == "compact"
        publication = await publisher(getattr(request.app, "state", None), request_drive_root(request)).current(
            lambda *observed: _production(request, *observed),
            tasks_ready=bool(ready is not None and ready.is_set()),
            supervisor_failed=bool(callable(supervisor_error) and supervisor_error()), builtin_dir=_builtin_dir(request),
            legacy=not compact)
        live = live_fields(request, publication)
        if compact:
            body = response_body(publication, live, compact=True, since="")
        else:
            body = await asyncio.to_thread(response_body, publication, live, compact=False,
                                           since=request.query_params.get("bindings_since", ""))
        response = Response(body, media_type="application/json", headers={
            GENERATION_HEADER: str(publication.generation),
            AGE_HEADER: f"{max(0.0, time.time() - publication.published_at):.3f}"})
    except Exception as exc:
        response = json_exception(exc)
    response.headers["Cache-Control"] = "no-store"
    return response


def _task_bindings_safe(request: Request | str, *, availability=None) -> dict:
    """The older interface's full list of moves. A Project scope alone is no move.
    A failed read has no revision, so callers keep the map they already have."""
    try:
        from ouroboros.projects_registry import all_task_project_bindings

        root = request if isinstance(request, str) else request_drive_root(request)
        return all_task_project_bindings(root, strict=True)
    except Exception:
        _gap(availability)
        return {}


__all__ = ["api_contract", "api_health", "api_state"]
