"""The mind's hands on its own disk: Storage -> Free, asked from a task (owner Q3 = A, 05.11.2026).

The Runtime section's ``storage`` fact gives the mind free space, what every retirer holds and why, and what
the last passes released (``context_runtime_facts.storage_fact``). A control event asks the Dashboard's Free
owner to apply the same liveness, custody and Keep checks at zero retention wait. Exact removals and passive
pages have their own wire form. Observing a request's reply never emits another event.

``propose_payload_release`` only PROPOSES: exact heavy files a finished task keeps, with their meaning and loss
and the report, method and result that stay (``payload_release.propose``). The owner alone releases them, in
Storage -> Free's by-hand form; no tool of the mind confirms a loss.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid

from ouroboros.tools.registry import ToolContext, ToolEntry

RECEIPT_POLL_SEC = 0.5  # how often the receipt row is read while the tool waits (transport pacing, not judgment)
WAIT_SEC_MAX = 300  # the longest one tool call waits for the receipt; a longer run reports as still running
_OMITTED = object()  # a supplied null is not omission


def _free_storage(ctx: ToolContext, dry_run=_OMITTED, wait_sec: int = 90, *, plan_id=_OMITTED, items=_OMITTED,
                  cursor=_OMITTED, limit=_OMITTED, version=_OMITTED, request_id=_OMITTED) -> str:
    from ouroboros import store
    from ouroboros.presence_authority import presence_ceiling_allows_tool, presence_ceiling_from_context
    from ouroboros.storage_free_receipts import read_receipt, valid_request_id
    from ouroboros.storage_free_view import REQUEST_PAGE_SIZE, plan_request_refusal
    from ouroboros.tool_access_paths import canonical_data_root
    from ouroboros.tool_access_roots import scoped_read_actor
    from ouroboros.tools.control_events import _emit_control_event
    from ouroboros.utils import utc_now_iso

    def refuse(reason, note):
        return json.dumps({"ok": False, "status": "refused", "reason": reason,
                           "note": "No Storage request was sent. " + note})

    selected = {key: value for key, value in {"plan_id": plan_id, "items": items, "cursor": cursor,
                "limit": limit, "version": version}.items() if value is not _OMITTED}
    lookup = request_id is not _OMITTED
    if (dry_run is not _OMITTED and (selected or lookup)) or (lookup and selected):
        fields = [*selected, *(["dry_run"] if dry_run is not _OMITTED else []), *(["request_id"] if lookup else [])]
        return refuse("selection_conflict", f"Conflicting fields: {', '.join(fields)}. For a preview, pass dry_run=true alone. "
                      "For a page or exact selection, omit dry_run and request_id. To read a reply, pass only request_id.")
    if dry_run is not _OMITTED and type(dry_run) is not bool:
        return refuse("bad_dry_run", "dry_run must be a Boolean. Pass true to preview; omit it with selectors.")
    if type(wait_sec) is not int:
        return refuse("bad_wait", f"wait_sec must be an integer. Omit it or pass seconds from 0 to {WAIT_SEC_MAX}.")
    actor = scoped_read_actor(ctx)
    if actor == "unverified_place" or (actor != "root" and (selected or lookup)):
        return refuse("access_blocked", "This caller cannot use this form. Ask in Main to inspect the plan or receipt.")
    if actor == "place":
        ceiling = presence_ceiling_from_context(ctx)
        if ceiling is None or not presence_ceiling_allows_tool(ceiling, "free_storage"):
            return refuse("access_blocked", "This Place has no grant for free_storage. Ask in Main.")
    # The registry still owns admission to the legacy whole-pool form for children.
    root = canonical_data_root(ctx)
    paging = bool(selected) and "items" not in selected
    if lookup:
        if not valid_request_id(request_id):
            return refuse("bad_request_id", "Invalid request_id. Copy the ID from the original reply; do not repeat the removal.")
        transport = "readback"
    else:
        request_id = uuid.uuid4().hex
        if selected:
            request = {"action": "page" if paging else "remove", **selected}
            if reason := plan_request_refusal(request):
                if reason == "view_changed":
                    if "version" not in request:
                        return refuse(reason, f"cursor={cursor} needs the version from the same page. Omit cursor to start over.")
                    return refuse(reason, "Use the nonblank version from the same page. To read the first page, pass plan_id alone.")
                return refuse(reason, {
                    "preview_outdated": "plan_id must be a nonblank string. Use receipt.page.plan from the held preview.",
                    "unknown_item": "items must be an array of nonblank ordinary IDs copied from the plan's pages.",
                    "nothing_selected": "items is empty. Pass the exact ordinary IDs to remove, or omit items to read a page.",
                    "bad_view": f"cursor must be a nonnegative integer; limit must be an integer from 1 to {REQUEST_PAGE_SIZE}.",
                    "selection_conflict": "Omit cursor and limit when sending items. To read a page, omit items.",
                }[reason])
            event = {"type": "free_storage_plan", "request": request}
        else:
            event = {"type": "free_storage", "dry_run": dry_run is True}
        transport = _emit_control_event(ctx, {**event, "request_id": request_id,
                                              "task_id": str(getattr(ctx, "task_id", "") or ""), "ts": utc_now_iso()})
    allowance = max(0, min(wait_sec, WAIT_SEC_MAX))
    deadline = time.monotonic() + (min(allowance, RECEIPT_POLL_SEC) if lookup else allowance if transport == "live" else 0)
    while True:
        try:
            read_wait = max(0, min(RECEIPT_POLL_SEC, deadline - time.monotonic()))
            receipt, unreadable = read_receipt(root, request_id, wait_sec=read_wait) or {}, False
        except (OSError, ValueError, store.StoreError, sqlite3.Error):
            receipt, unreadable = {}, True
        if lookup or receipt or time.monotonic() >= deadline:
            break
        time.sleep(min(RECEIPT_POLL_SEC, max(0, deadline - time.monotonic())))
    return _free_answer(receipt, request_id, transport, unreadable=unreadable, named=actor == "root", paging=paging)


def _aggregate_free_receipt(receipt: dict) -> dict:
    """A scoped caller gets whole-pool totals without task or file details."""
    totals = ("selected", "done", "removed", "deleting", "stuck", "failed", "free_after", "removed_bytes",
              "bytes_complete", "stopped")
    summary = {key: receipt[key] for key in ("state", "refusal", "requested_at", "finished_at", "request_id") if key in receipt}
    if preview := receipt.get("preview"):
        summary["preview"] = {"pool": {key: preview["pool"][key] for key in ("count", "bytes", "bytes_complete")
                                      if key in preview["pool"]}, "names_withheld": True}
    if outcome := receipt.get("outcome"):
        summary["outcome"] = {key: outcome[key] for key in totals if key in outcome}
    if stop := receipt.get("stop"):
        summary["stop"] = {key: stop[key] for key in ("phase", "state") if key in stop}
    return summary


def _free_answer(receipt, request_id, transport, *, unreadable, named, paging=False):
    from ouroboros.storage_free_receipts import RECEIPT_UNREADABLE
    from ouroboros.storage_free_view import RUN_EVIDENCE

    outcome = receipt.get("outcome") if isinstance(receipt.get("outcome"), dict) else {}
    unseen = isinstance(receipt.get("stop"), dict) and receipt["stop"].get("state") == "exit_unconfirmed"
    if receipt.get("state") in ("done", "failed"):
        status = ("exit_unconfirmed" if unseen else "refused" if receipt.get("refusal") else
                  "failed" if receipt["state"] == "failed" or outcome.get("error")
                  else "stopped" if outcome.get("stopped") else "done")
    elif transport == "serialization_failed":
        status = "not_sent"
    elif unreadable:
        status = RECEIPT_UNREADABLE
    elif transport == "readback":
        status = "receipt_unavailable"
    else:
        status = {"live": "requested", "deferred": "queued", "unconfirmed": "unconfirmed"}.get(transport, "not_sent")
    paging = paging or receipt.get("page_only") is True
    answer = {
        "ok": status == "done" if paging else status in ("done", "requested", "queued"), "status": status,
        "request_id": request_id, "transport": transport,
        "receipt": ({key: value for key, value in receipt.items() if key not in ("updated_at", "page_only")}
                    if named else _aggregate_free_receipt(receipt)),
        "note": (("No final receipt read. Call free_storage with just this request_id to read it. "
                  "A missing receipt does not resolve the outcome. Do not repeat this Free action." if named else
                  "No final receipt read. Ask in Main before requesting anything again.")
                 if status in ("requested", "queued", "unconfirmed", "receipt_unavailable", RECEIPT_UNREADABLE) else
                 "The request was not sent." if status == "not_sent" else
                 "Free did not start for this request. No Main notice was sent."
                 if receipt.get("refusal") and "finished_at" not in receipt else  # refused at request time
                 ("This receipt is for the named request. " if named else "Folder details are withheld. ")
                 + "The server also tries to notify the owner in Main "
                 + ("and log a storage_free event. This receipt confirms neither."
                    if any(outcome.get(key) for key in RUN_EVIDENCE) else
                    "but delivery is unconfirmed. No recorded item outcomes." if unseen else
                    "but delivery is unconfirmed. No storage_free event: no item was removed, moved, kept or marked failed.")),
    }
    if paging and status == "done":
        answer["note"] = "Ordinary pool page; no new listing, removal or Main notice."
    elif paging and not receipt and status != "not_sent":
        answer["note"] = "Page receipt not read. Read this request_id, or ask for the same passive page; neither removes anything."
    elif named and status == "done" and receipt.get("plan_id") and "items" in receipt:
        answer["note"] += " This plan has run. For another selection, get a new preview with dry_run=true."
    if receipt.get("refusal") in ("preview_outdated", "view_changed"):
        answer["note"] += (" Preview again with dry_run=true." if receipt["refusal"] == "preview_outdated" else
                           " Read the plan again from cursor 0 without version.")
    if receipt.get("refusal") == RECEIPT_UNREADABLE:
        answer["note"] = ("This delivery was not admitted: the server could not check for an earlier result. "
                          "An earlier delivery with this request_id may have acted. Do not repeat the Free action.")
    if unseen:
        answer["note"] = "A cleanup command may still be running after Stop (receipt.stop). Do not repeat the request. " + answer["note"]
    return json.dumps(answer, ensure_ascii=False, default=str)


def _read_refusal(ctx: ToolContext, root, task_id: str) -> str:
    """Why this caller may not read TASK_ID's store, or "" (the scope ``get_task_result`` reads by): a Presence turn
    only the work its binding addresses (``dialogue_provenance.presence_related_work``) or its own tree, a delegated
    child only its own tree, Main and a root task every task."""
    from ouroboros.dialogue_provenance import presence_caller_binding, presence_related_work, presence_target_record
    from ouroboros.task_store import read_document
    from ouroboros.tools.recent_tasks import _restricted_actor

    binding = presence_caller_binding(ctx)
    if binding is None and not _restricted_actor(ctx):
        return ""
    metadata = getattr(ctx, "task_metadata", None)
    own = str(getattr(ctx, "task_id", "") or "")
    own_root = str((metadata or {}).get("root_task_id") or own) if isinstance(metadata, dict) else own
    document = read_document(root, task_id) or {}
    if own and (task_id in (own, own_root) or str(document.get("root_task_id") or "") == own_root):
        return ""
    if binding is not None and presence_related_work(binding, presence_target_record(root, task_id) or {}):
        return ""
    return f"⚠️ ACCESS_BLOCKED: task {task_id or '?'} is outside what this task may read."


def _propose_payload_release(ctx: ToolContext, task_id: str = "", files: list | None = None,
                             retained: dict | None = None, consequence: str = "",
                             replace_offer: str = "", withdraw_offer: str = "") -> str:
    from ouroboros.payload_release import propose
    from ouroboros.tool_access_paths import canonical_data_root

    root, task_id = canonical_data_root(ctx), str(task_id or "")
    refusal = _read_refusal(ctx, root, task_id)
    if refusal:
        return json.dumps({"ok": False, "error": "ACCESS_BLOCKED", "detail": refusal}, ensure_ascii=False)
    answer = propose(root, task_id, files, retained, consequence, proposer=str(getattr(ctx, "task_id", "") or ""),
                     replace_offer=replace_offer, withdraw_offer=withdraw_offer)
    if answer.get("ok") and not answer.get("withdrawn"):
        answer["note"] = ("Proposed only. The owner sees it unchecked in Storage -> Free with every file, its role and "
                          "loss, and the refs that stay; nothing goes unless they choose it. Tell them why in Main.")
    return json.dumps(answer, ensure_ascii=False, default=str)


_FILE = {"type": "object", "properties": {
    "path": {"type": "string", "description": "Exact path relative to the task's artifact store (task_results/artifacts/<task>/)."},
    "role": {"type": "string", "description": "What this file is, in plain words (e.g. 'frozen copy of memory.sqlite taken for the measurement')."},
    "loss": {"type": "string", "description": "What can no longer be checked again once it is gone."},
}, "required": ["path", "role", "loss"], "additionalProperties": False}
_REFS = {"type": "array", "items": {"type": "string"}, "minItems": 1}


def storage_tool_entries() -> list[ToolEntry]:
    from ouroboros.storage_free_view import REQUEST_PAGE_SIZE

    return [
        ToolEntry("free_storage", {
            "name": "free_storage",
            "description": (
                "Preview or free finished work folders, copies and temporary environments through Storage -> Free "
                "at zero retention wait. Retention days give the owner time to inspect their work folders. "
                "Read the Runtime storage fact first. Free early only when the disk needs room now and the finished "
                "folders are worth less than the space they occupy; tell Main why. "
                "Saved-result, liveness and Keep checks still apply. Without selectors, true dry_run previews; false or "
                "omitted frees the ordinary pool. Main and roots outside Places get receipt.page; scoped callers get "
                "counts only. Saved groups and discards are owner-only. Unknown sizes are null; the owner can Count. "
                "Listings and runs try to tell Main; item outcomes are logged. Waiting does not stop a run. "
                "Read a missing reply by request_id; never resend an uncertain removal."
            ),
            "parameters": {"type": "object", "properties": {
                "dry_run": {"type": "boolean", "description": "Omit with selectors or request_id."},
                "wait_sec": {"type": "integer", "default": 90, "minimum": 0, "maximum": WAIT_SEC_MAX,
                             "description": "Seconds to wait for a reply. A request_id lookup reads once without polling."},
                "plan_id": {"type": "string", "description": "receipt.page.plan; alone reads first page."},
                "items": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                          "description": "Exact ordinary ids to remove under plan_id."},
                "cursor": {"type": "integer", "minimum": 0, "description": "Page only: next_cursor."},
                "limit": {"type": "integer", "minimum": 1, "maximum": REQUEST_PAGE_SIZE,
                          "description": "Page only."},
                "version": {"type": "string", "description": "Required for nonzero cursor."},
                "request_id": {"type": "string", "description": "Read one reply; no new event."},
            }, "additionalProperties": False},
        }, _free_storage, safety_policy="skip"),  # a trusted built-in: it acts only through the retirers' own proofs
        ToolEntry("propose_payload_release", {
            "name": "propose_payload_release",
            "description": (
                "Propose that the owner release exact heavy files ONE finished task you may read keeps (database snapshots, "
                "VM disks, run data), only after you read what they are. You never release anything: the owner sees the proposal "
                "unchecked in Storage -> Free and alone decides. Name each file by its exact path in that task's artifact "
                "store with its role and loss, and the retained refs that keep what matters: the report, the method "
                "(scripts, recipe) and the result ('task_result' names the task's own answer); the result alone when every "
                "file is a kept previous version. The host refuses links, "
                "files with another name, missing retained refs, overlap, and the always-protected classes: history, "
                "model requests and answers, reviews, memory, manifests, summaries, patches, chat media, attachments "
                "and source handles but raw test streams, a result-material copy its digest proves and what a person's "
                "own file held before a change (source_handles/previous_versions). An evidence "
                "folder may hold copies of model sessions or journals (a nanny's copies of its executor's transcripts): "
                "those are model inputs and outputs, never propose them; the host cannot tell them by name. A snapshot "
                "still needed by unfinished work is not proposed. replace_offer replaces one open proposal with a fresh "
                "owner choice; withdraw_offer closes one without releasing files. Otherwise files, retained and consequence are required. Old records stay. Proposal hashing "
                "reads every selected file once outside admission locks; large files can take time."
            ),
            "parameters": {"type": "object", "properties": {
                "task_id": {"type": "string", "description": "The finished task whose store holds the files."},
                "files": {"type": "array", "items": _FILE, "minItems": 1, "maxItems": 200},
                "retained": {"type": "object", "properties": {"report": _REFS, "method": _REFS, "result": _REFS},
                             "required": ["result"], "additionalProperties": False,
                             "description": "Store-relative paths that stay; each must exist and is checked again before the release."},
                "consequence": {"type": "string", "description": "What goes and what can no longer be redone; preserved whole."},
                "replace_offer": {"type": "string", "description": "Open offer id to supersede, with new files, retained refs and consequence."},
                "withdraw_offer": {"type": "string", "description": "Open offer id to withdraw; omit proposal fields and replace_offer."},
            }, "required": ["task_id"], "additionalProperties": False},
        }, _propose_payload_release, safety_policy="skip"),  # a proposal: the owner's choice in Storage is the effect
    ]
