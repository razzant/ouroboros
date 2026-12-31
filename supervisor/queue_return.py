"""Return a queue kept away from an older reader, once, under boot's import gate.

Before opening the stores to writers (also without a provider), join the two
publications by their *expanded* rows. Import accepts no Restart, starts no
task, spends no grant and writes no task result. Ordinary restore parks or
recovers the running attempts, then projects their final holds onto existing
cards using its one observation of the installation controls.

Only the packet has a journal. Its return directory holds the exact before and
after identities. An exclusive rename never overwrites a concurrent arrival.
Reading back the whole publication commits the return. After that point even a
crash before retiring the packet cannot replay it over a later publication.
"""
from __future__ import annotations

import os
import sys
import uuid
from contextlib import ExitStack
from pathlib import Path

from ouroboros.installation_stop import confirm_absent
from ouroboros.platform_file_rename import rename_exclusive
from ouroboros.utils import fsync_folder, machine_json, utc_now_iso
from ouroboros.work_stop import (
    SELECTION_KEY,
    continuation_refusal,
    declare_stop,
    hold_fact,
    refuse_continuation,
    saved_warm_sleep,
    stop_record,
)
from supervisor import queue_transfer as transfer
from supervisor.queue_transfer_check import (
    ACTIVE_CARD_STATES,
    _attempt, _card, _card_attempt, _occupied, _saved_source, _stop_door, _stronger, check_incoming_wait,
    check_result, local_payer, transferable, verified_release, working_predecessor,
)
from supervisor.queue_transfer_codec import (
    _ALIVE, _DISPATCH, _INPUTS, _SNAPSHOT, _checked, _digest, _encoded, _object, _plain_dir, _read, _require,
    _sealed, _text,
)
from supervisor.work_stop_migration import FORMAT_KEY


def _source(packet):
    state = packet.parent
    confirm_absent(state / "switch_intent.json")
    _plain_dir(packet, private=True)
    raw = _read(packet / "receipt", private=True)[0]
    _require(raw is not None, "queue switch has no confirmed receipt")
    receipt = _checked(raw)
    intent, step = receipt["intent"], receipt["step"]
    saved = transfer.read_packet(state.parent, intent=intent, step=step)
    # A later switch may already own the public receipt. Only the same
    # attempt can contradict the private copy.
    latest = _read(state / "switch_receipt.json")[0]
    if latest is not None:
        other = _object(latest)
        named = other.get("intent")
        _require(isinstance(named, dict), "unidentified queue switch receipt")
        if all(named.get(k) == intent[k] for k in ("target_sha", "requested_at")):
            _require(transfer._recorded_step(state, intent, landed=True) == step, "queue switch step changed")
    return receipt, saved


def _same_task(left, right):
    """Compare the entire assignment, including binding, payer, lineage, inputs and frozen source.

    Writers differ on null padding. A matching address alone, or a shared
    parent id, is not an identity. Never graft a receipt onto another row.
    """
    def basis(row):
        return {k: v for k, v in row["task"].items() if v is not None
                and k not in {"_attempt", "_budget_pause_hold", "admitted_dispatch"}}

    task = left["task"]
    occurrence = (task.get("metadata") or {}).get("schedule_occurrence") or {}
    witness = (_text(task.get("_admission_owner_token")) or task.get("origin_message_ref")
               or (occurrence.get("schedule_id") and occurrence.get("token"))
               or task.get("_working_recovery") or (task.get("_budget_pause") or {}).get("checkpoint"))
    return (witness and _attempt(left) and _attempt(left) == _attempt(right)
            and _encoded(basis(left)) == _encoded(basis(right)))


def _strongest(*doors):
    return "panic" if "panic" in doors else "owner_restart" if "owner_restart" in doors else "app_stop"


def _joined_rows(documents):
    rows = {}
    for document in documents:
        for lane in ("pending", "running"):
            for row in document[lane]:
                tid = row["id"]
                if hold := hold_fact(row["task"]):
                    # Both dispatch certificates have already matched the original spelling.
                    hold["release"] = verified_release(hold)
                if tid in rows:
                    previous_lane, previous = rows[tid]
                    _require(lane == previous_lane == "pending" and _same_task(previous, row),
                             f"conflicting queue attempts or sources for {tid}")
                    old, task = previous["task"], row["task"]
                    hold = _stronger(hold_fact(old), hold_fact(task), tid)
                    if hold:
                        task["_budget_pause_hold"] = hold
                    if task.get("admitted_dispatch") != old.get("admitted_dispatch"):
                        if "possible" in (task.get("admitted_dispatch"), old.get("admitted_dispatch")):
                            task["admitted_dispatch"] = "possible"
                        else:
                            task.pop("admitted_dispatch", None)
                rows[tid] = lane, row
    return rows


def _union(documents, field):
    records = {}
    for doc in documents:
        for entry in doc.get(field, []):
            key = entry["event"]["event_id"] if field == "park_activity" else entry["root_task_id"]
            _require(key not in records or _encoded(records[key]) == _encoded(entry),
                     f"conflicting queue {field}")
            records[key] = entry
    return list(records.values())


def _sources(saved, active):
    return [doc for doc in (saved.snapshot, active.snapshot) if doc is not None]


def _records(root, documents):
    """Observe every addressed decision, including those that would remove a row.

    The plan binds their contents. A different ending or Stop between moves
    must invalidate the plan even if it would remove exactly the same ids.
    """
    from ouroboros import store
    from ouroboros.cancel_intents import active_intents
    from ouroboros.cancel_retry_lineage import discharged_retry_latch
    from ouroboros.task_results import validate_task_id

    ids = {row["id"] for doc in documents for lane in ("pending", "running") for row in doc[lane]}
    sources = {validate_task_id(recovery["source_task_id"]) for doc in documents for lane in ("pending", "running")
               for row in doc[lane] if (recovery := row["task"].get("_working_recovery"))
               and recovery.get("source_task_id") != row["id"]}
    _require(ids.isdisjoint(sources), "both attempts of a queue retry are still present")
    for doc in documents:
        for row in doc["pending"]:
            task = row["task"]
            if task.get("_continuation_prepared") is not None:
                link = (task.get("metadata") or {}).get("continuation")
                _require(isinstance(link, dict) and _text(link.get("predecessor_task_id")),
                         f"unidentified prepared Continue for {row['id']}")
                sources.add(validate_task_id(link["predecessor_task_id"]))
    stops = active_intents(root, strict=True)
    with store.open_store(root, write=False) as txn:
        _require(txn.phase() == store.PUBLISHED, "unpublished queue result authority")
        occupied = _occupied(txn)
        if any(FORMAT_KEY not in doc for doc in documents):
            # The one legacy conversion and its crash checks use this transaction,
            # never the public boot gate that is still waiting for this very join.
            ids.update(tid for tid, in txn.conn.execute(
                "SELECT task_id FROM tasks INDEXED BY tasks_status WHERE status IN (?,?,?,?)", ACTIVE_CARD_STATES))
        cards = {tid: _card(txn, tid, occupied, _object) for tid in ids}
        # The old timeout writer could give the retry a new physical id.
        retries = {validate_task_id(card["superseded_by"]) for card in cards.values() if discharged_retry_latch(card)}
        for tid in (retries | sources) - ids:
            cards[tid] = _card(txn, tid, occupied, _object)
    return cards, {tid: stops[tid] for tid in (ids | sources) & stops.keys()}


def _prepared(root, task, cards, fences):
    """Only the Continue publisher may complete a preparation, including one whose receipt already landed."""
    from ouroboros.usage_admission import BillingAuthorityUnavailable, _group_fields
    from supervisor.continuation_admission import _checked_root, _claimed_binding, _prepared_card, unissued_hint
    from supervisor.restart_returns import restore_prepared_stop

    tid = task["id"]
    error = f"unverified prepared Continue for {tid}"
    try:
        hint = unissued_hint(task)  # nonce-derived id, token, digest, first attempt and no launch
        binding = hint["binding"]
        pred = binding["predecessor_task_id"]
        prior = _checked_root(cards[pred], pred)
        claim = _claimed_binding(prior, pred, binding["action_nonce"], tid)
        child = cards[tid]
        _require(task["_continuation_prepared"] and local_payer(root, prior) and _encoded(binding) == _encoded(claim)
                 and _text(binding["action_nonce"]) and _text(binding.get("admission_token"))
                 and _encoded(binding["chat_id"]) == _encoded(task["chat_id"])
                 and binding.get("project_id", "") == (task.get("project_id") or "")
                 and not (task.get(SELECTION_KEY) or task.get("_seed_return")
                          or (task.get("_budget_pause") or {}).get("exact_continuation")), error)
        group = _group_fields(binding, tid)
        for item in (task, child):
            metadata = item.get("metadata") or {}
            link = metadata.get("continuation") or {}
            for carrier in (item.get("billing_group"), metadata.get("billing_group"),
                            link if item is task or item is child and "admission" in link else None):
                if carrier is not None:
                    _require(_encoded(_group_fields(carrier, tid)) == _encoded(group), error)
        # On its first legacy pin 7.14 kept the revision only on the predecessor.
        if pinned := prior.get("billing_group"):
            original = _group_fields(pinned, pred)
            _require(all(_encoded(original[k]) == _encoded(group[k]) for k in group if k in binding), error)
        restore_prepared_stop(task, dict(task), child, fences)
        _prepared_card(child, binding, task, fences.get(tid), receipted="continuation_admission" in child)
    except (LookupError, AttributeError, TypeError, ValueError, BillingAuthorityUnavailable) as exc:
        raise ValueError(error) from exc


def _terminal_retry(root, row, card, intent):
    """Keep the worker's exact ending and event debt. A defaulted outcome is not a verified one."""
    from ouroboros.task_results import task_result_ended
    from ouroboros.task_status import execution_owner_record
    from supervisor.queue_timeouts import _deadline_launch_claim, retry_assignment, retry_deadline
    from supervisor.workers import _terminalization_retry_spec

    task, tid = row["task"], row["id"]
    retry = task["_terminalization_retry"]
    spec = _terminalization_retry_spec(task)
    error = f"unverified terminal retry for {tid}"
    _require(spec and _attempt(row) and all(retry.get(key) == spec[key] for key in ("reason", "status", "trigger"))
             and type(retry.get("reconcile_delegate_custody")) is bool
             and type(retry.get("event_published", False)) is bool and isinstance(retry.get("stop_source", ""), str)
             and not task.get("_continuation_prepared"), error)
    trigger, status = spec["trigger"], spec["status"]
    if trigger in ("deadline", "pending_result_authority", "project_routing_fence", "project_routing_fence_changed"):
        _require(status == "failed", error)
    elif trigger in ("acceptance_fence", "pending_parent_interrupted",
                     "pending_cancel_result", "pending_cancel_intent", "pending_cancel_event"):
        _require(status == "cancelled" and (trigger != "pending_parent_interrupted" or task.get("parent_task_id")), error)
    else:
        _require(trigger in ("worker_pool_kill", "pending_pool_kill"), error)
    if "claim_request_id" in retry:
        _require(trigger.startswith("pending_cancel") and _text(retry["claim_request_id"])
                 and (not intent or intent["request_id"] == retry["claim_request_id"]), error)
    ended, observed, attempt = task_result_ended(card), _card_attempt(card), _attempt(row)
    if trigger == "pending_cancel_event" and observed is not None and observed != attempt:
        # A failed claim release can leave this marker after the event was sent.
        # Preserve its publication bit: the worker retries only what is still owed.
        _require(retry.get("claim_owner") == "pending_drop" and not retry["reconcile_delegate_custody"]
                 and all(type(retry.get(k)) is int and retry[k] > 0 for k in ("claim_generation", "claim_pid"))
                 and not retry.get("stop_source"), error)
    marked = card.get("admitted_dispatch_attempt") == attempt
    assigned, owner = task.get("_execution_owner"), card.get("execution_owner")
    changed_owner = assigned is not None and owner is not None and _encoded(assigned) != _encoded(owner)
    if retry_deadline(task):
        if not ended and not task.get("_working_recovery"):
            _require(card.get("status") == "interrupted" and observed == retry_assignment(task), error)
        if changed_owner or (marked and observed != attempt):
            _require("unsubmitted_launch" in retry, error)
    if "unsubmitted_launch" in retry:
        launch = retry["unsubmitted_launch"]
        _require(trigger == "deadline" and isinstance(launch, dict) and launch.get("task_id") == tid
                 and type(launch.get("task_attempt")) is int and launch["task_attempt"] == attempt
                 and launch.get("data_root") == str(root) and task.get("_working_recovery")
                 and not any(task.get(key) for key in ("_budget_pause_resume", "_owner_wait_resume", "_seed_return"))
                 and _encoded(launch.get("source")) == _encoded(task["_working_recovery"]), error)
        if changed_owner:
            # Before put the queue already names the new worker. Without a RUNNING
            # mirror the exact launch claim below still names its predecessor.
            _require(marked and working_predecessor(row) == observed and _text(card.get("admitted_dispatch_mark"))
                     and _encoded(assigned) == _encoded(execution_owner_record(root, task, "pooled")), error)
        if not ended or observed != attempt or card.get("reason_code") == "deadline":
            claim, mark = _deadline_launch_claim(card), card.get("admitted_dispatch_mark")
            before = launch.get("claim" if marked else "prior")
            if ended:
                # The pending deadline writer changed status alone among the claim fields.
                _require(isinstance(before, dict) and before.get("status") in ACTIVE_CARD_STATES, error)
                claim["status"] = before["status"]
            if marked:
                # Older receipts (7.13.3) carried only the claim.
                _require(card.get("admitted_dispatch") == "possible" and launch.get("dispatch_mark", mark) == mark, error)
            else:
                claim["admitted_dispatch_mark"] = mark
            _require(card and _encoded(before) == _encoded(claim), error)


def _retry_source(root, row, cards, stops):
    """A historical root retry changed id once. Its receiver may since have relayed those same bytes."""
    from ouroboros.cancel_retry_lineage import (
        CancelIntentLineageIndeterminate, retry_root_shape, retry_successor_id, retry_successor_matches,
    )
    from ouroboros.terminal_time import execution_owner_attempt, same_drive, superseded_attempt

    tid, task = row["id"], row["task"]
    source = task.get("_working_recovery") or {}
    origin = source.get("source_task_id")
    if not origin or origin == tid:
        return
    old, leaf = cards.get(origin, {}), cards[tid]
    error = f"unverified queue retry source for {tid}"
    try:
        successor = retry_successor_id(origin, old)
        onward = retry_successor_id(tid, leaf)
    except CancelIntentLineageIndeterminate as exc:
        raise ValueError(error) from exc
    owner = old.get("execution_owner")
    attempt = source.get("from_attempt")
    lineage = retry_root_shape(origin, old)
    _require(successor == tid and not onward and old.get("status") == "interrupted" and origin not in stops
             and lineage["is_root_task"] and lineage["root_task_id"] == origin
             and local_payer(root, old) and type(attempt) is int and not superseded_attempt(old, attempt)
             and (owner is None or execution_owner_attempt(origin, owner) == attempt
                  and same_drive(owner.get("data_root", root), root) is True)
             and retry_successor_matches(origin, tid, leaf, origin)
             and str(old.get("chat_id", task["chat_id"])) == str(task["chat_id"])
             and old.get("project_id") in (None, "", task.get("project_id"))
             and _card_attempt(old) in (None, attempt), error)
    # The old pending projection omitted both top-level aliases. Never repair a disagreement.
    for key in ("original_task_id", "timeout_retry_from"):
        _require(task.get(key, origin) == origin and (task.get("metadata") or {}).get(key, origin) == origin, error)
        task[key] = origin
    _require(retry_root_shape(tid, task)["is_retry_root_attempt"] and task.get("root_task_id") == origin, error)
    prior = working_predecessor(row)
    if prior is not None:
        _require(prior > source["from_attempt"] and _card_attempt(leaf) in (prior, _attempt(row)), error)


def _normalize_legacy(documents, cards, result):
    """Convert only unstamped rows. Discover missing locators once, against both writers' ids."""
    from supervisor.work_stop_migration import normalize_snapshot

    if all(FORMAT_KEY in doc for doc in documents):
        return {}
    lanes = ("pending", "running")
    # Reserve stamped members' ids without passing any of their carriers
    # through the legacy converter. Their owner fences still cover children.
    combined = {lane: [row if FORMAT_KEY not in doc else {"task": {"id": row["id"]}}
                       for doc in documents for row in doc[lane]] for lane in lanes}
    combined["budget_root_fences"] = result["budget_root_fences"]
    observed = (cards[tid] for tid in sorted(cards) if cards[tid].get("status") in ACTIVE_CARD_STATES)
    count = len(combined["pending"])
    result["work_stop_migration"] = normalize_snapshot(combined, observed)
    ghosts = {}
    for row in combined["pending"][count:]:
        tid, task = row["id"], row["task"]
        card = cards[tid]
        pause, limit = card.get("budget_pause") or {}, card.get("resource_limit") or {}
        grant = pause.get("grant") or {}
        _require(task.get(SELECTION_KEY) is None and task.get("_budget_pause_resume") is None
                 and not limit.get("selected") and pause.get("state") != "resume_granted"
                 and isinstance(grant, dict) and (not grant and not pause.get("resume_generation")
                     or grant.get("revoked_at") and not grant.get("consumed_at") and not grant.get("released_hold")),
                 f"unsettled legacy queue grant for {tid}")
        # This locator was built entirely from this card. The API kept its token
        # in the receipt alone. An independently published row must bring its own.
        if "api_admission" in card:
            receipt = card["api_admission"]
            _require(isinstance(receipt, dict) and receipt.get("status") == "accepted" and _text(receipt.get("token"))
                     and not task.get("parent_task_id") and task["root_task_id"] == tid
                     and pause.get("exact_continuation") is True and _saved_source(pause.get("source_ref"), tid)
                     and not card.keys() & {"promotion_admission", "workspace_preparation", "schedule_admission",
                                            "continuation_admission"}, f"unverified legacy API receipt for {tid}")
            task.setdefault("_admission_owner_token", receipt["token"])
        ghosts[tid] = "pending", row
        if hold := hold_fact(task):
            hold["release"] = verified_release(hold)
    return ghosts


def _incoming_seed(lane, row, card):
    """The dead turn carries the stop's seed, or the pending receiver carries it after a prior recovery."""
    from ouroboros.owner_wait import governing_continuation
    from supervisor.task_admission import prestart_returned_unsent

    task, tid = row["task"], row["id"]
    seed = task["_seed_return"]
    _require(task.get("_is_direct_chat") is True and not task.get("_presence_turn")
             and not governing_continuation(task) and not task.get("_budget_pause")
             and not task.get("original_task_id") and not task.get("timeout_retry_from")
             and seed.get("source_task_id") == tid and type(seed.get("from_attempt")) is int
             and seed["from_attempt"] == 1 and card.get("admission_outcome") != "never_admitted"
             and (lane == "running" and _attempt(row) == 1
                  or lane == "pending" and prestart_returned_unsent(task, card)),
             f"unverified queue seed for {tid}")


def _retire_resume(root, lane, row, card):
    """Withdraw the queue side. Only the pause owner may revoke a durable unconsumed grant."""
    from ouroboros.budget_pause import STATE_PAUSED, STATE_RESUMED, exact_pause_marker
    from ouroboros.owner_wait import governing_continuation
    from supervisor.events_budget import _apply_consumed_resume
    from supervisor.exact_resume_publication import _current_pause
    from supervisor.task_admission import _exact_resume_granted

    task, tid = row["task"], row["id"]
    handoff = task["_budget_pause_resume"]
    root_id = task.get("root_task_id") or tid
    point = card.get("budget_pause") or {}
    error = f"unverified queue Resume for {tid}"
    _require(isinstance(point, dict), error)
    grant = point.get("grant") or {}
    # A newer wait took over on this very attempt. Only a working successor
    # carries a spent handoff from a previous attempt.
    waiting = governing_continuation(task) == "owner_wait"
    spent = point.get("state") == STATE_RESUMED
    attempt = working_predecessor(row) if spent and lane == "pending" and not waiting else _attempt(row)
    _require(isinstance(grant, dict) and point.get("exact_continuation") is True
             and point.get("root_task_id") in (None, "", root_id)
             and type(point.get("task_attempt")) is int and point["task_attempt"] == attempt
             and _text(point.get("pause_id")) and _saved_source(point.get("source_ref"), tid)
             and type(point.get("pause_generation")) is int and point["pause_generation"] > 0
             and _text(handoff.get("grant_id")) and type(handoff.get("grant_generation")) is int
             and handoff["grant_generation"] > 0 and not handoff.get("revoked_at")
             and handoff.get("authority") in ("explicit_resume", "sleep_readiness", "authority_readable"), error)
    identity = ("pause_id", "pause_generation", "source_ref", "task_attempt")
    prior = handoff.get("pause", {})
    _require(isinstance(prior, dict) and all(key in handoff for key in identity), error)
    checkpoint = prior.get("checkpoint", {})
    saved = task.get("_budget_pause") or {}
    if handoff["pause_id"] != point["pause_id"]:
        # The worker keeps an explicit selection after consuming it. A later
        # park of this attempt supersedes that selection and its rollback.
        _require(handoff["authority"] == "explicit_resume" and not waiting and not spent
                 and prior.get("exact_continuation") is True and prior.get("root_task_id") == root_id
                 and _text(handoff["pause_id"]) and _saved_source(handoff["source_ref"], tid)
                 and type(handoff["task_attempt"]) is int and handoff["task_attempt"] == attempt
                 and isinstance(checkpoint, dict)
                 and all(_encoded(checkpoint.get(k)) == _encoded(handoff[k]) for k in identity)
                 and (not grant or grant.get("revoked_at"))
                 and _current_pause({**task, "_budget_pause": prior}, point, handoff, saved_warm_sleep(point)), error)
        task.pop("_budget_pause_resume")
        return
    proposal = lane == "pending" and point.get("state") == STATE_PAUSED and bool(saved)
    for other in (handoff, checkpoint, saved.get("checkpoint", {}), {} if proposal else grant):
        _require(isinstance(other, dict)
                 and all(_encoded(other[key]) == _encoded(point[key]) for key in identity if key in other), error)
    if not spent:
        marker = exact_pause_marker(point, default_root=root_id)
        for old in (prior, saved or marker):
            _require(old.get("exact_continuation") is True and all(k in old.get("checkpoint", {}) for k in identity)
                     and all(old.get(k) == marker[k] for k in ("reason", "root_task_id", "scope", "rail")), error)
    if proposal:  # publish_wake_grant publishes its proposal beside a blocking pause before the CAS.
        _require(handoff["authority"] in ("sleep_readiness", "authority_readable")
                 and not grant.get("consumed_at") and (not grant or grant.get("revoked_at")), error)
        task.pop("_budget_pause_resume")
        return
    _require(grant.get("grant_id") == handoff["grant_id"] and grant.get("authority") == handoff["authority"]
             and _encoded(grant.get("generation")) == _encoded(handoff["grant_generation"])
             and not grant.get("revoked_at"), error)
    if not spent:
        _require(_exact_resume_granted(task, root, existing=card) and not waiting and grant.get("single_use") is True
                 and _encoded(grant.get("released_hold")) == _encoded(handoff.get("released_hold")), error)
        if released := grant.get("released_hold"):
            _require(isinstance(released, dict) and released.get("root_task_id") == root_id, error)
            hold = {**released, "release": verified_release(released)}
            task["_budget_pause_hold"] = _stronger(hold_fact(task), hold, tid)
        if lane == "pending":
            # Resume will CAS away this uncarried grant before making another.
            # A RUNNING attempt instead reaches park_saved_pause at restore.
            task["_budget_pause"] = saved or marker
        task.pop("_budget_pause_resume")
        return
    _require(type(grant.get("consumed_at")) in (int, float) and grant["consumed_at"] > 0
             and not task.get("_budget_pause"), error)
    # A pending successor already folded its clock before the handoff. A captured
    # RUNNING interval can still owe the in-memory equivalent of the consumption event.
    if "sleep_exclusion_since" in handoff:
        _require(lane == "running" and type(point.get("paused_duration_sec")) in (int, float)
                 and point["paused_duration_sec"] >= 0 and _apply_consumed_resume(row, point), error)
    task.pop("_budget_pause_resume", None)


def _hold(root, lane, row, card, door):
    from supervisor.queue_timeouts import retry_deadline
    from supervisor.restart_returns import hold_revoked_return
    from supervisor.task_admission import prestart_returned_unsent

    task, tid = row["task"], row["id"]
    if _attempt(row):
        task["_attempt"] = _attempt(row)
    if task.get("_seed_return") is not None:
        _incoming_seed(lane, row, card)
    wait = task.get("_owner_wait_resume")
    if wait is not None:
        check_incoming_wait(row, card)
        _require(lane == "pending" or "refusal" not in wait, f"refused queue wait already running for {tid}")
    if task.get("_budget_pause_resume") is not None:
        _retire_resume(root, lane, row, card)
    if wait is not None:
        task["admitted_dispatch"] = "possible"
        if lane == "pending":
            if wait["reason"] == "sleep":
                # Only park_saved_pause may turn a warm sleep into an exact pause.
                # It must see the wait but never the old permission to run it.
                wait.pop("restart_transaction_id")
            else:
                prior = task.pop("_budget_pause_hold", None)
                _require(hold_revoked_return(task, root), f"cannot withdraw queue wait for {tid}")
                if refusal := wait.get("refusal"):
                    refuse_continuation(task, refusal)
                row["attempt"] = task["_attempt"]
                if prior:
                    task["_budget_pause_hold"] = prior
    control_seed = (type(card.get("task_attempt")) is int and card["task_attempt"] == 1
                    and card.get("admitted_dispatch") == "none")
    pause = task.get("_budget_pause") or {}
    if task.get("admitted_dispatch") == "none" and (
            lane == "running" or _attempt(row) not in (None, 1) or task.get("_working_recovery") or task.get("original_task_id")
            or pause.get("exact_continuation") or task.get("timeout_retry_from") or card.get("original_task_id")
            or card.get("timeout_retry_from") or card.get("status") not in (None, "scheduled")
            or card.get("admission_outcome") == "never_admitted" or card.get("started_at")
            or _card_attempt(card) is not None and not control_seed or card.get("admitted_dispatch", "none") != "none"
            or card.get("execution_owner") or "admitted_dispatch_attempt" in card or card.get("admitted_dispatch_mark")
            or (card.get("schedule_admission") or {}).get("dispatch") == "possible"):
        task["admitted_dispatch"] = "possible"
    if lane == "running":
        # The dead attempt is neither a parked member nor its successor. Save
        # the restriction outside its envelope until ordinary recovery decides.
        row["queue_return_door"] = _strongest(door, row.get("queue_return_door"), _stop_door(hold_fact(task)))
        if selection := task.pop(SELECTION_KEY, None):
            # Keep the dead attempt's history outside the dispatch projection.
            _require(_attempt(row) and _text(selection.get("selected_by")) and "queue_return_selection" not in row,
                     f"unverified interrupted selection for {tid}")
            row["queue_return_selection"] = selection
        return
    if door != "panic" and retry_deadline(task):
        task.pop(SELECTION_KEY, None)
        return
    proof = prestart_returned_unsent(task, card)
    if (not proof and task.get("admitted_dispatch") != "none" and not task.get("_owner_wait_resume")
            and not task.get("_terminalization_retry")
            and not (pause or task.get("_working_recovery") or continuation_refusal(task))):
        task.pop(SELECTION_KEY, None)  # a refusal without a source must outlive the previous selection
        refuse_continuation(task, {"reason": "dispatch_outcome_unknown", "refusal_basis": "dispatch_unconfirmed"})
    _hold_pending(root, task, door, proof=proof)


def _hold_pending(root, task, door, *, proof=None):
    from supervisor.restart_returns import hold_stopped_queue
    from supervisor.task_admission import PRESTART_PROOF

    tid, pause = task["id"], task.get("_budget_pause") or {}
    prior = hold_fact(task)
    if proof is None:
        # Ordinary restore already verified this return. A stronger door replaces the card's limit.
        proof = (prior or {}).get(PRESTART_PROOF)
    previous = _stop_door(prior)
    if door == "app_stop":
        if not previous and (task.get("_owner_wait_resume") or {}).get("reason") == "sleep":
            declare_stop(task, stop_record("saved_sleep_recovery", held_at=utc_now_iso(),
                                          binding={"door": door, "root_task_id": task.get("root_task_id") or tid}))
        elif not previous:
            hold_stopped_queue(task, root, door, proof=proof, persist_result=False)
    elif previous not in ("panic", door):
        hold = stop_record("panic_hold" if door == "panic" else "owner_restart_hold", held_at=utc_now_iso(),
                           binding={"root_task_id": task.get("root_task_id") or tid})
        if door == "panic" or previous:
            task["_budget_pause_hold"] = _stronger(prior, hold, tid)
        else:
            declare_stop(task, hold)
    if pause and not hold_fact(task) and pause.get("reason") != "owner":
        # A technical retry and a monthly budget return test the member
        # independently of the saved point. Keep both barriers to that start.
        task["_budget_pause_hold"] = stop_record(
            "saved_work_hold", held_at=utc_now_iso(), binding={"root_task_id": task.get("root_task_id") or tid,
                                                              "door": door})
    if proof and (held := hold_fact(task)) and held.get(PRESTART_PROOF) != proof:
        task["_budget_pause_hold"] = {**held, PRESTART_PROOF: proof}
    task.pop(SELECTION_KEY, None)
    _require(hold_fact(task) or task.get("_budget_pause"), f"queue hold unconfirmed for {tid}")


def settle_return_holds(root, snapshot, retained, door):
    """Apply boot_door's one decision after parking and recovery, off Q.

    The original restriction follows only the rows it caught. A later stop
    covers both writers. An ordinary publication drops the snapshot receipt,
    so keep membership on the hold itself until Resume removes it.
    """
    from supervisor.events_budget import project_hold_result
    from supervisor.task_admission import PRESTART_PROOF, SEED_RETURN, seed_returnable

    joined = {row["id"]: row.get("queue_return_door") if lane == "running" else None for lane in ("pending", "running")
              for row in snapshot[lane]} if snapshot.get("queue_return") else {}
    for task in retained:
        tid = task["id"]
        prior = hold_fact(task)
        if tid not in joined and not (prior or {}).get("queue_return"):
            continue
        if task.get("_terminalization_retry"):
            if door == "panic":
                _hold_pending(root, task, door)
            continue  # restore_terminalization_retry_rows owns the ending, never project a scheduled card over it
        if tid in joined and not joined[tid] and (seed := task.get(SEED_RETURN)):
            # RUNNING seeds went through recover_saved_running. A receiver already pending at
            # the switch must recheck the same zero-call and outbox facts once the store opens.
            if not seed_returnable(root, task, seed["from_attempt"], strict=True):
                task.pop(SEED_RETURN)
                if prior:
                    task["_budget_pause_hold"] = {key: value for key, value in prior.items() if key != PRESTART_PROOF}
                refuse_continuation(task, {"reason": "dispatch_outcome_unknown", "refusal_basis": "dispatch_unconfirmed"})
        _hold_pending(root, task, _strongest(door, joined.get(tid)))
        hold = hold_fact(task)
        if not _stop_door(hold) or (tid not in joined and hold is prior):
            continue
        if _stop_door(hold) != "panic":
            task["_budget_pause_hold"] = {**hold, "queue_return": True}
            if task.get("_continuation_prepared"):
                hold = task["_budget_pause_hold"]  # the publisher compares the complete prepared pair
        # The marker belongs to the queue. Do not turn a mere request into an
        # admission or repeat the projection parking/recovery has just made.
        def needs_projection(card, hold=hold):
            limit = card.get("resource_limit") or {}
            return (card.get("status") in ("running", "interrupted", "scheduled")
                    and (limit.get("status") != "budget_hold" or any(limit.get(k) != v for k, v in hold.items())))

        failure = project_hold_result(root, tid, hold, existing_result_only=True, still=needs_projection,
                                      prepared=task if task.get("_continuation_prepared") else None)
        if failure is not None:
            raise OSError(f"cannot record the returned queue stop for {tid}") from failure


def _controls(root, receipt):
    """A received Panic covered the visible queue at that boot. Only the missing members still owe it."""
    received = transfer.panic_receipt(root)
    _require(received is not None or receipt["panic_receipt"] is None, "lost Panic receipt during queue transfer")
    return transfer._door(root), received


def _merge(root, saved, active, receipt):
    from ouroboros.budget_pause import budget_fence_selected
    from ouroboros.cancel_retry_lineage import discharged_retry_latch, retry_successor_matches
    from ouroboros.task_results import task_result_ended
    from supervisor.events_budget import root_budget_latch
    from supervisor.restart_retention import pause_ids, unseen_pause

    documents = _sources(saved, active)
    for doc in documents:
        transferable(root, doc, incoming=doc is active.snapshot)
    result = {key: _union(documents, key) for key in ("acceptance_fences", "budget_root_fences", "park_activity")}
    cards, stops = _records(root, documents)
    for lane in ("pending", "running"):
        for row in (active.snapshot or {}).get(lane, ()):
            _retry_source(root, row, cards, stops)
    ghosts = _normalize_legacy(documents, cards, result)
    # Only the older writer's pending projection could omit a promotion's routing token.
    guest = active.snapshot or {}
    legacy = {row["id"] for row in guest.get("pending", ())} if "generation" not in guest else set()
    # A result keyed by id cannot resolve two different assignments to that id.
    rows = _joined_rows(documents)
    rows.update(ghosts)
    fences = {f["root_task_id"]: f for f in result["budget_root_fences"]}
    retained = {}
    for tid, (lane, row) in rows.items():
        task, card = row["task"], cards[tid]
        if tid in ghosts:
            # The converter already consumed this very limit, including its
            # legacy spelling and attribution. It is not a second stop.
            card = {k: v for k, v in card.items() if k != "resource_limit"}
        before = ("", "") if tid in ghosts else pause_ids(task)
        retire = check_result(root, lane, row, card, intent=stops.get(tid), legacy_pending=tid in legacy)
        if task.get("_terminalization_retry") is not None:
            _terminal_retry(root, row, card, stops.get(tid))
            # A matching terminal is not proof that its task_done was sent.
            if task_result_ended(card) and not discharged_retry_latch(card):
                retire = False
        if not retire:
            if task.get("_continuation_prepared") is not None:
                _prepared(root, task, cards, fences)
            retained[tid] = lane, row, before
        elif discharged_retry_latch(card):
            successor = card["superseded_by"]
            leaf = cards.get(successor, {})
            _require(successor != tid and (task.get("root_task_id") or tid) == tid
                     and retry_successor_matches(tid, successor, leaf, tid) and task_result_ended(leaf)
                     and local_payer(root, leaf)
                     and str(leaf.get("chat_id", task["chat_id"])) == str(task["chat_id"])
                     and leaf.get("project_id") in (None, "", task.get("project_id")),
                     f"unverified queue retry discharge for {tid}")
    result.update(pending=[], running=[])
    door, received = _controls(root, receipt)
    decision = _digest(_encoded([(door, received), (cards, stops)]))
    cause = _strongest(door, receipt["door"], "panic" if received != receipt["panic_receipt"] else None)
    original = {row["id"] for lane in ("pending", "running") for row in (saved.snapshot or {}).get(lane, [])}
    if saved.snapshot is not None and FORMAT_KEY not in saved.snapshot:
        original.update(ghosts)  # this writer could already have lost these locators
    # The card can park a pending member before restore sees it. Publish the latch
    # restore would owe for that unseen pause, using the root BEFORE _hold
    # retires its selection. Owner pauses still follow their durable owner fence.
    selected = {rid for rid, fence in fences.items()
                if rid in retained and budget_fence_selected(retained[rid][1]["task"], fence)}
    for tid, (lane, row, before) in retained.items():
        task = row["task"]
        _hold(root, lane, row, cards[tid], cause if tid in original else door)
        marker = task.get("_budget_pause") or {}
        if (lane == "pending" and marker.get("scope") == "root" and marker.get("reason") != "owner"
                and unseen_pause(task, before)):
            rid = marker["root_task_id"]
            if rid not in fences or rid in selected:
                fences[rid] = root_budget_latch(rid, {**marker, "fence_id": None}, fences.get(rid, {}),
                                                resumed=rid in selected)
                selected.discard(rid)
            marker["fence_id"] = fences[rid]["fence_id"]
        result[lane].append(row)
    result["budget_root_fences"] = list(fences.values())
    transferable(root, result, incoming=True)
    return result, decision


def _publication(rows, receipt):
    """The publisher's wire format and monetary projection, with no claim of a live pool or heartbeat."""
    from supervisor.queue_publication import publication_documents

    generation = uuid.uuid4().hex
    docs = publication_documents({**rows, "pool": {"pool_observation_status": "unknown"},
                                  "rollback_readable": True, "restart_intent": {}, "restart_reply": {}})
    docs[_SNAPSHOT]["queue_return"] = receipt["step"]["sha256"]
    docs[_ALIVE] = {"heartbeats": {row["id"]: None for row in rows["running"]}, "row_waits": {}}
    return {name: machine_json({**doc, "generation": generation}).encode("utf-8") for name, doc in docs.items()}


def _stage(packet, receipt, saved):
    stage = packet / "preparing"
    if transfer._present(stage):
        _discard_preparation(stage, receipt)
    root = packet.parent.parent
    active = transfer.read_inputs(root)
    rows, decision = _merge(root, saved, active, receipt)
    output = _publication(rows, receipt)
    # Bind every file before the first one enters the packet. Only a
    # complete plan in returning/ can ever move an original.
    with ExitStack() as held:
        files, raw, after = {}, {}, {}
        for name, content in output.items():
            files[name] = held.enter_context(transfer._temporary(packet.parent / name, content))
            raw[name], after[name] = _read(files[name], private=True)
        _require(raw == output, "queue return staging failed")
        transfer._decode(raw, after)
        plan = _sealed(receipt=receipt, decision=decision, before=active.inventory, after=after,
                       work_stop_migration=rows.get("work_stop_migration", []))
        proof = held.enter_context(transfer._temporary(packet, plan))
        transfer._new_folder(stage)
        rename_exclusive(proof, stage / "plan")
        fsync_folder(stage)
        for name, source in files.items():
            rename_exclusive(source, stage / name)
        fsync_folder(stage)
        _require(set(os.listdir(stage)) == {"plan", *_INPUTS}, "unexpected queue return staging files")
        _require(transfer._inputs(packet.parent)[1] == active.inventory, "active queue changed during preparation")
        rename_exclusive(stage, packet / "returning")
    fsync_folder(packet)
    fsync_folder(packet.parent)


def _plan(folder, receipt, *, batch=None):
    _plain_dir(folder, private=True)
    plan = _checked(_read(folder / "plan", private=True, batch=batch)[0])
    _require(_encoded(plan.get("receipt")) == _encoded(receipt)
             and all(isinstance(plan.get(key), dict) and plan[key].keys() == set(_INPUTS)
                     for key in ("before", "after")), "unrelated queue return plan")
    return plan


def _positions(folder, plan, *, batch=None):
    """Recognize exactly the legal cuts between exclusive moves, before moving another byte."""
    state = folder.parent.parent
    previous, staged, moves, undo = {}, {}, [], []
    for name in (_DISPATCH, _SNAPSHOT, _ALIVE):
        before, after = plan["before"][name], plan["after"][name]
        source, active, prior = folder / name, state / name, folder / (name + ".old")
        content, facts = _read(active, batch=batch)
        original, moved = _read(prior, batch=batch)
        candidate, pending = _read(source, private=True, batch=batch)
        if moved is None and before is not None:
            _require(before == facts and pending == after, "active queue changed before return")
            moves.append((active, prior, before))
            original, facts = content, None
        else:
            _require(moved == before, "queue return lost an original")
            if moved is not None:
                undo.append((prior, active, before))
        if pending is not None:
            _require(facts is None and after == pending, "another queue writer appeared during return")
            moves.append((source, active, after))
        else:
            _require(facts == after, "returned queue changed before acknowledgement")
            undo.append((active, source, after))
            candidate = content
        previous[name], staged[name] = original, candidate
    return transfer._decode(previous, plan["before"]), transfer._decode(staged, plan["after"]), moves, undo


def _move_all(state, moves):
    for source, target, facts in moves:
        confirm_absent(state / "switch_intent.json")
        transfer._move(source, target, facts)


def _withdraw(folder, plan, undo):
    """Only before readback and only on the exact files this plan moved. A newer stop needs a fresh join."""
    state = folder.parent.parent
    _move_all(state, reversed(undo))
    _require(transfer._inputs(state)[1] == plan["before"] and transfer._inputs(folder)[1] == plan["after"],
             "could not restore the queue return inputs")
    _discard_unused(folder, plan)


def _discard_unused(folder, plan):
    """All new names are still here and no original was moved. Replanning can lose no decision."""
    _require(set(os.listdir(folder)) == {"plan", *_INPUTS} and transfer._inputs(folder)[1] == plan["after"],
             "queue return has already moved files")
    retired = folder.parent / "preparing"
    rename_exclusive(folder, retired)
    fsync_folder(folder.parent)
    _discard_preparation(retired, plan["receipt"])


def _discard_preparation(folder, receipt):
    """Retry a cut before publication or during withdrawal. Keep every unproved byte."""
    _plain_dir(folder, private=True)
    names = set(os.listdir(folder))
    if names:
        _require("plan" in names and names <= {"plan", *_INPUTS}, "unidentified queue return staging files")
        names.remove("plan")
        with ExitStack() as held:
            plan = _plan(folder, receipt, batch=held)
            for name in names:
                _, facts = _read(folder / name, private=True, batch=held)
                _require(facts is not None and facts == plan["after"][name], "unverified queue return staging files")
        for name in names:
            (folder / name).unlink()
        fsync_folder(folder)
        (folder / "plan").unlink()
    folder.rmdir()
    fsync_folder(folder.parent)


def _apply(packet, receipt, saved):
    state, folder = packet.parent, packet / "returning"
    plan = _plan(folder, receipt)
    if set(os.listdir(folder)) == {"plan", *_INPUTS} and transfer._inputs(state)[1] != plan["before"]:
        _discard_unused(folder, plan)
        raise ValueError("active queue changed before return, retry with both originals at next start")
    active, candidate, moves, undo = _positions(folder, plan)

    def still_current():
        records = _records(state.parent, _sources(saved, active))
        return plan["decision"] == _digest(_encoded([_controls(state.parent, receipt), records]))

    _require(_source(packet)[0] == receipt, "queue packet changed before return")
    if not still_current():
        _withdraw(folder, plan, undo)
        return False
    _require(candidate.snapshot.get("queue_return") == receipt["step"]["sha256"], "unrelated returned queue")
    # Publish restrictions first. A dead attempt's selection is outside the
    # dispatch projection. The old pulse cannot certify the new generation.
    _move_all(state, moves)
    published = transfer.read_inputs(state.parent)
    _require(published.inventory == plan["after"] and published.raw == candidate.raw,
             "queue holds were not published")
    if not still_current():
        _withdraw(folder, plan, _positions(folder, plan)[3])
        return False
    confirm_absent(state / "switch_intent.json")
    rename_exclusive(folder, packet / "applied")
    fsync_folder(packet)
    return True


def _returned(state, digest):
    _require(isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
             "invalid queue return digest")
    return state / ("queue_returned-" + digest)


def _retire(packet, receipt):
    plan = _plan(packet / "applied", receipt)
    for name, expected in plan["before"].items():
        _require(_read(packet / "applied" / (name + ".old"))[1] == expected, "queue return lost an original")
    # This receipt was committed only after readback. A later certified
    # publication, even an empty one, now owns all decisions.
    current = transfer.read_inputs(packet.parent.parent)
    _require(current.alive is not None and (current.inventory[_SNAPSHOT] == plan["after"][_SNAPSHOT]
             or current.snapshot.get("queue_return") != receipt["step"]["sha256"]),
             "unverified publication after queue return")
    confirm_absent(packet.parent / "switch_intent.json")
    rename_exclusive(packet, _returned(packet.parent, receipt["step"]["sha256"]))
    fsync_folder(packet.parent)


def verify_returned(root, *, intent, step) -> None:
    """Prove this switch's return after before_restore, still under the exclusive import gate.

    A later publication owns its decisions but can no longer prove this cut.
    Never rejoin the queues or consult live task or stop state here.
    """
    _require(isinstance(step, dict), "invalid queue switch step")
    if step.get("mode") == "checked":
        return transfer.validate_landed(root, intent=intent, step=step, check_only=True)

    state = transfer._state(root)
    packet = _returned(state, step.get("sha256"))

    def binding():
        confirm_absent(state / "switch_intent.json")
        confirm_absent(state / transfer.PACKET_REL.name)
        _require(transfer._recorded_step(state, intent, landed=True) == step, "queue receipt step changed")
        return transfer._binding(state, intent, pending=False)

    expected = binding()
    # _inspect binds the private receipt to the original inventory and profile,
    # including a switch made before the installation first had an identity.
    original = transfer._inspect(packet, expected, joined=False)
    _require(not original.copies and transfer._step(original.binding, original.saved.inventory) == step,
             "queue transfer step does not match")
    del original
    receipt = _checked(_read(packet / "receipt", private=True)[0])
    _require(_encoded(receipt.get("intent")) == _encoded(intent) and receipt.get("step") == step,
             "different queue switch receipt")
    folder = packet / "applied"
    plan = _plan(folder, receipt)
    with ExitStack() as held:
        _, published, moves, _ = _positions(folder, plan, batch=held)
        _require(not moves and published.alive is not None and published.snapshot.get("queue_return") == step["sha256"],
                 "unverified queue return publication")
        _require(binding() == expected, "queue profile changed during verification")


def awaiting_return(root):
    """One path on an ordinary start. The switch owner can still reverse an unconsumed transfer."""
    packet = Path(root) / transfer.PACKET_REL
    try:
        packet.lstat()
    except FileNotFoundError:
        return False
    confirm_absent(packet.parent / "switch_intent.json")
    return True


def before_restore(root, *, importing=False):
    """At the import gate, or before the first standalone restore without a server boot.

    The normal start probes just the packet's name. No publication, live
    admission or emergency stop polls for a transfer.
    """
    publisher = sys.modules.get("supervisor.queue_publication")
    if not importing:
        from ouroboros.store_switch import wait_ready
        _require(getattr(publisher, "_TRANSFER", None) is None, "outgoing queue still frozen")
        if wait_ready(root, timeout=0).get("status") == "published" or not awaiting_return(root):
            return
    state = transfer._state(root)
    packet = state / transfer.PACKET_REL.name
    q = sys.modules.get("supervisor.queue")
    if q is not None and q.owns_live_queue(root):
        from supervisor.queue_snapshot import _RESTORED

        _require(not q._queue_lock._is_owned(), "queue return under Q")
        with q._queue_lock:
            _require(not (str(q.QUEUE_SNAPSHOT_PATH.absolute()) in _RESTORED
                          or q.PENDING or q.RUNNING or q.QUEUE_PUBLICATION or q.DURABLE_ADMISSIONS
                          or q.WITHDRAWING or q.UNREAD_RECEIPTS or q.ADMISSION_RESERVATIONS),
                     "a live queue already owns this profile")
    if publisher is not None:
        transfer._writer_idle(publisher)
        _require(publisher._TRANSFER is None, "outgoing queue still frozen")
    receipt, saved = _source(packet)
    if not transfer._present(packet / "applied"):
        if not transfer._present(packet / "returning"):
            _stage(packet, receipt, saved)
        if not _apply(packet, receipt, saved):
            receipt, saved = _source(packet)
            _stage(packet, receipt, saved)
            _require(_apply(packet, receipt, saved), "queue controls did not settle, retry at next start")
    _require(_source(packet)[0] == receipt, "queue receipt changed during return")
    _retire(packet, receipt)


def unselected(transaction, snapshot):
    """A same-id restart offer cannot select an isolated attempt. Spend the original receipt at normal handover."""
    from ouroboros import delegate_restart_records as records

    # Restore's private copy only. recover_saved_running freezes this attempt's
    # source, then declare_stop binds its interrupted selection to that source.
    for row in snapshot["running"]:
        if selection := row.pop("queue_return_selection", None):
            row["task"][SELECTION_KEY] = selection
    if not transaction:
        return transaction
    ids = {row["id"] for lane in ("pending", "running") for row in snapshot[lane]}
    selection = dict(transaction)
    for key in ("task_ids", "applied_task_ids", "return_ids", "queue_ids", records.QUIZ_RETURN_NAMES):
        if key in selection:
            selection[key] = [tid for tid in selection[key] if tid not in ids]
    if "pending_handoffs" in selection:
        selection["pending_handoffs"] = [name for name, _, tid in records._pending_names(transaction) if tid not in ids]
    return selection
