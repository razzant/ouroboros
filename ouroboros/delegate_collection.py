"""Body-owned observation and mechanical collection of exact delegated runs.

The author still owns questions, consumption and disposition. This owner stores
execution facts, full source bytes, captures and supplied money independently of
that author's attention. Observers retain output and money; the existing maintenance
child prepares heavy captures. The server rechecks custody before publishing them.
"""
from __future__ import annotations

import atexit
import copy
import json
import logging
import os
import pathlib
import threading
import time
import uuid
from concurrent.futures import Future
from typing import Any, NamedTuple

from ouroboros import delegate_custody as c
from ouroboros import delegate_custody_current as current
from ouroboros import delegate_feed
from ouroboros.delegate_custody_current import collection_pending
from ouroboros.delegate_capture_attempt import (collection_due, record_attempt, GENERATION, failure_retry, output_owed,
                                                capture_required, legacy_cap, record_fact_snapshot)
from ouroboros.delegate_directory import is_in_place_run
from ouroboros.delegate_named_evidence import saved_named_evidence
from ouroboros.delegate_containment import granted_shape as _shape, hold_found_runs, hold_to_grant
from ouroboros.execution_domain import EngineClients, run_gateway, run_store_refusal
from ouroboros._usage_rows import REVIEW_ATTRIBUTION_KEYS

log = logging.getLogger(__name__)


def _peer_observation_lost(entry, exc) -> bool:
    """Whether a peer run lost observation because its link was revoked or is no longer usable."""
    from ouroboros.execution_domain import is_peer_ref

    if not is_peer_ref(getattr(entry, "engine_ref", None)):
        return False
    code = str(getattr(exc, "code", "") or "")
    refusal = str(getattr(exc, "refusal_code", "") or "")
    return refusal == "link_unknown" or code in ("link_unknown", "peer_link_unavailable")


def peer_link_loss(exc, *, lost: str = "Observation stopped") -> dict:
    """What such a loss (``_peer_observation_lost``) proves, one account for the run's recorded fault and for the
    answers of ``delegate_wait`` and ``delegate_cancel`` (``lost``: the act that no longer reaches the receiving
    Ouroboros): ``detail`` and the typed ``link_error`` and ``remote_work_state``, never that the remote work ended."""
    code = str(getattr(exc, "refusal_code", "") or getattr(exc, "code", "") or "peer_link_unavailable")
    return {"detail": f"{lost} because the peer link is unavailable ({code}: {exc}). This does NOT prove the remote "
                      "work stopped or failed; it may still be running on the receiving Ouroboros and its outcome is "
                      "unknown.",
            "link_error": code, "remote_work_state": "unknown_may_still_be_running"}


def record_observation_loss(root, entry, *, peer_error=None) -> None:
    """A lost link or a 404 that failed the owning-store check leaves the run open."""
    if entry.settled or entry.terminal_source:
        return
    if peer_error is not None:
        if not entry.standing_incident:
            c.record_containment_fault(root, entry, "peer_observation_lost", yields=True, **peer_link_loss(peer_error))
    else:
        c.record_containment_fault(root, entry, "run_absence_identity_unproven",
            "The daemon returned 404, but ownership by this store is unproven; run outcome remains unknown.", yields=True)


def observation_loss(run) -> dict:
    """The lost-observation episode standing on a held peer run, as a wake of that run names it (``observation_lost``):
    the recorded fault row's own ``event_id``, when it began and what it proves; ``{}`` when none stands."""
    fault = {} if getattr(run, "settled", False) else getattr(run, "containment_fault", None) or {}
    if fault.get("reason") != "peer_observation_lost":
        return {}
    return {"episode": str(fault.get("event_id") or ""), "since": str(fault.get("ts") or ""),
            **{key: fault[key] for key in ("link_error", "remote_work_state") if fault.get(key)}}


def peer_observation_lost_wake(ctx, runs) -> str:
    """Wake reason when a selected held peer run stopped observation after its link became unusable here: once per
    episode of that fault (``_loss_shown``), so a Pause that lasts costs one model round, not one per wait."""
    selected = [str(rid) for rid in (runs or ())]
    if not selected:
        return ""
    try:
        from ouroboros import model_sleep
        from ouroboros.store import acquisition_budget

        with acquisition_budget(0):
            owned = model_sleep._owned_runs(ctx, held_only=True)
        for rid in selected:
            lost = observation_loss(owned.get(rid))
            if lost and not _loss_shown(ctx, rid, lost["episode"]):
                return f"run_observation_lost:{rid}"
    except Exception:
        log.debug("Peer observation-loss check unavailable for %s", getattr(ctx, "task_id", ""), exc_info=True)
    return ""


def _loss_shown(ctx, run_id: str, episode: str) -> bool:
    """Whether the run's last acknowledged wake named this ``episode``. Every wake of the run published while it
    stands does (``delegate_supervision._publish``), so one published before the loss and read whole only after it
    hides nothing. Read only; unreadable is not shown, so it wakes."""
    from ouroboros.delegate_supervision import _load_state

    try:
        acknowledged = _load_state(ctx, run_id).get("last_acknowledged_wake") or {}
        shown = (acknowledged.get("payload") or {}).get("observation_lost") or {}
    except Exception:  # noqa: BLE001 - an unreadable record of wakes is not proof that one was shown
        return False
    return bool(episode) and shown.get("episode") == episode


def _retain(root, entry, value, suffix):
    from ouroboros.artifacts import store_actor_source_bytes
    ref = store_actor_source_bytes(root, entry.task_id, category="tool_results",
        source_id=f"delegated-{suffix}-{entry.run_id}",
        data=json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8"), extension="json")
    return {**ref, "task_id": entry.task_id}


def _read_source(root, entry, ref):
    from ouroboros.artifacts import read_actor_source_bytes
    return json.loads(read_actor_source_bytes(root, str(ref.get("task_id") or entry.task_id), ref))


def _content_withheld(detail: Any) -> str:
    """Non-empty reason ('paused' or 'stop') when a terminal detail came from state-only Stop read-back."""
    return str(c.summary_of(detail).get("contentWithheld") or "") if isinstance(detail, dict) else ""


def observe_run(root, entry, detail: dict) -> bool | None:
    """Publish exact execution/question facts, never collection, control or consumption. False: nothing new.
    None: the busy store refused the write (``emit`` said so in the log), so the fact is still owed."""
    summary = c.summary_of(detail)
    if c.names_another_run(detail, entry.run_id):  # a run held by its job id is still this run
        raise ValueError("execution observation belongs to another run")
    state = str(summary.get("state") or "")
    seq = detail.get("lastSeq", 0)
    if not isinstance(seq, int) or isinstance(seq, bool):
        raise ValueError("execution observation has no valid sequence")
    fresh = current.run(root, entry.run_id)
    if fresh is None or fresh.invocation_id != entry.invocation_id or fresh.task_id != entry.task_id:
        return False
    if seq < fresh.observation_seq:
        return False
    from ouroboros.delegate_resume import observe_bound_state
    if observe_bound_state(root, fresh, state) is False:
        return None
    if state in c.TERMINAL_STATES:
        if fresh.terminal_state and fresh.terminal_state != state:
            return False
        if fresh.terminal_source and summary.get("contentWithheld"):
            return False  # Never downgrade an existing terminal observation to a state-only Stop stub.
        source = _retain(root, fresh, detail, "terminal")
        if source.get("sha256") == fresh.terminal_source.get("sha256"):
            return False  # Retained revisions are immutable; changed source earns new bytes.
        if (fresh.review_owned and fresh.terminal_source and state == "succeeded"
                and fresh.request_event.get("surface") != "plan_review"):
            # A Plan takes its engine's latest reply. A verdict's unstamped final needs the terminal it came from:
            # another completion must not replace that witness. A temporarily unreadable source raises; a lost one yields.
            from ouroboros.delegate_output import kept_terminal_identity, terminal_answer_identity
            if kept_terminal_identity(root, fresh.run_id, "") not in ("", terminal_answer_identity(detail, fresh.run_id)):
                return False
        return c.emit(root, c.TERMINAL_OBSERVED, {
            "run_id": fresh.run_id, "task_id": fresh.task_id, "root_task_id": fresh.root_task_id,
            "parent_task_id": fresh.parent_task_id, "invocation_id": fresh.invocation_id,
            "route": fresh.route_id, "source": fresh.source, "project_id": fresh.project_id,
            "state": state, "reason": str((summary.get("outcomeFacts") or {}).get("reason") or ""),
            **({"content_withheld": True} if summary.get("contentWithheld") else {}),
            "observation_seq": seq, "source_ref": source}) or None
    if fresh.terminal_state:
        return False
    from ouroboros.gateways.claudexor import pending_interactions
    pending = pending_interactions(detail, strict=True)
    ids = [str(item["interaction_id"]) for item in pending]
    if not pending and not fresh.pending_interaction_ids:
        return False
    envelope = {"run_id": fresh.run_id, "pending_interactions": pending}
    source = _retain(root, fresh, envelope, "interactions")
    if source.get("sha256") == fresh.interaction_source.get("sha256"):
        return False
    return c.emit(root, c.INTERACTIONS_OBSERVED, {
        "run_id": fresh.run_id, "task_id": fresh.task_id, "observation_seq": seq,
        "source_ref": source, "interaction_ids": ids}) or None


def complete_terminal_facts(gateway, run_id: str, detail: dict) -> dict:
    """An existing terminal collector may complete its own remote snapshot, not re-poll status."""
    summary = c.summary_of(detail)
    if (not c.is_terminal(detail) or _content_withheld(detail) or "remoteArtifacts" not in summary
            or "remoteRunDir" not in summary or c.names_another_run(detail, run_id)):
        return detail
    from ouroboros.remote_deadline import note_run_end
    from ouroboros.remote_engines import RemoteEngineGateway

    if not isinstance(gateway, RemoteEngineGateway):
        return detail
    note_run_end(run_id, summary, engine_ref=gateway.engine_ref)
    if "runDir" in summary:
        return detail
    from ouroboros.delegate_custody_usage import run_names

    folder, facts = gateway.mirror_run_facts(run_id, str(summary.get("state") or ""),
                                             str(summary["remoteRunDir"] or ""), names=run_names(detail))
    return {**detail, "summary": {**summary, "remoteArtifacts": facts,
                                  **({"runDir": str(folder)} if folder is not None else {})}}


def fact_folder(entry, observed: dict, detail: dict) -> str:
    """The local folder of the run's remote facts for the observation ``observed``, "" while unproven: the one this
    pass mirrored into ``detail`` (``complete_terminal_facts``), else the one the observation's own retained bytes
    name (an ordinary read mirrored them first), taken only on the run's remote engine at that very snapshot's place
    on its shelf, never another path."""
    summary = c.summary_of(detail)
    folder, facts = summary.get("runDir"), summary.get("remoteArtifacts")
    if not (isinstance(folder, str) and folder and isinstance(facts, dict) and facts.get("state") == "mirrored"):
        return ""
    if "runDir" not in c.summary_of(observed):
        return folder
    from ouroboros.execution_domain import is_remote_ref, recorded_ref
    from ouroboros.remote_fact_mirror import fact_mirror_root

    ref = recorded_ref(entry)
    return folder if (is_remote_ref(ref) and "remoteRunDir" in summary and pathlib.Path(folder).parts == (
        *fact_mirror_root(ref, entry.run_id).parts, "final", str(facts.get("snapshot") or "")[:32])) else ""


def _collection_failure(entry, step, exc, failures) -> bool:
    """A changed physical failure is loud; unchanged retries keep the same known debt."""
    signature = (entry.terminal_source.get("sha256"), type(exc).__name__,
                 getattr(exc, "code", None), getattr(exc, "errno", None), getattr(exc, "reason", None), str(exc))
    changed = failures is None or failures.get(step) != signature
    if failures is not None:
        failures[step] = signature
    log.log(logging.WARNING if changed else logging.DEBUG,
            "Delegated %s remains owed for %s: %s", step, entry.run_id, exc, exc_info=True)
    return changed


def retry_retained_review_bills(root, runs, *, on_settlement):
    """Split the orphan pass before attach; the remaining runs keep their usual transport."""
    remaining, outcomes = [], []
    for entry in runs:
        result = _retry_retained_review_money(root, entry)
        if result is None:
            remaining.append(entry)
        else:
            if result["settled"]:
                on_settlement(root, entry)
            outcomes.append({"run_id": entry.run_id, "task_id": entry.task_id, "action": "settle_attempted", **result,
                             **c.output_disposition(entry)})
    return remaining, outcomes


def _retry_retained_review_money(root, entry) -> dict | None:
    """Retry only a held review run's money, without collecting or acknowledging its answer."""
    if not ((entry.review_owned or entry.source == "deep_self_review") and not entry.settled and entry.terminal_source):
        return None
    from ouroboros.remote_stops import owed

    if owed(entry):  # never take a persisted Stop's place in the orphan pass
        return None
    fresh = current.run(root, entry.run_id)
    if (fresh is None or fresh.source != entry.source or fresh.task_id != entry.task_id
            or fresh.invocation_id != entry.invocation_id or not fresh.terminal_source):
        return None
    if fresh.settled:
        return {"settled": True, "ledger_recorded": fresh.ledger_recorded, "retried": False}
    ref = fresh.terminal_source
    try:
        if ref.get("task_id") not in (None, fresh.task_id):
            raise ValueError("terminal source belongs to another task")
        detail = _read_source(root, fresh, ref)
        if (not isinstance(detail, dict) or not c.is_terminal(detail)
                or c.names_another_run(detail, fresh.run_id)
                or c.summary_of(detail).get("state") != fresh.terminal_state):
            raise ValueError("terminal source belongs to another observation")
    except (OSError, ValueError, RuntimeError) as exc:
        # A transient source read must not turn an engine absence into a lost receipt.
        log.debug("Retained review terminal unavailable for %s", fresh.run_id, exc_info=True)
        return {"settled": False, "ledger_recorded": fresh.ledger_recorded, "retried": False,
                "deferred": f"terminal_source:{type(exc).__name__}"}
    if _content_withheld(detail):
        return None  # the control read did not fetch the bill; the usual engine path can
    from ouroboros.usage_accounting import UsageScope, usage_scope

    with usage_scope(UsageScope()):
        return record_terminal_money(root, fresh, detail)


def record_terminal_money(root, entry, detail: dict, *, failures=None, terminal_read_owed=False) -> dict:
    """The old exact session accounting, without project retirement or output ACK."""
    from ouroboros.execution_domain import is_peer_ref

    if c.names_another_run(detail, entry.run_id):
        raise ValueError("terminal money belongs to another run")
    peer = is_peer_ref(entry.engine_ref)
    if entry.settled:
        if peer:
            return {"settled": True, "ledger_recorded": False, "peer_billed": True, "retried": False}
        return {"settled": True, "ledger_recorded": entry.ledger_recorded, "retried": False}
    from ouroboros.delegate_accepted import deferred_money
    if deferred := deferred_money(root, entry):  # an invocation's money lands once, on its one STARTED row
        return {"settled": False, "ledger_recorded": False, "retried": False,
                **({"peer_billed": True} if peer else {}), **deferred}
    from ouroboros.delegate_output import engine_locator
    from ouroboros.gateways.claudexor import final_attempt_facts, run_failure_cause
    from ouroboros.usage_accounting import record_subscription_session

    summary = c.summary_of(detail)
    if not c.is_terminal(detail):
        raise ValueError("cannot record terminal money for a live execution")
    observed = final_attempt_facts(detail, entry.run_id)
    settlement = {
        "run_id": entry.run_id, "task_id": entry.task_id, "root_task_id": entry.root_task_id,
        "parent_task_id": entry.parent_task_id, "route": entry.route_id, "source": entry.source,
        "category": entry.category, "model": observed.get("model", ""), "observed_attempt": observed,
        "state": str(summary.get("state") or ""), "preserve_containment": True,
        "terminal_read_owed": terminal_read_owed is True and not entry.review_owned and entry.source != "deep_self_review"}
    if peer:
        # Peer letters are paid and booked on the receiving Ouroboros, never on the sender's ledger or caps.
        from ouroboros.gateways.peer import _normalized_peer_cost

        raw_peer_cost = detail.get("peerCost")
        if not isinstance(raw_peer_cost, dict):
            final_summary = detail.get("finalSummary")
            raw_peer_cost = final_summary.get("cost") if isinstance(final_summary, dict) else {}
        peer_cost = _normalized_peer_cost(raw_peer_cost)
        failure = summary.get("failure") if isinstance(summary.get("failure"), dict) else {}
        facts = summary.get("outcomeFacts") if isinstance(summary.get("outcomeFacts"), dict) else {}
        failed = {} if str(summary.get("state") or "") in c.SUCCEEDED_STATES else {
            "requested_model": entry.model, "failure_code": str(failure.get("code") or summary.get("refusalCode") or ""),
            "reported_cause": run_failure_cause(failure) or str(summary.get("error") or ""),
            "outcome_reason": str(facts.get("reason") or "")}
        entry.settled = c.emit(root, c.SETTLED, {
            **settlement, **failed, "billed_by": "peer", "peer_cost": peer_cost,
            "cost_usd": None, "cost_final": True,
            "spend_disclosed": False, "spend_estimated": False, "cost_partial": False,
            "credential_profile_id": "", "access_profile": str(summary.get("effectiveAccess") or ""),
            "engine_locator": engine_locator(detail)})
        if entry.settled:
            entry.ledger_recorded = True
            entry.engine_locator = engine_locator(detail)
        return {"settled": entry.settled, "ledger_recorded": False, "peer_billed": True, "retried": True}
    from ouroboros.delegate_custody_usage import disclosed_cost, recorded_session_cost
    cash = disclosed_cost(summary, attempt_execution=detail.get("attemptExecution"), budget=detail.get("budget"))
    profile, access = observed.get("profile_id", ""), str(summary.get("effectiveAccess") or "")
    if not entry.ledger_recorded:
        try:
            from ouroboros.install_identity import require_owned_root

            require_owned_root(entry.ledger_root or root)  # the usage store is not behind ``open_store``'s check
            attempt_id = record_subscription_session(entry.run_id, drive_root=pathlib.Path(entry.ledger_root or root),
                route=entry.route_id, model=observed.get("model", ""), task_id=entry.task_id,
                root_task_id=entry.root_task_id, parent_task_id=entry.parent_task_id,
                category=entry.category, source=entry.source,
                prompt_tokens=c.disclosed_tokens(summary.get("inputTokens")),
                completion_tokens=c.disclosed_tokens(summary.get("outputTokens")),
                cached_tokens=c.disclosed_tokens(summary.get("cachedInputTokens")),
                input_token_usage=summary.get("inputTokenUsage"), attempt_execution=detail.get("attemptExecution"),
                effort_resolution=observed.get("effort_resolution"),
                spend_usd=summary.get("spendUsd"), spend_estimated=summary.get("spendEstimated") is True,
                budget=detail.get("budget"), credential_profile_id=profile, access_profile=access,
                **{key: getattr(entry, key) for key in REVIEW_ATTRIBUTION_KEYS})
        except Exception as exc:
            if _collection_failure(entry, "money", exc, failures):
                c.emit(root, c.SETTLE_FAILED, {"run_id": entry.run_id, "task_id": entry.task_id,
                                             "route": entry.route_id, "step": "ledger_write"})
        else:
            entry.ledger_recorded = True
            c.emit(root, c.LEDGER_RECORDED, {"run_id": entry.run_id, "task_id": entry.task_id,
                "root_task_id": entry.root_task_id, "parent_task_id": entry.parent_task_id, "route": entry.route_id})
            if not entry.review_owned:
                _emit_session_usage(root, entry, summary, observed, attempt_id)
    if entry.ledger_recorded:
        # A row booked from an earlier reading stands: this one final receipt repeats it, never a later amount, so a
        # row that cannot be read now leaves the receipt owed. The answer is retained and delivered without it.
        try:
            cash = recorded_session_cost(root, entry, allow_stale=False) or cash
        except Exception as exc:
            if _collection_failure(entry, "money", exc, failures):
                c.emit(root, c.SETTLE_FAILED, {"run_id": entry.run_id, "task_id": entry.task_id,
                                             "route": entry.route_id, "step": "ledger_read"})
            return {"settled": False, "ledger_recorded": True, "retried": True}
        if failures is not None:
            failures.pop("money", None)
        spend = cash["cost_usd"]
        failure = summary.get("failure") if isinstance(summary.get("failure"), dict) else {}
        facts = summary.get("outcomeFacts") if isinstance(summary.get("outcomeFacts"), dict) else {}
        failed = {} if str(summary.get("state") or "") in c.SUCCEEDED_STATES else {
            "requested_model": entry.model, "failure_code": str(failure.get("code") or ""),
            "reported_cause": run_failure_cause(failure), "outcome_reason": str(facts.get("reason") or "")}
        entry.settled = c.emit(root, c.SETTLED, {
            **settlement, **failed, "cost_usd": spend, "cost_final": cash["cost_final"],
            "spend_disclosed": spend is not None, "spend_estimated": cash["cost_estimated"], "cost_partial": cash["cost_partial"],
            "credential_profile_id": profile, "access_profile": access, "engine_locator": engine_locator(detail)})
        if entry.settled:
            entry.engine_locator = engine_locator(detail)
            from ouroboros.subscription_census import note_limit_failure

            note_limit_failure(failed.get("failure_code"))  # a limit code asks the census duty for a pass
            try:
                from ouroboros.subagent_history import record_session_execution
                record_session_execution(root, entry, detail, observed)
            except Exception:
                log.debug("Session history unavailable", exc_info=True)
    return {"settled": entry.settled, "ledger_recorded": entry.ledger_recorded, "retried": True}


def _emit_session_usage(root, entry, summary, observed, attempt_id):
    """Best-effort telemetry after money; a missing event never repeats inference.

    The custody event already represents unknown/legacy sessions. Only a valid
    native split adds token facts. Recollection can repeat this row; consumers
    key it by run, while the ledger remains the sole monetary authority.
    """
    from ouroboros.review_session_usage import session_usage_facts
    from ouroboros.contracts.record_contract import RECORD_CONTRACT_VERSION
    from ouroboros.event_usage import event_token_counts
    from ouroboros.utils import append_jsonl, utc_now_iso

    facts = session_usage_facts(entry.run_id, requested_route=entry.route_id,
                                observed_attempt=observed, summary=summary)
    if "input_token_usage" not in facts:
        return
    try:
        append_jsonl(c.event_log_path(root), {
            "type": "llm_usage", "ts": utc_now_iso(), "record_contract_version": RECORD_CONTRACT_VERSION,
            "task_id": entry.task_id, "root_task_id": entry.root_task_id or entry.task_id,
            "parent_task_id": entry.parent_task_id, "delegation_role": "subagent" if entry.parent_task_id else "",
            "source": entry.source, "category": entry.category, "provider": "claudexor", "api_key_type": "claudexor",
            "model": "", "claudexor": facts["claudexor"], "input_token_usage": facts["input_token_usage"],
            **event_token_counts(facts),
            "accounting_authority": "physical_attempt_ledger", "ledger_attempt_ids": [attempt_id],
        })
    except Exception:
        log.warning("Delegated usage event unavailable for %s", entry.run_id, exc_info=True)


def earlier_answer_owed(entry, full):
    """A published, bound whole final can still owe this one explicit read of its earlier answer."""
    from ouroboros.delegate_output import earlier_read_retry

    return (not output_owed(entry) and isinstance(full, dict) and not full.get("content_withheld")
            and full.get("run_id") == entry.run_id and full.get("state") == entry.terminal_state == "succeeded"
            and earlier_read_retry(full.get("primary_output")) == "transient")


def _retain_output(root, entry, detail, gateway, staging_task_id="", output_authority=None, *,
                   retained=None, staging_allowed=None, fact_snapshot=None):
    from ouroboros.delegate_output import refresh_terminal_primary, retain_terminal_bytes
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC
    from ouroboros.store import StoreError
    from ouroboros.tools.delegate_terminal_evidence import resolved_terminal_payload, state_booked_cost

    full = retained if retained is not None else retained_payload(root, entry, require_complete=False)
    if full is None or full.get("content_withheld") or _content_withheld(detail):
        # A legacy row has no captured grant, and a content-withheld Stop stub must never be
        # promoted to complete by reusing its empty primary_output.
        authority = _shape(entry) if entry.access or output_authority is None else output_authority
        full, complete, disclosure = resolved_terminal_payload(entry.run_id, detail, authority, entry, gateway,
                                                               timeout_sec=SHORT_POLL_TIMEOUT_SEC)
    else:
        # The same observed terminal already has an exact presentation source. Retrying what it still owes (the
        # final's whole text, an earlier answer whose read failed for now) does not re-derive its grant/containment;
        # a final already whole keeps the disclosure of how it was verified.
        previous = full.get("primary_output")
        primary, complete, disclosure = refresh_terminal_primary(
            gateway, entry.run_id, detail, previous, timeout_sec=SHORT_POLL_TIMEOUT_SEC,
            disclosure=full.get("primary_output_full"))
        if retained is not None and primary == previous:
            return {"complete": True, "published": True, "retry": ""}  # no new bytes, even for a new reader
        full["primary_output"] = primary
    if disclosure is not None:
        full["primary_output_full"] = disclosure
    # Choose the shelf after engine I/O. A superseded recipient loses delivery,
    # not the body's obligation to retain what it just read for the starter.
    if staging_allowed is not None and not staging_allowed():
        staging_task_id = ""
    # A claimed continuation can bind during I/O. Prefer its fresh head, but
    # metadata unreadability must not discard already acquired output.
    try:
        fresh = current.run(root, entry.run_id)
    except (OSError, StoreError):
        log.debug("Continuation head unavailable while retaining %s", entry.run_id, exc_info=True)
        fresh = entry
    if fresh is not None and fresh.superseded_by:
        full["superseded_by"] = fresh.superseded_by
    state_booked_cost(root, entry, full)  # a row an earlier reading booked: these bytes outlive this delivery
    # An earlier read still owed leaves the final complete. No reader can use the
    # updated primary until its artifact and publication have both been confirmed.
    text = json.dumps(full, ensure_ascii=False, indent=2)
    artifact = retain_terminal_bytes(root, staging_task_id or entry.task_id, entry.run_id, text, text.encode("utf-8"))
    if artifact is None:
        return {"retry": "transient"}
    retry = "" if complete else (disclosure or {}).get("retry", "changed_input")
    if (entry.output_sha == artifact["sha256"] and entry.output_source == artifact["source"]
            and entry.output_complete == complete
            and entry.output_terminal_sha == entry.terminal_source.get("sha256")):
        return {"artifact": artifact, "complete": complete, "published": True, "retry": retry}
    # The folder this read mirrored of that observation's remote facts is published with its answer, in the one row
    # that lands or does not (``apply_output_spilled``); a later refused write of the attempt cannot lose it.
    published = c.emit(root, c.OUTPUT_SPILLED, {"run_id": entry.run_id, "task_id": entry.task_id,
        "artifact": artifact["source"]["path"], "source": artifact["source"], "bytes": artifact["bytes"],
        "sha256": artifact["sha256"], "terminal_sha": entry.terminal_source.get("sha256", ""),
        "total_chars": len(text), "staged": True, "full_content": complete,
        **({"fact_snapshot": fact_snapshot} if fact_snapshot else {})})
    return {"artifact": artifact, "complete": complete, "published": published,
            "retry": retry if published else "transient"}


def directory_discard_owed(entry) -> bool:
    """An evidence-only engine directory copy whose discard receipt has not yet landed."""
    from ouroboros.delegate_directory import is_directory_run
    from ouroboros.delegate_registration_policy import evidence_only

    return bool(entry is not None and capture_required(entry) and is_directory_run(entry) and evidence_only(entry))


def collect_terminal(root, run_id: str, *, gateway=None, detail: dict | None = None,
                     allow_review: bool = False, staging_task_id: str = "", staging_allowed=None, stopped=None, failures=None,
                     output_authority=None, recapture=False, generation=GENERATION, background=False,
                     output_retry=False, gateway_factory=None, earlier_reader=None, read_custody=None) -> dict:
    """One result-owner entry for foreground collection and the body, including recovered debt.

    A contending caller reads committed facts; it never times out an integration
    or evicts a live collector. No queue/root/money lock is held at this entry.
    ``output_retry`` is an explicit wait: owed output and money retry even when this generation's
    attempt already ran; capture and named evidence still follow ``collection_due``.
    ``earlier_reader`` attaches, where no gateway is in hand, for the one read a whole final may still owe (its
    earlier answer's): that gateway serves the output's retention alone, never capture, evidence or a disposition.
    A pass attaches to the run's engine at most once: when ``gateway_factory`` was already tried, its answer stands.
    ``staging_allowed`` rechecks a retry recipient after the read and before staging; unproven authority leaves the
    same publication owed or retained on the physical starter's shelf.
    ``read_custody`` lets an explicit successor classify failed keyed reads. The best-effort head refresh during
    retention still falls back to the pre-I/O row so it cannot discard output already acquired.
    The folder a remote run's facts were mirrored into (``fact_snapshot``, bound to its observation by the SHA) is
    published in the row of the answer it was read with (``_retain_output``); a pass whose custody does not hold what
    it mirrored (every write that carried it refused) is ``pending`` with ``reason: fact_snapshot_unrecorded``, and so is
    one whose own answer row came back refused (``output_retention.published`` False); bytes it left as they were are not.
    """
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.delegate_continuation import disposition_refusal
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from ouroboros.tools.subagent_integration_delegated import retain_run_evidence
    from ouroboros import delegate_capture_job

    root = pathlib.Path(root)
    read_run = read_custody if read_custody is not None else current.run
    if stopped is not None and stopped():
        return {"status": "pending", "reason": "runtime_closing"}
    entry = read_run(root, run_id)
    if entry is None or (entry.review_owned and not allow_review):
        return {"status": "unavailable", "reason": "collection_owner_mismatch"}
    if getattr(entry, "_pending_stop_binding", False):
        return {"status": "pending", "reason": "custody_publication_unconfirmed"}
    if detail is not None:
        observe_run(root, entry, detail)
    entry = read_run(root, run_id)
    if entry is None or not entry.terminal_source:
        return {"status": "pending", "reason": "terminal_not_observed"}
    lock, held = c.disposition_lock_path(root, entry), {}
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = acquire_exclusive_file_lock(lock, timeout_sec=0, owner_aware_stale=True, outcome=held)
    if fd is None:  # only contention is another collector; any other refusal keeps the platform's cause
        return ({"status": "pending", "reason": "collection_in_progress"} if held.get("reason") == "contention"
                else {"status": "pending", "reason": "collection_lock_unavailable", "lock_outcome": dict(held)})
    capture, accepted, transient, gone = None, False, False, False
    retention = {}
    errors = []
    owned_gateway = earlier_gateway = None
    try:
        entry = read_run(root, run_id)
        if entry is None:
            return {"status": "unavailable", "reason": "custody_missing"}
        if entry.named_evidence:
            saved_named_evidence(root, entry)  # addressed validation; never called by tick
        prepared = delegate_capture_job.ready_result_owed(entry)
        discard_owed = directory_discard_owed(entry)
        due = (allow_review or (output_retry and prepared)
               or (discard_owed and entry.patch_captured
                   and (gateway is not None or (output_retry and gateway_factory is not None)))
               or collection_due(entry, generation=generation, recapture=recapture))
        # Reread the publication under the lock: an intervening successful read
        # or a failed COLLECTION_ATTEMPTED write cannot decide this retry.
        final_owed = output_owed(entry)
        retained = retained_payload(root, entry) if output_retry and not final_owed else None
        earlier_only = earlier_answer_owed(entry, retained)
        if not due and not (output_retry and (final_owed or earlier_only or not entry.settled)):
            return {"status": "pending" if collection_pending(entry) else "collected",
                    "workspace_capture": capture_projection(root, entry, reader_task_id=staging_task_id), "errors": []}
        output_attempt = entry.collection_attempt.get("output") or {}
        retry_final = final_owed and (output_retry or recapture or not output_attempt
            or output_attempt.get("terminal_sha") != entry.terminal_source.get("sha256")
            or (output_attempt.get("retry") == "transient" and output_attempt.get("generation") != generation))
        retry_output = earlier_only or retry_final
        attached = (gateway is None and gateway_factory is not None
                    and (retry_final or (due and discard_owed)
                         or (not background and not prepared and capture_required(entry))))
        if attached:
            try:  # the run's own engine (``execution_domain``), else the caller's discovery
                owned_gateway = gateway = run_gateway(entry, gateway_factory)
            except Exception:
                pass  # Retained output, local capture and money do not require transport.
        # Terminal result reads use only the recorded store; retained detail still settles its own money.
        output_gateway = gateway if gateway is not None and not run_store_refusal(gateway, entry) else None
        if earlier_only and gateway is None:
            try:  # only an earlier answer's read is owed: with no transport to take it, it stays owed
                earlier_gateway = (run_gateway(entry, earlier_reader)
                                   if earlier_reader is not None and not attached else None)
            except Exception:
                pass
            retry_output = earlier_gateway is not None and not run_store_refusal(earlier_gateway, entry)
        retry_capture = recapture or legacy_cap(entry) or (entry.collection_attempt.get("generation") != generation
            and (entry.named_evidence.get("retry") == "transient" or entry.capture_job.get("retry") == "transient"))
        if (background and retry_final and output_gateway is not None and entry.collection_attempt.get("inputs")
                and entry.collection_attempt.get("generation") != generation):  # an attempt made, not just a pinned folder
            # One new body may refresh owed output. Money alone never needs engine I/O.
            from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC
            try:
                observe_run(root, entry, output_gateway.get_run(run_id, timeout_sec=SHORT_POLL_TIMEOUT_SEC))
            except Exception as exc:
                gone = getattr(exc, "status_code", 0) == 404 and entry.daemon_store_id in ("", c.answering_store_id(exc))
                _collection_failure(entry, "observation", exc, failures)
            entry = read_run(root, run_id)
        try:
            detail = _read_source(root, entry, entry.terminal_source)
        except (OSError, ValueError, RuntimeError) as exc:
            _collection_failure(entry, "terminal_source", exc, failures)
            if due:
                record_attempt(root, entry, generation=generation, retry=failure_retry(exc),
                               output={} if gone else None,  # the run is gone too: no earlier read is worth a wait
                               errors=[f"terminal_source:{type(exc).__name__}"])
            return {"status": "pending", "reason": "terminal_source_unavailable"}
        if retry_output and output_gateway is not None and _content_withheld(detail):
            # A terminal-control Stop read-back withheld /result and prose; upgrade through an
            # ordinary read when the link permits it, without ever faking an empty ordinary result.
            from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC
            try:
                upgraded = observe_run(root, entry, output_gateway.get_run(run_id, timeout_sec=SHORT_POLL_TIMEOUT_SEC))
            except Exception as exc:
                _collection_failure(entry, "observation", exc, failures)
            else:
                if upgraded:
                    if read_custody is not None:
                        candidate = read_run(root, run_id)
                    try:
                        if read_custody is None:
                            candidate = read_run(root, run_id)
                        if candidate is not None:
                            detail = _read_source(root, candidate, candidate.terminal_source)
                            entry = candidate
                    except Exception as exc:
                        _collection_failure(entry, "observation", exc, failures)
        terminal_sha = entry.terminal_source["sha256"]
        fact_snapshot = None
        if retry_output:
            if not (stopped is not None and stopped()):
                observed = detail
                try:
                    detail = complete_terminal_facts(output_gateway, run_id, observed)
                except OSError as exc:
                    _collection_failure(entry, "remote_facts", exc, failures)
                if folder := fact_folder(entry, observed, detail):
                    fact_snapshot = {"terminal_sha": terminal_sha, "run_dir": folder}
            try:
                retention = _retain_output(root, entry, detail, output_gateway if gateway is not None else earlier_gateway,
                                           staging_task_id, output_authority, retained=retained if earlier_only else None,
                                           staging_allowed=staging_allowed, fact_snapshot=fact_snapshot)
            except Exception as exc:
                errors.append(f"output:{type(exc).__name__}")
                retention = {"retry": failure_retry(exc)}
                _collection_failure(entry, "output", exc, failures)
            else:
                if failures is not None:
                    failures.pop("output", None)
            if retry_final:
                output_attempt = {"terminal_sha": terminal_sha, "generation": generation,
                                  "retry": retention.get("retry", "")}
        transient |= output_attempt.get("retry") == "transient"
        entry = read_run(root, run_id)
        closing = stopped is not None and stopped()
        if closing:
            from ouroboros.execution_domain import is_peer_ref

            peer = is_peer_ref(entry.engine_ref)
            money = {"settled": entry.settled, "ledger_recorded": False if peer else entry.ledger_recorded,
                     **({"peer_billed": True} if peer else {})}
        else:
            money = record_terminal_money(root, entry, detail, failures=failures)
        entry = read_run(root, run_id)
        # This lock is shared with continue/apply. A possibly-started successor
        # owns the mutable snapshot, even before it has a bound run id.
        if (due and entry is not None and not (stopped is not None and stopped())
                and not disposition_refusal(root, entry)):
            try:
                if discard_owed and entry.patch_captured and not prepared:
                    capture = (capture_terminal_patch_for_drive(root, entry, gateway=gateway, retain_investigation=False)
                               if gateway is not None else capture_projection(root, entry, reader_task_id=staging_task_id))
                elif (background or prepared) and (entry.execution_root or entry.resource_ref.get("workspace_kind") == "directory") \
                        and not is_in_place_run(entry):  # an in-place run's capture is its fixed projection
                    capture = delegate_capture_job.request_or_result(root, entry, generation=generation, recapture=retry_capture)
                    if capture.get("status") != "pending":
                        if not delegate_capture_job.accept_result(root, entry, capture):
                            capture = {"status": "pending", "note": "The capture binding changed before publication."}
                else:
                    capture = capture_terminal_patch_for_drive(root, entry, gateway=gateway, retain_investigation=False)
                if isinstance(capture, dict) and capture.get("status") == "failed":  # a typed failure stays owed
                    raise RuntimeError(str(capture.get("note") or "patch capture failed"))
            except Exception as exc:
                errors.append(f"capture:{type(exc).__name__}")
                transient |= failure_retry(exc) == "transient" or (capture or {}).get("retry") == "transient"
                _collection_failure(entry, "capture", exc, failures)
                if capture and capture.get("status") in delegate_capture_job.READY:
                    capture = capture_projection(root, read_run(root, run_id) or entry, reader_task_id=staging_task_id)
            else:
                accepted = True
                if failures is not None:
                    failures.pop("capture", None)
        entry = read_run(root, run_id)
        if entry is not None:
            closing = stopped is not None and stopped()
            # Named evidence and evidence-only cleanup come AFTER full output
            # retention. Mutating results remain the author's decision.
            if not closing and accepted and capture and entry.output_complete and entry.output_source:
                try:
                    capture = retain_run_evidence(root, entry, capture, gateway, recapture=retry_capture,
                                                  named=(capture.get("named_evidence") or {}) if background else None)
                    transient |= isinstance(capture, dict) and capture.get("retry") == "transient"
                except Exception as exc:
                    errors.append(f"named_evidence:{type(exc).__name__}")
                    transient |= failure_retry(exc) == "transient"
                    _collection_failure(entry, "named_evidence", exc, failures)
            if not closing and entry.project_persistent and entry.project_owned:
                c.retire_project(root, gateway, entry)  # records kept, never deletes the project
            fresh = read_run(root, run_id)
            named = fresh.named_evidence
            retry = ("transient" if closing or transient or not fresh.settled
                     or named.get("retry") == "transient" else "changed_input" if output_owed(fresh) else "")
            if due or retry_final:
                record_attempt(root, fresh, terminal_sha=terminal_sha, generation=generation, retry=retry, errors=errors,
                               output=output_attempt, fact_snapshot=fact_snapshot)
            elif fact_snapshot is not None:  # an earlier answer's pass: its address joins the attempt already made
                record_fact_snapshot(root, fresh, fact_snapshot)
            # What this pass mirrored is owed until custody holds it, with the answer's row or the attempt's, and so is
            # the answer row it published and custody refused (``published`` is False only then): no row can remember
            # either, so the return says it is not collected, whatever else the attempt recorded.
            unrecorded = fact_snapshot is not None and (
                (read_run(root, run_id) or fresh).collection_attempt.get("fact_snapshot") != fact_snapshot)
            shown = capture
            if capture and not is_in_place_run(fresh) and fresh.resource_ref.get("workspace_kind") != "directory":
                # With its recorded decision, as capture_projection shows it. A decided run's capture still owed
                # to maintenance has read nothing yet: its saved capture is shown, with readers for the task this
                # delivery is staged for, and ``capture`` stays pending for the wake below (#1651).
                shown = (capture_projection(root, fresh, reader_task_id=staging_task_id)
                         if fresh.patch_result_lost or (capture.get("status") == "pending"
                                                       and fresh.patch_disposed in ("applied", "rejected"))
                         else _decided(fresh, capture))
            return {"status": ("pending" if unrecorded or retention.get("published") is False
                               or collection_pending(fresh) else "collected"),
                    "settlement": money, "workspace_capture": shown, "output_retention": retention, "errors": errors,
                    **({"reason": "fact_snapshot_unrecorded"} if unrecorded else {})}
        return {"status": "unavailable", "reason": "custody_missing"}
    finally:
        release_exclusive_file_lock(lock, fd)
        if background and capture and capture.get("status") == "pending":
            from ouroboros.maintenance import child
            child.request()  # Its zero-wait lookup must follow our final store publication.
        for opened in (owned_gateway, earlier_gateway):
            if opened is not None:
                opened.close()


def retained_payload(root, entry, *, require_complete: bool = True) -> dict | None:
    """Read verified canonical body bytes, without claiming a reader consumed them."""
    if (not entry.output_source or (require_complete and not entry.output_complete)
            or entry.terminal_source and entry.output_terminal_sha != entry.terminal_source.get("sha256")):
        return None
    try:
        return _read_source(root, entry, entry.output_source)
    except Exception:
        log.warning("Retained output unavailable for %s", entry.run_id, exc_info=True)
        return None


def _decided(entry, block: dict, *, unread=False) -> dict:
    """A recorded apply or reject, with who recorded it (#1651): the current custody fact, never a
    chain replay; a row reduced before the disposer was projected reads ``not_recorded``. Nothing
    is owed after it, so the undecided capture's note no longer applies. A loss over a failed capture
    that saved file changes says they stay (its block counts them); ``unread`` (a saved manifest that
    exists but cannot be read) leaves that count unknown, so no loss note then says nothing was kept."""
    if entry.patch_disposed not in ("applied", "rejected"):
        return block
    by = entry.patch_disposed_by
    who = (f"its starter {by}" if by == entry.task_id else f"task {by}, not its starter {entry.task_id}") \
        if by else "a task not recorded"
    kept = int(block.get("file_output_count") or 0)
    what = (entry.patch_disposed if not entry.patch_result_lost else
            f"rejected as lost: its private copy was gone before a patch was captured; the {kept} file change"
            f"{'s' * (kept != 1)} its failed capture saved {'is' if kept == 1 else 'are'} kept and never applied" if kept else
            "rejected as lost: its private copy was gone before a patch was captured; its saved capture cannot be "
            "read, so whether file changes it saved are kept is unknown, and nothing was applied" if unread else
            "rejected as lost: its private copy was gone and no saved or pinned result named it, so nothing "
            "was kept or applied")
    return {**block, "disposition": entry.patch_disposed, "disposed_by": by or "not_recorded",
            **({"result_lost": True} if entry.patch_result_lost else {}),
            **({"file_output_count": kept} if entry.patch_result_lost and not unread else {}),
            "note": f"Decided by {who}: {what}. No apply or reject is owed."}


def capture_projection(root, entry, *, reader_task_id="") -> dict | None:
    """Existing captured manifest or an honest pending fact; never triggers capture.

    A Git run's saved named-evidence summary rides along, so saved-result and
    retry-successor delivery keep its status and reader. A Git or skill run's recorded
    decision rides with its disposer; an engine directory keeps its own block."""
    from ouroboros.delegate_capture_job import READY, manifest_recorded, ordinary_git
    from ouroboros.delegate_directory import in_place_block
    from ouroboros.tools.delegate_integration import capture_receipt_unwritten

    if is_in_place_run(entry):
        return in_place_block(entry)
    directory = entry.resource_ref.get("workspace_kind") == "directory"
    if not entry.execution_root and not directory:
        return None
    cap_dir = c.delegated_capture_dir(root, entry.task_id, entry.run_id if directory else c.capture_key(entry))
    try:
        raw = (cap_dir / "workspace_patch.json").read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
        if not isinstance(manifest, dict):  # well-formed JSON that is no manifest reads as unreadable
            raise ValueError("a capture manifest is a JSON object")
    except (OSError, ValueError) as exc:
        from ouroboros.delegate_registration_policy import evidence_only

        if evidence_only(entry):  # no author decision is owed
            return {"status": "pending", "note": "Body capture is still owed; evidence only, never applied.",
                    "patch_disposition": entry.patch_disposed or "not_applicable"}
        if not directory and entry.patch_disposed in ("applied", "rejected"):  # decided: nothing is owed
            # Only an absent manifest shows that no capture saved anything.
            return _decided(entry, {"status": "missing"}, unread=not isinstance(exc, FileNotFoundError))
        return {"status": "pending", "note": "Body capture is still owed; no patch was applied. integrate_delegated_patch "
                "prepares a finished run's capture itself and returns it for inspection first.",
                "patch_disposition": entry.patch_disposed or "pending"}
    if directory:
        from ouroboros.delegate_directory import directory_capture_block
        block = directory_capture_block(root, entry, manifest)
    else:
        from ouroboros.tools.delegate_integration import _capture_block
        block = _capture_block(entry, cap_dir, manifest)
        _summary, named = saved_named_evidence(root, entry)
        if named:
            block["named_evidence"] = named
    if ordinary_git(entry) and block["status"] in READY and not manifest_recorded(entry, raw):
        block = capture_receipt_unwritten(block)
    block = capture_readers(block, entry, reader_task_id)
    return block if directory else _decided(entry, block)


def capture_readers(block, entry, task_id):
    """Another admitted reader (retry successor, orphan) gets the starter's exact capture files by absolute
    artifact path, even before publication: the patch, the manifest, a folder copy's publication receipt, the
    named-evidence summary and the run's kept ignored outputs (``returned_outputs``). Only a
    summary the starter's own capture folder holds is addressed; the reader still validates every path."""
    if not block or not task_id or task_id == entry.task_id:
        return block
    shown = {**block, **{f"{kind}_read": {"root": "artifact_store", "path": block[f"{kind}_artifact"]}
                         for kind in ("patch", "manifest", "published")
                         if block.get(f"{kind}_read") and block.get(f"{kind}_artifact")}}
    named, home = block.get("named_evidence"), pathlib.Path(str(block.get("manifest_artifact") or "")).parent
    relative = pathlib.PurePosixPath(str(((named or {}).get("summary_read") or {}).get("path") or ""))
    if (isinstance(named, dict) and block.get("manifest_artifact") and len(relative.parts) == 4
            and relative.parts[:2] == ("delegated_runs", home.name) and relative.name == "summary.json"
            and relative.parts[2].startswith("evidence")):
        shown["named_evidence"] = {**named, "summary_read": {
            "root": "artifact_store", "path": str(home / relative.parts[2] / "summary.json")}}
    outputs = block.get("returned_outputs")
    if isinstance(outputs, dict):  # the run's kept ignored outputs too, each by the absolute path its block names
        shown["returned_outputs"] = {**outputs, "files": [
            {**row, "read": {"root": "artifact_store", "path": row["artifact"]}} for row in outputs.get("files") or ()]}
        if outputs.get("manifest_artifact"):
            shown["returned_outputs"]["manifest_read"] = {"root": "artifact_store", "path": outputs["manifest_artifact"]}
    return shown


_RUNTIMES: dict[str, "BodyRuntime"] = {}
_RUNTIME_LOCK = threading.RLock()


class _Held(NamedTuple):
    """One held run as the body last read it, with what it owes the body, judged once per stamp."""
    stamp: Any  # the custody row's (``write_seq``, ``updated_at``); None for a run read for this tick alone
    entry: Any
    observe: bool  # follow a live run or recover a missing final from its engine
    collect: bool  # mechanical collection is due in ``generation`` (``collection_due``)
    generation: str


class _Jobs:
    """The body's physical jobs, each on a thread of its own: their number is the held runs' own (one read
    and one collection per run, plus the passes and the speech for all of them), never a pool width read from the
    worker setting, behind which a quiet run's held read kept the others waiting (R4 D-h). Threads are joined
    at interpreter exit as the old pool's were (``_join_at_exit``). A journal's receiver is no job of these:
    it holds nothing to finish (``delegate_feed.Feed``)."""
    def __init__(self):
        self.lock, self.threads, self.closed = threading.Lock(), set(), False

    def submit(self, fn, *args, **kwargs) -> Future:
        future = Future()
        def run():
            try:
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(fn(*args, **kwargs))
                    except BaseException as exc:
                        future.set_exception(exc)
            finally:
                with self.lock:
                    self.threads.discard(threading.current_thread())
        with self.lock:
            if self.closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            thread = threading.Thread(target=run, name="run-observe", daemon=True)
            thread.start()
            self.threads.add(thread)
        return future

    def shutdown(self, *, wait=True):
        with self.lock:
            self.closed, threads = True, list(self.threads)
        for thread in threads if wait else ():
            thread.join()


class BodyRuntime:
    """One generation's owned physical jobs. No background job grants actor authority."""
    def __init__(self, root, *, stop_event=None, gateway_factory=None, collection_ready=None):
        from ouroboros.platform_layer import process_start_time

        self.root = pathlib.Path(root).resolve()
        self.external_stop = stop_event
        self.gateway_factory = gateway_factory
        self.collection_ready = collection_ready or (lambda: True)
        self.stop = threading.Event()
        self.changed = threading.Event()
        self.lock = threading.RLock()
        self.runtime_id = uuid.uuid4().hex
        self.birth = process_start_time(os.getpid())
        self.observers = _Jobs()
        self.reads: dict[str, Future] = {}
        self.collections: dict[str, Future] = {}
        self.feed = delegate_feed.Feed(self.root)  # the live speech and the engine's reach (``delegate_feed``)
        self.requested: set[str] = set()
        self.collection_failures: dict[str, dict] = {}
        # Each held run's latest dated execution fact, as the last observation read it.
        self.observed: dict[str, dict] = {}
        self.observation_gaps: dict[str, tuple] = {}
        # The engine's attention token each held run was last fetched at: echoed as ``seen`` so an
        # unchanged question or terminal does not wake the pass again; set only AFTER the fetch.
        self.seen: dict[str, str] = {}
        self._watched: set[str] = set()
        self._ungranted: dict[str, None] = {}  # runs whose grant one detail has not yet held them to (``hold_found_runs``)
        self._holding: tuple = ()  # the last such detail begun (``hold_found_runs``)
        # The held set as this tick last listed it (run id -> ``_Held``), and the instant and this process's custody
        # writes at that listing (``_held``).
        self._held_entries: dict[str, _Held] = {}
        self._listed: tuple | None = None
        # Whether the observed engine serves the compact wait; None until it answered for the runs: the shared pass asks
        # for all (``_watch``). After a no, or an answer that does not say, every held run is read by its address.
        self._compact_wait = None
        self._observing = None
        self._connecting = None
        self._work = EngineClients()  # a work engine's runs are observed through their own engine
        self.thread = threading.Thread(target=self._drive, name="delegated-body", daemon=True)
        try:
            self.thread.start()
        except BaseException:
            self.stop.set()
            self.observers.shutdown(wait=False)
            raise

    @property
    def active(self):
        return self.thread.is_alive() and not self.stop.is_set() and not (
            self.external_stop is not None and self.external_stop.is_set())

    def identity(self):
        return {"active": self.active, "runtime_id": self.runtime_id,
                "pid": os.getpid(), "process_birth": self.birth}

    def ensure_runs(self, pairs, *, task_id: str = "") -> bool:
        if not self.active:
            return False
        ids = []
        for rid, iid in pairs:
            entry = current.run(self.root, str(rid))
            if (entry is None or entry.review_owned or entry.invocation_id != str(iid)
                    or (task_id and entry.task_id != task_id)):
                return False
            ids.append(entry.run_id)
        with self.lock:
            if not self.active:
                return False
            self.requested.update(ids)
            self.changed.set()
        return True

    def _gateway(self):
        if self.gateway_factory is not None:
            return self.gateway_factory()
        from ouroboros.claudexor_daemon import read_owned_gateway
        return read_owned_gateway()

    def _observer_gateway(self, entries=()):
        """One observation client per engine; discovery and handshake never hold the runtime lock. A work engine's
        run (its one entry in ``entries``) is observed through that engine. A client that could not be built is
        recorded for ``entries``: nothing answered them, so the engine's reach hears it."""
        from ouroboros.gateways.claudexor import ClaudexorUnavailable
        from ouroboros.gateways.claudexor_metadata import endpoint_generation

        work = next((entry for entry in entries if getattr(entry, "engine_ref", None)), None)
        with self.lock:
            gateway = self._work.held(work) if work is not None else self._observing
        endpoint = getattr(gateway, "_endpoint", None)
        if getattr(endpoint, "descriptor_path", "") and endpoint_generation(endpoint) is None:
            self._drop_observer_gateway(gateway)  # an old generation, not a healthy client serving another store
        if work is not None:
            try:
                return self._work.get(work)
            except ClaudexorUnavailable as exc:
                self._remember(work, None, error=exc)
                if _peer_observation_lost(work, exc):
                    self._record_peer_observation_lost(work, exc)
                raise
        with self.lock:
            if self._observing is not None:
                return self._observing
            owner = self._connecting is None
            if owner:
                self._connecting = Future()
            pending = self._connecting
        if owner:
            try:
                gateway = self._gateway()
                with self.lock:
                    self._observing = gateway
                pending.set_result(gateway)
            except BaseException as exc:
                pending.set_exception(exc)
            finally:
                with self.lock:
                    self._connecting = None
        try:
            return pending.result()
        except ClaudexorUnavailable as exc:
            for entry in entries:
                self._remember(entry, None, error=exc)
            raise

    def _peer_link_signature(self, ref: dict):
        from ouroboros import peer_channel, peer_links

        place_id = str(ref.get("place_id") or "")
        link_id = str(ref.get("link_id") or "")
        try:
            link = peer_links.outgoing_link(place_id, drive_root=self.root)
        except Exception:
            link = None
        if link is None or link.link_id != link_id:
            return ("unavailable", link_id)
        transport = peer_channel.TRANSPORT_CHANNEL if peer_channel.is_channel_link(link) else str(link.peer_url or "")
        return (link.link_id, transport, str(getattr(link, "remote_unknown_at", "") or ""))

    def _observation_key(self, entry):
        from ouroboros.execution_domain import is_peer_ref
        from ouroboros.gateways.claudexor_metadata import endpoint_generation

        if is_peer_ref(entry.engine_ref):
            return ("peer", entry.invocation_id, self._peer_link_signature(entry.engine_ref))
        gateway = self.engine(entry)
        endpoint = getattr(gateway, "_endpoint", None)
        generation = endpoint_generation(endpoint) if endpoint is not None else id(gateway)
        return generation, entry.invocation_id, entry.daemon_store_id

    def engine(self, entry):
        """The client this run is observed through now, None while none is held."""
        return self._work.held(entry) if entry.engine_ref else self._observing

    def unobservable(self, entry) -> bool:
        """This run's engine, as it stands, was found not to answer for it: nothing is asked until that changes."""
        gap = self.observation_gaps.get(entry.run_id)
        return gap is not None and gap == self._observation_key(entry)

    def _record_peer_observation_lost(self, entry, exc) -> None:
        """Stop polling a peer whose link was lost. Record each episode once, yielding to any standing incident
        even if another writer reports it after this read."""
        fresh = current.run(self.root, entry.run_id) or entry
        record_observation_loss(self.root, fresh, peer_error=exc)
        with self.lock:
            self.observation_gaps[fresh.run_id] = self._observation_key(fresh)

    def _drop_observer_gateway(self, gateway=None):
        if self._work.drop(gateway) and gateway is not None:
            return
        with self.lock:
            if gateway is not None and self._observing is not gateway:
                return
            gateway, self._observing = self._observing, None
        if gateway is not None:
            gateway.close()

    def _drop_if_lost(self, gateway, exc):
        """An unanswered read costs the shared client only when it may be an old engine's: other runs are being read
        on it, and the transport replaces the one connection that failed. While the engine's descriptor names the
        process the client was opened to, it stays. A peer has no descriptor, and a remote engine's is this computer's
        own copy, which outlives a lost SSH session: they cannot tell, so they are opened again."""
        from ouroboros.execution_domain import is_remote_ref
        from ouroboros.gateways.claudexor_metadata import endpoint_generation

        if (not getattr(exc, "status_code", 0) and not getattr(exc, "observation_answered", False)
                and (is_remote_ref(getattr(gateway, "engine_ref", None))
                     or endpoint_generation(getattr(gateway, "_endpoint", None)) is None)):
            self._drop_observer_gateway(gateway)

    _WATCH, _PRIME = "*watch", "*prime"  # the passes for all runs, keyed beside the per-run reads

    def _observation_refusal(self, entry, gateway):
        if refusal := run_store_refusal(gateway, entry):
            self._remember(entry, None, error=refusal)
            return refusal  # keep the shared gateway and the run's last valid attention token
        return None

    def _read(self, entry, seen=None):
        """This run's own detail read, one in flight per run, so a slow one keeps no other run waiting. ``seen`` (the
        engine's token, or a problem's acknowledgement) is echoed only after this read has kept its facts."""
        with self.lock:
            previous = self.reads.get(entry.run_id)
            if previous is None or previous.done():
                self.reads[entry.run_id] = self.observers.submit(self._observe, entry, seen)
            return self.reads[entry.run_id]

    def _observe(self, entry, seen=None):
        """One run's full detail: the addressed read a wake, a fallback beat or a problem row earns.
        The capability question (does this engine serve the compact wait?) is asked beside it, in
        its own guard and off the lock: a question that cannot be asked this beat (a catalog hole)
        is "not supported this beat", nothing is cached, and the old read runs regardless."""
        from ouroboros.gateways import claudexor_observation as observation
        from ouroboros.gateways.claudexor import _READ_TIMEOUT_SEC, SHORT_POLL_TIMEOUT_SEC, ClaudexorUnavailable
        gateway = self._observer_gateway([entry])
        if refusal := self._observation_refusal(entry, gateway):
            raise refusal
        try:
            supported = observation.wait_many_supported(gateway, timeout_sec=SHORT_POLL_TIMEOUT_SEC)
        except ClaudexorUnavailable:
            supported = False
        try:  # an ordinary read's bound: a short one never gets a long detail. It is named, because a remote engine's
            # read without one brings every file of an ended run first (``RemoteEngineGateway.get_run``)
            detail = gateway.get_run(entry.run_id, timeout_sec=_READ_TIMEOUT_SEC)
        except BaseException as exc:
            if self._absorb_refusal(entry, gateway, exc):
                return
            raise
        if supported and not entry.engine_ref:  # a known no is open again; yes and no are the pass's own to say
            with self.lock:
                self._compact_wait = self._compact_wait or None
        if self._absorb_detail(entry, gateway, detail) and seen is not None:
            with self.lock:
                self.seen[entry.run_id] = seen

    def _absorb_refusal(self, entry, gateway, exc) -> bool:
        """Record a refused read; True when the refusal settled the run (an owning store's absence,
        or a terminal fact retention cannot erase), or when peer link revocation stopped observation."""
        self._remember(entry, None, error=exc)
        entry = current.run(self.root, entry.run_id) or entry
        if _peer_observation_lost(entry, exc):
            self._drop_observer_gateway(gateway)
            self._record_peer_observation_lost(entry, exc)
            return True  # Stop hammering the revoked link; custody stays open because remote work may still run.
        if c.daemon_says_absent(exc) and entry.terminal_source:
            return True  # Retention loss cannot erase a terminal fact, including an in-flight publication.
        if c.daemon_says_absent(exc, gateway=gateway, run=entry):
            c.close_absent_run(self.root, gateway, entry, "body_observation_absent", absence=exc)
            return True
        if c.daemon_says_absent(exc):
            record_observation_loss(self.root, entry)
            with self.lock:
                self.observation_gaps[entry.run_id] = self._observation_key(entry)
        self._drop_if_lost(gateway, exc)
        return False

    def _absorb_detail(self, entry, gateway, detail) -> bool:
        """Keep what this detail says; False when the store refused it, so the run stays owed."""
        with self.lock:
            self.observation_gaps.pop(entry.run_id, None)
        if c.summary_of(detail).get("contentWithheld"):
            raise ValueError("execution observation withheld content")
        if getattr(entry, "resume_start_state", None) is not None:
            if c.names_another_run(detail, entry.run_id):
                raise ValueError("execution observation belongs to another run")
            from ouroboros.delegate_resume import recovered_cancel_detail
            # A successful exact read first binds an admission-left-unbound row to the store that
            # answered it (``bind_daemon_store``); a recovered start's facts are then kept only
            # from an answer proved to be its run in its own store (``recovered_cancel_detail``).
            # An unrecognized answer keeps ``unknown`` for a genuine later one and settles nothing.
            c.bind_daemon_store(self.root, gateway, entry)
            if not recovered_cancel_detail(gateway, entry, detail):
                raise ValueError("execution observation does not prove its run in its store")
        hold_to_grant(self.root, gateway, entry, detail)  # the rights floor, before the facts it read are kept
        self._ungranted.pop(entry.run_id, None)
        # A late valid source fact remains evidence; it grants no wait.
        written = observe_run(self.root, entry, detail)
        c.bind_daemon_store(self.root, gateway, entry)
        if entry.containment_fault.get("reason") in c.OBSERVATION_FAULTS:
            c.resolve_containment_fault(self.root, entry, "run_observed",
                                        expected_reason=entry.containment_fault["reason"])
        self._remember(entry, detail)
        self.feed.window(entry, gateway, detail)  # an engine without the run's journal keeps the window view
        return written is not None

    def _watch(self, entries, *, hold=True):
        """One pass over the watched runs through the observation adapter.

        An engine with the compact wait holds the call (its own default window; ``hold=False``
        reads the present state at once, for runs held since the pass in flight began) and
        names the runs whose addressed detail is now due: a question or a terminal, not yet
        fetched under the token echoed as ``seen``. Each due detail is its run's own read (``_read``):
        its facts are published and only then the token acknowledged, so a question is never
        acknowledged unfetched, and a run being read is left out of the next pass.
        An engine without the wait keeps today's beat: one detail read per run per tick.
        The hold is the observer's own tick window, not the engine's: closing the client does
        not wake a receive blocked in a hold on every platform (Linux ``close(2)`` leaves the
        blocked thread to the socket's own end), so a pass ends within the tick plus the
        transport bound (``SHORT_POLL_TIMEOUT_SEC``), never the engine's window. Until the engine has answered one
        for the runs, a pass asks for the present state at once, within an ordinary read's bound (a slow engine
        answers no short one), as each run's own first read had it.
        """
        from ouroboros.gateways import claudexor_observation as observation
        from ouroboros.gateways.claudexor import _READ_TIMEOUT_SEC, SHORT_POLL_TIMEOUT_SEC, ClaudexorUnavailable
        hold, bound = (False, _READ_TIMEOUT_SEC) if self._compact_wait is None else (hold, SHORT_POLL_TIMEOUT_SEC)
        gateway = self._observer_gateway(entries)
        entries = [entry for entry in entries if not self._observation_refusal(entry, gateway)]
        if not entries:
            return
        with self.lock:
            targets = [(entry.run_id, self.seen.get(entry.run_id)) for entry in entries]
        try:
            supported = observation.wait_many_supported(gateway, timeout_sec=bound)
        except ClaudexorUnavailable as exc:
            # A catalog that was not read, or a probe not served: it says nothing about the wait route. A hole
            # leaves the runs unanswered as below, asked again by the next pass; any other failed read (an unread
            # catalog among them) is "not supported this beat", as ``_observe`` reads it: nothing remembered.
            if observation.is_observation_hole(exc):
                self._unanswered(entries, exc, gateway)
                return
            supported = False
        try:
            wake = observation.wait_attention(gateway, targets, wait_sec=delegate_feed._TICK_SEC if hold else 0.0,
                                              timeout_sec=bound) if supported else None
        except ClaudexorUnavailable as exc:
            if not observation.is_observation_hole(exc):
                # A refusal of the pass itself, or an answer outside the contract (never a hole or
                # the engine's own retryable 503, which this pass leaves unanswered): this engine's
                # compact wait is unusable, so every run is read as before (logged once: the
                # engine identity is remembered, nothing re-asks it).
                observation.forget_support(gateway)
                with self.lock:
                    self._compact_wait = False
                log.warning("Body compact wait unusable on this engine (%s); each run's detail is read as before", exc)
            self._unanswered(entries, exc, gateway)
            return
        if supported and wake.hole is not None:  # no answer for the runs: what is known of the wait stays as it was
            self._unanswered(entries, wake.hole, gateway)
            return
        with self.lock:  # the route vanished under us: this pass read details, the next ticks read as before
            self._compact_wait = supported and wake.source != "detail"
        if not supported:
            return  # the next tick reads each run as before
        for index, (entry, row) in enumerate(zip(entries, wake.rows)):
            if not self.active:
                return
            if row.detail is not None:  # the route vanished under us: this pass read details, as before
                self._absorb_detail(entry, gateway, row.detail)
                continue
            if row.problem is not None or row.error is not None:
                # The engine could not place the run in this pass; only the addressed read, with
                # its store identity, may say the run is absent (``daemon_says_absent``). Once it
                # answered, the problem is acknowledged so the next pass holds again instead of
                # answering the same problem at once.
                self._read(entry, observation.ACKNOWLEDGED_PROBLEM if row.problem is not None else None)
                continue
            if getattr(entry, "resume_start_state", None) == "unknown":
                from ouroboros.delegate_resume import observe_bound_state, recovered_cancel_store
                # wait-many binds each summary by its position in the ordered target list: the
                # position names the run but proves no store (a substituted store's row binds by
                # position just as well), so the existing store/gateway link must hold too. An
                # unrecognized summary keeps ``unknown`` for a genuine later answer and is no
                # reason to skip this run's ordinary handling below.
                if (row.run_id != entry.run_id or not recovered_cancel_store(gateway, entry)
                        or observe_bound_state(self.root, entry, row.status) is False):
                    continue
            if wake.needs_attention(index):
                self._read(entry, row.token)
            elif row.pending is False and entry.pending_interaction_ids:
                # Answered since this observer last read the run: one addressed read clears
                # the question from custody. Every other quiet row stays read-free.
                self._read(entry)
            else:
                # A quiet row names no access. A run with a recorded grant that this pass has not observed yet still
                # owes its grant the one detail read (``hold_found_runs``), so a later run the engine ran wider is held
                # within seconds, not only at its first question, a problem or its end. A run already observed -- a
                # question fetched, a hole, an earlier row -- has been held or is owed by another route, and a row with
                # a pending question earns its read through the question, not here.
                with self.lock:
                    owed = row.pending is False and entry.access and entry.run_id not in self.observed
                self._remember(entry, None, row=row)
                c.bind_daemon_store(self.root, gateway, entry)
                if owed:
                    self._ungranted[entry.run_id] = None

    def _unanswered(self, entries, hole, gateway):
        """Nothing was learned about these runs this pass: the hole is each run's execution fact."""
        for entry in entries:
            self._remember(entry, None, error=hole)
        self._drop_if_lost(gateway, hole)

    def _remember(self, entry, detail, *, error=None, row=None):
        """Keep this read's execution fact for readers that must not poll the engine themselves
        (``gateway/reply_preparation.py``), including a received HTTP refusal; ``row`` is the
        compact wait's answer for a run whose detail this pass did not need."""
        from ouroboros.gateways.claudexor_observation import question_attention

        summary = c.summary_of(detail) if detail is not None else {}
        waiting, async_only = question_attention(detail) if detail is not None else (False, False)
        if row is not None:
            # The compact row says the same as the detail would: an opted-in engine marks a row
            # whose questions are all async ``blocking: false``; unknown keeps the blocking meaning.
            summary = {"state": row.status or ""}
            waiting, async_only = bool(row.pending), bool(row.pending) and row.blocking is False
        answered = detail is not None or row is not None or bool(getattr(error, "status_code", 0))
        self.feed.reached(entry, answered=answered, error=error)
        fact = {"run_id": entry.run_id, "task_id": entry.task_id, "invocation_id": entry.invocation_id,
                "answered": answered,
                "error_code": str(getattr(error, "code", "")), "http_status": getattr(error, "status_code", 0),
                "run_state": str(summary.get("state") or ""),
                "waiting_on_user": waiting, "async_questions_only": async_only,
                "at": time.monotonic()}  # dated on this process's clock, like every in-process reader
        with self.lock:
            previous, self.observed[entry.run_id] = self.observed.get(entry.run_id), fact
        self.feed.record(entry, fact, error)  # the parent's dated view, written only when it changed
        if delegate_feed.run_activity(fact) is True and delegate_feed.run_activity(previous) is not True:
            delegate_feed.announce_working(entry)  # first seen working too: a restarted host's idle cue learns of it

    def observation(self, run_id) -> dict:
        with self.lock:
            return dict(self.observed.get(str(run_id)) or {})

    def _collect(self, run_id, recapture=False):
        with self.lock:
            failures = self.collection_failures.setdefault(run_id, {})
        return collect_terminal(self.root, run_id, gateway_factory=self._gateway, stopped=lambda: not self.active,
                                failures=failures, recapture=recapture, generation=self.runtime_id, background=True)

    def _reread_terminal(self, entry):
        """An unchanged missing reply waits for the maintenance beat even while sleep checks custody.
        Changed facts or a newly reachable store earn an immediate read. delegate_wait reads separately."""
        from ouroboros.runtime_limits import BODY_MAINTENANCE_INTERVAL_SEC

        rid, now = entry.run_id, time.monotonic()
        key = self.runtime_id, entry.invocation_id, entry.daemon_store_id, entry.observation_seq
        failures = self.collection_failures.setdefault(rid, {})
        previous = failures.get("terminal_read")
        # unobservable() has already ruled out a current gap. Its replacement gets one immediate try.
        restored = self.observation_gaps.pop(rid, None) is not None
        if previous and previous[0] == key and now < previous[1] and not restored:
            return
        self._read(entry)
        failures["terminal_read"] = key, now + BODY_MAINTENANCE_INTERVAL_SEC

    def _owing(self, stamp, entry, woken=None) -> _Held:
        from ouroboros.delegate_resume import ACTIVE, recovered_writers_changed

        if getattr(entry, "_pending_stop_binding", False):  # remote Stop owns the temporary row until STARTED
            return _Held(stamp, entry, False, False, self.runtime_id)
        if getattr(entry, "resume_start_state", None) in ACTIVE:
            # This row just changed (possibly in a worker), or the body restarted: its tree and each successor holding
            # it, read with the rest of its listing (``woken``) or at once.
            if woken is None:
                recovered_writers_changed(self.root, [entry])
            else:
                woken.append(entry)
        observe = not entry.review_owned and not entry.terminal_source and (
            not entry.settled or current.terminal_read_due(entry)
            or (entry.source == "deep_self_review" and bool(entry.terminal_state)))
        return _Held(stamp, entry, observe,
                     collection_due(entry, generation=self.runtime_id), self.runtime_id)

    def _held(self) -> dict:
        """The held runs this tick looks at, each with what it owes the body. The set is listed once per tick period
        by this body's clock, or at once after this process wrote custody (its own jobs' effects); another process's
        write is seen at the next period, as every tick saw it before. A row is decoded only when its stamp moved, and
        what it owes is judged again only then or in a new generation (a transient collection retries in one): a
        settled run that keeps its patch costs a tick nothing while it stands. The recovered starts one listing judges
        again wake their trees and successors in one read."""
        from ouroboros.delegate_resume import recovered_writers_changed

        now, writes, generation = time.monotonic(), current.local_writes(), self.runtime_id
        if self._listed and now - self._listed[0] < delegate_feed._TICK_SEC and self._listed[1:] == (writes, generation):
            return dict(self._held_entries)
        stamped, woken = current.held_stamped(self.root), []
        if stamped is None:  # below the stamped schema: every row, every tick, as before
            self._listed = None
            self._held_entries = {rid: self._owing(None, entry, woken)
                                  for rid, entry in current.held_runs(self.root).items()}
        else:
            kept, fresh = self._held_entries, {}
            for rid, (stamp, facts) in stamped.items():
                old = kept.get(rid) if rid in kept and kept[rid].stamp == stamp else None
                fresh[rid] = (old if old.generation == generation else self._owing(stamp, old.entry, woken)) \
                    if old is not None else self._owing(stamp, current._decode(facts), woken)
            self._held_entries, self._listed = fresh, (now, writes, generation)
        if woken:
            recovered_writers_changed(self.root, woken)
        return dict(self._held_entries)

    def tick(self):
        if not self.active:
            return
        held = self._held()
        with self.lock:
            for jobs in (self.reads, self.collections):
                for rid, future in list(jobs.items()):
                    if future.done():
                        if not future.cancelled() and (error := future.exception()) is not None:
                            slow = getattr(error, "observation_reason", "") == "observation_read_timeout"
                            log.log(logging.WARNING if slow else logging.DEBUG,
                                    "Body operation for %s remains owed: %s", rid, error)
                        del jobs[rid]  # Completed history is not an in-flight registry.
            requested, self.requested = self.requested, set()
        for rid in requested:  # sleep custody needs the current row even between listings
            entry = current.run(self.root, rid)
            if entry is not None:
                held[rid] = self._owing(None, entry)
        with self.lock:
            for rid in set(self.observed) - set(held):
                del self.observed[rid]  # a run no longer held has no current execution fact
                self.observation_gaps.pop(rid, None)
                self.seen.pop(rid, None)
                self._watched.discard(rid)
            for rid in list(self.collection_failures):
                run = held.get(rid)
                if rid not in self.collections and not (run and (run.observe or collection_pending(run.entry))):
                    self.collection_failures.pop(rid, None)
            watch, ready, compact = [], None, self._compact_wait is not False
        self.feed.refresh(held)  # who hears a run speak: one look at the queue, outside this body's lock
        self.feed.place(self, held)  # my human's frames the receipt could not send, once the engine answers
        for run in held.values():
            if not (run.observe or run.collect) or not self.active:
                continue
            entry = copy.deepcopy(run.entry)  # every job its own entry: what this body read stays as read
            with self.lock:
                if run.observe and not self.unobservable(entry):
                    previous = self.reads.get(entry.run_id)
                    if previous is not None and not previous.done():
                        pass  # its own read is in flight; asking the wait about it would end the hold at once
                    elif current.terminal_read_due(entry):
                        self._reread_terminal(entry)
                    elif compact and not entry.engine_ref and not self.feed.ended(entry.run_id):
                        watch.append(entry)  # one compact wait per pass holds the owned engine's runs
                    else:
                        self._read(entry)
                if run.collect and (ready if ready is not None else (ready := bool(self.collection_ready()))):
                    previous = self.collections.get(entry.run_id)
                    if previous is None or previous.done():
                        self.collections[entry.run_id] = self.observers.submit(self._collect, entry.run_id)
        with self.lock:
            if self._compact_wait is None:  # each run found by now owes its grant one detail (``hold_found_runs``)
                self._ungranted.update({e.run_id: None for e in watch if e.access and e.run_id not in self.observed})
            pass_ = self.reads.get(self._WATCH)
            if watch and (pass_ is None or pass_.done()):
                self._watched = {entry.run_id for entry in watch}
                self.reads[self._WATCH] = self.observers.submit(lambda: self._watch(watch) or hold_found_runs(self))
            elif watch and self._compact_wait:  # the first question is one for all: a later run joins the next pass
                # A hold is in flight: a run held since it began gets its present state now,
                # not after the engine's window, so its first observation keeps today's beat.
                fresh = [entry for entry in watch if entry.run_id not in self._watched]
                prime = self.reads.get(self._PRIME)
                if fresh and (prime is None or prime.done()):
                    self._watched.update(entry.run_id for entry in fresh)
                    self.reads[self._PRIME] = self.observers.submit(self._watch, fresh, hold=False)

    def _drive(self):
        try:
            self.observers.submit(self.feed.speak, self)
            while not self.stop.is_set() and not (self.external_stop is not None and self.external_stop.is_set()):
                try:
                    self.tick()
                except Exception:
                    log.warning("Body run observation unavailable; custody retained", exc_info=True)
                self.changed.wait(delegate_feed._TICK_SEC)
                self.changed.clear()
        finally:
            self.stop.set()
            self.feed.wake.set()
            # Actual jobs remain owned until their physical return; a caller of
            # close(wait=False) neither joins on the control loop nor forgets them.
            # The observer transport closes first; the join below then lasts at most as long as one
            # ordinary read. The server's exits (Quit, Restart, Panic) do not wait for this thread.
            self._drop_observer_gateway()
            self.observers.shutdown(wait=True)
            with _RUNTIME_LOCK:
                if _RUNTIMES.get(str(self.root)) is self:
                    del _RUNTIMES[str(self.root)]

    def close(self, *, wait=False):
        self.stop.set()
        self.changed.set()
        self.feed.wake.set()  # the streams are cut now, also while a look of the body stands still
        if wait and threading.current_thread() is not self.thread:
            self.thread.join()


def start_body_runtime(root, *, stop_event=None, gateway_factory=None, collection_ready=None) -> BodyRuntime:
    key = str(pathlib.Path(root).resolve())
    with _RUNTIME_LOCK:
        existing = _RUNTIMES.get(key)
        if existing is not None:
            return existing  # A closing generation is not replaced while its jobs remain.
        runtime = BodyRuntime(key, stop_event=stop_event, gateway_factory=gateway_factory,
                              collection_ready=collection_ready)
        _RUNTIMES[key] = runtime
        return runtime


def body_runtime(root) -> BodyRuntime | None:
    with _RUNTIME_LOCK:
        runtime = _RUNTIMES.get(str(pathlib.Path(root).resolve()))
        return runtime if runtime is not None and runtime.active else None


def stop_body_runtime(root, *, wait=False) -> None:
    with _RUNTIME_LOCK:
        runtime = _RUNTIMES.get(str(pathlib.Path(root).resolve()))
    if runtime is not None:
        runtime.close(wait=wait)


@atexit.register
def _join_at_exit() -> None:
    """The interpreter exits: every body's jobs return first, as its old pool's did."""
    with _RUNTIME_LOCK:
        runtimes = list(_RUNTIMES.values())
    for runtime in runtimes:
        runtime.close()
        runtime.observers.shutdown(wait=True)
