"""The terminal story of ONE delegated run, as the parent reads it.

Containment breach detection and evidence, the terminal payload with its access
evidence and reported cost, and whole-or-declared-partial delivery. Extracted
from ``ouroboros/tools/delegate.py`` at its size gate (v7 DEL1 split);
``tools.delegate`` re-exports every name (same objects), so the wait loop, the
tests and monkeypatch targets keep addressing them on THAT surface.

The v7 ledger named this leaf ``tools/delegate_terminal.py``; it lands as
``delegate_terminal_evidence.py`` because upstream already owns
``ouroboros/delegate_terminal.py`` (the terminal reconciliation boundary) and
two neighbouring modules answering to one name would be a permanent grep trap
(owner fork F-2=A; the rename is recorded in the carried ledger).

Every parent-scope name the moved bodies read at call time is DECLARED and read
through ``_delegate()`` — the parent monolith keeps the one rebindable binding
per member, so patches on the historical surface keep their teeth.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:  # pragma: no cover - annotation-only names, lazy under future annotations
    from ouroboros.delegate_containment import _Breach
    from ouroboros.delegate_custody import RunCustody as _RunCustody
    from ouroboros.subagents import DelegatedRunShape
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.tool_result import ToolResult


def _delegate():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time (the owner-approved D18/D33 mechanical exception).
    """
    from ouroboros.tools import delegate

    return delegate


class _RetryCustodyReadFailed(Exception):
    """An explicit successor's keyed custody read failed instead of returning a row or a miss."""


def retry_terminal_result(ctx: ToolContext, run_id: str, *, gateway: Any = None) -> ToolResult:
    """Retrieve proven retry work without entering the nanny's live-control loop."""
    from ouroboros import delegate_custody as custody
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.deadline_utils import window_within_deadline
    from ouroboros.delegate_shared import _fail, _owned_run, retry_result_status
    from ouroboros.gateways.claudexor import ClaudexorUnavailable, _READ_TIMEOUT_SEC
    from ouroboros.store import StoreError

    drive = custody.custody_root(ctx)
    try:
        status, entry, predecessor = retry_result_status(ctx, drive, run_id, require_readable=True)
        if status == custody.UNKNOWN and entry is not None:
            return _retry_authority_unknown(run_id)
        if status != custody.OWNED or entry is None or not predecessor:
            refusal, _ = _owned_run(ctx, "delegate_wait", run_id)
            return refusal or _fail("delegate_wait", "run_not_owned", "No retry result authority.")
    except (OSError, StoreError):
        return _retry_authority_unknown(run_id)

    expected_state = entry.terminal_state
    can_deliver = _RetryDeliveryCheck(ctx, drive, entry)

    def delivery_refusal():
        if can_deliver.refusal == custody.UNKNOWN:
            return _retry_authority_unknown(run_id)
        return _fail("delegate_wait", "run_not_owned", "Retry result authority changed.", run_id=run_id)

    def answer(payload):
        if not payload or not can_deliver():
            return delivery_refusal()
        return _retry_answer(ctx, entry, payload, predecessor)

    def read_custody(root, rid):
        from ouroboros.delegate_custody_current import run

        try:
            return run(root, rid)
        except (OSError, StoreError) as exc:
            if can_deliver.refusal != custody.FOREIGN:
                can_deliver.refusal = custody.UNKNOWN
            raise _RetryCustodyReadFailed from exc

    borrowed = gateway is not None
    try:
        retained = retained_terminal_result(ctx, run_id, retry_money=True, retry_delivery=can_deliver,
                                            read_custody=read_custody)
        if retained is not None:
            return answer(retained)
        if can_deliver.denied:
            return answer(None)
        try:  # the run's own engine unless a caller lends its transport
            from ouroboros.execution_domain import run_gateway, run_store_refusal
            gateway = gateway if borrowed else run_gateway(entry, read_owned_gateway)
            bound = float(window_within_deadline(ctx, int(_READ_TIMEOUT_SEC)))
            if not getattr(gateway, "engine_version", ""):
                gateway.handshake(timeout_sec=bound)
            if refusal := run_store_refusal(gateway, entry):
                raise refusal
            detail = gateway.get_run(run_id, timeout_sec=bound)
            state = str(custody.summary_of(detail).get("state") or "")
            if state not in custody.TERMINAL_STATES or state != expected_state:
                return _fail("delegate_wait", "retry_result_not_terminal",
                             "The engine did not confirm the recorded terminal result.", run_id=run_id)
            # A retry admitted while this read was in flight makes this caller stale.
            if not can_deliver():
                return delivery_refusal()
            from ouroboros.delegate_containment import granted_shape

            payload = collect_and_deliver_terminal(ctx, run_id, detail, granted_shape(entry), entry, gateway,
                                                   retry_delivery=can_deliver, read_custody=read_custody)
            return answer(payload)
        except ClaudexorUnavailable as exc:
            retained = retained_terminal_after_gap(ctx, run_id, str(exc.code), retry_delivery=can_deliver,
                                                    read_custody=read_custody)
            if retained is not None:
                return answer(retained)
            if can_deliver.denied:
                return delivery_refusal()
            return _fail("delegate_wait", exc.code, str(exc), run_id=run_id)
    except _RetryCustodyReadFailed:
        return delivery_refusal()
    finally:
        if gateway is not None and not borrowed:
            gateway.close()


def _retry_authority_unknown(run_id):
    from ouroboros.delegate_shared import _fail

    return _fail("delegate_wait", "run_ownership_unknown",
                 "Retry result authority could not be confirmed on this read.", run_id=run_id,
                 hint=f"Retry the same delegate_wait(run_id={run_id!r}).")


def _retry_delivery_status(ctx, root, run_id, predecessor, state):
    from ouroboros.delegate_shared import retry_result_status
    from ouroboros.store import StoreError

    custody = _delegate().custody
    try:
        status, entry, owner = retry_result_status(ctx, root, run_id)
    except (OSError, StoreError):
        return custody.UNKNOWN
    if status != custody.OWNED:
        return status
    if entry is None:
        return custody.UNKNOWN
    return custody.OWNED if owner == predecessor and entry.terminal_state == state else custody.FOREIGN


class _RetryDeliveryCheck:
    """A refusal stands for this read; a later check can prove it was a denial."""

    def __init__(self, ctx, root, entry):
        self.binding = (ctx, root, entry.run_id, entry.task_id, entry.terminal_state)
        self.refusal = None

    @property
    def denied(self):
        return self.refusal is not None

    def __call__(self):
        custody = _delegate().custody
        if self.refusal != custody.FOREIGN:
            status = _retry_delivery_status(*self.binding)
            if status != custody.OWNED:
                self.refusal = status
        return not self.denied


def _retry_answer(ctx: ToolContext, entry: Any, payload: Dict[str, Any], predecessor: str) -> ToolResult:
    """A retry successor's read of its predecessor's finished run, with the same receipt line ``delegate_wait``
    gives its starter (``helper_receipt.run_result_line``)."""
    from ouroboros.delegate_shared import delegate_result
    from ouroboros.helper_receipt import run_result_line

    receipt = run_result_line(ctx, entry, payload.get("access_evidence")) if payload.get("status") == "terminal" else None
    return delegate_result({**payload, **({"receipt": receipt} if receipt else {}), "owner_task_id": predecessor,
                            "result_reader_task_id": str(getattr(ctx, "task_id", "") or ""), "terminal_result_only": True})


def _containment_breach(detail: Dict[str, Any], authority: "DelegatedRunShape") -> Optional[_Breach]:
    """Everything the ENGINE enforced, checked against what the host asked for.

    ONE reader for both halves of containment — the access profile and the harness
    HOME — because they fail identically: the request is only a request, the engine
    derives the truth, and a verification written for one half leaves the other
    trusting an echo. The HOME half is asked only of a run that carried the marker;
    a read-only child is scoped by Claudexor's ordinary envelope and asks for nothing.
    """
    widened = _delegate()._widened_access(detail, authority.access)
    if widened:
        return _delegate()._Breach(
            "access_profile_widened",
            f"The delegated run was enforced at access profile {widened!r} while this "
            f"task is only entitled to {authority.access!r}.",
            {"entitled_access": authority.access, "effective_access": widened},
        )
    if authority.delegated:
        return _delegate()._home_isolation_breach(detail)
    return None


_NESTED_HOME_NOTE = (
    "The scoped harness HOME for this run sits INSIDE the operator's own home, which is "
    "where the engine roots its scoped homes. That is allowed and the run's work is usable, "
    "but it is not isolation from the operator's home: everything there — credential stores "
    "and the Claudexor daemon token included — stays readable at its absolute path. Do NOT "
    "describe this run as running in an isolated home"
)


_NO_BOUNDARY_NOTE = (
    "NO OS-ENFORCED BOUNDARY was applied to this run. The engine reported no confinement "
    "mechanism for it, so the only containment it had is a scoped HOME — a redirect of "
    "`~`-relative lookups, which leaves the operator's home, credential stores and the "
    "Claudexor daemon token readable at their absolute paths. The run was allowed and its "
    "work is usable; do NOT describe it as sandboxed, confined or isolated, and weigh its "
    "output as coming from an unconfined shell in this worktree"
)


def _containment_evidence(detail: Dict[str, Any]) -> Dict[str, Any]:
    """What the ARTIFACTS prove about this run's containment — never what was asked.

    DESTINATION 3 of the disclosure: this is what the nanny hands its parent.

    BOTH halves, in one reader, because a report that states only the scoped HOME is the
    defect this function was rewritten to remove: a run with a kernel-enforced boundary
    and a run with none produced BYTE-IDENTICAL evidence here, both reading
    ``verified: true`` with a note about the HOME. Claudexor's own confinement document
    says the scoped home "is not a boundary and must never be reported as one".

    The predicate is what the engine says it APPLIED (``confinement_mechanism`` plus the
    denied path it proved), never which OS this host is. Ouroboros does not know what the
    engine did — only the artifact does — and a platform test would additionally freeze
    today's answer: the day a boundary ships for another OS, this reader is already right.

    Judged by the SAME predicate that halts a breached run, not by having been reached
    after it: a report whose honesty depends on its call site is one refactor away from
    claiming a containment nobody checked.

    This is also where a MISSING fact lands, because it is a reporting question and not an
    enforcement one: an attempt that disclosed nothing proves nothing, so ``verified``
    stays false and ``disclosed`` says how much of the run is actually covered. Silence
    read as success and silence enforced as a fault are the two ways to be wrong here,
    and stating the count avoids both.
    """
    from ouroboros.gateways.claudexor import attempt_containment

    attempts = attempt_containment(str(_delegate().custody.summary_of(detail).get("runDir") or ""))
    disclosed = sum(1 for attempt in attempts if attempt.home_isolated is not None)
    # An engine that reported nothing is indistinguishable from one that applied nothing,
    # and the mechanisms the ATTEMPTS name are the vocabulary — Ouroboros keeps no list of
    # its own to fall out of date. "Every attempt" and not "any": one unconfined attempt
    # is an unconfined run.
    mechanisms = sorted({attempt.boundary_mechanism for attempt in attempts})
    boundary = mechanisms[0] if attempts and len(mechanisms) == 1 and mechanisms[0] else ""
    # A3: the engine's own typed reason for a missing boundary — an AMPLIFIER of
    # the unconfined disclosure (why there is no mechanism on this host), parsed
    # from the same attempt artifact. Telemetry only, never an admission token.
    unavailable_reasons = sorted({
        attempt.confinement_unavailable_reason
        for attempt in attempts if attempt.confinement_unavailable_reason
    })
    # A3: a scoped home NESTED under the operator's own is allowed (the engine's
    # own layout — disclosed, never refused), but it is NOT "outside the
    # operator's own": the daemon token stays reachable at its absolute path.
    # Recorded on the report and honoured by every branch below, so a run that
    # ALSO carries an OS boundary can no longer be promoted to verified with a
    # note that contradicts its own artifact — and so `_record_containment` keeps
    # emitting the durable unconfined row for it.
    nested = _delegate().home_nested_under_operator_home(detail)
    report = {"verified": False, "attempts": len(attempts), "disclosed": disclosed,
              "os_boundary": boundary, "nested_under_operator_home": nested}
    if unavailable_reasons:
        report["confinement_unavailable_reason"] = "; ".join(unavailable_reasons)
    breach = _delegate()._home_isolation_breach(detail)
    if breach is not None:
        return {**report, "note": breach.detail}
    if not disclosed:
        return {**report, "note":
                "this run recorded no harness-HOME fact, so its confinement is UNPROVEN "
                "— do not report it as isolated"}
    if disclosed < len(attempts):
        return {**report, "note":
                "not every attempt of this run recorded a harness-HOME fact, so its "
                "confinement is UNPROVEN — do not report it as isolated"}
    if nested:
        note = _NESTED_HOME_NOTE
        if boundary:
            note += (
                f" (an {boundary} boundary WAS applied — weigh it as the real containment, "
                "but the scoped HOME is not one)"
            )
        if unavailable_reasons:
            note += " (engine-declared reason: " + "; ".join(unavailable_reasons) + ")"
        return {**report, "note": note}
    if not boundary:
        note = _NO_BOUNDARY_NOTE
        if unavailable_reasons:
            note += (
                " (engine-declared reason: " + "; ".join(unavailable_reasons) + ")"
            )
        return {**report, "note": note}
    return {**report, "verified": True, "note":
            f"every attempt recorded a scoped harness HOME outside the operator's own AND "
            f"an applied {boundary} boundary, proven against a path it denies"}


def _terminal_payload(run_id: str, detail: Dict[str, Any],
                      authority: "DelegatedRunShape",
                      entry: Optional[_RunCustody] = None) -> Dict[str, Any]:
    from ouroboros.effort_evidence import terminal_prompt_cache_ttl
    from ouroboros.execution_domain import is_peer_ref
    from ouroboros.gateways.claudexor import final_attempt_facts
    from ouroboros.persistent_reasoning import persistent_receipt

    summary = _delegate().custody.summary_of(detail)
    observed = final_attempt_facts(detail, run_id)
    peer = (entry is not None and is_peer_ref(entry.engine_ref)) or isinstance(detail.get("peerCost"), dict)
    start_ttl = ((entry.request_event if entry is not None else {}).get("prompt_cache_ttl")
                 or (entry.prompt_cache_ttl if entry is not None else None))
    ttl_facts = terminal_prompt_cache_ttl(observed, start_ttl)
    payload = {
        "status": "terminal",
        "run_id": run_id,
        "state": str(summary.get("state") or ""),
        # Model, harness and profile come from the SAME final attempt. The
        # summary's requested model and cross-attempt route are not evidence.
        "model": observed.get("model", ""),
        "observed_attempt": observed,
        "outcome_banner": detail.get("outcomeBanner"),
        "outcome_facts": summary.get("outcomeFacts"),
        "output_conformance": summary.get("outputConformance"),
        "final_summary": detail.get("finalSummary"),
        "primary_output": detail.get("primaryOutput"),
        "failure": summary.get("failure"),
        "last_seq": int(detail.get("lastSeq") or 0),
        "cost": (_reported_peer_cost(detail) if peer
                 else _reported_cost(summary, attempt_execution=detail.get("attemptExecution"), budget=detail.get("budget"))),
        # The ACCESS half of the same honesty, on EVERY terminal payload — see
        # `_access_evidence`. Both lanes: `readonly` staying `readonly` is the profile
        # that matters most, while `containment` is asked only of marker-carrying runs.
        "access_evidence": _access_evidence(detail, authority.access),
    }
    if isinstance(detail.get("attemptExecution"), list):
        payload["attempt_execution"] = detail["attemptExecution"]
    if isinstance(summary.get("peerHold"), dict):  # a linked Ouroboros holds an answer it cleared: not an empty one
        payload["held_there"] = dict(summary["peerHold"])
    if withheld := str(summary.get("contentWithheld") or ""):
        payload["content_withheld"] = withheld
        payload["content_withheld_note"] = (
            "This terminal was observed through a state-only Stop read-back across a Pause "
            "(contentWithheld='paused'); letter prose, /result and final receiver cost were NOT read, "
            "so primary_output=None is NOT an empty ordinary result."
            if withheld == "paused" else
            "This terminal was observed through a state-only Stop read-back "
            f"(contentWithheld={withheld!r}); letter prose, /result and final receiver cost were NOT read, "
            "so primary_output=None is NOT an empty ordinary result."
        )
    if ttl_facts is not None or "prompt_cache_ttl" in observed:
        payload["prompt_cache_ttl"] = ttl_facts
    if (persistent := persistent_receipt(entry.request_event if entry is not None else None, observed)) is not None:
        payload["persistent"] = persistent  # what the native turn says of the mode this run sent
    from ouroboros.delegate_continuation import terminal_continuity

    # The engine's own continuation facts: `resumable` (why the work stopped, its
    # limit window, which carriers can continue it) and one line per continued try.
    payload.update(terminal_continuity(run_id, summary))
    if authority.delegated:
        payload["containment"] = _containment_evidence(detail)
    # A retry may read already-completed work even when its recorded profile
    # was breached. Preserve that evidence without entering live cancellation.
    breach = _containment_breach(detail, authority)
    if breach is not None:
        payload["containment_breach"] = {
            "code": breach.code, "detail": breach.detail, **breach.facts,
        }
    facts = payload.get("outcome_facts")
    if isinstance(facts, dict) and str(facts.get("reason") or "") == "input_required":
        # The codex-shaped question (B4): that lane has no mid-run channel, so a
        # question arrives as this TERMINAL. There is deliberately NO rerun verb
        # here — the engine's rerun_with_feedback would start a run outside this
        # task's custody trail — so the answer is a continuation start this task holds.
        payload["input_required_note"] = (
            "This run ended NEEDING INPUT (outcome_facts.reason=input_required — "
            "see outcome_facts.work_state.required_inputs). Its harness has no "
            "mid-run question channel, so the question arrives as this terminal. Answer it with "
            f"delegate_start(subagent_id=..., continue_from='{run_id}', prompt=<your answers>) (a configured "
            "session omits subagent_id): the NEW run continues "
            "this work where the engine can, and its custody stays with you. "
            "Do not look for a rerun/decision verb — none exists on this surface."
        )
        # The typed twin of the note (serial addressed turns): this lane's next
        # turn is a NEW physical run (a continuation of this one), never this
        # live session — the honest opposite of waiting_on_user's ``same_session``.
        payload["continuation"] = "new_physical_run"
    return payload


def _access_evidence(detail: Dict[str, Any], expected: str) -> Dict[str, Any]:
    """What the engine's own DERIVED profile proves about this finished run.

    ``effectiveAccess`` is the only witness: ``summary["access"]`` is computed as
    ``effectiveAccess ?? the client's own request``, so reading it compares the request
    against itself and always passes. A WIDER profile stays unverified when a retry
    reads completed work; an ABSENT one cannot be enforced on a run that is over — cancelling a
    succeeded run to punish missing evidence would destroy the result the lane exists
    to fetch (the v6.87.37 lesson) — so it is named here instead.
    """
    summary = _delegate().custody.summary_of(detail)
    effective = str(summary.get("effectiveAccess") or "")
    state = str(summary.get("state") or "")
    report = {"requested": expected, "effective": effective,
              "verified": bool(effective), "state": state}
    if _delegate()._widened_access(detail, expected):
        return {**report, "verified": False,
                "note": "The engine applied a wider access profile than this run was granted."}
    if effective:
        return report
    if state in _delegate().custody.SUCCEEDED_STATES:
        return {**report, "note":
                "this run SUCCEEDED without ever disclosing an effective access "
                f"profile, so there is no evidence the engine enforced {expected!r} — "
                "do not report its containment as verified"}
    return {**report, "note":
            "no effective access profile was disclosed; a run that did not succeed may "
            "never have had one, so this is absence of evidence, not a breach"}


def _record_containment(ctx: ToolContext, entry: Optional[_RunCustody],
                        payload: Dict[str, Any]) -> None:
    """DESTINATION 1 of the disclosure: the durable record, written once per run.

    A missing boundary is not a fault and produces no refusal, which is exactly why it
    needs a durable line of its own — the run succeeds, its patch is integrated, and
    nothing else in the record would ever say the work came out of an unconfined shell.
    Emitted from what the PARENT was told, so the two cannot disagree.

    "Once per run" is now a DURABLE fact rather than a process-local one: the custody
    entry is replayed from the event log, so a restarted worker polling an already
    terminal run does not append a second identical finding.

    A NESTED scoped home is disclosed even when an OS boundary WAS recorded (A3):
    the boundary is real containment, the scoped home is not, and suppressing the
    row for that shape left the one durable line that says "this ran with the
    operator's home reachable" unwritten.
    """
    containment = payload.get("containment")
    if not isinstance(containment, dict):
        return
    if containment.get("os_boundary") and not containment.get("nested_under_operator_home"):
        return
    if entry is not None and entry.containment_disclosed:
        return
    _delegate()._emit(ctx, _delegate().custody.UNCONFINED, {
        "run_id": entry.run_id if entry is not None else "",
        "route": entry.route_id if entry is not None else "",
        "state": str(payload.get("state") or ""),
        "os_boundary": str(containment.get("os_boundary") or ""),
        "attempts": containment.get("attempts"),
        "home_disclosed": containment.get("disclosed"),
        "nested_under_operator_home": bool(containment.get("nested_under_operator_home")),
        "note": containment.get("note"),
        **({"confinement_unavailable_reason": containment["confinement_unavailable_reason"]}
           if containment.get("confinement_unavailable_reason") else {}),
    })
    if entry is not None:
        entry.containment_disclosed = True


def _reported_peer_cost(detail: Dict[str, Any]) -> Dict[str, Any]:
    """What a peer letter cost on the receiving Ouroboros, separated cleanly from sender ledger spend."""
    from ouroboros.gateways.peer import _normalized_peer_cost

    raw = detail.get("peerCost")
    if not isinstance(raw, dict):
        final = detail.get("finalSummary")
        raw = final.get("cost") if isinstance(final, dict) else {}
    peer_cost = _normalized_peer_cost(raw)
    known, final = peer_cost["known_usd"], peer_cost["final"]
    base = {"billed_by": "peer", "sender_cost_usd": 0.0, "receiver_cost": peer_cost}
    if known is None:
        return {
            **base,
            "cost_usd": None,
            "cost_final": False,
            "note": (
                "Paid and booked by the receiving Ouroboros; the receiver disclosed no spend for this letter "
                "(treat receiver cost as UNKNOWN, not zero). $0.00 charged to this Ouroboros's ledger or caps."
            ),
        }
    if not final:
        return {
            **base,
            "cost_usd": known,
            "cost_final": False,
            "cost_partial": True,
            "note": (
                "Paid and booked by the receiving Ouroboros; this is a known non-final subtotal on the receiver "
                "(the receiver's total cost is not final and this subtotal is not an upper bound). "
                "$0.00 charged to this Ouroboros's ledger or caps."
            ),
        }
    return {
        **base,
        "cost_usd": known,
        "cost_final": True,
        "note": (
            "Paid and booked by the receiving Ouroboros (final); "
            "$0.00 charged to this Ouroboros's ledger or caps."
        ),
    }


def _reported_cost(summary: Dict[str, Any], *, attempt_execution: Any = None, budget: Any = None,
                   booked: Any = None) -> Dict[str, Any]:
    """What this run cost, as the AGENT will read it.

    The nanny relays this payload to its parent, so it must tell the same story the ledger does and never
    call charged work free. ``booked`` is that ledger row itself.
    """
    from ouroboros.delegate_custody_usage import disclosed_cost
    cash = booked or disclosed_cost(summary, attempt_execution=attempt_execution, budget=budget)
    spend, estimated = cash["cost_usd"], cash["cost_estimated"]
    if cash["cost_partial"] and spend is not None:
        return {**cash, "note": "Tracked spend is a known subtotal, not an upper bound; the rest of the cost is unknown."}
    if spend is None:
        return {
            "cost_usd": None,
            "cost_final": False,
            "note": ("the ledger entry of this run could not be read now" if "cost_unread" in cash else
                     "the engine does not know this run's cash, and a list-price estimate is not a charge"
                     if "cost_unsettled" in cash else "the harness disclosed no spend for this run")
                    + "; treat the cost as UNKNOWN, not zero",
        }
    if estimated:
        # The amount is the best fact anyone has, so it rides; the FINALITY does not. An
        # estimated zero is not a proven free session and an estimated charge is not a
        # closed book — both are `cost_final: False`, matching the ledger row exactly.
        return {
            "cost_usd": spend,
            "cost_final": False,
            "note": "the harness ESTIMATED this run's spend rather than settling it; treat "
                    "the amount as APPROXIMATE and the cost as NOT final",
        }
    if spend > 0:
        return {
            "cost_usd": spend,
            "cost_final": True,
            "note": "The engine reported an incremental cash charge (BILLED); see the attempt evidence for its billing basis.",
        }
    return {
        "cost_usd": 0.0,
        "cost_final": True,
        "note": "The engine reported no incremental cash charge.",
    }


def _retained_terminal_payload(ctx: ToolContext, entry: _RunCustody, *, full=None,
                               retry_delivery=None, output_retention=None) -> Optional[Dict[str, Any]]:
    """Present body-retained bytes; only the later delivery seam credits this reader."""
    from ouroboros.delegate_collection import retained_payload
    from ouroboros.delegate_output import staged_source_path, output_consumed_by_reader

    root = _delegate().custody.custody_root(ctx)
    full = full if full is not None else retained_payload(root, entry, require_complete=False)
    if full is None:
        return None
    retention = output_retention or {}
    # Present this read's published bytes as they stand. A head that advanced
    # after their staging decision belongs to the next read, not a second spill.
    just_published = retention.get("published") and (retention.get("artifact") or {}).get("source") == entry.output_source
    changed = bool(not just_published and entry.superseded_by and full.get("superseded_by") != entry.superseded_by)
    if changed:
        full["superseded_by"] = entry.superseded_by
    text = json.dumps(full, ensure_ascii=False, indent=2)
    reader = str(getattr(ctx, "task_id", "") or "")
    if reader and (changed or entry.output_source.get("task_id") != reader):
        # Preserve the existing retry-reader source custody: identical bytes,
        # independently readable by this successor, never an inherited EOF.
        if reader != entry.task_id and not (retry_delivery or _RetryDeliveryCheck(ctx, root, entry))():
            return None
        from ouroboros.delegate_output import retain_terminal_bytes
        retained = retain_terminal_bytes(root, reader, entry.run_id, text, text.encode("utf-8"))
        if retained is None:
            return None
        published = _delegate().custody.emit(root, _delegate().custody.OUTPUT_SPILLED, {
                "run_id": entry.run_id, "task_id": entry.task_id, "source": retained["source"],
                "artifact": retained["source"]["path"], "sha256": retained["sha256"],
                "terminal_sha": entry.output_terminal_sha, "bytes": retained["bytes"],
                "staged": True, "full_content": entry.output_complete, "total_chars": len(text)})
        if retained["sha256"] != entry.output_sha or not published:
            entry.output_consumed = False
        entry.output_sha = retained["sha256"]
        entry.output_source, entry.output_artifact = retained["source"], retained["source"]["path"]
    path = str(staged_source_path(root, entry.output_source))
    artifact = {"root": "artifact_store", "path": path, "abs_path": path, "source": entry.output_source,
                "sha256": entry.output_sha, "chars": len(text), "lines": text.count("\n") + 1,
                "bytes": entry.output_source.get("size")}
    budget = _delegate().tool_result_limit("delegate_wait")
    if entry.output_complete and len(text) <= budget - _delegate()._PAYLOAD_ENVELOPE_HEADROOM:
        full["output_delivery"] = {"complete": True, "consumed": True, "inline_is_preview": False,
            "total_chars": len(text), "artifact": None, "retained_sha256": entry.output_sha, "read_next": None,
            "note": "The retained full terminal payload is inline; receipt follows actual full delivery."}
        return full
    return _delegate()._preview_payload(full, text, artifact, budget, full_ok=entry.output_complete,
        full_note=full.get("primary_output_full"), consumed=output_consumed_by_reader(entry, str(getattr(ctx, "task_id", "") or "")))


def resolved_terminal_payload(run_id, detail, authority, entry=None, gateway=None, *, timeout_sec=None):
    """Canonical terminal material, independent of retention and delivery; ``timeout_sec`` bounds the terminal's
    optional earlier-output read (``delegate_output.resolve_terminal_primary``) like the collector's own reads."""
    full = _terminal_payload(run_id, detail, authority, entry=entry)
    if entry is not None:
        _delegate().add_terminal_source_verification(full, entry)
        if entry.mode == "plan":
            from ouroboros.delegate_plan import terminal_plan

            full["plan"] = terminal_plan(entry, gateway, detail)
        if entry.promotion:
            full["promotion"] = dict(entry.promotion)
        if entry.superseded_by:  # its snapshot and work belong to that continuation's one capture now
            full["superseded_by"] = entry.superseded_by
    # Requested-vs-applied model, the review lane's own record (``session_model_delta``,
    # AgentSessionReviewExecutor's too): compared only when BOTH are known — the engine writes
    # aliases ('sonnet' beside 'claude-opus-5'), so a mismatch is an advisory disclosure, never a
    # failure of the run. A family or context selector stays the request beside what was sent and the observation.
    from ouroboros.delegate_custody_usage import session_model_delta
    from ouroboros.route_spec import is_engine_model_selector

    requested_model = str(getattr(entry, "model", "") or "") if entry is not None else ""
    requested_route = str(getattr(entry, "route_id", "") or "")  # the route it asked for, never a fallback's
    if is_engine_model_selector(requested_route, requested_model):
        full["requested_model"] = requested_model
    if (delta := session_model_delta(requested_model, {**(full.get("observed_attempt") or {}), "model": full.get("model")},
                                     exact=True, harness=requested_route)):
        full["capability_delta"] = [delta]
    withheld = str(_delegate().custody.summary_of(detail).get("contentWithheld") or "")
    if withheld:
        full["primary_output"] = None
        reason_text = (
            "State-only Stop read-back across a Pause withheld letter content and did not read /result."
            if withheld == "paused" else
            f"State-only Stop read-back ({withheld}) observed terminal state only and did not read /result."
        )
        return full, False, {
            "status": "content_withheld",
            "withheld_reason": withheld,
            "retry": "transient",
            "note": (
                f"{reason_text} primary_output is omitted (NOT an empty ordinary result). "
                "Re-read with delegate_wait while the link is Active to collect /result if available."
            ),
        }
    from ouroboros.delegate_output import resolve_terminal_primary

    primary, full_ok, full_note = resolve_terminal_primary(gateway, run_id, detail, timeout_sec=timeout_sec)
    full["primary_output"] = primary
    return full, full_ok, full_note


def _delivered_terminal_payload(ctx: ToolContext, run_id: str, detail: Dict[str, Any],
                                authority: "DelegatedRunShape",
                                entry: Optional[_RunCustody] = None,
                                gateway: Any = None, *, output_retention=None) -> Dict[str, Any]:
    """The terminal payload, delivered whole or declared partial — never head-cut.

    ``final_summary``/``primary_output`` carry the run's real work product, and Claudexor
    returns a preview of up to 256 KiB. Outer truncation would head-cut that at the tool
    result limit and sever the JSON mid-string, which destroys the document rather than
    shortening it. So the payload bounds ITSELF against the same limit the truncator
    applies, and the remainder becomes a readable artifact — after the engine's bounded
    preview has been resolved to the verified full artifact, because a payload built on
    a truncated preview delivers 256 KiB wearing the whole result's name.
    """
    from ouroboros.delegate_output import output_consumed_by_reader

    if entry is not None and entry.output_source:
        retained = _retained_terminal_payload(ctx, entry, output_retention=output_retention)
        if retained is not None:
            return retained
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC

    full, full_ok, full_note = resolved_terminal_payload(run_id, detail, authority, entry, gateway,
                                                         timeout_sec=SHORT_POLL_TIMEOUT_SEC)
    state_booked_cost(_delegate().custody.custody_root(ctx), entry, full)
    budget = _delegate().tool_result_limit("delegate_wait")
    text = json.dumps(full, ensure_ascii=False, indent=2)
    if len(text) <= budget - _delegate()._PAYLOAD_ENVELOPE_HEADROOM:
        withheld_note = (full_note.get("note") if isinstance(full_note, dict)
                         and full_note.get("status") == "content_withheld" else None)
        full["output_delivery"] = {
            # An unresolved engine-side truncation or state-only Stop read-back makes even an
            # inline-fitting payload NOT the whole result: complete/consumed follow the verified fact.
            "complete": full_ok, "consumed": full_ok, "inline_is_preview": False,
            "total_chars": len(text), "artifact": None, "read_next": None,
            "note": ("The whole terminal payload is inline." if full_ok else
                     withheld_note or
                     "INLINE BUT INCOMPLETE AT THE SOURCE: the engine reported its "
                     "primary output as a bounded preview and the full artifact could "
                     "not be matched to the size or the preview the run itself reported "
                     "(see primary_output_full). Treat this "
                     "as incomplete evidence, not as the verdict."),
        }
        if full_note is not None:
            full["output_delivery"]["primary_output_full"] = full_note
        return full
    artifact = _delegate()._stage_full_output(ctx, run_id, text)
    # The retained source names the ACTUAL staging task (this reader's context, which
    # for a confirmed retry successor is not the run's starter) beside its store path.
    source = (artifact or {}).get("source") or {}
    landed = _delegate()._emit(ctx, _delegate().custody.OUTPUT_SPILLED, {"run_id": run_id, "total_chars": len(text),
                                        "artifact": source.get("path") or (artifact or {}).get("path", ""),
                                        **({"source": dict(source)} if source else {}),
                                        "bytes": (artifact or {}).get("bytes"),
                                        "sha256": (artifact or {}).get("sha256", ""),
                                        "staged": artifact is not None,
                                        "full_content": bool(full_ok and artifact is not None)})
    if landed and entry is not None and artifact is not None:
        if entry.output_consumed and entry.output_sha and artifact["sha256"] != entry.output_sha:
            # The ack named OTHER bytes: a re-stage of different content at the same
            # path owes a fresh acknowledgement — consumed never transfers by path.
            entry.output_consumed = False
        entry.output_sha = artifact["sha256"]
        entry.output_artifact = source.get("path") or artifact["path"]
        entry.output_source = dict(source)
        entry.output_complete = bool(full_ok)
    return _delegate()._preview_payload(full, text, artifact, budget,
                            consumed=bool(full_ok and artifact is not None and entry is not None
                                and artifact["sha256"] == entry.output_sha
                                and output_consumed_by_reader(entry, str(getattr(ctx, "task_id", "") or ""))),
                            full_ok=full_ok, full_note=full_note)


def collect_and_deliver_terminal(ctx, rid, detail, authority, entry, gateway, *, retry_delivery=None,
                                 read_custody=None):
    """Join the body collection; deliver retained output independently of other duties."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_capture_job import ready_result_owed
    from ouroboros.delegate_collection import (collect_terminal, earlier_answer_owed, observe_run, retained_payload,
                                               capture_projection, capture_readers, body_runtime)
    from ouroboros.delegate_custody_current import run

    read_run = read_custody or run
    root = custody.custody_root(ctx)
    reader = str(getattr(ctx, "task_id", "") or "")
    if read_run(root, rid) is None:
        # This process can hold a physical start whose STARTED publication failed.
        # Re-publish only that known handle (never a second row for its invocation); never post another engine run.
        custody.bind_started(root, entry)
        if read_run(root, rid) is None:
            if retry_delivery is not None:
                return {"status": "observation_pending", "reason": "custody_publication_unconfirmed", "run_id": rid}
            from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC

            full, complete, note = resolved_terminal_payload(rid, detail, authority, entry, gateway,
                                                             timeout_sec=SHORT_POLL_TIMEOUT_SEC)
            text = json.dumps(full, ensure_ascii=False, indent=2)
            artifact = _delegate()._stage_full_output(ctx, rid, text)
            payload = _delegate()._preview_payload(full, text, artifact,
                _delegate().tool_result_limit("delegate_wait"), consumed=False, full_ok=complete, full_note=note)
            payload["settlement"] = {"settled": False, "ledger_recorded": False}
            payload["collection"] = {"status": "pending", "reason": "custody_publication_unconfirmed"}
            return payload
    try:
        observe_run(root, entry, detail)
    except (OSError, RuntimeError) as exc:
        if retry_delivery is not None:
            return {"status": "observation_pending", "reason": "terminal_source_unavailable", "run_id": rid}
        # The engine answer is already here. Preserve its existing honest
        # whole/partial delivery even when its durable observation cannot land.
        from dataclasses import replace
        payload = _delivered_terminal_payload(ctx, rid, detail, authority,
                                               replace(entry, output_source={}), gateway)
        payload["settlement"] = _settlement_projection(entry)
        payload["collection"] = {"status": "pending", "reason": "terminal_source_unavailable",
                                 "error": type(exc).__name__}
        _record_containment(ctx, entry, payload)
        return payload
    fresh = read_run(root, rid) or entry
    if (not fresh.settled or ready_result_owed(fresh)
            or (saved := retained_payload(root, fresh)) is None or earlier_answer_owed(fresh, saved)):
        from ouroboros.delegate_capture_attempt import GENERATION
        runtime = body_runtime(root)
        collection = collect_terminal(root, rid, gateway=gateway,
                                      staging_task_id=reader,
                                      staging_allowed=retry_delivery,
                                      output_authority=authority, background=runtime is not None,
                                      generation=runtime.runtime_id if runtime is not None else GENERATION,
                                      output_retry=True, read_custody=read_custody)
    else:
        collection = {"status": "pending" if not fresh.settled else "retained",
                      "reason": "available_output"}
    if retry_delivery is not None and not retry_delivery():
        return {}  # the caller returns the typed refusal, never the retained payload
    entry = read_run(root, rid) or fresh
    retained = collection.get("output_retention") or {}
    if retained_payload(root, entry, require_complete=False) is None:
        artifact = retained.get("artifact")
        if artifact:
            from ouroboros.artifacts import read_actor_source_bytes
            source = artifact["source"]
            text = read_actor_source_bytes(root, source["task_id"], source).decode("utf-8")
            full = json.loads(text)
            payload = _delegate()._preview_payload(full, text, artifact,
                _delegate().tool_result_limit("delegate_wait"), consumed=False,
                full_ok=retained.get("complete") is True, full_note=full.get("primary_output_full"))
            payload["collection"] = {"status": "pending", "reason": "output_publication_unconfirmed"}
            return payload
        if collection.get("status") == "unavailable":
            # An unavailable collector is not a contending one.
            from ouroboros.delegate_shared import _fail, delegate_payload
            note = (
                "This run belongs to a review panel. Rejoin the original review operation to collect "
                "its result; delegate_wait does not collect or settle panel-owned reviews."
                if entry.review_owned else
                "The terminal result cannot be collected through this wait. Inspect the recorded "
                "custody and owning operation before choosing another action."
            )
            return delegate_payload(_fail(
                "delegate_wait", str(collection.get("reason") or "collection_unavailable"), note,
                run_id=rid, state=str(custody.summary_of(detail).get("state") or ""),
                collection=collection, answered=True, last_seq=int(detail.get("lastSeq") or 0)))
        return {"status": "observation_pending", "reason": "collection_in_progress", "run_id": rid,
                "state": str(custody.summary_of(detail).get("state") or ""), "collection": collection,
                "answered": True, "last_seq": int(detail.get("lastSeq") or 0)}
    if retry_delivery is not None:
        payload = _retained_terminal_payload(ctx, entry, retry_delivery=retry_delivery, output_retention=retained)
        if payload is None:
            return {"status": "observation_pending", "reason": "terminal_source_unavailable", "run_id": rid}
    else:
        payload = _delivered_terminal_payload(ctx, rid, detail, authority, entry, gateway, output_retention=retained)
    payload["settlement"] = _settlement_projection(entry, collection.get("settlement"))
    state_booked_cost(root, entry, payload, kept=True)
    # Both copies of the capture this delivery shows address the same files for this reader.
    payload["collection"] = {key: capture_readers(value, entry, reader) if key == "workspace_capture" else value
                             for key, value in collection.items() if key != "output_retention"}
    capture = collection.get("workspace_capture") or capture_projection(root, entry, reader_task_id=reader)
    if capture is not None:
        payload["workspace_capture"] = capture_readers(capture, entry, reader)
    _record_terminal_delivery(ctx, entry, payload)
    return payload


def _settlement_projection(entry, result=None):
    """Accounting and registration remain separately disclosed current facts."""
    from ouroboros.execution_domain import is_peer_ref

    peer = is_peer_ref(getattr(entry, "engine_ref", None))
    return {"retried": False, **(result or {}), "settled": entry.settled,
            "ledger_recorded": False if peer else entry.ledger_recorded,
            **({"peer_billed": True} if peer else {}),
            **entry.registration_settlement()}


def state_booked_cost(root, entry, payload, *, kept=False):
    """A run's cost is its ledger row wherever one exists, even if a crash lost custody's mark of it; the engine's own
    figures stay in the attempt evidence. A ``kept`` answer stays as its receipt names it; a row that says otherwise
    stands beside it as ``current_cost``. A peer letter is booked by its receiver, never here."""
    from ouroboros.delegate_custody_usage import stated_session_costs

    if (entry is not None and "cost" in payload and payload["cost"].get("billed_by") != "peer"
            and (booked := stated_session_costs(root, [entry]).get(entry.run_id))
            and (cost := _reported_cost({}, booked=booked)) != payload["cost"]):
        payload["current_cost" if kept else "cost"] = cost


def _record_terminal_delivery(ctx, entry, payload):
    """Both terminal delivery paths disclose the same outstanding reader duties."""
    custody = _delegate().custody
    if (not (payload.get("output_delivery") or {}).get("complete")
            and custody.record_settled_unread(custody.custody_root(ctx), entry)):
        payload["result_not_collected"] = (
            "THIS RESULT IS NOT COLLECTED YET: the run is settled and its "
            "full output is staged, but nothing has read it to EOF. Read the "
            "artifact with the read_file arguments in "
            "output_delivery.read_next until it is covered end to end — a result you "
            "have not read is not a result you may report.")
    _record_containment(ctx, entry, payload)
    if entry.task_id == str(getattr(ctx, "task_id", "") or ""):
        from ouroboros.delegate_progress import emit_retained
        emit_retained(ctx, entry.run_id)


def retained_terminal_result(ctx, run_id, *, complete_only=True, retry_money=False, retry_delivery=None,
                             output_retention=None, read_custody=None):
    """Read exact owned bytes before transport; pending collection is a separate fact.

    ``retry_money`` is an explicit addressed read (``delegate_wait``'s, its wake's, a confirmed retry's): what the
    retained terminal still owes is retried first, through the one collector, and the bytes it then holds are the
    ones shown, so an acknowledgement names them. Money and a ready result need no transport; a discard receipt
    attaches to the run's own engine (``read_owned_gateway``, never starting one), and an earlier answer whose read
    failed for now (the published gap beside a whole final) attaches there for that read alone (``earlier_reader``). A
    pass that takes nothing leaves the bytes and their receipt as they were; a passive read retries nothing. A
    successor whose retry authority no longer holds once that collection returns receives nothing."""
    from ouroboros.delegate_capture_job import ready_result_owed
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_collection import (capture_projection, retained_payload, collection_pending,
                                               collect_terminal, body_runtime, directory_discard_owed, earlier_answer_owed)
    root = _delegate().custody.custody_root(ctx)
    read_run = read_custody or run
    entry = read_run(root, run_id)
    if entry is None or entry.terminal_state not in _delegate().custody.TERMINAL_STATES:
        return None
    reader = str(getattr(ctx, "task_id", "") or "")
    if retry_delivery is None and entry.task_id != reader:
        retry_delivery = _RetryDeliveryCheck(ctx, root, entry)
    if retry_delivery is not None and not retry_delivery():
        return None

    def exact(entry):
        full = retained_payload(root, entry, require_complete=complete_only)
        return full if full is not None and full.get("run_id") == run_id and full.get("state") == entry.terminal_state \
            else None

    full = exact(entry)
    if full is None:
        return None
    discard_retry = directory_discard_owed(entry) and (entry.patch_captured or ready_result_owed(entry))
    earlier = earlier_answer_owed(entry, full)
    if retry_money and (not entry.settled or ready_result_owed(entry) or discard_retry or earlier):
        from ouroboros import claudexor_daemon
        from ouroboros.delegate_capture_attempt import GENERATION
        runtime = body_runtime(root)
        attach = claudexor_daemon.read_owned_gateway
        collection = collect_terminal(root, run_id, output_retry=True, background=runtime is not None,
                                      generation=runtime.runtime_id if runtime is not None else GENERATION,
                                      staging_task_id=reader,
                                      staging_allowed=retry_delivery,
                                      gateway_factory=attach if discard_retry else None, earlier_reader=attach if earlier else None,
                                      read_custody=read_custody)
        output_retention = collection.get("output_retention")
        entry = read_run(root, run_id) or entry
        full = exact(entry)
        if full is None:
            return None
    if retry_delivery is not None and not retry_delivery():
        return None  # no delivery to a stale recipient, even if the body's publication already landed
    if entry.output_complete and entry.task_id == reader:
        from ouroboros.place_projection import observe_letter_run  # a letter's complete end, before any preview bounds
        observe_letter_run(ctx, entry, payload=full)  # it, is also its card in its own work's room (no-op otherwise)
    payload = _retained_terminal_payload(ctx, entry, full=full, retry_delivery=retry_delivery,
                                         output_retention=output_retention)
    if payload is not None:
        pending = collection_pending(entry, root)
        payload["current_observation"] = {"status": "retained", "basis": "retained_terminal_source"}
        payload["settlement"] = _settlement_projection(entry)
        state_booked_cost(root, entry, payload, kept=True)
        payload["collection"] = {"status": "pending" if pending else "retained"}
        capture = capture_projection(root, entry, reader_task_id=reader)
        if capture is not None:
            payload["workspace_capture"] = capture
        _record_terminal_delivery(ctx, entry, payload)
    return payload


def retained_terminal_after_gap(ctx, run_id, reason, *, retry_delivery=None, read_custody=None):
    """A retained exact result survives engine loss; observation failure is disclosed."""
    from ouroboros.delegate_custody_current import run

    root = _delegate().custody.custody_root(ctx)
    entry = (read_custody or run)(root, run_id)
    reader = str(getattr(ctx, "task_id", "") or "")
    if retry_delivery is None and entry is not None and entry.task_id != reader:
        retry_delivery = _RetryDeliveryCheck(ctx, root, entry)
    payload = retained_terminal_result(ctx, run_id, complete_only=False, retry_delivery=retry_delivery,
                                       read_custody=read_custody)
    if payload is None:
        from ouroboros.delegate_collection import collect_terminal
        from ouroboros.execution_domain import is_peer_ref, recorded_ref

        owned = (entry is not None and is_peer_ref(recorded_ref(entry))  # an owned engine's gap stays as it was
                 and entry.terminal_state in _delegate().custody.TERMINAL_STATES
                 and bool(entry.terminal_source)
                 and (retry_delivery is None or retry_delivery()))
        if owned:
            # Stage locally from the already-observed terminal_source with zero transport calls
            # (e.g. a Stop read-back observed terminality while Paused before any body tick ran).
            collection = collect_terminal(root, run_id, staging_task_id=reader,
                                          staging_allowed=retry_delivery,
                                          background=False, output_retry=True, read_custody=read_custody)
            payload = retained_terminal_result(ctx, run_id, complete_only=False, retry_delivery=retry_delivery,
                                               output_retention=collection.get("output_retention"),
                                               read_custody=read_custody)
    if payload is not None:
        payload["current_observation"] = {"status": "unavailable", "reason": reason,
                                          "basis": "retained_terminal_source"}
    return payload
