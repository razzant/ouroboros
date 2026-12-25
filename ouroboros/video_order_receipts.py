"""One video order's retained receipts and settlement: no provider call, media read or UI.

An order keeps fixed records beside its ledger row: ``request``, ``submission``, ``refusal``, ``create_failure``,
``byok``, ``byok_reply``, ``terminal``, ``byok_split``, ``bill`` and ``media``, each created once. The first terminal
reply is the outcome; its first complete bill and first usable media address can arrive separately. A closed bill's amount
and basis are kept with the reply that established them, independent of any later billing marker. A raised create's
fixed failure record can recover a bill or proved refusal even if the ledger never learned the exception. ``reconcile``
uses the same revision-checked writes as ``recover_video`` for an ended owner's row (docs/VIDEO_GENERATION.md).
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from ouroboros import usage_store
from ouroboros._usage_money import decimal_of
from ouroboros._usage_response import (
    BYOK_COST_BASIS, _billing_reports, _metadata_carriers, _reconcile_failure_price,
    physical_failure_evidence, provider_cost_value, refusal_failure_payload,
)
from ouroboros._usage_settlement import ProviderJob, failure_description, unresolved_fields
from ouroboros.observability import read_blob_ref, read_call_manifest, read_call_payload, write_blob, write_call_manifest
from ouroboros.store import StoreError
from ouroboros.usage_ledger import UsageAccountingError, is_abandoned_settlement

log = logging.getLogger(__name__)

CATEGORY = "video_generation"
TERMINAL = frozenset({"completed", "failed", "cancelled", "expired"})
STATES = TERMINAL | {"pending", "in_progress"}
OPEN = frozenset({"dispatched", "unresolved"})
BACKENDS = frozenset({"openrouter", "gemini"})
PROVEN_REFUSAL = "video_create_rejected"  # the ledger's $0 settlement of a documented create refusal without a job
KEEP_ERRORS = (OSError, ValueError, TypeError, RecursionError, StoreError)
UNPROVEN = "unproven"  # a bare amount may be a gateway fee, even when the create receipt was retained


def call_id(attempt: str, stage: str) -> str:
    return f"{attempt}_video_{stage}"


def note(notes, text):
    if text not in notes:
        notes.append(text)


def usage_of(job) -> dict:
    return job.get("usage") if isinstance(job.get("usage"), dict) else {}


def private(backend: str, body):
    """A Gemini reply kept without a second copy of its clip: long inline data becomes its digest."""
    if backend != "gemini" or not isinstance(body, dict) or not isinstance(body.get("steps"), list):
        return body

    def part(item):
        data = item.get("data") if isinstance(item, dict) else None
        if not isinstance(data, str) or len(data) <= 4096:
            return item
        digest = hashlib.sha256(data.encode("utf-8", "replace")).hexdigest()
        return {**{key: value for key, value in item.items() if key != "data"},
                "data_omitted": {"chars": len(data), "sha256": digest}}

    def step(item):
        content = item.get("content") if isinstance(item, dict) else None
        return {**item, "content": [part(entry) for entry in content]} if isinstance(content, list) else item

    return {**body, "steps": [step(item) for item in body["steps"]]}


def reply(backend, job, marker=None, *, byok=UNPROVEN) -> dict:
    """One validated reply as it is kept: its fields (the clip itself is kept as the file) and its private body.
    ``marker`` is the job's BYOK marker known only to this process, carried so it survives the process."""
    payload = {"backend": backend, "job": {key: value for key, value in job.items() if key != "mp4"},
               "reply": private(backend, getattr(job, "source", {}))}
    if marker is not None:
        payload["is_byok"] = marker
    if job["status"] in TERMINAL:
        counts, amount, final = counters(backend, job, byok)
        if final:
            payload["price"] = {"cost_usd": amount, "basis": counts.get("cost_basis", "")}
    return payload


def publish(root, task, attempt, model, kind, payload, notes):
    """Keep ``payload`` privately (no public projection) as this order's one ``kind`` record, created once at its fixed
    address, and return its ref; None when storage failed (noted; without ``notes`` it raises). An existing record
    raises FileExistsError."""
    try:
        return write_call_manifest(root, task_id=task, call_id=call_id(attempt, kind), create_only=True, manifest={
            "call_type": f"video_api_{kind}", "full_payload_ref": write_blob(root, payload, task_id=task),
            "full_payload_redacted": False, "full_payload_custody": "private_unredacted_cas",
            "invocation_id": attempt, "request_kind": "video", "model": model})
    except FileExistsError:
        raise
    except KEEP_ERRORS as exc:
        if notes is None:
            raise
        note(notes, f"The take's {kind} record could not be written ({type(exc).__name__}).")
        return None


def read(root, task, attempt, stage, model):
    """``(payload, ref)`` of one of this order's records, or None when it was never kept."""
    try:
        manifest, payload, ref = read_call_payload(Path(root), task_id=task, call_id=call_id(attempt, stage))
    except FileNotFoundError as exc:
        if getattr(exc, "call_manifest_present", False):
            raise  # the record exists but its body is gone: unreadable, never "not kept"
        return None
    kind = stage.partition("_")[0] if stage.startswith(("obs_", "error_")) else stage
    if (manifest.get("invocation_id"), manifest.get("model"), manifest.get("call_type")) != (
            attempt, model, f"video_api_{kind}") or not isinstance(payload, dict):
        raise ValueError("A video record does not belong to this order.")
    return payload, (ref or {}).get("manifest_ref")


def projection(payload):
    """A kept reply's job, rebuilt from the fields validated when it arrived, and its backend."""
    fields, backend, body = payload.get("job"), payload.get("backend"), payload.get("reply")
    if (backend not in BACKENDS or not isinstance(fields, dict) or not isinstance(fields.get("id"), str)
            or fields.get("status") not in STATES):
        raise ValueError("A kept video reply is malformed.")
    job = ProviderJob.Projection(body if isinstance(body, dict) else {}, **fields)
    if "price" in payload:
        price = payload["price"]
        if (backend != "openrouter" or job["status"] not in TERMINAL or not isinstance(price, dict)
                or provider_cost_value(price.get("cost_usd")) is None or price.get("basis") not in ("", BYOK_COST_BASIS)):
            raise ValueError("A kept video price is malformed.")
        job.retained_price = price
    return job, backend


def observation(root, task, attempt, stage, model):
    """A kept reply as ``(job, stage, ref, backend)``, or None when it was never kept."""
    if (found := read(root, task, attempt, stage, model)) is None:
        return None
    job, backend = projection(found[0])
    return job, stage, found[1], backend


def pointed(root, task, attempt, model, kind="terminal", notes=None):
    """The order's first ``kind`` reply, ``(job, kind, ref, backend)``: ``terminal`` is its first recorded outcome,
    ``bill`` the first that priced it. None before one is kept or, given ``notes``, when it is unreadable (noted);
    without ``notes`` an unreadable record raises."""
    try:
        found = observation(root, task, attempt, kind, model)
        if found and found[0]["status"] not in (TERMINAL if kind != "media" else {"completed"}):
            raise ValueError(f"The order's {kind} record is not a terminal reply.")
    except KEEP_ERRORS as exc:
        if notes is None:
            raise
        note(notes, f"The take's first {kind} record is unreadable ({type(exc).__name__}).")
        return None
    return found


def claim(root, task, attempt, model, kind, backend, observed, notes, marker=None, *, byok=UNPROVEN):
    """The first reply of ``kind`` wins, as ``(job, kind, ref)``: kept itself once at the order's ``kind`` record, which
    every later reader adopts. When storage fails ``observed`` returns unchanged; the ledger revision orders writers."""
    if observed[1] == kind:
        return observed
    payload = reply(backend, observed[0], marker, byok=byok)
    try:
        ref = publish(root, task, attempt, model, kind, payload, notes)
    except FileExistsError:
        first = pointed(root, task, attempt, model, kind, notes)
        return first[:3] if first and first[3] == backend and first[0]["id"] == observed[0]["id"] else observed
    if not ref:
        return observed
    if "price" in payload:
        observed[0].retained_price = payload["price"]
    return observed[0], kind, ref


def same(one, other) -> bool:
    return bool(one and other) and (one["id"], one["status"]) == (other["id"], other["status"])


def recorded(row):
    """The terminal job status the ledger already settled for this order, or None: the first outcome stands."""
    status = row.get("provider_job_status") if row.get("state") == "settled" else None
    return status if status in TERMINAL else None


def request_backend(row, request):
    """Confirm an archived request addresses the original ledger payer without resolving the current credential."""
    binding = row.get("provider_receipt_binding")
    backend, payer = request.get("backend"), request.get("identity")
    if (backend not in BACKENDS or not isinstance(binding, dict) or binding.get("api_surface") != CATEGORY
            or not isinstance(payer, list) or len(payer) != 4 or not all(isinstance(v, str) for v in payer)
            or not payer[2] or not isinstance(recipient := request.get("recipient"), str) or not recipient
            or (recipient, row.get("model")) != (binding.get("recipient"), binding.get("model"))
            or (payer[0], payer[1] or "default") != (row.get("provider"), row.get("connection") or "default")
            or payer[3] != binding.get("dispatch_account", "")
            or (backend == "openrouter") != (row.get("provider") == "openrouter")):
        return None
    return backend


def video_billing_mode(body: Any) -> tuple[bool | None, bool]:
    """``(is_byok, conflict)`` of one OpenRouter video reply, a create's error envelope or a job: its envelope and error,
    their usage and metadata carriers, as the failure reader prices them. Absent is ``(None, False)``; a malformed or
    contradicting marker is ``(None, True)``. Without a mode a bare amount can be the BYOK gateway fee alone."""
    marks = [part["is_byok"] for node, _, _ in _billing_reports(((body, None),))
             for carrier in (node, *_metadata_carriers(node)) for part in (carrier, carrier.get("usage"))
             if isinstance(part, dict) and "is_byok" in part]
    if any(type(mark) is not bool for mark in marks) or len(set(marks)) > 1:
        return None, True
    return (marks[0] if marks else None), False


def _wallet_bill(reports, wallet):
    if wallet is True:  # A proved BYOK mode labels that reply's unmarked usage.
        reports = [(node, total, {"is_byok": True, **raw}) for node, total, raw in reports]
    return _reconcile_failure_price(reports, len(reports), strict_wallet=True)


def video_job_price(body: Any, byok: bool | None) -> tuple[float | None, bool, str]:
    """``(cost, invalid, basis)`` of an unsuccessful OpenRouter video reply, a refused create or a failed job. ``byok`` is
    the order's kept mode or None; the reply's own mode joins it and never lowers a kept BYOK. Retail prices the agreeing
    amount and BYOK only its complete split; an amount without a mode is ambiguous (invalid). An unconfirmed zero is no
    price: a refusal's $0 needs its own proof."""
    own, conflict = video_billing_mode(body)
    if conflict or (byok is True and own is False):
        return None, True, ""
    wallet = own if own is not None else byok
    bill = _wallet_bill(_billing_reports(((body, None),)), wallet)
    cost = bill.chosen[0] if bill.chosen else None
    if bill.invalid or (cost and (wallet is None or wallet and not bill.basis)):
        return None, True, ""
    return (cost, False, bill.basis) if cost or (cost == 0 and bill.confirmed_zero) else (None, False, "")


def reported_mode(job):
    """Reply-local mode: bool, UNPROVEN if absent, None if malformed or contradictory."""
    raw = getattr(job, "source", None)
    mode, conflict = video_billing_mode(raw if isinstance(raw, dict) else {})
    return None if conflict else UNPROVEN if mode is None else mode


def keep_mode(root, task, attempt, model, backend, job, stated, notes) -> bool:
    """Keep a reply's BYOK marker at the order's ``byok`` record, else the reply itself at ``byok_reply``. True when
    either holds it now, False when both writes failed."""
    for kind, payload in (("byok", {"job": job["id"], "is_byok": stated}), ("byok_reply", reply(backend, job))):
        try:
            if publish(root, task, attempt, model, kind, payload, notes):
                return True
        except FileExistsError:
            return True
    return False


def mark_mode(root, attempt, stated) -> bool:
    """Keep the take's BYOK marker (``stated``: True, or False for a create receipt seen without one) on its ledger
    row's receipt binding, through the store's revision-checked evidence write; money and state stay as they are. A
    kept True is never lowered. True when the row holds the marker now, False when it could not be written."""
    value = stated if type(stated) is bool else None
    try:
        for _ in range(3):
            with usage_store.hold(Path(root)) as txn:
                row = txn.attempt(attempt) or {}
                binding = row.get("provider_receipt_binding")
                if not isinstance(binding, dict) or binding.get("api_surface") != CATEGORY:
                    return False
                if "is_byok" in binding and (binding["is_byok"] is not False or value is False):
                    return binding["is_byok"] == value or binding["is_byok"] is not False
                if txn.record_evidence(attempt, {"provider_receipt_binding": {**binding, "is_byok": value}},
                                       expected_revision=row["revision"]):
                    return True
    except (*KEEP_ERRORS, UsageAccountingError):
        return False
    return False


def carried(held):
    """What this process holds for a take but could not keep, to ride on its next kept record as ``is_byok``: True for
    a BYOK marker, or None if evidence is missing or malformed."""
    return True if True in (held or {}).get("marks", ()) else None


def mode(root, task, attempt, model, backend, notes=None, held=None, row=None):
    """The order's BYOK mode: True, False (retail), ``UNPROVEN`` or None (unreadable or contradictory; the bill stays
    unknown). Marks come from the ledger row's receipt binding (``mark_mode``; ``row`` or the store), then the
    ``byok`` record, else the kept submission, ``byok_reply``, terminal, bill and media; the first non-False one
    decides. A priced reply must state retail itself: a BYOK indication can first appear after create, and that
    later observation may be lost. Without ``notes`` unreadable raises."""
    if backend != "openrouter":
        return False
    held = held or {}
    try:  # the gateway accepts an order's replies only under its job ID: these records describe one job
        binding = (row if row is not None else _row(root, attempt)).get("provider_receipt_binding")
        ledger = [binding["is_byok"]] if isinstance(binding, dict) and "is_byok" in binding else []
        found = read(root, task, attempt, "byok", model)
        if found:
            marks = [*ledger, found[0].get("is_byok")]
        else:
            kept = {kind: read(root, task, attempt, kind, model)
                    for kind in ("submission", "byok_reply", "terminal", "bill", "media")}
            marks = list(ledger)
            for payload in filter(None, kept.values()):
                stated = reported_mode(projection(payload[0])[0])
                marks += [payload[0].get("is_byok", False), stated if stated != UNPROVEN else False]
    except (*KEEP_ERRORS, UsageAccountingError) as exc:
        if notes is None:
            raise
        note(notes, f"The take's BYOK marker cannot be read ({type(exc).__name__}); its bill stays unknown.")
        return None
    stated = next((mark for mark in [*marks, *held.get("marks", ())] if mark is not False), False)
    if stated is False:
        return UNPROVEN
    return True if stated is True else None


def counters(backend: str, job, byok=False) -> tuple[dict, float | None, bool]:
    """``(counters, cost, final)`` of one validated reply: one reading for the create, every GET and a late bill.
    OpenRouter's ``usage.cost`` is the bill; with BYOK it is the gateway fee alone, the bill only with a numeric
    upstream share beside it (that sum carries the shared reader's ``cost_basis``). ``byok`` is the order's ``mode``: a
    reply that omits the marker keeps it, one that denies it or a malformed marker or share leaves the bill unknown,
    and under ``UNPROVEN`` only the reply's own marker counts. Terminal prices must agree with the original reply's
    totals and bounds. Gemini reports tokens; a generic cost there is no price."""
    seen = usage_of(job)
    if backend == "gemini":
        names = (("prompt_tokens", "total_input_tokens"), ("completion_tokens", "total_output_tokens"),
                 ("total_tokens", "total_tokens"))
        return {name: seen[key] for name, key in names if key in seen}, None, False
    counts = {key: seen[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens") if key in seen}
    if (pinned := getattr(job, "retained_price", None)) is not None:
        if pinned["basis"]:
            counts["cost_basis"] = pinned["basis"]
        return counts, pinned["cost_usd"], True
    raw = getattr(job, "source", None)
    own = reported_mode(job)
    conflict = byok is None or own is None or byok is True and own is False
    stated = None if conflict else byok if own == UNPROVEN else own
    if stated == UNPROVEN:
        stated = None
    if job.get("status") in TERMINAL - {"completed"}:
        if conflict:
            return {**counts, "cost_invalid": True}, None, False
        cost, invalid, basis = video_job_price(raw if isinstance(raw, dict) else {}, stated)
        return {**counts, **({"cost_basis": basis} if basis else {}), **({"cost_invalid": True} if invalid else {})}, \
            cost, cost is not None
    reports = _billing_reports(((raw, None),))
    wire = reports[0][2] if reports else {}
    details = wire.get("cost_details")
    share = details.get("upstream_inference_cost") if isinstance(details, dict) else None
    numeric = type(share) in (int, float) and provider_cost_value(share) is not None  # as the gateway reads a cost
    amount = "cost" in seen or wire.get("cost") is not None
    if not (reports and type(stated) is bool and "cost" in seen and (not stated or numeric)):
        if (stated is None and (amount or byok != UNPROVEN) or (amount and "cost" not in seen)
                or (stated and share is not None and not numeric)):
            counts["cost_invalid"] = True
        return counts, None, False
    if stated is False and share is not None and provider_cost_value(share) is None:
        # A retail reply may use a nonnumeric placeholder for the unused BYOK share.
        reports[0] = raw, None, {**wire, "cost_details": {**details, "upstream_inference_cost": None}}
    bill = _wallet_bill(reports, stated)
    if bill.invalid or bill.chosen is None:
        return {**counts, "cost_invalid": True}, None, False
    if bill.basis:
        counts["cost_basis"] = bill.basis
    return counts, bill.chosen[0], True


def unmarked_split(backend, job, mode):
    """A completed reply whose original split can become a bill when a later BYOK marker reaches this order."""
    return (backend == "openrouter" and job["status"] == "completed" and mode == UNPROVEN
            and reported_mode(job) == UNPROVEN and counters(backend, job, True)[2])


def first_bill(root, task, attempt, model, backend, observed, byok, notes, *, marker=None, retained_only=False):
    """The order's first retained price for ``observed``'s outcome, as ``(job, stage, ref)``. Its ``bill`` record stands
    even when it reads unknown now; a priced kept outcome is its own bill (no copy is made); else ``observed``, when
    priced, is claimed as the bill. ``observed`` itself while nothing kept priced the take. A caller keeping a new
    reply that can complete a bill names it as owed first (``video_tools._owe``). A media receipt can preserve the
    first bill if its own record could not be written. A later marker can qualify an earlier unmarked split."""
    job = observed[0]
    outcome = (*observed, backend) if observed[1] == "terminal" else pointed(root, task, attempt, model, "terminal", notes)
    if not (outcome and outcome[3] == backend and same(outcome[0], job) and outcome[2]):
        outcome = None
    if outcome and getattr(outcome[0], "retained_price", None) is not None:
        return outcome[:3]
    if (bill := pointed(root, task, attempt, model, "bill", notes)) and bill[3] == backend and same(bill[0], job):
        return bill[:3]
    media = pointed(root, task, attempt, model, "media", notes)
    if media and media[3] == backend and same(media[0], job) and getattr(media[0], "retained_price", None) is not None:
        return media[:3]
    split = pointed(root, task, attempt, model, "byok_split", notes) if byok is True else None
    candidate = next((kept[:3] for kept in (outcome, split, media)
                      if kept and kept[3] == backend and same(kept[0], job) and counters(backend, kept[0], byok)[2]),
                     observed)
    if retained_only or not counters(backend, candidate[0], byok)[2]:
        return candidate
    first = claim(root, task, attempt, model, "bill", backend, candidate, notes, marker, byok=byok)
    return first if same(first[0], job) else candidate


def _row(root, attempt) -> dict:
    with usage_store.read(Path(root)) as txn:
        return txn.attempt(attempt) or {}


def _reservation(root, row):
    from ouroboros.usage_accounting import AttemptReservation

    return AttemptReservation(
        row["attempt_id"], Path(root), row["model"], row["provider"], row.get("reservation_upper_bound_usd"),
        provider_reported_cost_only=bool(row.get("provider_reported_cost_only")),
        connection=str(row.get("connection") or ""), connection_revision=str(row.get("connection_revision") or ""),
        manual_tariff=row.get("manual_tariff"))


def settle(root, task, attempt, model, backend, observed, notes, *, held=None, strict=False, revision=None) -> dict:
    """Record one terminal reply ``(job, stage, ref)`` once and return the row. A known final bill is never replaced, a
    missing one stays unknown, the row's revision orders concurrent readers, and a reply contradicting the settled
    outcome claims nothing. Only the outcome's first retained price prices a settled take. ``strict`` raises custody
    and ledger faults; otherwise they leave notes and the row as last read. With ``revision`` only that revision of the
    row is written: a newer one is returned untouched."""
    from ouroboros import usage_accounting as usage

    row, quiet = {}, None if strict else notes
    for _ in range(1 if revision is not None else 3):
        row = _row(root, attempt)
        if not row:
            raise ValueError("The order's ledger row is missing.")
        if revision is not None and row.get("revision") != revision:
            return row
        if recorded(row) not in (None, observed[0]["status"]):
            note(notes, "The ledger already records another outcome for this order; it was left unchanged.")
            return row
        byok = mode(root, task, attempt, model, backend, quiet, held, row)  # read again for each price
        job, _, ref = first_bill(root, task, attempt, model, backend, observed, byok, quiet,
                                 marker=carried(held), retained_only=revision is not None)
        counts, cost, final = counters(backend, job, byok)
        if row["state"] in OPEN or is_abandoned_settlement(row):
            row = usage.settle_attempt(_reservation(root, row), counts, cost_usd=cost, cost_final=final,
                                       expected_revision=row["revision"], token_source=job, job_status=job["status"])
            if revision is not None:
                return row  # maintenance made its one write against the supplied observation
            if row["state"] in OPEN or is_abandoned_settlement(row):
                continue  # another writer moved the row first: read it again
        if row["state"] != "settled" or row.get("provider_job_status") != job["status"]:
            note(notes, "The ledger already records another outcome for this order; it was left unchanged.")
            return row
        if not final or row.get("cost_final"):
            return row
        if not ref:
            note(notes, f"The provider reported ${cost:g}, but its reply could not be kept, so the ledger was not "
                        "changed; recover_video with refresh_price=true asks again.")
            return row
        receipt = usage.apply_provider_price_receipt(Path(root), attempt, {
            "attempt_id": attempt, "provider": row["provider"], "cost_usd": cost,
            "binding": row.get("provider_receipt_binding"), "evidence_ref": ref,
            **({"cost_basis": counts["cost_basis"]} if "cost_basis" in counts else {})},
            expected_revision=row["revision"])
        if receipt["status"] in {"applied", "duplicate"}:
            return receipt["row"]
        if receipt["status"] in {"stale", "conflict"} and revision is not None:
            return receipt["row"]
        if revision is not None and receipt.get("reason") == "binding_mismatch":
            current = _row(root, attempt)
            if current and current["revision"] != revision:
                return current
        if receipt.get("reason") == "binding_mismatch" and revision is None and (
                _row(root, attempt).get("provider_receipt_binding") != row.get("provider_receipt_binding")):
            continue  # a marker was added to the binding meanwhile: read the row again
        if receipt["status"] != "stale":
            if strict:
                raise UsageAccountingError(f"video price receipt {receipt.get('reason') or receipt['status']}")
            note(notes, f"The provider's bill could not be recorded ({receipt.get('reason') or receipt['status']}).")
            return row
    note(notes, "Other readers kept changing this order's ledger row; read it again with recover_video.")
    return row


def outcome(root, task, attempt, model, row, notes=None):
    """The order's kept outcome for settling ``row`` offline, ``(job, stage, ref, backend)`` or None: its terminal
    record, else a create receipt that ended the take, else its bill or media. Where the ledger settled another outcome
    first, use only a receipt matching that outcome and the submitted job."""
    first = pointed(root, task, attempt, model, "terminal", notes)
    submitted = observation(root, task, attempt, "submission", model)
    if first is None and submitted:
        if submitted[0]["status"] in TERMINAL and recorded(row) in (None, submitted[0]["status"]):
            first = submitted
    job = submitted or first
    settled = recorded(row)
    for kind in ("terminal", "bill", "media"):
        kept = first if kind == "terminal" else pointed(root, task, attempt, model, kind, notes)
        if (kept and settled in (None, kept[0]["status"])
                and (job is None or (job[0]["id"], job[3]) == (kept[0]["id"], kept[3]))):
            return kept
    return None


def _original_row(root, row):
    """Reload one attempt, comparing all fixed coordinates before giving any newer row back to its caller."""
    attempt = row.get("attempt_id")
    current = _row(root, attempt) if isinstance(attempt, str) and attempt else {}
    keys = ("attempt_id", "task_id", "model", "provider", "category", "connection")
    original, stored = row.get("provider_receipt_binding"), current.get("provider_receipt_binding")
    if (current.get("kind") == "attempt" and current.get("category") == CATEGORY
            and all(current.get(key) == row.get(key) for key in keys)
            and isinstance(original, dict) and isinstance(stored, dict) and stored.get("api_surface") == CATEGORY
            and all(stored.get(key) == original.get(key) for key in ("api_surface", "recipient", "model", "dispatch_account"))):
        return current
    return None


def reconcile(root: Path, row: dict) -> dict:
    """Settle one ended owner's video order from its own kept receipts, offline, writing only the supplied revision
    of ``row``. Returns the ledger row as it now stands: the newer row untouched when it moved past ``row``, ``row``
    itself when it is absent, belongs to another order or account, or nothing kept applies. A kept priced outcome
    settles as it is, without a bill copy. Custody, parse and ledger faults raise, so the debt stays owed. No provider
    is contacted and no clip is read."""
    current = _original_row(root, row)
    if current is None:
        return row
    if current.get("revision") != row.get("revision"):
        return current  # a newer revision than the one supplied is never written here
    open_order = current["state"] in OPEN or is_abandoned_settlement(current)
    if current.get("cost_final") or not (open_order or current["state"] == "settled"):
        return row
    task, model, attempt = current["task_id"], current["model"], current["attempt_id"]
    request = read(root, task, attempt, "request", model)
    backend = request_backend(current, request[0]) if request else None
    if backend is None:
        return row  # not a receipt of this row's account
    found = outcome(root, task, attempt, model, current)
    if found is None:
        return replay_create_failure(root, current, request)
    if found[3] != backend:
        return row
    settled = settle(root, task, attempt, model, backend, found[:3], [], strict=True, revision=row["revision"])
    return settled if settled.get("revision") != row.get("revision") else row


def proven_create_refusal(row):
    """A finalized exact $0 for a proved refused create, including its ``late_receipt`` replacement."""
    facts = row.get("physical_failure")
    amount = row.get("cost_usd")
    return (row.get("provider") == "openrouter" and row.get("state") == "settled" and row.get("cost_final") is True
            and not row.get("provider_job_status") and not isinstance(amount, bool)
            and isinstance(amount, (int, float)) and decimal_of(amount).is_zero()
            and (row.get("settle_reason") == PROVEN_REFUSAL or (
                isinstance(facts, dict) and facts.get(PROVEN_REFUSAL) is True)))


def _create_failure_price(provider, payload, refused):
    """One reading of a raised create, live or replayed: a qualified bill, or an independently proved no-order $0."""
    if provider != "openrouter":  # direct Gemini's token counts are not a dollar amount
        return {}, None, ""
    cost, invalid, basis = video_job_price(payload, None)
    free = refused and not invalid and cost in (None, 0.0)
    counts = {"cost_basis": basis} if basis else {"cost_invalid": True} if invalid else {}
    return counts, 0.0 if free else cost, PROVEN_REFUSAL if free else ""


def _settle_create(reservation, price, facts, transition, settlement_fields, *, exc=None, revision=None):
    """Book an observed bill and any retained refusal proof together; the ledger owns the revision and late reason."""
    counts, amount, reason = price
    fields = settlement_fields(reservation, counts, amount, True, token_source=exc)
    if reason:
        fields["settle_reason"] = reason
    if facts:
        fields["physical_failure"] = facts
    return transition(reservation, "settled", _expected_revision=revision, **fields)


def _keep_create_failure(reservation, facts):
    """Index a qualified raised create before the ledger write. The fixed address belongs to the physical send and
    the exact original request, so a failed row write leaves an offline witness, never a second order."""
    root, attempt, model = reservation.drive_root, reservation.attempt_id, reservation.model
    task = reservation.scope.task_id if reservation.scope is not None else ""
    if not (task and facts.get("stage") == "raised_exception" and facts.get("evidence_ref")):
        return
    try:
        try:
            manifest, ref = read_call_manifest(root, task_id=task, call_id=call_id(attempt, "request"))
        except FileNotFoundError:
            return  # no original request witness; nothing can replay this record
        if (manifest.get("invocation_id"), manifest.get("model"), manifest.get("call_type")) != (
                attempt, model, "video_api_request"):
            return
        publish(root, task, attempt, model, "create_failure", {
            "physical_failure": facts, "request_sha256": ref["manifest_ref"]["sha256"]}, None)
    except Exception:
        log.exception("Failed to address a video create failure: %s", attempt)


def settle_raised_create(reservation, exc, transition, settlement_fields, return_claim):
    """Settle a raising video endpoint on its own receipts, apart from Chat price, health and retries. A local send
    end survives a missing failure record but does not retire a bound receiver or prove a remote outcome."""
    from ouroboros._usage_wait import bounded_cleanup
    from ouroboros.gateways.video_api import openrouter_video_create_rejected
    from ouroboros.transport_custody import release_pre_dispatch_attempt

    root, attempt = reservation.drive_root, reservation.attempt_id
    reason = failure_description(exc)
    end = {"_unbound_send_ended": not getattr(exc, "response_body_error", False)}
    price, facts = ({}, None, ""), None
    receipt = getattr(exc, "stream_receipt", None)
    if isinstance(receipt, dict) and receipt.get("attempt_id") not in (None, "", attempt):
        reason = "Received stream evidence names another physical attempt"
    else:
        try:
            payload = refusal_failure_payload(exc)
            refused = (reservation.provider == "openrouter" and not getattr(exc, "processing_refusal_conflict", False)
                       and openrouter_video_create_rejected(exc, payload))
            price = _create_failure_price(reservation.provider, payload, refused)
            facts = physical_failure_evidence(root, attempt, payload=payload, exc=exc)
            if facts is not None:
                facts[PROVEN_REFUSAL] = refused  # live wire proof, never re-derived from an error body alone
                if price[1] is not None:
                    _keep_create_failure(reservation, facts)
                with usage_store.hold(root) as txn:
                    current = txn.attempt(attempt)
                    txn.record_evidence(attempt, {"physical_failure": facts}, expected_revision=current["revision"])
        except Exception:
            log.exception("Failed to retain video create failure evidence: %s", attempt)
    if release_pre_dispatch_attempt(reservation, exc) == "released":
        return_claim(attempt)
        return "released"
    try:
        if price[1] is not None:
            return _settle_create(reservation, price, facts, transition, settlement_fields, exc=exc)["state"]
        return transition(reservation, "unresolved", **end, **unresolved_fields(reservation, reason, exc), **price[0])["state"]
    except Exception as failure:
        log.exception("Failed to settle a raised video create: %s", attempt)
        reason = f"failure_accounting_failed:{type(failure).__name__}: {reason}"
        with bounded_cleanup():  # the dispatched row alone; a concurrently closed row stands
            return transition(reservation, "unresolved", _from_states=("dispatched",), **end,
                              **unresolved_fields(reservation, reason, None))["state"]


def replay_create_failure(root, row, request):
    """Replay one raised create from its own physical row or fixed failure witness, restoring proof and money in
    one revision-checked transition. A kept submission wins over a raised create. Missing proof leaves the row
    unchanged; I/O faults propagate so maintenance keeps the debt. No network, media reads or history scans."""
    from ouroboros import usage_accounting as usage

    current = _original_row(root, row)
    if current is None or not request or request_backend(current, request[0]) != "openrouter":
        return row
    if current["revision"] != row["revision"]:
        return current
    if (current.get("cost_final") or current.get("provider_job_status") in STATES
            or not (current["state"] in OPEN or is_abandoned_settlement(current))):
        return row
    task, model, attempt = current["task_id"], current["model"], current["attempt_id"]
    if read(root, task, attempt, "submission", model):
        return row
    witness = read(root, task, attempt, "create_failure", model)
    facts = current.get("physical_failure")
    if witness:
        kept = witness[0].get("physical_failure")
        if (not isinstance(request[1], dict) or witness[0].get("request_sha256") != request[1].get("sha256")
                or (facts is not None and facts != kept)):
            return row
        facts = kept
    if not (isinstance(facts, dict) and facts.get("stage") == "raised_exception" and facts.get("evidence_ref")):
        return row
    evidence = read_blob_ref(Path(root), facts["evidence_ref"], task_id=task)
    if (not isinstance(evidence, dict) or evidence.get("attempt_id") != attempt
            or not isinstance(body := evidence.get("body"), dict)):
        return row
    price = _create_failure_price("openrouter", body, facts.get(PROVEN_REFUSAL) is True)
    if price[1] is None:
        return row
    return _settle_create(_reservation(root, current), price, facts, usage._transition, usage._settlement_fields,
                          revision=current["revision"])
