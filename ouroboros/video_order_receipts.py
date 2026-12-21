"""One video order's retained receipts and their settlement, offline: no provider call, file read or UI.

An order keeps fixed records beside its ledger row: ``request`` and ``submission`` (persisted calls), then
``refusal``, ``byok``, ``byok_reply``, ``terminal`` and ``bill``, each created once. The first terminal reply is the
order's outcome and the first priced reply of that outcome its bill; a later reply replaces neither. ``reconcile``
records what these say for a row whose owner ended, through the same revision-checked writes ``recover_video`` uses
(docs/VIDEO_GENERATION.md).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ouroboros import usage_accounting as usage, usage_store
from ouroboros._usage_response import BYOK_COST_BASIS, consumed_cost_value, provider_cost_value, video_job_price
from ouroboros.observability import read_call_payload, write_blob, write_call_manifest
from ouroboros.store import StoreError
from ouroboros.usage_ledger import is_abandoned_settlement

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


def reply(backend, job, marker=None) -> dict:
    """One validated reply as it is kept: its fields (the clip itself is kept as the file) and its private body.
    ``marker`` is the job's BYOK marker known only to this process, carried so it survives the process."""
    return {"backend": backend, "job": {key: value for key, value in job.items() if key != "mp4"},
            "reply": private(backend, getattr(job, "source", {})), **({"is_byok": marker} if marker is not None else {})}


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
    if (manifest.get("invocation_id"), manifest.get("model")) != (attempt, model) or not isinstance(payload, dict):
        raise ValueError("A video record does not belong to this order.")
    return payload, (ref or {}).get("manifest_ref")


def projection(payload):
    """A kept reply's job, rebuilt from the fields validated when it arrived, and its backend."""
    fields, backend, body = payload.get("job"), payload.get("backend"), payload.get("reply")
    if (backend not in BACKENDS or not isinstance(fields, dict) or not isinstance(fields.get("id"), str)
            or fields.get("status") not in STATES):
        raise ValueError("A kept video reply is malformed.")
    return usage.ProviderJob.Projection(body if isinstance(body, dict) else {}, **fields), backend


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
        if found and found[0]["status"] not in TERMINAL:
            raise ValueError(f"The order's {kind} record is not a terminal reply.")
    except KEEP_ERRORS as exc:
        if notes is None:
            raise
        note(notes, f"The take's first {kind} record is unreadable ({type(exc).__name__}).")
        return None
    return found


def claim(root, task, attempt, model, kind, backend, observed, notes, marker=None):
    """The first reply of ``kind`` wins, as ``(job, kind, ref)``: kept itself once at the order's ``kind`` record, which
    every later reader adopts. When storage fails ``observed`` returns unchanged; the ledger revision orders writers."""
    if observed[1] == kind:
        return observed
    try:
        ref = publish(root, task, attempt, model, kind, reply(backend, observed[0], marker), notes)
    except FileExistsError:
        first = pointed(root, task, attempt, model, kind, notes)
        return first[:3] if first and first[3] == backend and first[0]["id"] == observed[0]["id"] else observed
    return (observed[0], kind, ref) if ref else observed


def same(one, other) -> bool:
    return bool(one and other) and (one["id"], one["status"]) == (other["id"], other["status"])


def recorded(row):
    """The terminal job status the ledger already settled for this order, or None: the first outcome stands."""
    status = row.get("provider_job_status") if row.get("state") == "settled" else None
    return status if status in TERMINAL else None


def keep_mode(root, task, attempt, model, backend, job, notes) -> bool:
    """Keep a reply's BYOK marker at the order's ``byok`` record, else the reply itself at ``byok_reply``. True when
    either holds it now, False when both writes failed."""
    stated = usage_of(job).get("is_byok", False)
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
    except (*KEEP_ERRORS, usage.UsageAccountingError):
        return False
    return False


def carried(held):
    """What this process holds for a take but could not keep, to ride on its next kept record as ``is_byok``: True for
    a BYOK marker, or None if evidence is missing or malformed."""
    return True if True in (held or {}).get("marks", ()) else None


def mode(root, task, attempt, model, backend, notes=None, held=None, row=None):
    """The order's BYOK mode: True, False (retail), ``UNPROVEN`` or None (unreadable or contradictory; the bill stays
    unknown). Marks come from the ledger row's receipt binding (``mark_mode``; ``row`` or the store), then the
    ``byok`` record, else the kept submission, ``byok_reply``, terminal and bill replies; the first non-False one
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
                    for kind in ("submission", "byok_reply", "terminal", "bill")}
            marks = list(ledger)
            for payload in filter(None, kept.values()):
                marks += [usage_of(projection(payload[0])[0]).get("is_byok", False), payload[0].get("is_byok", False)]
    except (*KEEP_ERRORS, usage.UsageAccountingError) as exc:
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
    and under ``UNPROVEN`` only the reply's own marker counts. An unsuccessful job is priced by the shared reader of
    failure bills. Gemini reports tokens; a generic cost there is no price."""
    seen = usage_of(job)
    if backend == "gemini":
        names = (("prompt_tokens", "total_input_tokens"), ("completion_tokens", "total_output_tokens"),
                 ("total_tokens", "total_tokens"))
        return {name: seen[key] for name, key in names if key in seen}, None, False
    counts = {key: seen[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens") if key in seen}
    raw = getattr(job, "source", None)
    own = seen.get("is_byok") if "is_byok" in seen else None  # the reply's own explicit word, if any
    if job.get("status") in TERMINAL - {"completed"}:
        wallet = (own if type(own) is bool else None) if byok == UNPROVEN else byok
        cost, invalid, basis = video_job_price(raw if isinstance(raw, dict) else {}, wallet)
        return {**counts, **({"cost_basis": basis} if basis else {}), **({"cost_invalid": True} if invalid else {})}, \
            cost, cost is not None
    raw = raw["usage"] if isinstance(raw, dict) and isinstance(raw.get("usage"), dict) else {}
    share = (raw.get("cost_details") if isinstance(raw.get("cost_details"), dict) else {}).get("upstream_inference_cost")
    numeric = type(share) in (int, float) and provider_cost_value(share) is not None  # as the gateway reads a cost
    if byok == UNPROVEN:
        stated = own if type(own) is bool else None
    else:
        stated = seen.get("is_byok", byok)
        if byok is not False and stated is False:
            stated = None  # a reply that denies the job's earlier marker is unreadable, never retail
    cost, amount = None, "cost" in seen or raw.get("cost") is not None
    if type(stated) is bool and "cost" in seen:
        details = {"upstream_inference_cost": share if numeric else None}
        cost = provider_cost_value(consumed_cost_value({"cost": seen["cost"], "is_byok": stated, "cost_details": details}))
        if stated and cost is not None:
            counts["cost_basis"] = BYOK_COST_BASIS  # the gateway fee with its upstream share: the whole bill
    if cost is None and ((stated is None and (amount or byok != UNPROVEN))
                         or (raw.get("cost") is not None and "cost" not in seen)
                         or (stated and share is not None and not numeric)):
        counts["cost_invalid"] = True  # a reported amount or marker is unreadable here
    return counts, cost, cost is not None


def first_bill(root, task, attempt, model, backend, observed, byok, notes, *, marker=None, retained_only=False):
    """The order's first retained price for ``observed``'s outcome, as ``(job, stage, ref)``. Its ``bill`` record stands
    even when it reads unknown now; a priced kept outcome is its own bill (no copy is made); else ``observed``, when
    priced, is claimed as the bill. ``observed`` itself while nothing kept priced the take. A caller keeping a new
    priced reply of a settled take names it as owed first (``video_tools._owe``)."""
    job = observed[0]
    outcome = (*observed, backend) if observed[1] == "terminal" else pointed(root, task, attempt, model, "terminal", notes)
    if outcome and outcome[3] == backend and same(outcome[0], job) and outcome[2] and counters(backend, outcome[0], byok)[2]:
        return outcome[:3]
    if (bill := pointed(root, task, attempt, model, "bill", notes)) and bill[3] == backend and same(bill[0], job):
        return bill[:3]
    if bill or retained_only or not counters(backend, job, byok)[2]:
        return observed
    first = claim(root, task, attempt, model, "bill", backend, observed, notes, marker)
    return first if same(first[0], job) else observed


def _row(root, attempt) -> dict:
    with usage_store.read(Path(root)) as txn:
        return txn.attempt(attempt) or {}


def _reservation(root, row):
    return usage.AttemptReservation(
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
                raise usage.UsageAccountingError(f"video price receipt {receipt.get('reason') or receipt['status']}")
            note(notes, f"The provider's bill could not be recorded ({receipt.get('reason') or receipt['status']}).")
            return row
    note(notes, "Other readers kept changing this order's ledger row; read it again with recover_video.")
    return row


def outcome(root, task, attempt, model, row, notes=None):
    """The order's kept outcome for settling ``row`` offline, ``(job, stage, ref, backend)`` or None: its terminal
    record, else a create receipt that ended the take, else its bill. Where the ledger settled another outcome first,
    a bill of the ledger's outcome is used, so its price still lands."""
    first = pointed(root, task, attempt, model, "terminal", notes)
    if first is None and (submitted := observation(root, task, attempt, "submission", model)):
        if submitted[0]["status"] in TERMINAL and recorded(row) in (None, submitted[0]["status"]):
            first = submitted
    bill = pointed(root, task, attempt, model, "bill", notes)
    job = first or observation(root, task, attempt, "submission", model)
    if bill and job and (bill[0]["id"], bill[3]) != (job[0]["id"], job[3]):
        bill = None  # not this order's job
    settled = recorded(row)
    if settled and (first is None or first[0]["status"] != settled):
        return bill if bill and bill[0]["status"] == settled else None
    return first or bill


def reconcile(root: Path, row: dict) -> dict:
    """Settle one ended owner's video order from its own kept receipts, offline, writing only the supplied revision
    of ``row``. Returns the ledger row as it now stands: the newer row untouched when it moved past ``row``, ``row``
    itself when it is absent, belongs to another order or account, or nothing kept applies. A kept priced outcome
    settles as it is, without a bill copy. Custody, parse and ledger faults raise, so the debt stays owed. No provider
    is contacted and no clip is read."""
    attempt = str(row.get("attempt_id") or "")
    current = _row(root, attempt) if attempt else {}
    identity = ("attempt_id", "task_id", "model", "provider", "category")
    if (not current or current.get("category") != CATEGORY
            or any(current.get(key) != row.get(key) for key in identity)):
        return row
    if current.get("revision") != row.get("revision"):
        return current  # a newer revision than the one supplied is never written here
    open_order = current["state"] in OPEN or is_abandoned_settlement(current)
    if current.get("cost_final") or not (open_order or current["state"] == "settled"):
        return row
    if current.get("settle_reason") == PROVEN_REFUSAL:
        return row
    task, model = current["task_id"], current["model"]
    request = read(root, task, attempt, "request", model)
    binding = current.get("provider_receipt_binding")
    backend = request[0].get("backend") if request else None
    if (backend not in BACKENDS or not isinstance(binding, dict)
            or (request[0].get("recipient"), model) != (binding.get("recipient"), binding.get("model"))):
        return row  # not a receipt of this row's account
    found = outcome(root, task, attempt, model, current)
    if found is None or found[3] != backend:
        return row
    settled = settle(root, task, attempt, model, backend, found[:3], [], strict=True, revision=row["revision"])
    return settled if settled.get("revision") != row.get("revision") else row
