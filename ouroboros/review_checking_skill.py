"""When a stopped Skills page reviewer can no longer take its local checking copy back."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

from ouroboros import review_continuation as continuation, review_ledger as ledger
from ouroboros.delegate_named_evidence import linked
from ouroboros.review_checking import _RECEIPTED, _capture_directory, _capture_summary, _checking_area_present, seat_dir
from ouroboros.unindexed import SUFFIX

TASK = "api_skill_review"


def _matches(row: dict, **facts) -> bool:
    return all(row.get(key) == value for key, value in facts.items())


def _same_path(recorded, path):
    return isinstance(recorded, str) and Path(recorded).is_absolute() and Path(recorded).resolve() == path.resolve()


def _outstanding(snapshot, wave, slot, operations, tokens):
    """The caller ruled out activity at the path. A moved or unlocated start still needs a distinct assignment."""
    from ouroboros.delegate_custody import TERMINAL_STATES

    def possible(row, other, seat, token):
        return (row.get("operation_id") in operations or token in tokens or not isinstance(other, str)
                or not other.strip() or row.get("review_wave_id", other) != other
                or other == wave and (not isinstance(seat, str) or not seat.strip() or seat == slot
                                      or row.get("slot_id", seat) != seat or row.get("review_slot_id", seat) != seat))

    return any(possible(row, row.get("review_wave_id"), row.get("review_slot_id"), row.get("invocation_id"))
               for row in snapshot["pending"]) or any(
        possible(run.request_event, run.review_wave_id, run.review_slot_id, run.invocation_id)
        for run in snapshot["runs"].values() if run.terminal_state not in TERMINAL_STATES)


def _no_run(root, choice, seat, holder, matches):
    """A choice can precede both transfer and START. An entered handoff requires the claim owner's proof."""
    from ouroboros import delegate_invocation as inv
    from ouroboros.delegate_engine_claims import recorded_run_refusal

    op, token = choice["operation_id"], choice["invocation_id"]
    start, bound = inv.snapshot(root, [token])[token]
    if bound or holder not in (op, choice["supersedes"]):
        return False
    details = seat.get("failure_details") or {}
    state, status = seat["operation_state"], seat["status"]
    unsent = state == status == "not_dispatched"
    unpublished = not seat.get("outcome") and not seat.get("usage_ref") and not seat.get("physical_dispatch_observed")
    if start is None:
        # The ledger decision precedes START. An empty store slot alone is not a closure.
        retired = unsent and seat.get("failure_code") in (continuation.START_UNSENT, continuation.WINDOW_SPENT)
        return unpublished and not details and (status == "pending" or retired)
    if (holder != op or not _matches(start, state="failed_definite", run_id="")
            or not matches(start["request"], operation_id=op, invocation_id=token, idempotency_key=token,
                           continuation_of=choice["continues_run"])):
        return False
    # Custody can close the handoff before the collector publishes the result.
    pending_claim = (status == "pending" and unpublished and not details
                     and start.get("handoff") == inv.HANDOFF_ENTERED)
    if refusal := recorded_run_refusal(start):
        return pending_claim or (state in {"settled", "late_settled"} and status == "error"
                                 and _matches(details, engine_claim="refused", claim_resolution=refusal))
    if details.get("claim_resolution") or inv.RECEIPT in start or start.get(inv.CLAIM) is not None:
        return False
    if pending_claim or (unsent and details.get("engine_claim") == "unsent"):
        return start["request"].get(inv.MODE) is True and inv.CLAIM in start
    # The cold collector also writes not_dispatched, without the projection's failure code.
    return (inv.never_entered(start) and not details.get("engine_claim")
            and (unsent and not seat.get("physical_dispatch_observed") or status == "pending" and unpublished))


class SkillCopies:
    """One retirement pass. Read one addressed record per copy and the attempt file at most once."""

    def __init__(self, root):
        self.root = Path(root)
        self.hold_reason = self.legacy_tip = ""

    @cached_property
    def _attempts(self) -> tuple:
        from ouroboros.review_state import _attempt_has_active_review_custody, _attempt_review_roster_rows, _load_state_unlocked

        try:
            attempts = _load_state_unlocked(self.root, strict_attempt_authority=True).attempts
        except (OSError, ValueError, TypeError, AttributeError, OverflowError):
            return {}, {}
        compacted, legacy = {}, {}
        for attempt in attempts:
            rid, key = attempt.review_record_id, attempt.review_retry_key
            if not rid:
                continue
            skill = attempt.task_id == TASK and attempt.tool_name == "review_skill" and attempt.paid
            if skill:
                # Older starts name the retry key. Two purchases can share it, never an operation.
                legacy[key] = rid if key not in legacy else None
                for row in _attempt_review_roster_rows(attempt):
                    earlier = row.get("superseded_operation_ids")
                    original = earlier[0] if isinstance(earlier, list) and earlier else row.get("operation_id")
                    if isinstance(original, str):
                        legacy[key, original] = rid if (key, original) not in legacy else None
            lost = (rid not in compacted and skill and attempt.status in {"reviewed", "failed", "blocked", "succeeded"}
                    and attempt.raw_stripped and not attempt.owed_roster_publication
                    and not attempt.triad_raw_results and not attempt.scope_raw_result
                    and not _attempt_has_active_review_custody(attempt))
            compacted[rid] = (key, attempt.pre_review_fingerprint) if lost else None
        return compacted, legacy

    @staticmethod
    def tracks(marker, runs):
        """A reused path with only old runs must not fall back to the pre-ledger rule."""
        return bool(marker.get("holder_operation_id")) or any(
            run.review_wave_id or run.review_slot_id or run.review_skill or run.request_event.get("review_wave_id")
            for run in runs)

    def _record(self, wave, original):
        """Today's address is the purchase id. Older requests carry a shared retry key."""
        try:
            rid = ledger.validate_record_id(wave)
        except ValueError:
            _, legacy = self._attempts
            rid = legacy.get((wave, original), legacy.get(wave))
        record = ledger.load_record(self.root, rid) if rid else None
        if (record and _matches(record, record_id=rid, review_wave_id=wave, task_id=TASK, surface="skill")
                and (rid == wave or record["fingerprints"]["retry_key"] == wave)):
            return record
        return {}

    def closed(self, area: Path, marker: dict, snapshot: dict, runs: list, snapshot_at) -> bool:
        """Under the seat lock, with no open starts or runs at this path, identify the current seat."""
        self.hold_reason = "custody_unreadable"
        original = marker["operation_id"]
        by_op = {run.request_event.get("operation_id"): run for run in runs}
        if not (first := by_op.get(original)):
            return False
        wave, slot, skill = first.review_wave_id, first.review_slot_id, first.review_skill
        digest = marker["source"].get("content_hash")
        if (not all((wave, slot, skill, original, digest)) or not _same_path(marker.get("area"), area)
                or linked(area) or linked(area.parent) or linked(area.parent / "checking.json")):
            self.hold_reason = "marker_unreadable"
            return False

        def matches(row, **facts):
            return _same_path(row.get("execution_root"), area) and _matches(
                row, task_id=TASK, review_wave_id=wave, review_slot_id=slot, review_skill=skill,
                slot_id=slot, surface="multi_model_review", **facts)

        for run in runs:
            if (not run.run_id or not run.invocation_id or snapshot["runs"].get(run.run_id) is not run
                    or (run.task_id, run.review_wave_id, run.review_slot_id, run.review_skill) != (TASK, wave, slot, skill)
                    or not matches(run.request_event, invocation_id=run.invocation_id)):
                return False

        self.hold_reason = "review_state_unreadable"
        try:
            record = self._record(wave, original)
            if not record or not _matches(record["subject"], skill=skill, tree_sha=digest):
                return False
            [seat] = (row for row in record["rows"] if row["seat_id"] == slot)
            rid, op = record["record_id"], seat["operation_id"]
            legacy_tip = ""
            if "legacy_run_id" in marker or len(by_op) != len(runs):
                # Automatic continuations shared an operation. The tip owns the save, the first run the clock.
                if "legacy_run_id" in marker:
                    if not marker.get("capture_id"):
                        return False
                    tip = marker["legacy_run_id"]
                else:
                    # Before the marker named the run, only the answer named it. Never reuse an unbound save.
                    if (op != original or seat["status"] not in ledger.ANSWERED_STATUSES
                            or self.receipt(area, marker, op).get("status") in _RECEIPTED):
                        return False
                    usage = (seat.get("outcome") or {}).get("usage_ref") or seat["usage_ref"]
                    tip = legacy_tip = usage["delegated_run_id"]
                chain = {r.run_id: r for r in runs if r.request_event["operation_id"] == original}
                first = by_op[original] = chain.pop(tip)
                if not chain or len(by_op) + len(chain) != len(runs):
                    return False
                while first.continuation_of:
                    if first.request_event.get("continuation_of") != first.continuation_of:
                        return False
                    first = chain.pop(first.continuation_of)
                if chain:
                    return False
            prior = seat.get("superseded_operation_ids", [])
            named = {*prior, op}
            if ((prior[0] if prior else op) != original or len(named) != len(prior) + 1
                    or not by_op.keys() <= named or not continuation._session(seat)):
                return False
            holder, run = continuation._holder(marker, "own"), by_op.get(op)
            target = first
            choice = continuation._last_decision(seat)
            if prior:
                # After a refusal the last actual run may be several operations back.
                target = next(by_op[name] for name in reversed(prior) if name in by_op)
                token = continuation.successor_invocation_id(rid, slot, op)
                if (op != continuation.successor_operation_id(rid, slot, prior[-1])
                        or not _matches(choice, supersedes=prior[-1], invocation_id=token, continues_run=target.run_id,
                                        origin_invocation_id=first.invocation_id, surface="multi_model_review", thread_id="")
                        or not isinstance(choice["window_end"], str) or not isinstance(choice["stop"], dict) or not choice["stop"]
                        or run and not _matches(run.request_event, invocation_id=token, continuation_of=target.run_id)):
                    return False
            elif seat.get("continuations"):
                return False
            if run and holder != op:
                return False
            if not self._ended(record, seat, first, run or target, choice, marker, snapshot_at):
                return False
            self.hold_reason = "run_fate_unknown"
            if not run and not _no_run(self.root, choice, seat, holder, matches):
                return False
            tokens = {row.invocation_id for row in runs} | {c["invocation_id"] for c in seat.get("continuations", [])}
            if _outstanding(snapshot, wave, slot, named, tokens):
                return False
            self.legacy_tip = legacy_tip  # Bind only if the Keep gate admits this copy's first save.
            return True
        except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
            return False  # a read gap, a malformed record or ambiguous seats prove nothing

    def _ended(self, record, seat, first, target, choice, marker, snapshot_at):
        """A recorded choice can still send. An offer needs a new choice and the original roster."""
        from ouroboros.deadline_utils import parse_deadline_ts
        from ouroboros.review_seat_outcome import UNREAD_OUTCOME

        state, status, op = seat["operation_state"], seat["status"], seat["operation_id"]
        pending = ledger.seat_open(seat)
        if record["state"] == ledger.STATE_PENDING:
            if not any(map(ledger.seat_open, record["rows"])):
                return False
        elif record["state"] != ledger.STATE_SETTLED or pending and not ledger.open_additional_seats(record):
            return False
        outcome = seat.get("outcome") or {}
        if outcome and not _matches(outcome, status=status, operation_id=op, slot_id=seat["seat_id"]):
            return False
        ran = target.request_event["operation_id"] == op
        ids = {ref["delegated_run_id"] for ref in (outcome.get("usage_ref"), seat.get("usage_ref"))
               if ref and "delegated_run_id" in ref}
        code = seat.get("failure_code")
        details = seat.get("failure_details") or {}
        claim = details.get("engine_claim")
        # Final collection can close the seat before its accepted start binds.
        late_bound = (ran and state == "custody_lost" and status == "error"
                      and code == "accepted_start_unbound" and claim == "accepted")
        if state == "custody_lost" and not late_bound:
            return (ran and status == "error" and code in {"review_custody_lost", "review_custody_legacy_gap"}
                    and ids <= {"", target.run_id})
        if late_bound or (pending and ran and claim in {"unknown", "accepted"}):
            ids.discard("")  # An observation before binding has no run id yet.
        if code == UNREAD_OUTCOME or seat.get("late_result_pending") or ids - {target.run_id if ran else ""}:
            return False

        def window_spent():
            if choice:  # A successor inherits the original deadline, even when its own run has a shorter cap.
                end = parse_deadline_ts(choice["window_end"])
                return end is not None and end <= snapshot_at
            opened, finite = continuation.review_window_open(self.root, first, at=snapshot_at)
            return finite and not opened

        stop = details.get("resumable", {})
        released = target.registration_outcome in continuation.RELEASED_REGISTRATIONS
        if pending or late_bound:
            # Only an unrun choice can still send after its predecessor's registration was released.
            self.hold_reason = "continuation_pending" if choice else "seat_open"
            if stop != {} or (pending and (status != "pending" or state not in ledger._OPEN_SEAT_STATES)):
                return False
            if not ran:
                return not code and window_spent()
            return target.terminal_state == "succeeded" or released or window_spent()
        if ran:
            if state not in {"settled", "late_settled"}:
                return False
            if status in ledger.ANSWERED_STATUSES:
                return stop == {} and (target.terminal_state == "succeeded" or bool(ids))
            if status not in {"error", "interrupted", "parse_failure"}:
                return False
        elif code == continuation.WINDOW_SPENT or (
                code == continuation.START_UNSENT and continuation._holder(marker, "own") == choice["supersedes"]):
            # A settled choice cannot take the predecessor's copy. _no_run still requires absence of its START.
            return True

        offer = continuation._offer(seat)
        if not offer:
            # A bare error can still be awaiting publication of a resumable stop.
            return (ran and not marker.get("held_for_continuation") and stop == {}
                    and (target.terminal_state == "succeeded" or bool(ids and (outcome or code))))
        if offer["continues_run"] != target.run_id:
            return False
        if released or window_spent():
            return True
        self.hold_reason = "seat_open"
        prints = record.get("fingerprints") or {}
        key = prints.get("retry_key"), prints.get("binding")
        return all(key) and self._attempts[0].get(record["record_id"]) == key

    def receipt(self, area: Path, marker: dict, operation: str) -> dict:
        """Distinguish an interrupted first save from a receipt that might cover a partial removal."""
        from ouroboros.review_checking import SEAT_LOCK_NAME

        home = seat_dir(self.root, TASK, operation)
        original = marker["operation_id"]
        if area.parent != seat_dir(self.root, TASK, original).resolve():
            raise ValueError("checking copy home mismatch")
        if operation != original and not _checking_area_present(home):
            return {}  # _save_unreceipted restores a missing successor home from the physical marker
        if linked(home):
            raise ValueError("linked checking copy holder")
        if operation != original and not _checking_area_present(home / "checking.json"):
            # A crash after mkdir can leave just the lock a later views pass takes.
            if all(p.name == SEAT_LOCK_NAME and not linked(p) and p.is_file() for p in home.iterdir()):
                return {}
            raise ValueError("unidentified checking copy holder")
        _private_file(home / "checking.json")
        own = marker if operation == original else continuation._checking_home(self.root, TASK, operation)[0]
        if (not _matches(own, task_id=TASK, operation_id=operation, source=marker["source"])
                or not _same_path(own.get("area"), area)
                or any(own.get(k) for k in ("remote", "thread_seat", "materializing"))
                or own.get("held_home", "") != (original if operation != original else "")
                or operation != original and any(_checking_area_present(home / name) for name in ("area", "area" + SUFFIX))):
            raise ValueError("checking copy holder mismatch")
        evidence = _capture_directory(home, own)
        if not _checking_area_present(evidence):
            return {}
        if linked(evidence) or not evidence.is_dir():
            raise ValueError("invalid checking copy evidence directory")
        if not _checking_area_present(evidence / "summary.json"):
            return {}  # _capture_locked saves in a fresh generation, leaving interrupted files alone
        _private_file(evidence / "summary.json")
        receipt = _capture_summary(home, own)
        if (receipt.get("status") not in (*_RECEIPTED, "capture_failed") or receipt.get("source") != marker["source"]
                or not _same_path(receipt.get("evidence_dir"), evidence)):
            raise ValueError("invalid checking copy receipt")
        return receipt

    def sync_receipt(self, area: Path, operation: str, receipt: dict) -> bool:
        """Under the seat and Keep locks, flush the holder's save before every removal attempt.

        A visible receipt may have survived a failed sync. A retry can also have advanced
        capture_id, so take the generation from the holder's current marker.
        """
        import logging
        from ouroboros.confined_files import native_name
        from ouroboros.utils import fsync_folder

        home = seat_dir(self.root, TASK, operation)
        try:
            owner = continuation._checking_home(self.root, TASK, operation)[0]
            evidence = _capture_directory(home, owner)
            if not owner or linked(evidence) or not _same_path(receipt["evidence_dir"], evidence):
                return False
            folders, sizes = set(), {}
            if not all(isinstance(receipt.get(key), list) for key in ("files", "named_evidence")):
                return False
            for entry in receipt["files"] + receipt["named_evidence"]:
                if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                    return False
                parts = entry["path"].split("/")
                if not all(map(native_name, parts)):
                    raise ValueError("invalid evidence file name")
                folder = evidence
                for part in ("files", *parts[:-1]):
                    folder /= part
                    if folder not in folders:
                        if linked(folder) or not folder.is_dir():
                            raise ValueError("invalid evidence folder")
                        folders.add(folder)
                _sync_file(folder / parts[-1], entry)
                sizes[entry["path"]] = entry["size"]
            # Pre-count receipts still list the changed entries. A partial save names each gap.
            if "retained_bytes" in receipt and receipt["retained_bytes"] != sum(sizes.values()):
                return False
            gaps = {gap["path"] for gap in receipt["gaps"]} if receipt["status"] == "partial" else set()
            for name, change in receipt["entries"].items():
                after = change["after"]
                if after and after["kind"] == "file" and name not in gaps and sizes.get(name) != after["size"]:
                    return False
            for folder in sorted(folders, key=lambda p: len(p.parts), reverse=True):
                fsync_folder(folder)
            _sync_file(evidence / "summary.json")
            fsync_folder(evidence)
            _sync_file(home / "checking.json")
            fsync_folder(home)
            if home.resolve() != area.parent:  # the physical marker names this successor
                _sync_file(area.parent / "checking.json")
                fsync_folder(area.parent)
            for parent in home.parents:
                fsync_folder(parent)
                if parent == self.root:
                    break
            return True
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logging.getLogger(__name__).warning("Could not sync review evidence for %s: %s", operation, exc)
            return False


def _private_file(path: Path):
    import stat

    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or linked(path):
        raise ValueError("expected a private evidence file")
    return info


def _sync_file(path: Path, entry: dict | None = None) -> None:
    """Verify retained bytes even after a crash left the receipt but lost a file's contents."""
    import os
    import stat
    from ouroboros.artifact_storage import stream_artifact_file
    from ouroboros.platform_layer import IS_WINDOWS
    from ouroboros.review_checking import _open_regular

    info = _private_file(path)
    # Windows requires a writable handle to flush. Captures preserve the source's read-only bit.
    readonly = IS_WINDOWS and not info.st_mode & stat.S_IWRITE
    if readonly:
        path.chmod(info.st_mode | stat.S_IWRITE)
    try:
        with path.open("r+b") if IS_WINDOWS else _open_regular(path) as handle:
            if entry is not None:
                stream_artifact_file(handle, expected={**entry, "immutable": True})
            os.fsync(handle.fileno())
    finally:
        if readonly:
            path.chmod(info.st_mode)
