"""Durable records for commit-gate and review_change operations.

A record (``state/review_ledger/<record_id>.json``, contract v1 stamped through
``contracts.schema_versions``) states what was reviewed, who was asked, what each seat
was asked to run and observed to run, what came back and how the gate read it
(ARCHITECTURE §6 "Review ledger record"). The hot index (``index.jsonl`` beside it) is a
bounded projection appended after the record and its retained sources exist
(ARCHITECTURE §10.1 "Continuity data-flow map").

Honesty rules enforced here: ``unknown`` is a value, never zero or a blank (an observed model nobody
reported is not a distinct model); a ``pending`` record (revision 0: opened at its wave's reservation,
before any send) has no final verdict (``NOT_PERFORMED`` until a settlement raises ``revision``); a stale
snapshot never overwrites; ``PASS`` needs a usable answer and a gate that blocked never reads as ``PASS``.
``per_question.*``: ``PASS`` | ``FAIL`` | ``not_performed`` (assigned to nobody) |
``unanswered`` (assigned, no usable answer).

One brief, two parts (PR-3 B): every seat is asked the ``change`` question; a seat that
retrieves (a pool seat, a session, a native inspection episode) is asked the ``coupling``
question in the same brief; a ``coupling_only`` seat answers only that. ``seat_parts``
is the one place the vector is derived, ``reduce_verdict`` the one aggregate (and its order)
the gate and the record share. A single-question wave (``SINGLE_QUESTION_PARTS``: a task
result, a skill payload) asks its one part of every seat; a declared per-item severity policy
(``apply_severity_policy``) decides which of its findings are critical before the verdict is read.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import pathlib
import re
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

from ouroboros.contracts.schema_versions import read_schema_version, with_schema_version
from ouroboros.review_dispatch import fit_withheld, panel_submission_facts
from ouroboros.review_execution_projection import (
    api_reply_model, api_review_dispatch_evidence, distinct_model_facts, ledger_seat_model, normalize_model_name, plan_unparseable_ledger_row,
)
from ouroboros.utils import append_jsonl, iter_jsonl_objects, json_dumps_utf8, utc_now_iso, write_text_atomic

log = logging.getLogger(__name__)

REVIEW_LEDGER_SCHEMA_VERSION = 1
LEDGER_SUBDIR = "review_ledger"
INDEX_NAME = "index.jsonl"
PREFLIGHT_HEADS_NAME = "preflight_heads.json"  # checkout key -> its newest preflight record id ("" = any)
LEDGER_LOCK_NAME = "review_ledger.lock"
INDEX_MAX_BYTES = 2_000_000  # hot-index rotation threshold; segments stay beside it
UNKNOWN = "unknown"
STATE_SETTLED, STATE_PENDING = "settled", "pending"
VERDICT_PASS, VERDICT_FAIL = "PASS", "FAIL"
VERDICT_NOT_PERFORMED, VERDICT_QUORUM_FAILED, VERDICT_NOT_DISPATCHED = "NOT_PERFORMED", "QUORUM_FAILED", "NOT_DISPATCHED"
AGGREGATE_VERDICTS = frozenset({VERDICT_PASS, VERDICT_FAIL, VERDICT_NOT_PERFORMED, VERDICT_QUORUM_FAILED, VERDICT_NOT_DISPATCHED})
QUESTION_NOT_PERFORMED, QUESTION_UNANSWERED = "not_performed", "unanswered"
PART_CHANGE, PART_COUPLING, PART_RESULT, PART_SKILL = "change", "coupling", "result", "skill"
PARTS = (PART_CHANGE, PART_COUPLING)  # a change wave's two questions
SINGLE_QUESTION_PARTS = (PART_RESULT, PART_SKILL)
ALL_PARTS = (*PARTS, *SINGLE_QUESTION_PARTS)
SURFACES = frozenset({"commit_gate", "change", "intention", "result", "skill", "system", "preflight"})
ANSWERED_STATUSES = frozenset({"responded", "partial"})  # a readable answer arrived
HEAVY_VERDICT_FIELDS = ("critical_findings", "advisory_findings", "additional_findings")
_RECORD_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SOURCE_CATEGORY = "context_checkpoints"


def _empty_checklist() -> Dict[str, Any]:
    return {"layer": "core", "body_fact": UNKNOWN, "how": UNKNOWN, "checklist_hash": "",
            "rules_source": {"path": "", "sha": ""}}


@dataclass
class ReviewLedgerRecord:
    """Contract v1 of one review wave; ``to_dict`` stamps ``_schema_version``."""

    record_id: str
    revision: int = 1
    state: str = STATE_SETTLED
    ts: str = ""
    task_id: str = ""
    root_task_id: str = ""
    review_wave_id: str = ""
    surface: str = "commit_gate"
    subject: Dict[str, Any] = field(default_factory=dict)
    brief: Dict[str, Any] = field(default_factory=lambda: {
        "goal": "", "scope": "", "parts": [], "author_questions": [], "checklist": _empty_checklist()})
    enforcement: str = ""
    mode: str = ""
    enforcement_blocks: bool = False
    panel: Dict[str, Any] = field(default_factory=dict)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    verdict: Dict[str, Any] = field(default_factory=dict)
    author_decision: Optional[Dict[str, Any]] = None
    tests: Dict[str, Any] = field(default_factory=lambda: {"policy": "NOT_RUN", "result": UNKNOWN})
    preflight: Dict[str, Any] = field(default_factory=lambda: {"status": "not_performed", "record_id": ""})
    # The exhibit frozen for this attempt; dispatch and observed exposure are separate facts.
    preflight_execution: Dict[str, Any] = field(default_factory=lambda: {"status": "unobserved"})
    dispatch_refusal: Optional[Dict[str, Any]] = None
    cost: Dict[str, Any] = field(default_factory=lambda: {"usd": 0.0, "unknown": True})
    fingerprints: Dict[str, Any] = field(default_factory=lambda: {"review_contract": "", "binding": ""})

    def to_dict(self) -> Dict[str, Any]:
        return with_schema_version(asdict(self), REVIEW_LEDGER_SCHEMA_VERSION)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ReviewLedgerRecord":
        version = read_schema_version(payload, default=REVIEW_LEDGER_SCHEMA_VERSION)
        if version != REVIEW_LEDGER_SCHEMA_VERSION:
            raise ValueError(f"review ledger record schema {version} is not {REVIEW_LEDGER_SCHEMA_VERSION}")
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{key: value for key, value in payload.items() if key in known})


def validate_record_id(record_id: Any) -> str:
    text = str(record_id or "").strip()
    if not _RECORD_ID_RE.fullmatch(text):
        raise ValueError("review ledger record_id must match [A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
    return text


def _stamp() -> str:
    return utc_now_iso().replace("-", "").replace(":", "").split(".")[0].replace("+0000", "")


def new_record_id() -> str:
    return f"rl-{_stamp()}-{uuid.uuid4().hex[:12]}"


def ledger_root(ctx: Any) -> pathlib.Path:
    """The canonical data root owns the ledger: a child execution drive is disposable,
    its review record is not (ARCHITECTURE §10 "Canonical versus execution roots")."""
    try:
        from ouroboros.tool_access_paths import canonical_data_root

        return canonical_data_root(ctx)
    except Exception:
        return pathlib.Path(getattr(ctx, "drive_root")).resolve(strict=False)


def ledger_dir(drive_root: Any, *, create: bool = False) -> pathlib.Path:
    path = pathlib.Path(drive_root) / "state" / LEDGER_SUBDIR
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def record_path(drive_root: Any, record_id: str) -> pathlib.Path:
    return ledger_dir(drive_root) / f"{validate_record_id(record_id)}.json"


def index_path(drive_root: Any) -> pathlib.Path:
    return ledger_dir(drive_root) / INDEX_NAME


@contextlib.contextmanager
def _ledger_lock(drive_root: Any) -> Iterator[None]:
    """Exclusive lock around compare-revision-then-write; failure permits no mutation and names its ``reason``."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    lock_path, held, fd = pathlib.Path(drive_root) / "locks" / LEDGER_LOCK_NAME, {}, None
    with contextlib.suppress(Exception):
        fd = acquire_exclusive_file_lock(lock_path, timeout_sec=4.0, stale_sec=90.0, owner_aware_stale=True, outcome=held)
    if fd is None:
        error = OSError(f"review ledger lock unavailable at {lock_path}")
        error.reason = held.get("reason", "unknown")  # ``maintenance_jobs.contention`` needs a reported lock conflict
        raise error
    try:
        yield
    finally:
        release_exclusive_file_lock(lock_path, fd)


def _task_for_sources(task_id: Any) -> str:
    from ouroboros.task_results import validate_task_id

    try:
        return validate_task_id(task_id)
    except ValueError:
        return "review-ledger"


def retain_text_source(drive_root: Any, task_id: str, *, record_id: str, seat_id: str, role: str, part: str = "",
                       text: Any, on_error: Callable[[Exception], Any] = lambda exc: None, loose: bool = False) -> Dict[str, Any]:
    """Retain one brief or one raw answer as exact bytes BEFORE any index row names
    it. A failure is recorded as an ``unavailable`` ref, never dropped, unless ``on_error`` raises its own refusal."""
    body = str(text if text is not None else "")
    ref: Dict[str, Any] = {"role": role, "part": part, "seat_id": seat_id, "chars": len(body),
                           "status": "retained" if body else "empty", "ref": None}
    if not body:
        return ref
    try:
        from ouroboros.artifacts import store_actor_source_bytes
        owner = _task_for_sources(task_id)
        ref["ref"] = store_actor_source_bytes(
            drive_root, owner, category=_SOURCE_CATEGORY, data=body.encode("utf-8"), extension="txt", loose=loose, fsync=loose,
            source_id=f"review-ledger-{record_id}-{seat_id}-{role}" + (f"-{part}" if part else ""))
        ref["task_id"] = owner
    except Exception as exc:
        on_error(exc)
        ref.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
    return ref


def read_source(drive_root: Any, task_id: str, ref: Dict[str, Any]) -> bytes:
    """Exact bytes of a retained ref (size and sha verified; retained child roots consulted)."""
    from ouroboros.artifacts import read_actor_source_bytes

    entry = ref if isinstance(ref, dict) and "role" in ref else {"ref": ref}
    return read_actor_source_bytes(drive_root, str(entry.get("task_id") or task_id), entry.get("ref"))


class ReviewSourceChanged(ValueError):
    """The exact selected source is no longer named by its owning record."""


def read_selected_source(drive_root: Any, task_id: str, record_id: str, seat_id: str, *,
                         role: str, part: str, sha256: str) -> bytes:
    """Resolve an exact owned seat source, including an earlier selection after settlement, or a wave
    failure note, which the record keeps as the panel's source (``verdict.wave_failures``), no seat's."""
    record = load_record(drive_root, record_id)
    if not record or record.get("task_id") != task_id:
        raise LookupError("Review does not belong to this task.")
    seats = [row for row in record.get("rows") or [] if isinstance(row, dict) and row.get("seat_id") == seat_id]
    notes = [note["source_ref"] for note in (record.get("verdict") or {}).get("wave_failures") or []
             if isinstance(note, dict) and isinstance(note.get("source_ref"), dict) and note["source_ref"].get("seat_id") == seat_id]
    if len(seats) > 1 or not (seats or notes):
        raise LookupError("Saved reviewer seat is unavailable.")
    sources = [*notes, *(ref for seat in seats for ref in (*seat.get("source_refs", []), *seat.get("historical_source_refs", [])))]
    selected = next((s for s in sources if isinstance(s, dict) and s.get("role") == role
                     and str(s.get("part") or "") == part and s.get("status") == "retained"
                     and isinstance(s.get("ref"), dict) and s["ref"].get("sha256") == sha256), None)
    if selected is None:
        raise ReviewSourceChanged("The selected saved review source changed or is unavailable.")
    return read_source(drive_root, task_id, selected)


def source_ref_resolvable(drive_root: Any, task_id: str, ref: Dict[str, Any]) -> bool:
    """Cheap existence+size check of one retained ref (the full read verifies sha)."""
    if not isinstance(ref, dict):
        return False
    if ref.get("status") in ("empty", "observability"):
        return True  # nothing to hold, or held by the observability store, not this ledger
    inner = ref.get("ref")
    if ref.get("status") != "retained" or not isinstance(inner, dict):
        return False
    try:
        from ouroboros.evidence_packs import handle_info  # loose or a pack member of this task

        info = handle_info(drive_root, str(ref.get("task_id") or task_id), str(inner.get("path") or ""))
        return info is not None and int(info["size"]) == int(inner.get("size", -1))
    except Exception:
        return False


def record_sources_resolvable(drive_root: Any, payload: Dict[str, Any]) -> bool:
    """True when the record file and every retained source ref of every row resolve."""
    try:
        if not record_path(drive_root, str(payload.get("record_id") or "")).is_file():
            return False
    except ValueError:
        return False
    task_id = str(payload.get("task_id") or "")
    refs = [ref for row in payload.get("rows") or [] for key in ("source_refs", "historical_source_refs")
            for ref in (row or {}).get(key) or []]
    refs.extend([((payload.get("brief") or {}).get("dispute_input") or {}).get("rebuttal"),
                 (payload.get("author_decision") or {}).get("source_ref")])
    refs.extend(note.get("source_ref") for note in (payload.get("verdict") or {}).get("wave_failures") or []
                if isinstance(note, dict))
    return all(source_ref_resolvable(drive_root, task_id, ref) for ref in refs if isinstance(ref, dict) and "role" in ref)


def _read_json(path: pathlib.Path, *, soft: bool = False) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload
        raise ValueError("expected a JSON object")
    except (OSError, ValueError) as exc:
        if not soft and not isinstance(exc, FileNotFoundError):
            raise ValueError(f"review ledger record {path.stem} could not be read") from exc
        return None


def record_revision(record: Dict[str, Any]) -> int:  # zero-aware: a reservation is 0, an unnumbered record 1
    return int(1 if record.get("revision") is None else record["revision"])


def _payload(record: Any) -> Dict[str, Any]:
    payload = with_schema_version(record.to_dict() if isinstance(record, ReviewLedgerRecord) else dict(record),
                                  REVIEW_LEDGER_SCHEMA_VERSION)
    payload.update(record_id=validate_record_id(payload.get("record_id")), revision=record_revision(payload))
    if payload.get("state") not in {STATE_SETTLED, STATE_PENDING}:
        raise ValueError(f"review ledger state must be settled|pending, got {payload.get('state')!r}")
    if payload.get("surface") not in SURFACES:
        raise ValueError(f"review ledger surface {payload.get('surface')!r} is not a known surface")
    aggregate = (payload.get("verdict") or {}).get("aggregate")
    if aggregate not in AGGREGATE_VERDICTS:
        raise ValueError(f"review ledger aggregate {aggregate!r} is outside the verdict vocabulary")
    payload.setdefault("ts", utc_now_iso())
    return payload


def _places_head(drive_root: Any, record: Dict[str, Any], previous: Optional[Dict[str, Any]]) -> tuple:
    """The look this write of ``record`` places at its checkout head (``None``: none) and the proof a recovered one
    needs: ``record`` on the write that made it an answered preflight look, or on any later write (a same-revision
    retry included) of one with a recorded input time, which replays a head write a stop cut off, ordered by capture.
    An undated look's later write only bounds when its input was read, so it can only recover the look as its
    answering write left it (``previous``), proven by ``review_state.unindexed_answer`` (``place_preflight_look``)."""
    from ouroboros.review_state import completed_preflight_look as answered, look_time, unindexed_answer

    if record.get("surface") != "preflight" or not answered(record):
        return None, None
    if not (previous and answered(previous)) or look_time(record):
        return record, None
    return previous, lambda: unindexed_answer(drive_root, previous)


def _write_and_index(drive_root: Any, path: pathlib.Path, payload: Dict[str, Any], previous: Optional[Dict[str, Any]],
                     prior: Optional[dict] = None) -> None:
    if payload["surface"] == "skill":
        from ouroboros.review_price import skill_record_cost
        payload["cost"] = skill_record_cost(drive_root, payload, prior=prior)
    write_text_atomic(path, json_dumps_utf8(payload, ensure_ascii=False, indent=2) + "\n")
    _keep_preflight_head(drive_root, *_places_head(drive_root, payload, previous))  # first: a rotation never archives the seed
    _rotate_index_if_needed(drive_root)
    append_jsonl(index_path(drive_root), index_row(drive_root, payload), ensure_record_boundary=True)


def write_record(drive_root: Any, record: Any) -> Dict[str, Any]:
    """Write the record atomically, then index it. An existing equal or newer revision wins and is returned unchanged
    (``review_projection._keep_newer_producer_facts`` precedent); unreadable bytes stay and raise ``ValueError``."""
    payload = _payload(record)
    path = record_path(drive_root, payload["record_id"])
    with _ledger_lock(drive_root):
        existing = _read_json(path)
        if existing is not None and int(existing.get("revision") or 0) >= payload["revision"]:
            log.info("review ledger %s revision %s not overwritten by revision %s",
                     payload["record_id"], existing.get("revision"), payload["revision"])
            if (look := _places_head(drive_root, existing, existing))[0] is not None:
                _keep_preflight_head(drive_root, *look)
            return existing
        _write_and_index(drive_root, path, payload, existing)
    return payload


class RecordUnchanged(Exception):
    """Raised by a ``revise_record`` mutation that finds nothing to change: no write, no new revision."""


def revise_record(drive_root: Any, record_id: str, mutate: Callable[[Dict[str, Any]], Any]) -> Optional[Dict[str, Any]]:
    """Locked read-modify-write that raises ``revision`` by one; ``None`` when absent, unreadable bytes stay and raise
    ``ValueError``. A mutation raising ``RecordUnchanged`` (a rejoin, a settled record) returns the record as it is."""
    path = record_path(drive_root, record_id)
    with _ledger_lock(drive_root):
        current = _read_json(path)
        if current is None:
            return None
        prior = json.loads(json.dumps(current)) if current.get("surface") == "skill" else None  # a JSON read: exact deep copy
        try:
            updated = mutate(dict(current))
        except RecordUnchanged:
            if (look := _places_head(drive_root, current, current))[0] is not None:
                _keep_preflight_head(drive_root, *look)
            return current
        payload = {**_payload(updated if isinstance(updated, dict) else current), "revision": record_revision(current) + 1, "ts": utc_now_iso()}
        _write_and_index(drive_root, path, payload, current, prior=prior)
    return payload


def load_record(drive_root: Any, record_id: str) -> Optional[Dict[str, Any]]:
    """Read the full record by id for the PR/merge reader. An inadmissible id or
    a missing file returns ``None``; unreadable bytes raise ``ValueError``."""
    try:
        path = record_path(drive_root, record_id)
    except ValueError:
        return None
    return _read_json(path)


def note_author_decision(drive_root: Any, record_id: str, decision: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Attach the author's informed decision to the record it continued from.

    Host facts on that decision are kept. Landing is not: a failed Git command
    has not landed, so only ``note_commit_landing`` writes it, after success.
    """
    from ouroboros.review_doctrine import decision_for_ledger
    from ouroboros.review_history import retain_author_decision

    try:
        return revise_record(drive_root, record_id, lambda payload: {
            **payload, "author_decision": retain_author_decision(drive_root, payload, decision_for_ledger(decision, record_id))})
    except (OSError, ValueError):
        log.warning("review ledger author decision not recorded on %s", record_id, exc_info=True)
        return None


def note_commit_landing(drive_root: Any, record_id: str, landing: Optional[Dict[str, Any]],
                        commit: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Record what this record's successful Git command landed (``review_doctrine.landed_record``):
    the commit against the reviewed tree, and the author's landing on a decision it holds. A repeat is a no-op."""
    from ouroboros.review_doctrine import landed_record
    from ouroboros.review_history import retain_author_decision

    try:
        current = load_record(drive_root, record_id)
        if current is None or landed_record(current, landing, commit, recorded_at="") is None:
            return current
        return revise_record(drive_root, record_id, lambda payload: landed_record(
            payload, landing, commit, recorded_at=utc_now_iso(),
            retain=lambda body, decision: retain_author_decision(drive_root, body, decision)) or payload)
    except (OSError, ValueError):
        log.warning("review ledger commit landing not recorded on %s", record_id, exc_info=True)
        return None


def attach_tests_evidence(drive_root: Any, record_id: str, *, tests: Dict[str, Any],
                          tree_sha: str) -> Optional[Dict[str, Any]]:
    """Attach a test run's facts (the commit gate's ``tests`` vocabulary) to the record
    of the SAME candidate: written only when ``tree_sha`` is the record's subject tree,
    so a proof of one tree never lands on the record of another. Returns the revised
    record, or ``None`` when the record is absent or names a different tree."""
    record = load_record(drive_root, record_id)
    if record is None:
        return None
    recorded = str((record.get("subject") or {}).get("tree_sha") or "")
    if not tree_sha or recorded != str(tree_sha):
        log.warning("tests evidence for tree %s not attached to record %s of tree %s",
                    str(tree_sha)[:12], record_id, recorded[:12])
        return None
    return revise_record(drive_root, record_id, lambda payload: {**payload, "tests": {**dict(tests), "tree_sha": str(tree_sha)}})


def index_row(drive_root: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Bounded projection of one record, its custody ``retry_key`` beside its purchase id (an older row's
    ``review_wave_id`` was that key). Heavy fields are stripped only when the record and every retained source it
    names resolve on disk (``review_state_custody._strip_attempt_heavy_payload`` precedent); a row whose source is
    not resolvable keeps them, so nothing is lost silently."""
    verdict, panel, subject = (dict(payload.get(k) or {}) for k in ("verdict", "panel", "subject"))
    resolvable = record_sources_resolvable(drive_root, payload)
    row: Dict[str, Any] = {
        "record_id": payload["record_id"], "revision": payload["revision"], "state": payload.get("state"),
        "ts": payload.get("ts"), "task_id": payload.get("task_id"), "root_task_id": payload.get("root_task_id"),
        "review_wave_id": payload.get("review_wave_id"), "surface": payload.get("surface"),
        # A skill record is found by its skill name (``subject.skill``) in the hot index, never by its path.
        "subject": {**{k: subject.get(k) for k in ("root_kind", "kind", "base", "head", "tree_sha", "diff_sha")},
                    **({"skill": subject["skill"]} if subject.get("skill") else {})},
        **({"capture_started_at": subject["capture_started_at"]} if payload.get("surface") == "preflight" and subject.get("capture_started_at") else {}),
        "enforcement": payload.get("enforcement"),
        "verdict": {k: verdict.get(k) for k in ("aggregate", "per_question", "quorum", "degraded_reasons")},
        "panel": {k: panel.get(k) for k in ("seats", "additional_seats", "distinct_models", "distinct_engines", "single_model_panel")},
        "cost": payload.get("cost"), "dispatch_refusal": payload.get("dispatch_refusal"),
        **{key: str((payload.get("fingerprints") or {}).get(key) or "") for key in ("reuse_key", "retry_key")},
        "source_ref": {"kind": "review_ledger_record", "path": f"state/{LEDGER_SUBDIR}/{payload['record_id']}.json"},
        "heavy_stripped": resolvable,
    }
    if not resolvable:
        row["verdict"].update({k: verdict.get(k) for k in (*HEAVY_VERDICT_FIELDS, "wave_failures")})
        row["rows"] = payload.get("rows")
    return row


def _index_segments(drive_root: Any, gap_reasons: set[str] | None = None) -> List[pathlib.Path]:
    """Archived index segments, oldest first (``index.<stamp>.jsonl``)."""
    try:
        with os.scandir(ledger_dir(drive_root)) as entries:
            return sorted(pathlib.Path(e.path) for e in entries if e.is_file() and e.name != INDEX_NAME
                          and e.name.startswith("index.") and e.name.endswith(".jsonl"))
    except OSError as exc:  # a missing folder holds no archive; any other failure is a stated gap, never "complete"
        return [] if (gap_reasons is None or isinstance(exc, FileNotFoundError)) else gap_reasons.add("unlistable_archive") or []


def _rotate_index_if_needed(drive_root: Any) -> None:
    """Rotate a large hot index. Rows whose record no longer resolves are carried into
    the fresh hot index instead of being archived: an index may rotate only after
    its source is retained."""
    hot = index_path(drive_root)
    try:
        if hot.stat().st_size < INDEX_MAX_BYTES:
            return
    except OSError:
        return
    keep, archive = [], []  # rows that stay hot, rows archived
    for row in iter_jsonl_objects(hot):  # objects only (``dict_only``)
        record = load_record(drive_root, str(row.get("record_id") or "")) if row.get("heavy_stripped") else row
        (archive if record is not None and record_sources_resolvable(drive_root, record) else keep).append(row)
    target, suffix = ledger_dir(drive_root) / f"index.{_stamp()}.jsonl", 0
    while target.exists():
        suffix += 1
        target = ledger_dir(drive_root) / f"index.{_stamp()}_{suffix}.jsonl"
    for path, rows in ((target, archive), (hot, keep)):
        write_text_atomic(path, "".join(json_dumps_utf8(row, ensure_ascii=False) + "\n" for row in rows))


def archived_segments_exist(drive_root: Any) -> bool:
    """Whether rotated index segments exist beside the hot index (a directory listing, no row read)."""
    return bool(_index_segments(drive_root))


def index_stamp(drive_root: Any, gap_reasons: set[str] | None = None) -> tuple:
    """The identity of the index's current bytes: ``(name, mtime_ns, size)`` of the hot index and of every
    archived segment (a directory listing and stats, no row read); a written row or a rotation changes it, so a
    reader may memoize one parse of the index under it, never under a failed listing (``gap_reasons`` names it)."""
    stamps = []
    for path in [index_path(drive_root), *_index_segments(drive_root, gap_reasons)]:
        try:
            stat = path.stat()
            stamps.append((path.name, stat.st_mtime_ns, stat.st_size))
        except OSError:
            stamps.append((path.name, 0, 0))
    return tuple(stamps)


def newest_rotation_ts(drive_root: Any, gap_reasons: set[str] | None = None) -> str:
    """When the hot index last rotated, read off the newest archived segment's name (``index.<stamp>.jsonl``; one
    directory listing, no row read; an unlistable folder joins ``gap_reasons``) as an ISO timestamp, "" when none:
    rows written before it may live in an archived segment, rows written after it are all in the hot index."""
    stamps = [m.group(1) for path in _index_segments(drive_root, gap_reasons)
              if (m := re.fullmatch(r"index\.(\d{8}T\d{6})(?:_\d+)?\.jsonl", path.name))]
    s = max(stamps, default="")
    return f"{s[0:4]}-{s[4:6]}-{s[6:8]}T{s[9:11]}:{s[11:13]}:{s[13:15]}+00:00" if s else ""


def _index_rows(drive_root: Any, *, task_id: str = "", surface: str = "", limit: Optional[int] = None,
                hot_only: bool = False, exact_task: bool = False, gap_reasons: set[str] | None = None, segments: Any = None) -> List[Dict[str, Any]]:
    def paths():  # the archive is listed once the hot index was read: a rotation in between repeats a row, never hides one
        yield index_path(drive_root)
        yield from () if hot_only else reversed(_index_segments(drive_root, gap_reasons)) if segments is None else segments
    seen, out = {}, []
    for path in paths():
        rows: List[Dict[str, Any]] = []
        try:  # with ``gap_reasons`` an unreadable segment is its reason beside the rows read (in it too), else the caller's
            rows.extend(iter_jsonl_objects(path, gap_reasons=gap_reasons))
        except OSError:
            if gap_reasons is None:
                raise
            gap_reasons.add("unreadable_segment")
        for row in reversed(rows):
            record_id, revision = str(row.get("record_id") or ""), row.get("revision") or 0
            if ((task_id and task_id not in (row.get("task_id"), row.get("root_task_id"))) or (exact_task and row.get(
                    "task_id") != task_id) or (surface and str(row.get("surface") or "") != surface)):
                continue
            if not record_id or isinstance(revision, bool) or not isinstance(revision, int):  # names no record exactly
                (gap_reasons if gap_reasons is not None else set()).add("invalid_index_row")
            elif (prior := seen.get(record_id)) is None:
                seen[record_id] = len(out)
                out.append(row)
            elif revision > (out[prior].get("revision") or 0):
                out[prior] = row  # a revision row appended out of order still wins by number
            if limit is not None and len(out) >= limit:
                return out
    return out


def recent_records(drive_root: Any, task_id: str = "", limit: int = 20, *, hot_only: bool = False, surface: str = "",
                   gap_reasons: set[str] | None = None) -> List[Dict[str, Any]]:
    """Newest-first index rows (junction for context assembly): the hot index, then archived segments newest-first,
    one row per record at its highest revision. ``task_id`` matches the record's task OR root task (one task's own, whole:
    ``review_history.task_rows``); empty matches all; ``surface`` keeps one surface's records. ``hot_only`` reads the
    bounded hot index alone (``INDEX_MAX_BYTES``). ``gap_reasons`` collects parse gaps from the segments actually read."""
    return _index_rows(drive_root, task_id=task_id, surface=surface, limit=max(1, int(limit)),
                       hot_only=hot_only, gap_reasons=gap_reasons)


def surface_records(drive_root: Any, surface: str) -> List[Dict[str, Any]]:
    """Every index row of one surface, newest first, one per record at its highest revision: the whole index in ONE
    read, which a reader of many lookups memoizes under ``index_stamp``."""
    return _index_rows(drive_root, surface=str(surface or ""))


def _preflight_heads(drive_root: Any) -> Dict[str, Any]:
    """Read saved heads or the bounded legacy window. Incomplete history cannot establish absence."""
    path, saved = ledger_dir(drive_root) / PREFLIGHT_HEADS_NAME, None
    if path.exists():
        data = _read_json(path, soft=True)
        if (data is None or not isinstance(data.get("heads"), dict)
                or not isinstance(data.get("complete"), bool) or not isinstance(data.get("unordered", {}), dict)
                or any(type(at) not in (int, float) for at in data.get("unordered", {}).values())
                or any(not isinstance(v, str) or not v for v in data["heads"].values())):
            raise ValueError(f"review ledger preflight heads {path} are unreadable")
        if data.get("order") == "capture_started_at":
            return data
        saved = {**data, "written": path.stat().st_mtime}
    from ouroboros.review_state import select_preflight_heads

    gaps: set[str] = set()
    rows = recent_records(drive_root, limit=50, hot_only=True, surface="preflight", gap_reasons=gaps)
    archives = _index_segments(drive_root, gaps)
    whole = not gaps and len(rows) < 50 and not archives  # a partial history cannot say which of its looks is newest
    return {"order": "capture_started_at",
            **select_preflight_heads(rows if whole else None, lambda rid: load_record(drive_root, rid), saved)}


def _keep_preflight_head(drive_root: Any, look: Optional[Dict[str, Any]], proof: Optional[Callable[[], Optional[bool]]] = None) -> None:
    """Under the ledger lock only the answered ``look`` that ``_places_head`` names moves its head; the file changes
    only when the heads do. Pruning leaves incomplete coverage. Any write first converts an earlier writer's heads,
    while the index still holds the looks that order them."""
    path = ledger_dir(drive_root) / PREFLIGHT_HEADS_NAME
    root = str(((look or {}).get("subject") or {}).get("root") or "")
    if not root and path.exists() and ((saved := _read_json(path, soft=True)) is None or "order" in saved):
        return
    from ouroboros.review_state import place_preflight_look, preflight_head_keys

    try:
        data = _preflight_heads(drive_root)
    except (OSError, ValueError):
        log.warning("preflight heads not updated; source record and index retained", exc_info=True)
        return
    if not place_preflight_look(data, preflight_head_keys(root) if root else (), look or {},
                                lambda rid: load_record(drive_root, rid), recovered=proof):
        return _keep_preflight_head(drive_root, None)  # a recovery with ``proof`` took nothing: as any other write
    heads, unordered = data["heads"], data.get("unordered", {})  # an unknown may hold no pointer
    kept, bounds = ({k: v for k, v in held.items() if not k or pathlib.Path(k).exists()} for held in (heads, unordered))
    data.update(heads=kept, unordered=bounds,
                complete=data["complete"] and len(kept) == len(heads) and len(bounds) == len(unordered))
    if _read_json(path, soft=True) != data:  # a replayed placement that changes nothing writes nothing
        write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def latest_preflight_record(drive_root: Any, *, repo_key: str = "") -> Optional[Dict[str, Any]]:
    """Read the checkout's current look (empty key: any). An incomplete imported
    window or unreadable source raises ValueError rather than declaring no look."""
    data = _preflight_heads(drive_root)
    record_id = data["heads"].get(repo_key, "")
    if not record_id and not data["complete"]:
        raise ValueError("preflight history incomplete for this checkout; the look may be outside the retained window")
    if repo_key in data.get("unordered", {}):
        raise ValueError("which preflight look of this checkout read the newest input is not established")
    record = load_record(drive_root, record_id) if record_id else None
    if record_id and record is None:
        raise ValueError(f"review ledger preflight head {record_id} names no record")
    return record


def seat_engine_handle(seat: Dict[str, Any]) -> str:
    """``configured_subagents.engine_handle`` over the facts a direct row states."""
    from ouroboros.configured_subagents import engine_handle
    from ouroboros.route_spec import ROUTE_KIND_AGENT_SESSION, ROUTE_KIND_API_MODEL

    requested = dict(seat.get("requested") or {})
    session = "session" in str(requested.get("route") or "")
    return engine_handle({
        "kind": ROUTE_KIND_AGENT_SESSION if session else ROUTE_KIND_API_MODEL,
        "target_id": str(requested.get("session_target") or requested.get("model") or ""),
        "credential_profile_id": str(requested.get("profile") or ""),
        "effort": str(requested.get("effort") or ""),
        "processing_preference": str(requested.get("processing_preference") or ""),
    })


COVERAGE_FULL, COVERAGE_PARTIAL, COVERAGE_MISSING, COVERAGE_NOT_ASKED = "full", "partial", "missing", "not_asked"
ANSWER_NOT_ASKED, ANSWER_UNANSWERED, ANSWER_RESPONDED = "not_asked", "unanswered", "responded"
COUPLING_QUORUM = 1  # one usable coupling answer performs the coupling question


def panel_facts(rows: List[Dict[str, Any]], *, composition: str = "full_pool", reason: str = "",
                chosen_by: str = "owner") -> Dict[str, Any]:
    """The panel block (§1.6): ``composition`` is ``full_pool`` (every configured seat
    sat) or ``composed`` (the author narrowed the pool and owes a reason);
    ``reason_missing`` is a fact only about a composed panel without one. Older
    records spelled the owner's whole pool ``configured``; readers treat it as
    ``full_pool``. ``seats`` counts the ASSIGNED seats — the quorum's denominator
    (``build_wave_record`` reduces over them); a critic the author added beside the
    pool is ``additional_seats``. Model and engine counts include every seat."""
    handles = set()
    for seat in rows:
        try:
            handles.add(seat_engine_handle(seat))
        except Exception:
            handles.add(UNKNOWN)
    facts = distinct_model_facts(ledger_seat_model(item) for item in rows)
    composition = "full_pool" if str(composition or "") in ("", "configured") else str(composition)
    reason = str(reason or "")
    assigned = [str(seat.get("seat_id") or "") for seat in rows if not seat.get("additional")]
    additional = [str(seat.get("seat_id") or "") for seat in rows if seat.get("additional")]
    return {"seats": len(assigned), "additional_seats": len(additional), "distinct_models": facts["distinct_models"],
            "observed_unknown_seats": facts["observed_unknown_seats"], "distinct_engines": len(handles),
            "single_model_panel": facts["single_model_panel"], "composition": composition, "reason": reason,
            "reason_missing": composition == "composed" and not reason.strip(), "chosen_by": str(chosen_by or "owner"),
            "assigned": assigned, "additional": additional}


def seat_parts(slot: Any, *, coupling_only: bool = False) -> tuple:
    """The parts one seat is asked, from the one fact that decides it: a seat that
    RETRIEVES (``ReviewSlot.retrieves`` / a plan row's ``retrieves``) reads the
    repository itself and is asked both questions; a packet seat reads only the
    assembled change and is asked ``change``; a ``coupling_only`` seat answers
    ``coupling`` alone (the contract's §4.11)."""
    if coupling_only:
        return (PART_COUPLING,)
    retrieves = slot.get("retrieves") if isinstance(slot, dict) else getattr(slot, "retrieves", None)
    if retrieves is None and not isinstance(slot, dict):
        # A slot-like object without the derived property: the one delivery-class
        # predicate over the row's route and its own explicit native-delivery fact
        # (a catalog id is NOT a delivery signal, F8).
        from ouroboros.review_execution import delivery_retrieves

        retrieves = delivery_retrieves(getattr(slot, "route", None), getattr(slot, "native_retrieval", None))
    return PARTS if retrieves else (PART_CHANGE,)


def answer_keys(parts: Iterable[str]) -> tuple:
    """The answer block a seat carries: a single-question seat (result, skill) its one question alone, every other
    seat both change-wave questions (one it was not asked stays ``not_asked``)."""
    asked = tuple(parts)
    return next(((part,) for part in SINGLE_QUESTION_PARTS if part in asked), PARTS)


def single_question_part(rows: Iterable[Dict[str, Any]]) -> str:
    """The one question a single-question wave asks (``result`` / ``skill``), "" for a change wave."""
    asked = {part for seat in rows for part in seat.get("parts") or []}
    return next((part for part in SINGLE_QUESTION_PARTS if part in asked), "")


def _answered(seat: Dict[str, Any]) -> bool:
    return str(seat.get("status") or "") in ANSWERED_STATUSES


def counted_pending(rows: List[Dict[str, Any]], *, pending: bool = False, lost_is_terminal: bool = False) -> bool:
    """Physical adviser custody survives, but never keeps the counted wave open. ``lost_is_terminal`` (a
    ``review_change`` wave, which no gate holds): a seat whose custody is lost is a failed seat of a settled
    record (outcome unknown, never re-sent), never open."""
    opened = [row for row in rows if not (lost_is_terminal and row.get("operation_state") == "custody_lost") and (
              row.get("late_result_pending") or row.get("status") == "pending"
              or row.get("operation_state") in {"in_flight", "custody_lost", "pending_dispatch"})]
    return any(not (row.get("additional") or (row.get("review_plan") or {}).get("additional"))
               for row in opened) if opened else pending


def panel_not_reached(rows: List[Dict[str, Any]], *, lost_is_terminal: bool = False) -> List[Dict[str, str]]:
    """Terminal absences with an observed cause; seats still awaiting are not failures (``lost_is_terminal``, as in
    ``counted_pending``: a ``review_change`` wave's lost seat is such an absence, never awaiting)."""
    def awaiting(row: Dict[str, Any]) -> bool:
        if lost_is_terminal and row.get("operation_state") == "custody_lost":
            return False
        return bool(row.get("late_result_pending")) or row.get("operation_state") in {"in_flight", "custody_lost", "pending_dispatch"}

    return [{"seat_id": str(row.get("seat_id") or row.get("slot_id") or ""),
             "cause": str(row.get("failure_code") or row.get("error") or row.get("reported_cause") or (row.get("intention") or {}).get("error")
                          or row.get("operation_state") or row.get("status") or "unknown")}
            for row in rows if row.get("status") not in {*ANSWERED_STATUSES, "answered", "unparseable", "pending", "in_flight", "pending_dispatch"}
            and not plan_unparseable_ledger_row(row) and not awaiting(row)]


def _part_verdict(seat: Dict[str, Any], part: str) -> Optional[str]:
    """The seat's usable verdict on ``part``, "" without one; None when its row keeps no answer block for it."""
    answers = seat.get("answers")
    answer = answers.get(part) if isinstance(answers, dict) else None
    if not isinstance(answer, dict):  # a pre-``answers`` or malformed row
        return None
    if answer.get("status") != ANSWER_RESPONDED:
        return ""
    return str(answer.get("verdict") or "").upper()


def _uncounted_criticals(seat: Dict[str, Any]) -> List[tuple]:
    """``(part, row)`` of each critical FAIL the seat states in a part that gives no verdict (``discarded``)."""
    return [(part, row) for part, answer in (seat.get("answers") or {}).items()
            if isinstance(answer, dict) and answer.get("status") != ANSWER_RESPONDED for row in answer.get("discarded") or ()
            if (row.get("verdict"), row.get("severity")) == (VERDICT_FAIL, "critical")]


def row_verdict(seat: Dict[str, Any]) -> str:
    """FAIL when any assigned part FAILed, PASS when every assigned part PASSed, else the seat's own status word
    (``unanswered`` for a seat that spoke without a usable answer to one of its parts)."""
    if "not_dispatched" in (str(seat.get("status") or ""), str(seat.get("operation_state") or "")):
        return VERDICT_NOT_DISPATCHED
    if not _answered(seat):
        return str(seat.get("status") or "") if str(seat.get("status") or "") == "pending" else QUESTION_UNANSWERED
    verdicts = [_part_verdict(seat, part) for part in (seat.get("parts") or [])]
    if VERDICT_FAIL in verdicts:
        return VERDICT_FAIL
    if verdicts and all(v == VERDICT_PASS for v in verdicts):
        return VERDICT_PASS
    return QUESTION_UNANSWERED


def advisers_only(record: Dict[str, Any]) -> bool:
    panel = record.get("panel") or {}
    return panel.get("seats") == 0 and bool(panel.get("additional_seats"))

def reusable_outcome(record: Dict[str, Any]) -> bool:
    rows, verdict = record.get("rows") or [], record.get("verdict") or {}
    return verdict.get("aggregate") in (VERDICT_PASS, VERDICT_FAIL) or (verdict.get("reason") == "no_counted_reviewers" and bool(rows) and all(row.get("additional") and row_verdict(row) in (VERDICT_PASS, VERDICT_FAIL) for row in rows))

def question_verdict(rows: List[Dict[str, Any]], part: str, *, required: int) -> str:
    """One part across the panel: ``not_performed`` when no seat was asked, FAIL
    when any usable answer FAILed, PASS when at least ``required`` usable answers
    PASSed, else ``unanswered``. An answered seat whose row keeps no answer block
    for the part is a gap: it neither votes nor lets the question PASS."""
    asked = [seat for seat in rows if part in (seat.get("parts") or [])]
    if not asked:
        return QUESTION_NOT_PERFORMED
    verdicts = [_part_verdict(seat, part) for seat in asked]
    if VERDICT_FAIL in verdicts:
        return VERDICT_FAIL
    gap = any(verdict is None and _answered(seat) for seat, verdict in zip(asked, verdicts))
    if not gap and verdicts.count(VERDICT_PASS) >= max(1, int(required)):
        return VERDICT_PASS
    return QUESTION_UNANSWERED

def _quorum_for(count: int) -> int:
    from ouroboros.review_model_routes import adaptive_quorum

    return int(adaptive_quorum(count)) if count else 0

def reduce_verdict(rows: List[Dict[str, Any]], *, gate_blocked: bool = False, gate_reason: str = "",
                   dispatch_refusal: Optional[Dict[str, Any]] = None, pending: bool = False,
                   quorum_required: Optional[int] = None,
                   recorded: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, Any]:
    """Reduce assigned seats to the shared aggregate; additional seats remain in ``per_row`` only. A change wave asks
    ``PARTS``; a single-question wave (a result, a skill) its one question, so no coupling can leave it unperformed.
    Order is refusal, adviser-only ``no_counted_reviewers``, open custody, quorum, unanswered coupling, FAIL, gate
    block, a critical finding no verdict counts, then PASS. ``reason`` names the branch and the record preserves the
    open state. ``recorded`` (``_recorded_decisions``) keeps an older body's recorded decisions for seats whose
    ``answers`` the rows no longer carry, instead of re-deriving them."""
    recorded = recorded or {}
    per_row = {str(seat.get("seat_id") or ""): row_verdict(seat) for seat in rows}
    per_row.update(recorded.get("per_row") or {})
    counted = [seat for seat in rows if not seat.get("additional")]
    single = single_question_part(counted)
    asked_parts = (single,) if single else PARTS
    parts = {}
    for part in asked_parts:
        assigned = sum(1 for seat in counted if part in (seat.get("parts") or []))
        parts[part] = {"required": COUPLING_QUORUM if part == PART_COUPLING and assigned else _quorum_for(assigned),
                       "assigned": assigned,
                       "responded": sum(1 for seat in counted if _part_verdict(seat, part))}
    per_question = {part: question_verdict(counted, part, required=parts[part]["required"]) for part in asked_parts}
    per_question.update(recorded.get("per_question") or {})
    responded = sum(1 for seat in counted if _answered(seat))
    required = int(quorum_required) if quorum_required is not None else _quorum_for(len(counted))
    quorum = {"required": required, "responded": responded, "assigned": len(counted), "parts": parts}
    main_part = asked_parts[0]  # ``change``, or the single question: its PASS is the wave's
    if dispatch_refusal is not None:
        aggregate, reason = VERDICT_NOT_DISPATCHED, "dispatch_refusal"
    elif all(row_verdict(seat) == VERDICT_NOT_DISPATCHED for seat in counted):  # an empty roster too
        aggregate, reason = VERDICT_NOT_DISPATCHED, "nothing_dispatched"
    elif pending:
        aggregate, reason = VERDICT_NOT_PERFORMED, "review_late_result_pending"
    elif responded < max(1, required):
        aggregate, reason = VERDICT_QUORUM_FAILED, "review_quorum"
    elif PART_COUPLING in asked_parts and per_question[PART_COUPLING] not in (VERDICT_PASS, VERDICT_FAIL):
        aggregate, reason = VERDICT_NOT_PERFORMED, "coupling_not_performed"
    elif VERDICT_FAIL in per_question.values():
        aggregate, reason = VERDICT_FAIL, "critical_findings"
    elif gate_blocked:
        aggregate, reason = VERDICT_NOT_PERFORMED, f"gate_block:{gate_reason}" if gate_reason else "gate_block"
    elif any(_uncounted_criticals(seat) for seat in counted):
        aggregate, reason = VERDICT_NOT_PERFORMED, "critical_not_counted"
    elif per_question[main_part] == VERDICT_PASS:
        aggregate, reason = VERDICT_PASS, "pass"
    else:
        aggregate, reason = VERDICT_NOT_PERFORMED, f"{main_part}_unanswered"
    if not counted and dispatch_refusal is None and any(v != VERDICT_NOT_DISPATCHED for v in per_row.values()):
        single = single_question_part(rows)
        aggregate, reason = VERDICT_NOT_PERFORMED, "no_counted_reviewers"
        per_question = dict.fromkeys((single,) if single else PARTS, QUESTION_NOT_PERFORMED)
    return {"aggregate": aggregate, "quorum": quorum, "per_row": per_row, "per_question": per_question, "reason": reason}


def apply_severity_policy(answer: Dict[str, Any], policy: Any) -> Dict[str, Any]:
    """One answered part under a declared per-item severity policy (``brief.checklist.severity_policy``:
    item → ``critical`` | ``advisory`` | ``seat``; the ``*`` key is the rule for an item the policy does
    not name, else ``seat``): each finding's severity follows its item (``seat`` keeps the reviewer's own;
    a missing or unknown severity reads ``critical``), and the answer's verdict and critical count follow
    the findings. The policy is context of the brief, applied before the verdict is read: a reviewer
    never decides which item blocks. Without a policy or without findings the answer is returned as it is."""
    if not policy or not isinstance(policy, dict) or not isinstance(answer, dict) or not answer.get("findings"):
        return answer
    findings = []
    for item in answer.get("findings") or []:
        if isinstance(item, dict):
            rule = str(policy.get(str(item.get("item") or ""), policy.get("*", "seat")) or "seat")
            given = str(item.get("severity") or "").strip().lower()
            severity = rule if rule in ("critical", "advisory") else (
                "advisory" if given in ("advisory", "warning", "warn") else "critical")
            item = {**item, "severity": severity}
        findings.append(item)
    critical = sum(1 for item in findings if isinstance(item, dict) and item.get("severity") == "critical")
    changed = {**answer, "findings": findings, "critical": critical}
    if str(answer.get("status") or "") == ANSWER_RESPONDED:
        changed["verdict"] = VERDICT_FAIL if critical else VERDICT_PASS
    return changed


# The one set of words for a wave that reduced to NOT_PERFORMED, keyed by the ``reason`` above, for every reader.
NOT_PERFORMED_PHRASES: Dict[str, str] = {
    "coupling_not_performed": "the coupling question (Part 2) was answered by no seat",
    "change_unanswered": "no seat answered the change (Part 1) with a PASS/FAIL verdict",
    "critical_not_counted": "a critical finding stands in an uncountable answer; no PASS forms over it: read it, then ask again or decide",
    "review_late_result_pending": "physical review operation(s) remain unresolved",
    "no_counted_reviewers": "only additional reviewers were seated; their opinions are heard but never counted",
    **{f"{part}_unanswered": f"no seat answered the {part} question with a PASS/FAIL verdict" for part in SINGLE_QUESTION_PARTS},
}


def _seat_from_plan(seat_id: str, parts: Iterable[str], plan: Dict[str, Any]) -> Dict[str, Any]:
    requested = {"route": str(plan.get("route") or ""), "model": str(plan.get("model") or ""),
                 "effort": str(plan.get("effort") or ""), "profile": str(plan.get("session_profile") or ""),
                 "delivery": "retrieving" if plan.get("retrieves") else "packet",
                 "session_target": str(plan.get("session_target") or ""),
                 "processing_preference": str(plan.get("processing_preference") or ""),
                 "subagent_id": str(plan.get("subagent_id") or "")}
    effective = {k: requested[k] for k in ("route", "model", "effort", "profile", "delivery")}
    parts = [part for part in ALL_PARTS if part in tuple(parts)]
    return {"seat_id": seat_id, "subagent_id": requested["subagent_id"], "parts": parts,
            "additional": bool(plan.get("additional")),
            "requested": requested, "effective": {**effective, "verdict_method": "", "source": "requested"},
            "observed_model": UNKNOWN, "status": "not_dispatched", "operation_state": "not_dispatched",
            "answers": {part: _blank_answer(part, ANSWER_NOT_ASKED if part not in parts else "not_dispatched")
                        for part in answer_keys(parts)},
            "parts_answered": [], "coverage": "not_asked", "capability_delta": [], "usd": None,
            "critical_count": 0, "raw_text": "", "brief_sha": str(plan.get("brief_sha") or ""), "source_refs": []}


def _blank_answer(part: str, status: str) -> Dict[str, Any]:
    return {"status": status, "verdict": "", "findings": [], "critical": 0,
            "coverage": ("n/a" if part != PART_COUPLING
                         else COVERAGE_NOT_ASKED if status == ANSWER_NOT_ASKED else COVERAGE_MISSING)}


def _legacy_change_answer(raw: Dict[str, Any], answered: bool, status: str,
                          typed_critical: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A record without ``answers`` (a reserved roster row, an older stub) speaks only to ``change``: a typed critical
    list outranks severity tags inside parsed items, and only a FAILED critical item is a finding (as the gate reads)."""
    findings = [{**i, "severity": "critical"} for i in typed_critical] or [
        i for i in (raw.get("parsed_items") or []) if isinstance(i, dict) and str(i.get("verdict") or "").upper() == "FAIL"]
    critical = sum(str(i.get("severity") or "").lower() == "critical" for i in findings)
    return {"status": ANSWER_RESPONDED if answered else status, "verdict": (VERDICT_FAIL if critical else VERDICT_PASS) if answered else "",
            "findings": findings, "critical": critical, "coverage": "n/a"}


def typed_critical_items(listed: Any) -> List[Dict[str, Any]]:
    """The actual typed critical items of a record's list (``_apply_raw``); an empty, absent or malformed list names none."""
    return [item for item in listed if isinstance(item, dict)] if isinstance(listed, list) else []


def _apply_raw(seat: Dict[str, Any], raw: Dict[str, Any]) -> None:
    """One answer onto its seat; ``_apply_execution`` always follows with what ran, its model and cost kind."""
    from ouroboros.helper_receipt import service_gap_fact  # a start's failed preparation: kept past an outcome-less end
    from ouroboros.review_records import TYPED_FAILURE_FACT_KEYS, review_failure_facts, unvoted_words
    from ouroboros.review_session_usage import incomplete_review_cash

    outcome = raw.get("outcome") or {}
    status = str(outcome.get("status") or raw.get("status") or seat["status"])
    answered = status in ANSWERED_STATUSES
    usage = raw.get("usage") or {}
    dispatched = api_review_dispatch_evidence(usage, operation_state=raw.get("operation_state") or "")
    if dispatched is True or (dispatched is not False and (raw.get("delegated_run_id") or usage.get("delegated_run_id"))):
        seat["physical_dispatch_observed"] = True
    elif dispatched is False:
        seat.pop("physical_dispatch_observed", None)
    if (answered and seat["requested"]["route"] != "agent_session"
            and dispatched is not False
            and (named := api_reply_model(usage))):
        seat.update(reported_model=named, observed_model=named)
    answers = outcome.get("answers") or (raw.get("answers") if isinstance(raw.get("answers"), dict) else {})
    bare = not outcome and "answers" not in raw  # a record without ``answers``
    typed_critical = typed_critical_items(raw.get("critical_findings") if bare else None)
    # It speaks through actual typed critical items on any seat (they can only FAIL it; an empty or malformed list is
    # no answer, never a PASS), and through its parsed items only on a seat that carries ``answers``.
    legacy = bool(typed_critical) or (bare and isinstance(seat.get("answers"), dict) and "parsed_items" in raw)
    if not isinstance(seat.get("answers"), dict):
        seat["answers"] = {part: _blank_answer(part, ANSWER_NOT_ASKED) for part in answer_keys(seat["parts"])}
    for part in seat["parts"]:
        given = answers.get(part)
        if isinstance(given, dict):
            seat["answers"][part] = {**_blank_answer(part, ANSWER_UNANSWERED), **given}
        elif part == PART_CHANGE and not answers and legacy:
            seat["answers"][part] = _legacy_change_answer(raw, answered, status, typed_critical)
        else:
            seat["answers"][part] = _blank_answer(part, status if not answered else ANSWER_UNANSWERED)
    seat.update({key: raw[key] for key in ("operation_id", "outcome_id", "usage_ref") if raw.get(key)})
    gap = service_gap_fact(raw) or service_gap_fact(outcome) or service_gap_fact(usage.get("review_source_delivery")) or service_gap_fact(seat)
    seat.update(status=status,
                parts_answered=[p for p in seat["parts"] if seat["answers"][p]["status"] == ANSWER_RESPONDED],
                usd=None if (incomplete := incomplete_review_cash(usage)) else raw.get("cost_usd"),
                cost_kind="unknown" if incomplete else "",  # reset on every new answer
                raw_text=str(raw.get("raw_text") or unvoted_words(usage) or (raw.get("error") if not answered else "") or ""),
                critical_count=sum(int(seat["answers"][p].get("critical") or 0) for p in seat["parts"]),
                operation_state=str(raw.get("operation_state") or ("settled" if answered else status)))
    # Only this answer says these: a legacy terminal keeps no earlier pending interpretation, a settling answer no pending timeout's
    # failure facts, only the producer's word says no reviewer was sent (a Pause before launch), and a seat nothing was sent for keeps no gap.
    for key in ("outcome", "owner_pause_preparing", "service_gap", *TYPED_FAILURE_FACT_KEYS):
        seat.pop(key, None)
    seat.update({**({"outcome": dict(outcome)} if outcome else {}),
                 **({"owner_pause_preparing": True} if usage.get("owner_pause_preparing") else {}),
                 **({} if row_verdict(seat) == VERDICT_NOT_DISPATCHED else gap),
                 **{key: raw[key] for key in TYPED_FAILURE_FACT_KEYS if key in raw}})
    if not answered and not seat_open(seat) and not seat.get("reported_cause"):
        # Keep only the producer's words in the row that outlives the side files.
        cause = review_failure_facts({**raw, "status": status, "failure_code": "x"})["reported_cause"]
        if cause:
            seat["reported_cause"] = cause
    coverage = raw.get("coverage")
    if isinstance(coverage, dict):
        coverage = coverage.get("status") or coverage.get("state") or "unobserved"
    if coverage or answered:
        seat["coverage"] = str(coverage or "unobserved")
    if raw.get("capability_delta"):
        seat["capability_delta"] = list(raw["capability_delta"])
    for role in ("prompt_ref", "response_ref"):
        if isinstance(raw.get(role), dict):
            seat["source_refs"].append({"role": f"observability_{role[:-4]}", "part": ",".join(seat["parts"]),
                                        "seat_id": seat["seat_id"], "status": "observability", "ref": raw[role]})


def _apply_execution(seat: Dict[str, Any], executions: Dict[str, Any], since_ts: str) -> None:
    from ouroboros.reviewer_slot_config import review_cost_facts  # last line: the cost kind follows the route the seat ran on
    requested = seat["requested"]
    execution = executions.get(seat["seat_id"]) if isinstance(executions, dict) else None
    if seat["operation_state"] == "not_dispatched":  # any route: nothing was witnessed sending
        seat["effective"] = {**dict.fromkeys(seat["effective"], ""), "source": "not_dispatched"}
    elif isinstance(execution, dict) and not (since_ts and str(execution.get("ts") or "") < since_ts):
        effective = dict(execution.get("effective") or {})  # an explicit '' route is proven unsent (released before its send); a missing key is a legacy row
        seat["effective"] = {"route": str(effective.get("route") or "") if "route" in effective else str(requested["route"]), "model": str(effective.get("model") or ""),
                             "effort": str(execution.get("effort") or requested["effort"]),
                             "profile": str(effective.get("profile_id") or requested["profile"]),
                             "delivery": requested["delivery"], "verdict_method": str(effective.get("verdict_method") or ""),
                             "source": "reviewer_slot_last_execution",
                             **({"provider": effective["provider"]} if "provider" in effective else {})}
        if execution.get("capability_delta"):
            seat["capability_delta"] = list(execution["capability_delta"])
        if effective.get("physical_dispatch_observed") is True:
            seat["physical_dispatch_observed"] = True
        if seat.get("usd") == execution.get("cost_usd") and execution.get("cost_kind") in {"measured", "unknown"}:
            seat["cost_kind"] = execution["cost_kind"]  # this operation's classified amount, including zero or a gap
        if _answered(seat):
            if execution.get("reported_model"):
                seat["reported_model"] = execution["reported_model"]
            seat["observed_model"] = ledger_seat_model(seat) or UNKNOWN
    seat.update(review_cost_facts(seat.get("usd"), route=requested["route"], model=requested["model"], observed=seat["effective"], recorded_kind=seat.get("cost_kind", "")))


def build_rows(facts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Join roster, actors and executions. A legacy raw row without parts is a packet seat asked change."""
    structured = dict(facts.get("structured") or {})
    executions, since = dict(facts.get("slot_executions") or {}), str(structured.get("started_ts") or "")
    raws = [r for r in (facts.get("triad_raw") or []) if isinstance(r, dict) and not fit_withheld(r)]
    plans = list(structured.get("rows") or []) or [
        {"slot_id": r.get("slot_id") or "", "model": r.get("model_id") or "", "route": r.get("route") or "api_chat",
         "parts": list(r.get("parts") or (PART_CHANGE,)), "retrieves": PART_COUPLING in (r.get("parts") or ()),
         "additional": bool(r.get("additional") or (r.get("review_plan") or {}).get("additional"))}
        for r in raws]
    rows = []
    for i, plan in enumerate(plans):
        seat = _seat_from_plan(str(plan.get("slot_id") or f"seat-{i + 1}"), plan.get("parts") or seat_parts(plan), plan)
        raw = next((r for r in raws if str(r.get("slot_id") or "") == seat["seat_id"]), None)
        if raw is None and len(plans) == len(raws) and not str(raws[i].get("slot_id") or ""):
            raw = raws[i]  # positional join for records that carry no slot id
        if raw is not None:
            _apply_raw(seat, raw)
        _apply_execution(seat, executions, since)
        rows.append(seat)
    return rows


def _retain_wave_sources(drive_root: Any, task_id: str, record_id: str, rows: List[Dict[str, Any]],
                         structured: Dict[str, Any]) -> None:
    """Every distinct brief text (``structured["brief_texts"]``: sha → text) and every
    seat's raw answer, retained before the index row that will name them. A seat's
    brief is the one its row's ``brief_sha`` names."""
    texts = {str(k): str(v or "") for k, v in dict(structured.get("brief_texts") or {}).items()}
    refs: Dict[str, Dict[str, Any]] = {}
    for seat in rows:
        sha = str(seat.get("brief_sha") or "")
        text = texts.get(sha, "")
        if not text:
            continue
        if sha not in refs:
            refs[sha] = retain_text_source(drive_root, task_id, record_id=record_id, seat_id="panel", role="prompt",
                                           part=",".join(seat["parts"]), text=text)
        # One retained text, named by every seat that was given it, each with ITS parts.
        seat["source_refs"].append(dict(refs[sha], seat_id=seat["seat_id"], part=",".join(seat["parts"])))
    for seat in rows:
        _retain_seat_text(drive_root, task_id, record_id, seat)


def _retain_seat_text(drive_root: Any, task_id: str, record_id: str, seat: dict, *, retain=True) -> None:
    """Pending notes remain historical evidence; only terminal answers/failures are current sources."""
    if retain and (seat.get("raw_text") or seat.get("status") == "parse_failure"):  # an empty answer keeps an empty source
        pending = seat_open(seat)
        role = "pending" if pending else "response" if seat.get("status") in {*ANSWERED_STATUSES, "parse_failure"} else "failure"
        seat.setdefault("historical_source_refs" if pending else "source_refs", []).append(retain_text_source(
            drive_root, task_id, record_id=record_id, seat_id=seat["seat_id"], role=role,
            part=",".join(seat["parts"]), text=seat["raw_text"]))


def seat_text_source(seat: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The one saved text a reader shows for a seat, selected without reading: the current ``response``,
    else the current ``failure`` note, else the text kept in ``historical_source_refs`` (a ``pending`` note
    or a displaced original), so an older note never replaces a received answer. Within a group the newest
    retained source wins; a group without one yields its newest source, whose status names the gap."""
    current = [s for s in seat.get("source_refs") or [] if isinstance(s, dict)]
    history = [s for s in seat.get("historical_source_refs") or []
               if isinstance(s, dict) and s.get("role") in ("response", "failure", "pending")]
    for sources in ([s for s in current if s.get("role") == "response"],
                    [s for s in current if s.get("role") == "failure"], history):
        if sources:
            return next((s for s in reversed(sources) if s.get("status") == "retained"), sources[-1])
    return None


def _checklist_facts(*, layer: str = "", body_fact: str = "", how: str = "") -> Dict[str, Any]:
    """The rules the wave was judged by (``review_checklist.checklist_fingerprint``):
    the sha256 of the layered checklist text and ``rules_source`` = the blob id of the
    executing install's ``docs/CHECKLISTS.md`` — the bytes the brief builders read,
    whatever root the subject lives in (D31) — plus the subject's layer and body fact
    (``unknown`` when nobody established them; the gate's wave is the body's)."""
    from ouroboros.tools.review_checklist import checklist_fingerprint

    facts = _empty_checklist()
    try:
        facts.update(checklist_fingerprint(layer or "body"))
    except (OSError, TypeError, ValueError):
        pass
    facts.update({k: v for k, v in (("layer", layer), ("body_fact", body_fact), ("how", how)) if str(v or "").strip()})
    return facts


def _assigned_rows(assigned: Any) -> List[str]:
    """Canonical ``seat:part`` rows of a composition given as ``(seat, part)`` pairs,
    ``(seat, part, standing)`` triples or seat dicts (``seat_id``/``slot_id`` with
    ``parts``). A seat outside the quorum (standing ``additional`` / row
    ``additional=True``) is a different composition from the same seat assigned:
    its row carries the ``:additional`` suffix."""
    rows: List[str] = []
    for item in assigned or ():
        if isinstance(item, dict):
            seat = str(item.get("seat_id") or item.get("slot_id") or "")
            suffix = ":additional" if item.get("additional") else ""
            rows.extend(f"{seat}:{part}{suffix}" for part in (item.get("parts") or []))
        else:
            seat, part, *standing = item
            suffix = ":additional" if "additional" in standing else ""
            rows.append(f"{seat}:{part}{suffix}")
    return sorted(rows)


def reuse_key_digest(*, surface: str, kind: str, root: str, diff_sha: str, tree_sha: str, layer: str,
                     assigned: Any, enforcement: str, contract_fp: str, round_sha: str = "") -> str:
    """sha256 of the reuse identity (§6 "Subject operation", identity a): surface, subject
    kind/root/diff/tree, checklist layer, assigned composition, enforcement and review contract,
    plus the logical round (``review_subject.review_round_sha``: rebuttal, author questions, goal,
    scope, resolved base/head), so only the IDENTICAL request reuses a settled answer. Governance
    text never enters (DEVELOPMENT 05): the record keeps the rules it was judged by as provenance."""
    fields = {"surface": str(surface or ""), "kind": str(kind or ""), "root": str(root or ""),
              "diff_sha": str(diff_sha or ""), "tree_sha": str(tree_sha or ""), "layer": str(layer or ""),
              "assigned": _assigned_rows(assigned), "enforcement": str(enforcement or ""),
              "contract_fp": str(contract_fp or ""), "round_sha": str(round_sha or "")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def round_sha_of(*, rebuttal_sha: str = "", questions: Any = (), goal: str = "", scope: str = "",
                 base: str = "", head: str = "", since_review: str = "", frames: str = "") -> str:
    """The logical-round digest over a record's own fields — the same bytes
    ``review_subject.review_round_sha`` hashes from a frozen subject. A named ``since_review`` and the author's
    frames (their manifest digest) join only when given, so every earlier round keeps its digest."""
    fields = {"rebuttal_sha": str(rebuttal_sha or ""), "questions": [str(item) for item in (questions or [])],
              "goal": str(goal or ""), "scope": str(scope or ""), "base": str(base or ""), "head": str(head or ""),
              **({"since_review": str(since_review)} if since_review else {}), **({"frames": str(frames)} if frames else {})}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _reusable_in(drive_root, key, path, lookup, legacy_key, owner_task, gap):
    rows = [row for row in iter_jsonl_objects(path) if isinstance(row, dict)]
    lookup["rows_read"] += len(rows)
    for row in reversed(rows):
        candidate = str(row.get("reuse_key") or "")
        historical = bool(candidate and legacy_key and candidate != key and candidate == legacy_key(row))
        if candidate != key and not historical:
            continue
        record = None
        with contextlib.suppress(ValueError):
            record = load_record(drive_root, str(row.get("record_id") or ""))
        fingerprints = (record or {}).get("fingerprints")
        bound = (isinstance(fingerprints, dict) and record.get("record_id") == row.get("record_id")
                 and fingerprints.get("reuse_key") == candidate and (not historical or legacy_key(record) == candidate))
        if bound and record.get("state") == STATE_SETTLED and reusable_outcome(record):
            return record, gap
        if historical and (not bound and row.get("state") == STATE_SETTLED or (
                owner_task and row.get("task_id") == owner_task and (not bound or record.get("state") != STATE_SETTLED))):
            raise ValueError(f"The indexed prior review {row.get('record_id')} cannot be verified; no new review was sent.")
        if not bound and candidate == key and owner_task and row.get("task_id") == owner_task and (
                row.get("state") == STATE_SETTLED and row.get("surface") in {"change", "preflight"} and not row.get("dispatch_refusal")):
            gap = gap or str(row.get("record_id") or "unknown")
    return None, gap


def find_reusable(drive_root, reuse_key, *, lookup=None, legacy_key=None, owner_task=""):
    """First usable settled record: hot, then newest archive first; count reads and recheck legacy keys against full records."""
    facts = lookup if lookup is not None else {}
    facts.update({"rows_read": 0, "archive_segments": 0})
    if not (key := str(reuse_key or "").strip()):
        return None
    record, gap = _reusable_in(drive_root, key, index_path(drive_root), facts, legacy_key, owner_task, None)
    for segment in reversed(_index_segments(drive_root)) if record is None else ():
        facts["archive_segments"] += 1
        record, gap = _reusable_in(drive_root, key, segment, facts, legacy_key, owner_task, gap)
        if record is not None:
            break
    if facts["archive_segments"]:
        log.info("review ledger reuse lookup missed the hot index and opened %d archived segment(s) (%d rows read, %s)",
                 facts["archive_segments"], facts["rows_read"], "found" if record is not None else "no settled record")
    if record is None and gap is not None:
        raise ValueError(f"The indexed prior review {gap} cannot be verified; no new review was sent.")
    return record


def build_wave_record(facts: Dict[str, Any], *, surface: str, record_id: str = "",
                      drive_root: Any = None) -> ReviewLedgerRecord:
    """One review wave of one subject → one record, for every surface.

    ``facts`` is the plain mapping the surface's hook assembles from its context
    (``commit_gate._review_ledger_facts`` for the gate); with a ``drive_root`` the
    briefs and raw answers are retained first. The ``subject`` block is the frozen
    subject's (``facts["subject"]``, ``FrozenSubject.record_subject``) when the wave
    was run on one, else the gate's binding (``index`` of the system repo, parent as
    ``base``). ``fingerprints.reuse_key`` is the caller's pre-wave key when given, else the
    same digest computed from the record's own fields (the author's frames' digest among them)."""
    if surface not in SURFACES:
        raise ValueError(f"review ledger surface {surface!r} is not a known surface")
    record_id = record_id or new_record_id()
    rows = build_rows(facts)
    task_id = str(facts.get("task_id") or "")
    structured = dict(facts.get("structured") or {})
    if drive_root is not None:
        _retain_wave_sources(drive_root, task_id, record_id, rows, structured)
    refusal = facts.get("dispatch_refusal")
    pending = counted_pending(counted_roster(rows, surface), pending=bool(facts.get("pending")), lost_is_terminal=bool(facts.get("lost_seat_terminal")))
    verdict = reduce_verdict(rows, gate_blocked=bool(facts.get("blocked")),
                             gate_reason=str(facts.get("block_reason") or ""), dispatch_refusal=refusal, pending=pending)
    degraded = [str(x) for x in (facts.get("degraded_reasons") or []) if str(x).strip()]
    if facts.get("blocked") and facts.get("block_reason") and verdict["aggregate"] != VERDICT_FAIL:
        degraded.append(f"gate_block:{facts.get('block_reason')}")
    verdict.update({k: list(facts.get(k) or []) for k in HEAVY_VERDICT_FIELDS}, degraded_reasons=degraded)
    for seat in rows:
        seat.pop("raw_text", None)  # retained as a source above; the row names it, never copies it
    frozen = facts.get("subject") or structured.get("subject") or {}
    frozen = dict(frozen.record_subject() if hasattr(frozen, "record_subject") else frozen)
    if frozen:
        subject = {k: str(frozen.get(k) or "") for k in ("root_kind", "root", "kind", "base", "head", "tree_sha", "diff_sha", "checkout")}
    else:
        binding = dict(facts.get("binding") or {})
        parents = binding.get("parents")
        subject = {"root_kind": "system_repo", "root": str(facts.get("repo_dir") or ""), "kind": "index",
                   "base": str(parents[0]) if isinstance(parents, list) and parents else str(parents or ""), "head": "",
                   "tree_sha": str(binding.get("tree_sha") or ""), "diff_sha": str(binding.get("diff_sha256") or "")}
    subject["candidate_branch"] = str(facts.get("candidate_branch") or "")
    # The root whose rules the seats were given (a frozen subject names it; the gate states
    # the serving body's): the record says WHICH body judged, not only that one did.
    subject["governance_root"] = str(facts.get("governance_root") or frozen.get("governance_root") or "")
    from ouroboros.review_history import wave_history_input

    dispute_input = wave_history_input(drive_root, facts, subject, record_id)
    checklist = _checklist_facts(layer=str(facts.get("layer") or structured.get("layer") or ""),
                                 body_fact=str(facts.get("body_fact") or ""), how=str(facts.get("body_how") or ""))
    enforcement, contract_fp = str(facts.get("enforcement") or ""), str(facts.get("review_contract_fingerprint") or "")
    reuse_key = str(facts.get("reuse_key") or structured.get("reuse_key") or "") or reuse_key_digest(
        surface=surface, kind=subject["kind"], root=subject["root"], diff_sha=subject["diff_sha"], tree_sha=subject["tree_sha"],
        layer=checklist["layer"], assigned=rows, enforcement=enforcement,
        contract_fp=contract_fp, round_sha=round_sha_of(
            rebuttal_sha=str(facts.get("rebuttal_sha256") or ""), questions=facts.get("author_questions") or [],
            goal=str(facts.get("goal") or ""), scope=str(facts.get("scope") or ""),
            base=subject["base"], head=subject["head"], **{key: str(facts.get(key) or "") for key in ("since_review", "frames")}))
    return ReviewLedgerRecord(
        record_id=record_id, state=STATE_PENDING if pending else STATE_SETTLED, ts=utc_now_iso(), task_id=task_id,
        root_task_id=str(facts.get("root_task_id") or ""), review_wave_id=str(facts.get("review_wave_id") or ""),
        surface=surface, subject=subject,
        brief={"goal": str(facts.get("goal") or ""), "scope": str(facts.get("scope") or ""),
               "parts": [part for part in ALL_PARTS if any(part in (seat.get("parts") or []) for seat in rows)],
               "author_questions": list(facts.get("author_questions") or []), "checklist": checklist,
               **{key: str(facts[key]) for key in ("since_review", "frames") if facts.get(key)},  # named only when given
               "dispute_input": dispute_input},
        enforcement=enforcement, mode=str(facts.get("mode") or ""),
        enforcement_blocks=bool(facts.get("enforcement_blocks")),
        panel={**panel_facts(rows, composition=str(facts.get("composition") or "full_pool"),
                          reason=str(facts.get("composition_reason") or ""), chosen_by=str(facts.get("chosen_by") or "owner")),
               **panel_submission_facts(facts),
               "not_reached": panel_not_reached(rows, lost_is_terminal=bool(facts.get("lost_seat_terminal")))},
        rows=rows, verdict=verdict,
        tests=dict(facts.get("tests") or {"policy": "NOT_RUN", "result": UNKNOWN}),
        preflight=dict(facts.get("preflight") or {"status": "not_performed", "record_id": ""}),
        preflight_execution=dict(facts.get("preflight_execution") or {"status": "unobserved"}),
        dispatch_refusal=dict(refusal) if isinstance(refusal, dict) else None,
        cost=record_cost(rows),
        fingerprints={"review_contract": contract_fp, "binding": str(facts.get("binding_fingerprint") or ""),
                      "reuse_key": reuse_key, "retry_key": str(facts.get("retry_key") or structured.get("retry_key") or "")},
    )


def build_commit_gate_record(facts: Dict[str, Any], *, record_id: str = "", drive_root: Any = None) -> ReviewLedgerRecord:
    """One commit-gate wave → one record (``build_wave_record`` on the gate surface)."""
    return build_wave_record(facts, surface="commit_gate", record_id=record_id, drive_root=drive_root)


# What a pending record keeps from the attempt that DISPATCHED the wave when a later
# attempt settles it: the subject, the brief with the checklist/rules the seats were
# judged by, the panel, the fingerprints (reuse key over those rules), and per seat
# the requested row, its parts and the brief it was given; the execution exhibit too,
# and a dispatch that recorded none (pre-exhibit) stays unobserved, never backfilled.
PROVENANCE_FIELDS = ("task_id", "root_task_id", "review_wave_id", "surface", "subject", "brief", "enforcement", "mode",
                     "enforcement_blocks", "panel", "fingerprints", "preflight", "preflight_execution",
                     "dispatch_refusal", "author_decision")
ROW_PROVENANCE_FIELDS = ("subagent_id", "parts", "additional", "requested", "brief_sha")


def _merge_evidence(*groups: Iterable[Any]) -> list:
    """Explicit finding identities merge; otherwise only identical complete evidence deduplicates."""
    merged = {}
    for group in groups:
        for value in group:
            identity = (value.get("finding_id") or value.get("obligation_id")) if isinstance(value, dict) else None
            key = ((str(value.get("seat_id") or ""), str(value.get("part") or ""), str(identity))
                   if identity else json.dumps(value, sort_keys=True, default=str))
            merged[key] = value
    return list(merged.values())


def _settled_sources(prior: dict, fresh: dict) -> dict:
    """Keep dispatch prompts, replace current answer/failure refs, retain all displaced originals."""
    current = [s for s in fresh.get("source_refs") or [] if s.get("role") != "prompt"]
    old = [s for s in prior.get("source_refs") or [] if s.get("role") != "prompt" and s not in current]
    return {"source_refs": [s for s in prior.get("source_refs") or [] if s.get("role") == "prompt"] + current,
            "historical_source_refs": _merge_evidence(prior.get("historical_source_refs") or [],
                                                     fresh.get("historical_source_refs") or [], old)}


def settle_pending_payload(prior: Dict[str, Any], fresh: Dict[str, Any]) -> Dict[str, Any]:
    """The payload that settles a pending record: provenance is the dispatching
    attempt's (``prior`` — ``PROVENANCE_FIELDS`` and, per seat, ``ROW_PROVENANCE_FIELDS``
    plus its prompt refs); the settling attempt (``fresh``, built from the same wave's
    late answers) contributes only what those answers decide — each seat's answers,
    status, cost, observed model and response refs, the verdict, the cost, the state —
    so a rules or brief update between dispatch and settle never rewrites what the
    seats actually read. ``revision``/``ts`` are ``revise_record``'s."""
    settled = {**prior, **fresh, **{key: prior[key] for key in PROVENANCE_FIELDS if key in prior},
               **({} if "preflight_execution" in prior else {"preflight_execution": {"status": "unobserved"}})}
    if (prior.get("brief") or {}).get("dispute_input") is None:
        from ouroboros.review_history import _gap
        # Missing dispatch provenance cannot be filled from today's history.
        settled["brief"] = {**(prior.get("brief") or {}), "dispute_input": {"previous_records": [], "gaps": [
            _gap("paid wave has no saved dispute-input binding", record_id=prior.get("record_id"))]}}
    before = {str(row.get("seat_id") or ""): row for row in prior.get("rows") or []}
    incoming = {str(row.get("seat_id") or ""): row for row in fresh.get("rows") or []}
    rows = []
    for key in dict.fromkeys([*before, *incoming]):
        kept, row = before.get(key), incoming.get(key)
        if kept is None or row is None:
            rows.append(row if kept is None else kept)
            continue
        # A drain can return an old PENDING snapshot after another collector saved an answer. An operation identity is immutable:
        # a different producer cannot replace this seat, and a seat an explicit continuation reopened takes only its own
        # successor's row. A closed seat naming its operation keeps its facts (its answer, its proved $0) against a row no producer collected this write.
        kept_op, row_op, kept_open = kept.get("operation_id"), row.get("operation_id"), seat_open(kept)
        # The dispatching row stays when another producer answered it, an unnamed projection meets a superseded or closed
        # named seat, an older body recorded the seat's decision without ``answers`` (never re-answered), or it would reopen.
        other_producer = bool(kept_op and row_op and kept_op != row_op)
        unnamed_meets_closed = not row_op and (bool(kept.get("superseded_operation_ids")) or (bool(kept_op) and not kept_open))
        legacy_decision = not kept_open and _answered(kept) and not isinstance(kept.get("answers"), dict)
        if other_producer or unnamed_meets_closed or legacy_decision or (not kept_open and seat_open(row)):
            rows.append(kept)
            continue
        from ouroboros.review_records import TYPED_FAILURE_FACT_KEYS
        # Only the settling row says its outcome and failure facts; a seat nothing was sent for keeps no gap, any other keeps its start's.
        alone = ("outcome", *TYPED_FAILURE_FACT_KEYS, *(("service_gap",) if row_verdict(row) == VERDICT_NOT_DISPATCHED else ()))
        merged = {**{k: v for k, v in kept.items() if k not in alone}, **row,
                  **{field: kept[field] for field in ROW_PROVENANCE_FIELDS if field in kept}, **_settled_sources(kept, row)}
        rows.append(merged)
    prior_verdict, fresh_verdict = prior.get("verdict") or {}, fresh.get("verdict") or {}
    settled["rows"], surface, gate_reason = rows, settled.get("surface"), str(fresh_verdict.get("reason") or "")
    counted_open = any(seat_open(r) for r in counted_roster(rows, surface) if not r.get("additional"))
    still_open = counted_open or (surface == "commit_gate" and prior.get("state") != STATE_SETTLED and any(map(seat_open, rows)))
    verdict = reduce_verdict(rows, gate_blocked=gate_reason.startswith("gate_block"), gate_reason=gate_reason.removeprefix("gate_block:"),
                             pending=counted_open, dispatch_refusal=settled.get("dispatch_refusal"), recorded=_recorded_decisions(prior_verdict, rows))
    for name in (*HEAVY_VERDICT_FIELDS, "degraded_reasons", "wave_failures"):
        if name != "wave_failures" or name in prior_verdict or name in fresh_verdict:
            verdict[name] = _merge_evidence(prior_verdict.get(name) or [], fresh_verdict.get(name) or [])
    settled.update(verdict=verdict, cost=record_cost(rows), state=STATE_PENDING if still_open else STATE_SETTLED,
                   panel={**settled.get("panel", {}), "not_reached": panel_not_reached(rows, lost_is_terminal=not still_open)})
    return settled


def seat_findings(triad_raw: Iterable[Dict[str, Any]],
                  additional: set) -> tuple:
    """(critical, advisory, additional) FAIL items, each attributed to its seat and the PART it answered
    (``answers`` by part; a record without ``answers`` is a packet seat whose ``parsed_items`` are the
    change's). A critical one that no verdict counts is advice that says so, as in the commit gate's list."""
    from ouroboros.triad_review import uncounted_finding

    critical, advisory, extra = [], [], []
    for raw in triad_raw:
        seat = str(raw.get("slot_id") or "")
        answers = raw.get("answers") if isinstance(raw.get("answers"), dict) else None
        if answers:
            items = [(part, item) for part in ALL_PARTS for item in (answers.get(part) or {}).get("findings") or [] if isinstance(item, dict)]
            items += [(part, uncounted_finding(part, answers[part], row)) for part, row in _uncounted_criticals(raw)]
        else:
            items = [(PART_CHANGE, item) for item in raw.get("parsed_items") or []
                     if isinstance(item, dict) and str(item.get("verdict") or "FAIL").upper() == "FAIL"]
        for part, item in items:
            severity = "critical" if str(item.get("severity") or "").lower() == "critical" else "advisory"
            finding = {**item, "seat_id": seat, "part": part, "severity": severity}
            (extra if seat in additional else critical if severity == "critical" else advisory).append(finding)
    return critical, advisory, extra


_OPEN_SEAT_STATES = frozenset({"in_flight", "pending_dispatch"})


def record_cost(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Each distinct physical operation's money once: every seat's current operation and the operations an
    explicit continuation superseded (``prior_operations``); one missing amount keeps the total unknown."""
    amounts = [usd for row in rows for usd in (row.get("usd"), *(p.get("usd") for p in row.get("prior_operations") or []))]
    known = [float(usd) for usd in amounts if isinstance(usd, (int, float))]
    return {"usd": round(sum(known), 6), "unknown": len(known) < len(amounts)}


def seat_open(seat: Dict[str, Any]) -> bool:
    """A seat whose answer may still arrive: a live controller holds it in flight or has not
    dispatched it yet. ``custody_lost`` is terminal ("outcome unknown, never re-sent"), so it
    never keeps a record pending."""
    return str(seat.get("status") or "") == "pending" or str(seat.get("operation_state") or "") in _OPEN_SEAT_STATES


def counted_roster(rows: List[Dict[str, Any]], surface: Any) -> List[Dict[str, Any]]:  # seats not "additional" hold a record; a commit gate's pending one also waits for advisers, its verdict never does
    return rows if surface == "commit_gate" or any(not s.get("additional") for s in rows) else [{**s, "additional": False} for s in rows]


def open_additional_seats(record: Optional[Dict[str, Any]]) -> bool:
    """Whether a settled mixed record still holds an open additional adviser (never advisers-only or refused)."""
    rows = [r for r in (record or {}).get("rows") or () if isinstance(r, dict)]
    return (bool(record) and record.get("state") == STATE_SETTLED and not record.get("dispatch_refusal")
            and any(map(seat_open, rows)) and not any(seat_open(r) for r in counted_roster(rows, "") if not r.get("additional")))


def _recorded_decisions(before: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """An older body's recorded decisions for seats the roster counts as answered but whose ``answers`` block the
    rows no longer carry (a pre-``answers`` ledger): the recorded per-row verdict is the only evidence left, so a
    settlement keeps it, and a FAIL question a legacy FAIL fed stays FAIL — a missing answer never votes or PASSes."""
    legacy = {str(row.get("seat_id") or "") for row in rows
              if _answered(row) and not isinstance(row.get("answers"), dict)}
    per_row = {sid: str(v) for sid, v in (before.get("per_row") or {}).items()
               if sid in legacy and str(v) in (VERDICT_PASS, VERDICT_FAIL)}
    per_question = {part: VERDICT_FAIL for part, v in (before.get("per_question") or {}).items()
                    if str(v) == VERDICT_FAIL and VERDICT_FAIL in per_row.values()}
    return {"per_row": per_row, "per_question": per_question}


def settle_from_collected(drive_root: Any, record_id: str, raws: Iterable[Dict[str, Any]], *, writer=None,
                          accept: Optional[Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], bool]] = None,
                          matches: Optional[Callable[[Dict[str, Any]], bool]] = None) -> Optional[Dict[str, Any]]:
    """Settle a pending record from collected answers (``review_pause``), or close an open additional adviser on a
    settled mixed record with matching nonempty operation/wave identity (keeping counted answers, verdict, both
    questions, author decision and settled state). ``None`` when absent; unchanged records return as they are."""
    from ouroboros.reviewer_slot_config import collected_slot_execution
    by_slot = {str(raw.get("slot_id") or ""): raw for raw in raws if isinstance(raw, dict)}
    def _mutate(prior: Dict[str, Any], *, retain=True) -> Dict[str, Any]:
        settled_mixed = open_additional_seats(prior)
        if (matches is not None and not matches(prior)) or (prior.get("state") != STATE_PENDING and not settled_mixed):
            raise RecordUnchanged()
        surface, task_id, policy = prior.get("surface"), str(prior.get("task_id") or ""), ((prior.get("brief") or {}).get("checklist") or {}).get("severity_policy")
        wave = str(prior.get("review_wave_id") or (prior.get("fingerprints") or {}).get("retry_key") or "")
        rows, applied, closed_verdicts = [], [], {}
        for row in prior.get("rows") or []:
            seat, sid = json.loads(json.dumps(row, default=str)), str(row.get("seat_id") or "")
            raw = by_slot.get(sid)
            if raw is not None and seat_open(seat):
                op, raw_op = str(seat.get("operation_id") or ""), str(raw.get("operation_id") or "")
                out = raw.get("outcome") if isinstance(raw.get("outcome"), dict) else {}
                st, op_st = str(out.get("status") or raw.get("status") or ""), str(raw.get("operation_state") or "")
                ok = (bool(seat.get("additional")) and bool(op) and op == raw_op and bool(st) and st != "pending"
                      and op_st not in _OPEN_SEAT_STATES and (not raw.get("late_result_pending") or op_st == "custody_lost")
                      and str(out.get("operation_id") or op) == op and str(out.get("slot_id") or sid) == sid
                      and not (raw.get("review_wave_id") and wave and str(raw["review_wave_id"]) != wave)
                      if settled_mixed else (not op or op == raw_op or (not raw_op and not seat.get("superseded_operation_ids"))))
                if ok and (accept is None or accept(prior, seat, raw)):
                    if not out and isinstance(policy, dict) and isinstance(raw.get("answers"), dict):
                        raw = {**raw, "answers": {p: apply_severity_policy(a, policy) for p, a in raw["answers"].items()}}
                    seat["source_refs"] = []
                    _apply_raw(seat, raw)
                    _apply_execution(seat, collected_slot_execution(seat, raw, surface=str(prior.get("surface") or ""), record_id=record_id), "")
                    applied.append({**raw, "answers": seat["answers"]} if out.get("answers") or "critical_findings" in raw else raw)
                    closed_verdicts[sid] = row_verdict(seat)
                    _retain_seat_text(drive_root, task_id, record_id, seat, retain=retain)
                    seat.update(_settled_sources(row, seat))
                    seat.pop("raw_text", None)
            rows.append(seat)
        still_open = any(seat_open(r) for r in counted_roster(rows, surface) if surface == "commit_gate" or not r.get("additional"))
        if not applied and (still_open or settled_mixed):
            raise RecordUnchanged()
        before = dict(prior.get("verdict") or {})
        found = dict(zip(HEAVY_VERDICT_FIELDS, seat_findings(applied, {str(s.get("seat_id") or "") for s in rows if s.get("additional")})))
        # A mixed record's decision is closed; a FAIL an older body recorded without a reason is not re-derived.
        if settled_mixed or (before.get("aggregate") == VERDICT_FAIL and "reason" not in before):
            merged = ("additional_findings",) if settled_mixed else HEAVY_VERDICT_FIELDS
            verdict = {**before, "per_row": {**dict(before.get("per_row") or {}), **closed_verdicts},
                       **{key: _merge_evidence(before.get(key) or [], found[key]) for key in merged}}
        else:
            verdict = reduce_verdict(rows, dispatch_refusal=prior.get("dispatch_refusal"), pending=any(seat_open(r) for r in counted_roster(rows, surface) if not r.get("additional")),
                                     recorded=_recorded_decisions(before, rows))
            verdict.update({key: _merge_evidence(before.get(key) or [], found[key]) for key in HEAVY_VERDICT_FIELDS}, **{key: list(before.get(key) or []) for key in ("degraded_reasons", "wave_failures")})
        return {**prior, "rows": rows, "verdict": verdict, "state": STATE_SETTLED if settled_mixed or not still_open else STATE_PENDING,
                "cost": record_cost(rows), "panel": {**dict(prior.get("panel") or {}), "not_reached": panel_not_reached(rows, lost_is_terminal=not still_open)}}
    return writer(_mutate) if writer is not None else revise_record(drive_root, record_id, _mutate)


def mark_provenance_unknown(record: ReviewLedgerRecord) -> ReviewLedgerRecord:
    """A wave settled by an attempt that rejoined open custody WITHOUT the record of the
    attempt that dispatched it (a wave started before the ledger existed): the rules the
    seats were judged by and the brief they read are not this attempt's current ones,
    and nothing retained says which — so the record says ``unknown`` in the checklist's
    own vocabulary, names no prompt and offers no reuse key, rather than claiming the
    current rules for answers given under others."""
    record.brief = {**record.brief, "checklist": _empty_checklist()}
    for seat in record.rows:
        seat["source_refs"] = [ref for ref in seat.get("source_refs") or [] if str(ref.get("role") or "") != "prompt"]
        seat["brief_sha"] = ""
    record.fingerprints = {**record.fingerprints, "reuse_key": ""}
    return record


def rows_from_plan(plan: dict, routes: list, triad_raw: list) -> list:
    """The ledger's seat rows of one wave straight from the dispatch plan: the
    aligned row vectors (``models``, ``slot_ids``, ``routes``, ``parts``,
    ``brief_shas``, …) joined with the parsed actor records (``build_rows``)."""
    models = list(plan.get("models") or [])
    routes = list(routes or plan.get("routes") or [])

    def _vec(key, default=""):
        rows = list(plan.get(key) or [])
        return rows + [default] * (len(models) - len(rows))

    rows = []
    for i, model in enumerate(models):
        route = routes[i] if i < len(routes) else "api_chat"
        rows.append({
            "slot_id": str(_vec("slot_ids")[i] or ""), "model": str(model or ""),
            "route": str(getattr(route, "value", route) or ""), "effort": str(_vec("efforts")[i] or ""),
            "session_profile": str(_vec("session_profiles")[i] or ""),
            "session_target": str(_vec("session_targets")[i] or ""),
            "retrieves": bool(_vec("retrieves", False)[i]), "subagent_id": str(_vec("subagent_ids")[i] or ""),
            "parts": list(_vec("parts", ())[i] or (PART_CHANGE,)), "brief_sha": str(_vec("brief_shas")[i] or ""),
            "additional": bool(_vec("additional", False)[i]),
        })
    return build_rows({"structured": {"rows": rows}, "triad_raw": list(triad_raw)})


@dataclass
class CouplingOutcome:
    """The coupling question's outcome of one wave (``per_question.coupling``):
    attribute access for the gate's callers, ``to_dict`` for the record."""

    verdict: str = "not_performed"
    status: str = "not_performed"
    blocked: bool = False
    critical_findings: List[Dict[str, Any]] = field(default_factory=list)
    advisory_findings: List[Dict[str, Any]] = field(default_factory=list)
    seats: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def coupling_outcome(verdict: dict, rows: list) -> CouplingOutcome:
    """The coupling question's outcome of one wave, for the orchestrator and the
    coupling history: ``per_question.coupling`` plus the seats' Part-2 findings.
    ``status`` is ``responded`` only when the question has a PASS/FAIL answer."""
    critical, advisory, seats = [], [], []
    for seat in rows:
        answer = (seat.get("answers") or {}).get(PART_COUPLING)
        if not answer:
            continue
        # ``coverage`` is the seat's READ coverage (the diagnostic the history
        # prints); ``matrix`` is how much of the required matrix it answered.
        seats.append({"slot_id": seat.get("seat_id") or seat.get("slot_id"), "model": seat.get("model"),
                      "status": answer.get("status"), "verdict": answer.get("verdict"),
                      "coverage": seat.get("coverage"), "matrix": answer.get("coverage"),
                      "error": answer.get("error", "")})
        for finding in answer.get("findings") or []:
            (critical if finding.get("severity") == "critical" and not seat.get("additional") else advisory).append(finding)
    status = str((verdict.get("per_question") or {}).get(PART_COUPLING) or "not_performed")
    return CouplingOutcome(verdict=status, status="responded" if status in (VERDICT_PASS, VERDICT_FAIL) else status,
                           blocked=status == VERDICT_FAIL, critical_findings=critical, advisory_findings=advisory, seats=seats)


__all__ = [
    "ALL_PARTS", "PART_RESULT", "PART_SKILL", "REVIEW_LEDGER_SCHEMA_VERSION", "SINGLE_QUESTION_PARTS", "ReviewLedgerRecord",
    "answer_keys", "apply_severity_policy", "build_commit_gate_record", "newest_rotation_ts", "index_stamp",
    "surface_records", "build_rows", "build_wave_record", "RecordUnchanged", "record_cost",
    "distinct_model_facts", "find_reusable", "index_path", "index_row", "ledger_dir", "ledger_root", "load_record",
    "mark_provenance_unknown", "new_record_id", "normalize_model_name", "note_author_decision",
    "note_commit_landing", "panel_facts", "read_source", "read_selected_source",
    "recent_records", "record_path", "record_sources_resolvable", "reduce_verdict", "retain_text_source", "reuse_key_digest",
    "counted_roster", "record_revision", "revise_record", "row_verdict", "rows_from_plan", "seat_findings", "seat_open", "open_additional_seats", "settle_from_collected",
    "seat_text_source", "settle_pending_payload", "single_question_part", "CouplingOutcome", "coupling_outcome", "seat_parts", "source_ref_resolvable", "write_record",
]
