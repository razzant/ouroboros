"""Shared evidence sections: the task contract and its effective claims, the
host-attested verification receipts, the owner's verbatim corpus and the marks
in force at a result ask (the readings, and the room's late reviews kept apart).

Each section carries its sources' own text and discloses omissions. Readers: result
review (``tools.review_result``), delivery criteria (``loop_delivery``), owner
words, post-task synthesis and plan facts.
The retired task-acceptance packet's budget and content revision stay below only
while other modules' acceptance branches still name them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
from typing import Any, Dict, List, Tuple

from ouroboros.utils import truncate_review_artifact, truncate_within_limit

# The parent logger name is pinned on purpose: records moved with their code
# keep the exact `%(name)s` every handler and reader saw before the split.
log = logging.getLogger("ouroboros.review_evidence")


_ACCEPT_NOTES_CAP = 8000               # commit-review exhibit preview bound


def _accept_cap(value: Any, limit: int | None, suffix: str = "") -> str:
    """The receipt's own text (serialized when structured), bounded with a disclosed cut."""
    red = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if limit is None:
        return red
    if not suffix:
        return truncate_review_artifact(red, limit=limit)
    prefix = red[:-len(suffix)] if red.endswith(suffix) else red
    return truncate_within_limit(prefix, max(0, limit - len(suffix))) + suffix


def _accept_task_contract(ctx: Any) -> Dict[str, Any]:
    """Return the full normalized task contract, never a hand-maintained allowlist.

    Explicit contract fields win over nested metadata."""
    contract = getattr(ctx, "task_contract", {})
    meta = getattr(ctx, "task_metadata", {})
    out: Dict[str, Any] = {}
    if isinstance(contract, dict):
        out.update(contract)
    if isinstance(meta, dict):
        nested = meta.get("task_contract")
        if isinstance(nested, dict):
            for k, v in nested.items():
                out.setdefault(k, v)
        for k in ("goal", "objective", "requirements", "interface", "expected_output"):
            if not out.get(k) and meta.get(k) not in (None, "", [], {}):
                out[k] = meta[k]
    return out


def _comparison_exhibit(receipt: Dict[str, Any]) -> Dict[str, Any]:
    """Only a newly recorded comparison cause changes the indexed exhibit's shape."""
    from ouroboros._outcome_receipts import receipt_comparison_cause

    if cause := receipt_comparison_cause(receipt):
        return {"comparison_cause": cause, "returncode": receipt.get("returncode"), "expected_match": "bytes_equal"}
    return {}


def _accept_verification_summary(receipts: list) -> Dict[str, Any]:
    """Compact first-class projection of the host-attested verify_and_record receipts — the
    reviewer should see at a glance whether the agent's OWN checks were green or RED (esp. a
    finalized-over-red), without scrolling a raw receipt list."""
    from ouroboros._outcome_receipts import (
        IDENTITY_PATH_LIMIT,
        canonical_path_set,
        disclosed_list_projection,
        receipt_disclosed_reconciliation_key,
        receipt_expected_whitespace_normalized,
        receipt_identity_projection,
        receipt_inconclusive_facts,
        unreconciled_failed,
        unreconciled_masked,
    )

    valid = [r for r in (receipts or []) if isinstance(r, dict)]
    if not valid:
        return {"count": 0}
    statuses = [str(r.get("status") or "") for r in valid]
    latest = valid[-1]
    # The OUTSTANDING SETS, not two latest-pointers: "is anything still unverified" is a
    # question about identities, and the reviewer is told how MANY are open, not only
    # that one is (round 2 — a newer red used to erase an older still-red one entirely).
    _masked = unreconciled_masked(valid)
    _masked_pass = _masked[-1] if _masked else None
    # v6.78.0: the SHARED identity projection (SSOT with the fixed ledger receipt row),
    # bounded through `_accept_cap` (disclosed truncation; the text itself is unrewritten).
    def _identity(receipt: Dict[str, Any]) -> Dict[str, Any]:
        return receipt_identity_projection(receipt, bound=_accept_cap, check_cap=400)

    _reds = unreconciled_failed(valid)
    _red = _reds[-1] if _reds else None
    red_comparison = _comparison_exhibit(_red) if _red else {}
    _latest_identity = _identity(latest)
    # Canonicalize the RAW set first, render and bound it second — always that order.
    # Truncation is lossy, so de-duplicating the RENDERED strings (as
    # this did) collapsed distinct long paths sharing a rendered prefix while
    # `artifacts_missing_after_omitted` still reported 0. Same rule, same helper, as the
    # receipt path sets and `fold_retrieval_usage`'s raw-keyed URL dedup.
    _missing_after = canonical_path_set([
        p for r in valid for p in (r.get("artifacts_missing_after") or [])
    ])
    return {
        "count": len(valid),
        "failed_count": sum(1 for s in statuses if s == "fail"),
        "passing_count": sum(1 for s in statuses if s in ("pass", "observed")),
        # v6.78.0 (owner Q28=B): a red is cleared only by a later green carrying the SAME
        # typed identity key — `criterion_id`, else canonical `check` text, else observed
        # `paths` set, kind AND value (a red carrying NO key at all is still cleared by
        # any later green). Advisory, never a gate.
        "unreconciled_red": bool(_red),
        # How many DISTINCT verifications are still red — `unreconciled_red_identity`
        # names only the newest, so without this a second outstanding red would be
        # invisible behind a flag that looks like it describes exactly one.
        "unreconciled_red_count": len(_reds),
        # A flag whose CAUSE is missing is not reconstructible: the unreconciled red is
        # not necessarily the latest receipt (a later green of a DIFFERENT verification
        # leaves it standing), so projecting only `latest_*` would show the reviewer
        # `unreconciled_red=true` with no way to see WHICH verification is still red.
        # Same shared projection, so the red's identity is rendered exactly as the
        # ledger renders it. Absent when there is no unreconciled red.
        **({"unreconciled_red_identity": _identity(_red)} if _red else {}),
        **({"unreconciled_red_comparison": red_comparison} if red_comparison else {}),
        **({"unreconciled_red_check_unconfirmed": True} if _red and _red.get("check_unconfirmed") is True else {}),
        # DISCLOSED: at least one receipt is governed by canonical TEXT (the check
        # command, or the observed path set) rather than a criterion_id, so a
        # cosmetically different green re-run does not clear it. Judge the substance,
        # not the command spelling. Never true of a MASKED pass, which reconciles on the
        # criterion_id alone or on any later clean grounding. Both this flag and
        # `reconciliation_identity_kinds` read the SHARED mode-aware key the
        # reconciliation itself compares — the reviewer is told the authority that
        # actually decided, never one re-derived beside it (round 6).
        "expected_whitespace_normalized": any(
            receipt_expected_whitespace_normalized(r) for r in valid
        ),
        "reconciliation_identity_kinds": sorted(
            {receipt_disclosed_reconciliation_key(r)[0] for r in valid}
        ),
        "latest_status": str(latest.get("status") or ""),
        # v6.78.0: the latest receipt's identity through the SAME shared projection —
        # criterion_id, check text, and the observed-path SET that IS the identity of the
        # command-less artifact-observation class (for which `latest_check` is empty), plus
        # the disclosed omitted count / full-set hash whenever the path list is bounded.
        # The receipt `check`/`summary`/paths reach the reviewer as recorded, DISCLOSED-truncated
        # by `_accept_cap`.
        "latest_identity": _latest_identity,
        "latest_check": _latest_identity["check"],
        "latest_returncode": latest.get("returncode"),
        # Disclosure keys (node-runtime sprint, D6/R4), mirroring the fixed
        # ledger projection (`verification_receipt_ledger_row`) — a receipt key
        # missing from EITHER side is silently dropped, so both carry them.
        # Present only when the latest receipt has them: `latest_duration_ms`
        # (check process lifetime), `latest_signal` (POSIX signal name of a
        # killed check — a 9ms SIGKILL is not an ordinary red), `latest_timed_out`
        # (only true: the wait expired and no comparison ran) and
        # `latest_resolved_runtime` (the substituted physical executable;
        # absent = the recorded check argv ran as written), bounded like the rest.
        **({"latest_duration_ms": latest.get("duration_ms")} if latest.get("duration_ms") is not None else {}),
        **({"latest_signal": str(latest.get("signal") or "")} if latest.get("signal") else {}),
        **({"latest_timed_out": True} if latest.get("timed_out") is True else {}),
        **({"latest_resolved_runtime": _accept_cap(str(latest.get("resolved_runtime") or ""), 300)} if latest.get("resolved_runtime") else {}),
        **({"latest_memory_oom": latest.get("memory_oom")} if isinstance(latest.get("memory_oom"), dict) else {}),
        "latest_expected_match": str(latest.get("expected_match") or ""),
        **{f"latest_{key}": value for key, value in receipt_inconclusive_facts(latest).items()},
        "latest_summary": _accept_cap(str(latest.get("summary") or ""), 2000),
        # C: aggregate the after-only artifact-lifecycle flag across ALL receipts (a deleted
        # deliverable is interesting even if a later receipt passed clean). Flag-only — the
        # status stays pass; the LLM reviewer judges whether attesting a now-missing artifact
        # is acceptable (Bible P5).
        "artifacts_missing_after_any": any(bool(r.get("artifacts_missing_after")) for r in valid),
        # Same P1 rule as the identity paths, through the SAME shared helper: the bound
        # stays, the SILENCE does not. Truncation happens HERE, after the set
        # was canonicalized, so what is counted is what is carried.
        **disclosed_list_projection(
            _missing_after, key="artifacts_missing_after", limit=IDENTITY_PATH_LIMIT,
            bound=_accept_cap, item_cap=200,
        ),
        # v6.52.2: a PASS whose check can MASK the real exit code (`... | tail`, `|| true`) is
        # WEAK grounding — surface it so the reviewer does not credit a possibly-laundered green.
        # Flag-only; the LLM reviewer judges (Bible P5).
        "check_exit_masking_unreconciled": bool(_masked_pass),
        # As with the reds: how many masked greens are still un-re-grounded, not just
        # whether one is.
        "check_exit_masking_unreconciled_count": len(_masked),
        **disclosed_list_projection(
            sorted({
                str(reason) for r in valid for reason in (r.get("check_exit_masking_reasons") or [])
            }),
            key="check_exit_masking_reasons",
            limit=10,
            bound=_accept_cap,
        ),
        # v6.54.4 criterion provenance: how many checks verified a criterion the
        # AGENT synthesized vs one the task states. An agent_defined-only summary
        # asks the reviewer to judge criterion equivalence, not just check results.
        "criterion_source_counts": {
            "task_stated": sum(1 for r in valid if str(r.get("criterion_source") or "") == "task_stated"),
            "agent_defined": sum(1 for r in valid if str(r.get("criterion_source") or "") == "agent_defined"),
        },
        "latest_criterion_source": str(latest.get("criterion_source") or ""),
        "latest_criterion_basis": _accept_cap(str(latest.get("criterion_basis") or ""), 400),
    }


def _accept_receipt_exhibits(receipts: list) -> list:
    """Canonical indexed receipt exhibits: one compact host-attested row per receipt
    under its global index (``verification_receipts[i]``), so a reader cites a receipt
    the view actually carries, with its status visible. ``timed_out: true`` records
    an expired wait with no comparison. It does not confirm process exit.
    Stop now and legacy timeout receipts omit the marker, so its absence does not
    establish a normal return."""
    from ouroboros._outcome_receipts import receipt_identity_projection

    return [{
        "ref": f"verification_receipts[{idx}]",
        "status": str(r.get("status") or ""),
        "matched": r.get("matched") if "matched" in r else None,
        **({"timed_out": True} if r.get("timed_out") is True else {}),
        **({"check_unconfirmed": True} if r.get("check_unconfirmed") is True else {}),
        **_comparison_exhibit(r),
        "contract_kind": str(r.get("contract_kind") or ""),
        "criterion_source": str(r.get("criterion_source") or ""),
        "provenance": "host_attested",
        **receipt_identity_projection(r, bound=_accept_cap, check_cap=200),
    } for idx, r in enumerate(x for x in (receipts or []) if isinstance(x, dict))]


def marks_in_force(ctx: Any, task_id: str) -> Tuple[str | None, List[Dict[str, Any]]]:
    """``(room, marks)``: the room a result ask reads and the marks in force there and globally, beside the rows they
    target. The room is ``"Project room <chat id>"`` as the tree is bound now, else the one the work's own memory view
    reads (``memory_view.view_room_id``): a place turn's ``"conversation <chat id>"``, otherwise ``"Main"``. A reading
    has its ``id``, ``scope``, ``text``, author (``who``: ``chronicle_store.draft_signer`` for the mind, else the
    author's kind), the day it was marked (``date``), its ``target`` as the marks block names it (a chat row by who
    spoke there and its address, which carries the row's own time, never the day the mark was placed) and whether the work
    under review set it itself (``own``). The host's late reviews of the room are no readings: each is the room view's
    own entry (``late_review``: its source and sha) with its full source's ``path`` in the runtime data, kept apart as
    advice. A missing room leaves the global readings and an explicit gap. A separate execution
    drive has no copy of the late review. The caller reports an unreadable journal."""
    from ouroboros import work_domain
    from ouroboros.chronicle_store import ChronicleStore, draft_signer, is_late_review_mark
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.memory_view import view_role, view_room_id
    from ouroboros.memory_view_marks import late_review_entry, mark_entry, mark_sources
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.store import StoreError
    from ouroboros.tool_access_paths import optional_canonical_data_root

    root = optional_canonical_data_root(ctx)
    if root is None:
        return "", []
    meta, store = getattr(ctx, "task_metadata", None) or {}, ChronicleStore(root)
    task = {"metadata": meta, "task_contract": getattr(ctx, "task_contract", None)}
    try:
        project = RoomResolver(root, strict=True)(task_id, meta.get("parent_task_id"), meta.get("root_task_id"))
        room = str(project or view_room_id(task, ctx, root, project_chat_ids=(), presence=view_role(task) == "presence"))
    except (StoreError, OSError, ValueError):
        room = ""
    # A surviving index lets the store distinguish a lost journal from a first start.
    marks = store.active_marks(room) if store.log_path.exists() or store.index_path.exists() else []
    if not room:
        marks = [mark for mark in marks if mark.get("scope") == "global"]
    sources = mark_sources(root, [mark for mark in marks if not is_late_review_mark(mark)])
    # Result staging carries this task's own files. A late review belongs to a different task.
    drive = getattr(ctx, "drive_root", None)
    local = drive and pathlib.Path(drive).resolve() == root and not work_domain.managed()
    readings = []
    for mark in marks:
        if is_late_review_mark(mark):  # its full source by the path a reading seat opens, not a reader it cannot call
            readings.append({**late_review_entry(mark, str), "path": _runtime_path(mark) if local else None})
            continue
        author = mark.get("author") if isinstance(mark.get("author"), dict) else {}
        readings.append({"id": mark.get("id"), "scope": mark.get("scope") or "room", "text": mark.get("text") or "",
                         "who": draft_signer(author) if author.get("kind") == "mind" else author.get("kind") or "not recorded",
                         "date": str(mark.get("ts") or "")[:10] or "date not recorded",
                         "target": mark_entry(mark, str, sources)["on"], "own": str(author.get("task_id") or "") == task_id})
    if not room:
        return None, readings
    name = f"Project room {room}" if project else "Main" if room == str(WEB_UI_CHAT_ID) else f"conversation {room}"
    return name, readings


def _runtime_path(mark: Any) -> str:
    """A late review's full source as a path in the runtime data, which a reviewing seat with file tools opens: the
    writer's own ``read_file`` reader on the runtime data, else a task source's place in its task's artifact store
    (``headless.ARTIFACTS_DIR``), whatever reader its writer named; ``""`` for any other source, whose place the ask
    does not claim."""
    from ouroboros.headless import ARTIFACTS_DIR

    mark = mark if isinstance(mark, dict) else {}
    target = mark.get("target_ref") if isinstance(mark.get("target_ref"), dict) else {}
    read = (mark.get("review") or {}).get("source_read") if isinstance(mark.get("review"), dict) else None
    args = read.get("arguments") if isinstance(read, dict) and isinstance(read.get("arguments"), dict) else {}
    if isinstance(read, dict) and read.get("tool") == "read_file" and args.get("root") == "runtime_data" and args.get("path"):
        return str(args["path"])
    if target.get("kind") != "task_source" or target.get("root") != "artifact_store":
        return ""
    task_id, path = str(target.get("task_id") or ""), str(target.get("path") or "")
    return f"{ARTIFACTS_DIR.as_posix()}/{task_id}/{path}" if task_id and path else ""


# How a result ask names the marks in force (``marks_in_force``): the readings, then the room's late reviews as advice.
# A late review names its full source by its path in the runtime data, which a reviewing seat with file tools opens;
# the room view's memory_read reader is a call no reviewing seat can make.
_READINGS = {"head": "Readings: the marks in force at this ask ({room} and the global ones), each with its author, the "
                     "day it was marked and its target.",
             "room_gap": "Readings: room unavailable. Only global marks are included.",
             "reading": "- [mark {id} by {who}, marked {date}; {scope}{own}; target {target}] {text}",
             "own": "; set by the work under review",
             "late_head": "Late review feedback (host) of {room}: {intro}",
             "late": "- [mark {id} by host, kept since {date}; full source {path} in the runtime data, sha256 {sha}] {text}",
             "late_unplaced": "- [mark {id} by host, kept since {date}; full source sha256 {sha}] {text}",
             "late_unavailable": "- [mark {id} by host, kept since {date}; full source unavailable in this review, sha256 {sha}] {text}",
             "unreadable": "Readings: the marks in force could not be read here ({error})."}


def _late_head(room: str) -> str:
    from ouroboros.memory_view_marks import LATE_REVIEW_INTRO

    return _READINGS["late_head"].format(room=room, intro=LATE_REVIEW_INTRO.format(who="the integrating mind releases it"))


def _indented(text: Any) -> str:
    """An entry's further lines (its target's or its text's) under its first, whatever line break they carry: never
    a heading of the ask."""
    return "\n  ".join(str(text or "").splitlines())


def readings_lines(ctx: Any, task_id: str) -> List[str]:
    """The result ask's lines for the marks in force: the readings under their own line, the room's late reviews
    under the room view's advisory framing (``memory_view_marks.LATE_REVIEW_INTRO``), each head naming the room read;
    none when nothing is in force, and one host line when the store is unreadable (the rest of what was asked
    stands). A mark's further lines are indented under its own, as a row's words are (``words_block``)."""
    try:
        room, marks = marks_in_force(ctx, task_id)
    except Exception as exc:  # an unreadable store hides nothing else of what was asked
        return [_READINGS["unreadable"].format(error=f"{type(exc).__name__}: {exc}")]
    readings = [item for item in marks if "late_review" not in item]
    late = [item for item in marks if "late_review" in item]
    lines = ([_READINGS["room_gap"]] if room is None else
             [_READINGS["head"].format(room=room)] if readings else [])
    lines.extend(_indented(_READINGS["reading"].format(
        **{**item, "own": _READINGS["own"] if item["own"] else ""})) for item in readings)
    if late:
        lines.append(_late_head(room))
    for item in late:
        path = item["path"]
        key = "late_unavailable" if path is None else "late" if path else "late_unplaced"
        lines.append(_indented(_READINGS[key].format(id=item["id"], date=item["date"], path=path,
                                                     text=item["text"], sha=item["late_review"]["sha256"][:12])))
    return lines


def readings_words_material() -> List[str]:
    """The result ask's own words for the marks in force over fixed placeholders, in every branch ``readings_lines``
    writes (each kind of room, both scopes, a reading the work under review set or not, the late reviews, an
    unreadable store): they belong to the result review's contract (``tools.review_result.result_contract_words``)."""
    item = {"id": "⟨id⟩", "who": "⟨who⟩", "date": "⟨date⟩", "target": "⟨target⟩", "text": "⟨text⟩"}
    rooms = ("Main", "Project room ⟨room⟩", "conversation ⟨room⟩")
    return [*(_READINGS["head"].format(room=room) for room in rooms),
            *(_READINGS["reading"].format(**item, scope=scope, own=own)
              for scope in ("room", "global") for own in ("", _READINGS["own"])),
            *(_late_head(room) for room in rooms),
            *(_READINGS[key].format(id="⟨id⟩", date="⟨date⟩", path="⟨path⟩", sha="⟨sha⟩", text="⟨text⟩")
              for key in ("late", "late_unplaced", "late_unavailable")),
            _READINGS["room_gap"], _READINGS["unreadable"].format(error="⟨error⟩")]


def _accept_effective_claims(
    ctx: Any, contract: Dict[str, Any], drive_root: Any, task_id: str,
) -> tuple[list, str, Dict[str, Any]]:
    """Effective claims + provenance + the plan-history exhibit — ONE binder.

    Claims come from the pure seam (``contracts.task_contract.effective_acceptance_claims``)
    for the ingress contract; otherwise the LATEST plan revision's ``done_when`` binds,
    open objections or not (``plan_record.acceptance_view``); a task with only a v1/v2
    record binds the claims the old organ had selected (its closed wave, or an Advisory
    author selection) with legacy provenance. The exhibit carries the ACTUAL text of every
    revision's done_when, which revisions the council saw, the objections open now and —
    when ingress wins — the adopted promises. Generic lookup failures stay fail-soft; a
    recorded source that cannot be read raises ``PlanReviewSourceUnavailable`` instead of
    discarding known claims."""
    from ouroboros import plan_record
    from ouroboros.contracts.task_contract import effective_acceptance_claims
    from ouroboros.tools.plan_review_artifacts import PlanReviewSourceUnavailable

    claims, source = effective_acceptance_claims(contract)
    root = getattr(ctx, "budget_drive_root", None) or drive_root
    if not root or not str(task_id or ""):
        return claims, source, {}
    try:
        record = plan_record.load_plan_record(pathlib.Path(str(root)), str(task_id))
    except plan_record.PlanRecordInvalid as exc:
        raise PlanReviewSourceUnavailable(f"PLAN_RECORD_UNAVAILABLE: {exc}") from exc
    except Exception:
        return claims, source, {}
    legacy, legacy_error = plan_record.legacy_facts(pathlib.Path(str(root)), str(task_id))
    if legacy_error and plan_record.latest_revision(record) is None:
        # Never judge without the bar: an earlier-schema state (or the author plan it names) that cannot
        # be read, with no organ revision to bind instead, is a typed infrastructure failure.
        raise PlanReviewSourceUnavailable(f"PLAN_REVIEW_STATE_UNAVAILABLE: {legacy_error['source']}: {legacy_error['error']}")
    if not plan_record.engaged(record) and not legacy.get("engaged"):
        return claims, source, {}
    claims, source, exhibit = plan_record.acceptance_view(record, claims, legacy=legacy)
    if legacy_error:
        exhibit["legacy_unreadable"] = dict(legacy_error)  # the latest revision binds; the unread earlier state is named
    return claims, source, exhibit


def _owner_content_projection(content: Any) -> str:
    """Render owner text verbatim while replacing binary image payloads by refs."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    parts: List[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        block_type = str(block.get("type") or "")
        if block_type in {"text", "input_text"}:
            parts.append(str(block.get("text") or ""))
            continue
        if block_type in {"image", "image_url"}:
            raw = block.get("image_url") or block.get("source") or ""
            digest = hashlib.sha256(str(raw).encode("utf-8")).hexdigest()[:16]
            caption = str(block.get("_caption") or block.get("caption") or "").strip()
            parts.append(f"[image ref sha256:{digest}{'; caption=' + caption if caption else ''}]")
    return "\n".join(parts)


def renders_exactly(entry: Any, content: Any, drive_roots: Any, task_id: str) -> bool:
    """Whether ``content``, a corpus row recorded before ``words`` (#2941), is byte for byte the projection an earlier
    drain recorded for this exact mailbox ``entry``: its own text, then every image it rendered as a caption beside a
    block of verified pixels, composed again here by the drain's own composer from the task's own store. The text is
    never parsed. A moved store, changed or missing bytes, a manifest without captured identities, an error line or a
    failed composition proves nothing, so a mismatch stays a conflict. Composing a mailbox row writes nothing: only an
    inline image (``image_base64``/``image_source_ref``, never on such a row) would retain a copy, and is refused."""
    if not (isinstance(entry, dict) and isinstance(entry.get("text"), str) and isinstance(content, str)) or any(
            key in entry for key in ("image_base64", "image_source_ref")):
        return False
    from ouroboros.artifacts import resolve_attachment_manifest
    from ouroboros.context import build_incoming_user_content
    from ouroboros.context_budget import MAX_LIVE_IMAGE_BLOCKS

    for drive in drive_roots:
        try:
            rows = resolve_attachment_manifest(drive, task_id, entry)
            rendered = build_incoming_user_content(entry, drive, task_id)
        except Exception:  # noqa: BLE001 - a source this store cannot compose proves nothing
            continue
        if isinstance(rendered, list):  # the drain of that time wrote nothing for a picture past the limit
            rendered = rendered[:1 + 2 * MAX_LIVE_IMAGE_BLOCKS]
        images = rendered[1:] if isinstance(rendered, list) else []
        paired = len(images) >= 2 and len(images) % 2 == 0 and all(
            text.get("type") == "text" and image.get("type") == "image_url" and image.get("_caption") == text.get("text")
            for text, image in zip(images[::2], images[1::2]))
        verified = all(row.get("sha256") for row in rows if row.get("is_image") and row.get("status") == "staged")
        if paired and verified and _owner_content_projection(rendered) == content:
            return True
    return False


def captured_owner_corpus(result, container, gaps) -> list:
    """Read the retained capture and report its section gaps before comparing corpus identities."""
    malformed = "retained_owner_corpus_malformed"
    evidence = container(result, "review_evidence", dict, malformed)
    inputs = container(evidence, "task_inputs", dict, malformed)
    unavailable = container(inputs, "unavailable_sections", list, malformed)
    if any(not isinstance(section, str) for section in unavailable):
        gaps.append(malformed)
    if "owner_requirements_and_decisions" in unavailable:
        gaps.append("owner_corpus_capture_unavailable")
    return container(inputs, "owner_requirements_and_decisions", list, malformed)


def _accept_owner_directives(ctx: Any, drive_root: Any, task_id: str) -> List[Dict[str, Any]]:
    """Collect the task-local canonical owner corpus without semantic inference."""
    from ouroboros.answer_facts import accepted_answer_stamp, with_answer_limits
    from ouroboros.owner_source import legacy_form_variant

    rows: List[Dict[str, Any]] = []
    seen_ids: set[tuple] = set()
    seen_texts: set[str] = set()

    def add(source: str, content: Any, msg_id: str = "", origin: Any = None, reply_to: Any = None,
            exact: Any = ()) -> None:
        text = _owner_content_projection(content)
        if not text.strip() and not dict(exact).get("attachments"):
            return
        # One source is one row: an identified row repeats only a row of one of its ids (a mailbox msg_id, a chat
        # message's room and client id), never another message in the same words. Only ordinary anonymous text
        # repeats by words alone: an old form's host notice does not describe its typed values.
        client = str((origin or {}).get("client_message_id") or "")
        digest = (origin or {}).get("row_sha256")
        ids = {("row", digest)} if digest else set()
        if msg_id and not digest:
            ids.add(("msg", str(msg_id)))
        if client and not digest:
            ids.add(("client", str((origin or {}).get("chat_id") or ""), client))
        row = {"source": source, "content": text}
        if msg_id:
            row["msg_id"] = str(msg_id)
        # The typed origin the recorder already resolved (a task message's source task,
        # the sibling it was relayed from, an owner answer's card) travels with the row:
        # every reader of this one corpus sees a relayed proposal as such, without inferring it from the text.
        row.update({key: str(value) for key, value in (origin or {}).items() if value})
        if isinstance(reply_to, dict) and reply_to:  # the message these words reply to, never counted as them
            row["reply_to"] = dict(reply_to)
        row.update(exact)  # ``words``: the exact text a rendered row was delivered as, kept as its recorder wrote it
        if (variant := legacy_form_variant(row, named=bool(ids))) is not None:
            sightings = {(key, variant) for key in ids or {()}}
            if sightings & seen_ids:
                return
            seen_ids.update(sightings)
        elif ids & seen_ids or (not ids and text in seen_texts):
            return
        else:
            seen_texts.add(text)
        seen_ids.update(ids)
        if digest and msg_id:
            seen_ids.add(("msg", str(msg_id)))  # the exact mailbox may also be read by its delivery id
        rows.append(row)

    recorded = getattr(ctx, "_owner_directives", None)
    if isinstance(recorded, list):
        from ouroboros.safety_evidence import trusted_mail_kind
        for item in recorded:
            if isinstance(item, dict):
                facts = {key: item[key] for key in ("words", "ts", "received", "sent_at", "edited_at") if key in item} | accepted_answer_stamp(item, retained=True)
                if item.get("source") in {"initial_user", "origin_message"} and item.get("carried"):
                    facts["carried"] = True
                if item.get("attachments"):
                    from ouroboros.chat_uploads import stored_refs
                    facts["attachments"] = stored_refs(item["attachments"])
                mail_kind = trusted_mail_kind(item.get("mail_kind"), source=item.get("source"))
                add(
                    str(item.get("source") or "task_local"),
                    item.get("content"),
                    str(item.get("msg_id") or ""),
                    {**{key: item.get(key) for key in ("source_task_id", "relayed_from_task_id", "quiz_id",
                                                       "client_message_id", "chat_id", "row_sha256", "relay_source_root",
                                                       # a confirmed place row keeps its provider identity
                                                       "conversation_id", "message_id",
                                                       # a schedule's text keeps its schedule, field and supplier
                                                       "schedule_id", "field", "supplier", "supplier_task_id", "supplied_at")},
                     **({"mail_kind": mail_kind} if mail_kind else {})},
                    item.get("reply_to"), facts,
                )

    messages = getattr(ctx, "messages", None)
    # The task-local collector is canonical when PRESENT, even when its rows project
    # to nothing; transcript parsing is only a compatibility fallback for a context
    # that never recorded one, avoiding two physical copies of each turn. The
    # fallback labels state what they are — a transcript position, or a host
    # marker found in the text — never owner authority.
    if not isinstance(recorded, list) and isinstance(messages, list):
        first_user = True
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or str(message.get("role") or "") != "user":
                continue
            content = message.get("content")
            rendered = _owner_content_projection(content)
            if first_user:
                add("initial_text_transcript", content, f"transcript:{index}")
                first_user = False
            elif "[Message from my human]:" in rendered:
                add("transcript_marked_owner", content, f"transcript:{index}")

    if drive_root is not None and task_id:
        try:
            from ouroboros.owner_mailbox import KIND_CARD_INPUT, KIND_OWNER_TEXT, drain_owner_entries
            from ouroboros.owner_words import mailbox_owner_input
            from ouroboros.safety_evidence import mailbox_mail_kind

            for entry in drain_owner_entries(pathlib.Path(drive_root), task_id, seen_ids=set()):
                if (entry.get("kind") or KIND_OWNER_TEXT) in (KIND_OWNER_TEXT, KIND_CARD_INPUT):
                    item = mailbox_owner_input(drive_root, entry)
                    mail_kind = mailbox_mail_kind(entry, item)
                    add(item["source"], item["content"], str(entry.get("msg_id") or ""),
                        {**{key: item.get(key) for key in ("source_task_id", "quiz_id")},
                         **accepted_answer_stamp(item, retained=True),
                         **({"mail_kind": mail_kind} if mail_kind else {})},
                        item.get("reply_to"))
        except Exception:
            log.debug("Failed to collect owner mailbox for the owner corpus", exc_info=True)
    from ouroboros.owner_held_state import post_answer_context

    limits = post_answer_context(ctx)
    return [with_answer_limits(row, limits) for row in rows]
