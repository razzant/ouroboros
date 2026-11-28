"""Cold dispute inputs over the existing review ledger and attempt state.

One dispute per task (owner decision 6A, 09.10): every review record of this exact
task, from any checkout or repository, each keeping its own subject as attribution;
another task's records join only through an explicit comparison (``since_review``),
never as rounds. A caller that names a checkout reads that checkout's series alone.
Original responses live in the ledger's task sources; prompt packs are never
recursively inlined. This view records evidence, not new decisions or review authority.
"""
from __future__ import annotations

import copy
import json
import pathlib
from typing import Any


def _gap(reason: str, **source: Any) -> dict:
    return {"code": "REVIEW_HISTORY_SOURCE_UNAVAILABLE", "reason": reason, "source": source}


def _attempts(drive_root: Any, repo_root: Any, task_id: str, attempts_root: Any = None, unread: list | None = None,
              tasks: Any = ()) -> list:
    """This task's attempt rows: on the checkout ``repo_root`` names, or on every checkout of the task when it is
    ``None``. A task with its own data folder keeps its commit gate's rows there (``attempts_root``) and its
    ``review_change`` rows in the canonical folder: both are its history, joined as
    ``review_status_projection.with_canonical_change_attempts`` joins them (the canonical row wins an identity both
    folders hold, in the loader's own order; an identity names its checkout, so equal attempt numbers of two
    checkouts stay two rows). With ``unread``, a folder whose state cannot be read is named there and the other
    folder's rows stay; without it the failure is the caller's. ``tasks`` widens the exact task to the roots it
    continues (``_member_tasks``); one paid attempt is always looked up on its own task."""
    from ouroboros.review_state import _load_state_unlocked, make_repo_key
    from ouroboros.review_state_records import _attempt_identity_tuple, _attempt_order_key

    if drive_root is None or not task_id:
        return []
    key = make_repo_key(pathlib.Path(repo_root)) if repo_root is not None else None
    folders = [pathlib.Path(drive_root)]
    if attempts_root and pathlib.Path(attempts_root).resolve() != folders[0].resolve():
        folders.append(pathlib.Path(attempts_root))
    # Exact task/repository identity, never the lifecycle reader's legacy fallback
    # and never root_task_id (a sibling task's paid budget is not its dispute).
    rows: dict = {}
    for folder in folders:
        try:
            held = _load_state_unlocked(folder, strict_attempt_authority=True).attempts
        except (OSError, TypeError, ValueError) as exc:
            if unread is None:
                raise
            unread.append((folder if len(folders) > 1 else None, exc))
            continue
        for row in held:
            if (row.task_id in tasks if tasks else row.task_id == task_id) and (key is None or row.repo_key == key):
                rows.setdefault(_attempt_identity_tuple(row), row)
    return sorted(rows.values(), key=_attempt_order_key)


_MEMBERS: dict = {}  # (drive, task) -> the task and the roots it continues: proved once, at its admission
_MEMBERS_HELD = 16


def _member_tasks(drive_root: Any, task_id: str) -> tuple:
    """The tasks whose reviews are this task's one dispute: the task and the roots it continues, nearest first
    (``continuation_admission.continuation_ancestry``, the chain the paid review pool already follows), so a Continue
    successor's first panel and resident rows see the rounds its predecessors ran. A sibling or a child is never one;
    an unprovable hop ends the chain there."""
    key = (str(drive_root), task_id)
    if key not in _MEMBERS:
        try:
            from supervisor.continuation_admission import continuation_ancestry

            chain = tuple(continuation_ancestry(drive_root, task_id)) or (task_id,)
        except Exception:  # noqa: BLE001 -- an unreadable chain is this task alone, as the walk itself ends
            chain = (task_id,)
        while len(_MEMBERS) >= _MEMBERS_HELD:
            _MEMBERS.pop(next(iter(_MEMBERS)))
        _MEMBERS[key] = chain
    return _MEMBERS[key]


# Review records that belong to a task's change dispute: every ledger surface but the plan family's intentions.
_PLAN_SURFACES = frozenset({"intention"})
_TASK_RECORDS: dict = {}   # (drive, task) -> (index stamp, ids, parse gaps): one parse per change of its bytes
_TASK_RECORDS_HELD = 16


def task_record_ids(drive_root: Any, task_id: str) -> tuple[list, set]:
    """Every review record of this exact task in the ledger index, hot and rotated segments, oldest first, and the
    parse gaps of the segments read (``utils.iter_jsonl_objects``: a damaged row can hide a record named only there):
    one pass over the index (never the first page, never ``recent_records``, which also matches descendants),
    memoized with its gaps under ``review_ledger.index_stamp`` so the readers of one round share it and a partial
    read is never taken for a complete one. A missing index of a task without reviews is plain emptiness. A cold build
    finds here a record whose attempt row is gone; an ordinary update names its producing record instead."""
    from ouroboros import review_ledger

    if drive_root is None or not task_id:
        return [], set()
    key, stamp = (str(drive_root), task_id), review_ledger.index_stamp(drive_root)
    held = _TASK_RECORDS.get(key)
    if held is not None and held[0] == stamp:
        return list(held[1]), set(held[2])
    reasons: set = set()
    ids = [str(row["record_id"]) for row in reversed(review_ledger._index_rows(
        drive_root, task_id=task_id, exact_task=True, gap_reasons=reasons))
        if str(row.get("surface") or "") not in _PLAN_SURFACES]
    while len(_TASK_RECORDS) >= _TASK_RECORDS_HELD:
        _TASK_RECORDS.pop(next(iter(_TASK_RECORDS)))
    _TASK_RECORDS[key] = (stamp, tuple(ids), frozenset(reasons))
    return ids, reasons


def _source_text(drive_root: Any, task_id: str, source: dict, seen: dict, gaps: list) -> dict:
    from ouroboros.review_ledger import read_source

    if source.get("status") == "empty":
        return {"text": "", "source": source}
    ref = source.get("ref") or {}
    identity = ref.get("sha256")
    try:
        if source.get("status") != "retained" or not identity:
            raise ValueError("original text has no retained source")
        # Verify each address even when another source has identical contents.
        text = read_source(drive_root, task_id, source).decode("utf-8")
        if identity in seen:
            return {"source": source, "same_content_as": seen[identity]}
        seen[identity] = source
        return {"text": text, "source": source}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        gaps.append(_gap(str(exc), source_ref=source))
        return {"source": source, "unavailable": True}


def _author_decisions(drive_root: Any, record: dict, gaps: list) -> list:
    """Current and superseded explicit decisions, by immutable source identity."""
    from ouroboros.review_ledger import read_source

    author = record.get("author_decision") or {}
    ref, seen, rows = author.get("source_ref"), set(), []
    if not ref:
        return [author] if author else []
    while ref:
        identity = (ref.get("ref") or {}).get("sha256")
        if identity in seen:
            gaps.append(_gap("author decision source chain contains a cycle", source_ref=ref))
            break
        seen.add(identity)
        try:
            value = json.loads(read_source(drive_root, str(record.get("task_id") or ""), ref))
            if value.get("kind") != "review_author_decision" or value.get("record_id") != record["record_id"]:
                raise ValueError("author decision source identity mismatch")
            rows.append({**value["decision"], "source_ref": ref})
            ref = value.get("previous_source")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            gaps.append(_gap(str(exc), record_id=record["record_id"], source_ref=ref))
            break
    if not rows and author:
        rows.append(author)  # an unreadable source does not erase available recorded reasons
    return list(reversed(rows))


def _record_view(drive_root: Any, record: dict, seen: dict, gaps: list) -> dict:
    from ouroboros.review_ledger import seat_text_source

    rid, task_id = record["record_id"], str(record.get("task_id") or "")
    brief = record.get("brief") or {}
    view = {"review_record_id": rid, "revision": record.get("revision"), "surface": record.get("surface"),
            "subject": copy.deepcopy(record.get("subject") or {}), "verdict": copy.deepcopy(record.get("verdict") or {}),
            "commit_message": str(brief.get("goal") or ""), "state": record.get("state"),
            "brief": {k: copy.deepcopy(brief[k]) for k in ("goal", "scope", "author_questions") if k in brief},
            "critical": [], "advisory": [], "reviewers": [],
            "author_decisions": _author_decisions(drive_root, record, gaps)}
    for row in record.get("rows") or []:
        # The seat's answer, else its failure or pending note; the source's role says which.
        response = seat_text_source(row)
        seat = {k: copy.deepcopy(row[k]) for k in ("seat_id", "parts", "status", "answers", "requested", "effective") if k in row}
        if response:
            seat["response"] = _source_text(drive_root, task_id, response, seen, gaps)
        elif row.get("status") not in {"not_dispatched", "skipped", "pending"}:
            gaps.append(_gap("reviewer response source binding is absent", record_id=rid, seat_id=row.get("seat_id")))
        view["reviewers"].append(seat)
    inputs = brief.get("dispute_input")
    if isinstance(inputs, dict):
        if inputs.get("rebuttal"):
            view["author_rebuttal"] = _source_text(drive_root, task_id, inputs["rebuttal"], seen, gaps)
        gaps.extend(copy.deepcopy(inputs.get("gaps") or []))
    else:
        gaps.append(_gap("legacy record has no dispute-input binding; earlier links/rebuttal are unknown", record_id=rid))
    return view


def _series_class(surface: Any) -> str:
    """The records a record can succeed: the code surfaces (``_CHANGE_SURFACES``) one another, any other surface (a
    result, a skill, a whole-system report) only its own kind."""
    return "code" if surface in _CHANGE_SURFACES else str(surface or "")


def _checkout(record: dict) -> str:
    from ouroboros.review_state import make_repo_key

    root = (record.get("subject") or {}).get("root")
    return make_repo_key(pathlib.Path(root)) if root else ""


def review_dispute_history(history: Any = (), *, drive_root: Any, repo_root: Any, task_id: str,
                           previous_records: list | None = None, exclude_record_id: str = "",
                           attempts_root: Any = None, include_records: Any = (), discover: bool = False,
                           series_root: Any = None, series_surface: str = "change") -> dict:
    """One shared projection/index for packet, native, session and retrieving briefs and the author's view.

    ``repo_root=None`` is the task's one dispute (the task and the roots it continues, ``_member_tasks``): every
    record bound to an attempt of it on any checkout,
    the records ``include_records`` names (a producer's own record, the records already resident) and, with
    ``discover``, every record of this exact task in the ledger index (``task_record_ids``); each record keeps its
    own subject. A ``repo_root`` reads that checkout's series alone. ``previous_records`` pins a saved packet's
    inputs. A record is current until a later record of its series (``_series_class``: code reviews one another,
    any other kind its own) names it in ``previous_records``: seeing a record demotes nothing, and a result, skill
    or system record shown beside a code dispute is attributed background no code record makes historical. Links
    survive heavy-payload retirement; a legacy missing link remains a gap beside whatever the attempt still knows.
    Records, sources and ``review_change`` attempt rows are the canonical folder's (``drive_root``);
    ``attempts_root`` names the task's own data folder, where the commit gate writes its attempt rows, read beside
    them when it is another folder. ``series_root`` (a new wave's preparation, of kind ``series_surface``) adds
    ``series_heads``: the heads of that checkout's own series, whichever entrance found them (an attempt, the index,
    a name), and ``presented_records``, the records shown.
    """
    if isinstance(history, dict) and history.get("kind") == "review_dispute_history":
        return copy.deepcopy(history)
    rounds, gaps, seen_text, records, done, visiting = [], [], {}, {}, set(), set()
    unread: list = []
    tasks = _member_tasks(drive_root, task_id) if repo_root is None and drive_root is not None and task_id else (task_id,)
    try:
        attempts = _attempts(drive_root, repo_root, task_id, attempts_root, unread, tasks=tasks)
    except (OSError, TypeError, ValueError) as exc:
        attempts, unread = [], [(None, exc)]
    gaps.extend(_gap(f"attempt bindings could not be read ({type(exc).__name__})", task_id=task_id,
                     **({"folder": str(folder)} if folder else {})) for folder, exc in unread)
    if previous_records is not None:
        ids = list(previous_records)
    else:
        found = [row.review_record_id for row in attempts if row.review_record_id]
        if repo_root is None:
            found += [str(rid) for rid in include_records or () if rid]
            if discover:
                try:
                    listed, reasons = [], set()
                    for member in tasks:
                        ids_of, gaps_of = task_record_ids(drive_root, member)
                        listed, reasons = [*ids_of, *listed], reasons | gaps_of  # the earliest root's rounds first
                    found += listed
                    if reasons:  # a damaged row may hide a record named only there: stated, never taken as complete
                        gaps.append(_gap("the review ledger index was read in part (" + ", ".join(sorted(reasons))
                                         + "): a record named only in a damaged row is missing here", task_id=task_id))
                except (OSError, TypeError, ValueError) as exc:
                    gaps.append(_gap(f"the review ledger index could not be read ({type(exc).__name__})", task_id=task_id))
        ids = [rid for rid in dict.fromkeys(found) if rid != exclude_record_id]
    stack = [(rid, False) for rid in reversed(ids)]
    while stack:
        rid, expanded = stack.pop()
        if expanded:
            visiting.discard(rid)
            done.add(rid)
            rounds.append(_record_view(drive_root, records[rid], seen_text, gaps))
            continue
        if rid in visiting:
            gaps.append(_gap("review record history contains a cycle", record_id=rid))
            continue
        if rid in done:
            continue
        try:
            from ouroboros.review_ledger import load_record
            record = load_record(drive_root, rid)
            if not record:
                raise ValueError("known review record is unavailable")
            if record.get("task_id") not in tasks or (repo_root is not None and pathlib.Path(
                    (record.get("subject") or {}).get("root") or "").resolve() != pathlib.Path(repo_root).resolve()):
                raise ValueError("review record task/checkout identity does not match")
            records[rid] = record
            prior = ((record.get("brief") or {}).get("dispute_input") or {}).get("previous_records") or []
            visiting.add(rid)
            stack.append((rid, True))
            stack.extend((p, False) for p in reversed(prior))
        except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
            gaps.append(_gap(str(exc), record_id=rid))
            done.add(rid)
    if previous_records is None:
        views = {view["review_record_id"]: view for view in rounds}
        for row in attempts:
            if row.review_record_id == exclude_record_id and exclude_record_id:
                continue
            if row.review_record_id in records:
                if row.author_disposition:
                    view = views[row.review_record_id]
                    if row.author_disposition not in view["author_decisions"]:
                        view["author_decisions"].append(copy.deepcopy(row.author_disposition))
                continue
            if not (row.paid or row.critical_findings or row.advisory_findings or row.author_disposition or row.triad_raw_results):
                continue
            # Across checkouts attempt numbers repeat: a task-wide round names its checkout.
            checkout = {"checkout": row.repo_key} if repo_root is None else {}
            gaps.append(_gap("attempt has no readable review-record binding", task_id=task_id, attempt=row.attempt,
                             tool_name=row.tool_name, record_id=row.review_record_id, **checkout))
            rounds.append({"attempt": row.attempt, "commit_message": row.commit_message,
                "subject": {"snapshot_hash": row.snapshot_hash, "binding": row.pre_review_fingerprint, **checkout},
                "critical": copy.deepcopy(row.critical_findings), "advisory": copy.deepcopy(row.advisory_findings),
                "author_decisions": [copy.deepcopy(row.author_disposition)] if row.author_disposition else [],
                "legacy_responses": [{k: copy.deepcopy(v) for k, v in raw.items() if k in
                    {"slot_id", "model", "model_id", "status", "text", "raw_text", "findings", "items"}}
                    for raw in row.triad_raw_results if isinstance(raw, dict)]})
    rounds.extend(copy.deepcopy(list(history or [])))
    # A record succeeds only its own series' kind: a link an older wave wrote across kinds demotes nothing.
    referenced = {p for record in records.values()
                  for p in ((record.get("brief") or {}).get("dispute_input") or {}).get("previous_records") or []
                  if p in records and _series_class(records[p].get("surface")) == _series_class(record.get("surface"))}
    heads = [rid for rid in dict.fromkeys(r.get("review_record_id") for r in rounds) if rid in records
             and rid not in referenced]
    from ouroboros.review_doctrine import history_author_fields

    decision_rows = []
    for row in rounds:
        identity = {k: row[k] for k in ("review_record_id", "revision", "attempt", "subject") if k in row}
        role = ("current" if row.get("review_record_id") in heads else "historical")
        if row.get("state") != "settled":
            role = "open"
        for seat in row.get("reviewers") or []:
            for part, answer in (seat.get("answers") or {}).items():
                decision_rows.append({**identity, "decision_kind": "review_part", "seat_id": seat.get("seat_id"), "part": part,
                    "history_role": role if answer.get("status") == "responded" else "open",
                    "source": (seat.get("response") or {}).get("source"),
                    "remark": answer.get("items") or answer.get("findings") or answer.get("summary"),
                    "status": {"recorded_verdict": answer.get("verdict"), "response_status": answer.get("status")},
                    "reason": copy.deepcopy(answer)})
        for decision in row.get("author_decisions") or []:
            decision_rows.append({**identity, "decision_kind": "author_decision",
                                  "history_role": "open" if decision.get("disposition") in {"partial", "deferred"} else role,
                                  **history_author_fields(decision)})
    from ouroboros.review_history_view import canonical_decision_projection
    result = canonical_decision_projection({"kind": "review_dispute_history", "status": "source_unavailable" if gaps else "complete",
            "rounds": rounds, "decision_rows": decision_rows, "gaps": gaps, "record_heads": heads})
    if series_root is not None:
        from ouroboros.review_state import make_repo_key

        key, kind = make_repo_key(pathlib.Path(series_root)), _series_class(series_surface)
        result["series_heads"] = [rid for rid in heads if rid != exclude_record_id
                                  and _series_class(records[rid].get("surface")) == kind and _checkout(records[rid]) == key]
        result["presented_records"] = [rid for rid in dict.fromkeys(r.get("review_record_id") for r in rounds)
                                       if rid in records]  # shown, in order; a failed read is its gap
    return result


def retain_author_decision(drive_root: Any, record: dict, decision: dict) -> dict:
    """Retain superseded author reasons on the existing record's source chain."""
    from ouroboros.review_ledger import retain_text_source

    previous = record.get("author_decision") or {}
    prior = previous.get("source_ref")
    if previous and not prior:
        prior = retain_author_decision(drive_root, {**record, "author_decision": None}, previous)["source_ref"]
    value = {"kind": "review_author_decision", "record_id": record["record_id"],
             "decision": decision, "previous_source": prior}
    ref = retain_text_source(drive_root, str(record.get("task_id") or ""), record_id=record["record_id"],
        seat_id="author", role="author_decision", text=json.dumps(value, ensure_ascii=False, sort_keys=True))
    return {**decision, "source_ref": ref}


def _paid_view(drive: Any, rid: str, inputs: dict, supplied: Any, *, root: Any, task: str, own: Any) -> dict:
    """What a paid wave's seats were given, read from its retained briefs (each seat's whole brief, the earlier rounds
    in it) and never from today's records: a later author decision, answer or selection stays out of a rejoin. A wave
    whose briefs are not retained is read again as it was prepared, its pinned records (the records it presented, or
    before that field its own checkout's series), beside the gap that says so (BIBLE P1)."""
    from ouroboros.review_ledger import load_record

    gaps: list = []
    try:
        record = (load_record(drive, rid) if rid else None) or {}
    except (OSError, ValueError) as exc:
        record = {}
        gaps.append(_gap(f"the paid wave's record could not be read ({type(exc).__name__})", record_id=rid))
    briefs = []
    for row in record.get("rows") or []:
        prompt = next((s for s in row.get("source_refs") or [] if isinstance(s, dict) and s.get("role") == "prompt"), None)
        if prompt is not None and prompt.get("status") == "retained":
            briefs.append({"seat_id": row.get("seat_id"), "parts": row.get("parts"), "source": copy.deepcopy(prompt)})
        elif row.get("status") not in {"not_dispatched", "skipped"}:
            gaps.append(_gap("the brief this paid seat was given is not retained", record_id=rid, seat_id=row.get("seat_id")))
    if briefs:
        return {"kind": "review_dispute_history", "status": "source_unavailable" if gaps else "complete", "rounds": [],
                "decision_rows": [], "gaps": gaps, "record_heads": [], "paid_briefs": briefs}
    gaps.append(_gap("this paid wave's briefs are not retained: its earlier rounds are read again as recorded now",
                     record_id=rid))
    presented = inputs.get("presented_records")
    history = review_dispute_history(supplied, drive_root=drive, repo_root=None if isinstance(presented, list) else root,
                                     task_id=task, attempts_root=own, previous_records=presented if isinstance(
                                         presented, list) else inputs.get("previous_records", []))
    history["gaps"].extend(gaps)
    return history


def prepare_history(ctx: Any, frozen: Any, rebuttal: str) -> dict:
    """Bind the history actually prepared, and exact rebuttal, before dispatch.

    The seats are shown the task's one dispute (every record of this task, any checkout); ``dispute_input`` pins
    what they saw (``presented_records``) apart from what this wave succeeds (``previous_records``: the heads of
    this checkout's own series, as before), and the automatic Git comparison uses those heads and the author's
    named review alone. A rejoin reports what the paid seats were given (``_paid_view``: their retained briefs, else
    the pinned records read again beside a gap) and keeps the saved input, its comparison and the operation's
    identity. Commit already has an attempt row here; review_change binds this
    same value in its wave facts (its paid attempt does not exist until physical dispatch). Neither path creates an
    attempt or changes custody/paid accounting, and the paid identities never hash the presented list.
    """
    from ouroboros.review_ledger import ledger_root, load_record, retain_text_source
    from ouroboros.review_state import make_repo_key, update_state

    root = frozen.spec.root if frozen is not None else getattr(ctx, "repo_dir", None)
    drive, task = ledger_root(ctx), str(getattr(ctx, "task_id", "") or "")
    own = getattr(ctx, "drive_root", None)  # the commit gate's attempt rows live in the task's own data folder
    rid = str(getattr(ctx, "_current_review_record_id", "") or "")
    number = int(getattr(ctx, "_current_review_attempt_number", 0) or 0)
    tool = str(getattr(ctx, "_current_review_tool_name", "") or "commit_reviewed")
    inputs, source_gaps = None, []
    reconcile = bool(getattr(ctx, "_review_reconcile_only", False))
    if reconcile:
        try:
            saved = load_record(drive, rid) if rid else None
            inputs = ((saved or {}).get("brief") or {}).get("dispute_input")
            if inputs is None:
                prior = next((a for a in _attempts(drive, root, task, own) if a.attempt == number and a.tool_name == tool), None)
                inputs = getattr(prior, "review_input", None) or None
        except (OSError, TypeError, ValueError) as exc:
            source_gaps.append(_gap(f"saved paid inputs could not be read ({type(exc).__name__})", record_id=rid))
        if inputs is None:
            source_gaps.append(_gap("paid wave has no saved dispute-input binding", record_id=rid))
            inputs = {"previous_records": [], "gaps": source_gaps}
    supplied = getattr(ctx, "_review_history", ())
    surface = {"commit_reviewed": "commit_gate", "review_result": "result", "review_skill": "skill"}.get(
        tool, str(getattr(getattr(frozen, "spec", None), "surface", "") or "change"))  # the kind this wave records
    if inputs is None:  # a new wave: the task's whole dispute, found cold
        history = review_dispute_history(supplied, drive_root=drive, repo_root=None, task_id=task, exclude_record_id=rid,
                                         attempts_root=own, discover=True, series_root=root, series_surface=surface)
    else:  # a rejoin: what its seats were given, from their retained briefs
        history = _paid_view(drive, rid, inputs, supplied, root=root, task=task, own=own)
    heads, presented = history.pop("series_heads", []), history.pop("presented_records", [])
    if inputs is None:
        source = retain_text_source(drive, task, record_id=rid or str(getattr(ctx, "_current_review_retry_key", "") or "preparation"),
                                    seat_id="author", role="rebuttal", text=rebuttal)
        inputs = {"previous_records": heads, "presented_records": presented, "rebuttal": source, "gaps": []}
        comparison = subject_comparison(ctx, frozen, heads if _series_class(surface) == "code" else [],
                                        named=str(getattr(ctx, "_review_since", "") or ""))  # a Git delta: code alone
        if comparison:
            inputs["comparison"] = comparison
        if source.get("status") == "unavailable":
            inputs["gaps"].append(_gap("author rebuttal retention failed", source_ref=source))
        if number and task and root:
            def bind(state: Any) -> None:
                rows = state.filter_attempts(repo_key=make_repo_key(pathlib.Path(root)), task_id=task, tool_name=tool, attempt=number)
                for row in rows:
                    row.review_input = copy.deepcopy(inputs)
            try:
                update_state(pathlib.Path(ctx.drive_root), bind)
            except (OSError, TypeError, ValueError) as exc:
                inputs["gaps"].append(_gap(f"attempt input binding failed ({type(exc).__name__})", attempt=number))
    history["gaps"].extend(copy.deepcopy(inputs.get("gaps") or []))
    if history["gaps"]:
        history["status"] = "source_unavailable"
    if inputs.get("comparison"):  # a rejoin restores the frozen comparison, never a new one
        history["comparison"] = copy.deepcopy(inputs["comparison"])
    ctx._review_dispute_history, ctx._review_dispute_input = history, inputs
    return history


_COMPARED_ANCHORS = 4    # earlier reviews whose delta is computed; later ones are named, not compared
_LISTED_PATHS = 40       # changed paths listed per anchor; the count covers the rest
_EXCERPT_CHARS = 2500    # diff excerpt bound per anchor (a disclosed cut)
_EXCERPTS = 2            # changed anchors that carry an excerpt
_CHANGE_SURFACES = ("commit_gate", "change", "preflight")


def _current_subject(ctx: Any, frozen: Any) -> dict:
    """The subject under review: the frozen one, else the gate's live staged index; its
    surface is the one its record will carry (the gate's ``commit_gate``)."""
    from ouroboros.tools.review_subject import _real_index_tree, _rev_parse, _tree_delta_name_status

    surface = ("commit_gate" if str(getattr(ctx, "_current_review_tool_name", "") or "") == "commit_reviewed"
               else str(getattr(getattr(frozen, "spec", None), "surface", "") or "change"))
    if frozen is not None:
        return {"root": str(frozen.spec.root), "kind": str(frozen.spec.kind), "base": str(frozen.parent_sha),
                "head": str(frozen.spec.head or ""), "tree": str(frozen.tree_sha), "surface": surface,
                "touched": {path for _status, path in frozen.name_status}}
    root = str(getattr(ctx, "repo_dir", "") or "")
    base = _rev_parse(root, "HEAD^{commit}")
    tree = _real_index_tree(root)
    return {"root": root, "kind": "index", "base": base, "head": "", "tree": tree, "surface": surface,
            "touched": {path for _status, path in _tree_delta_name_status(root, base, tree)}}


def _same_repository(ctx: Any, earlier: str, current: str) -> bool:
    """The named record's checkout is this repository: the same directory, the same
    host copy provenance, or a linked checkout of the same Git object store."""
    from ouroboros.tools.review_change_custody import paid_repo_key
    from ouroboros.workspace_copies import same_directory, source_is_system_repo

    if not earlier:
        return False
    if same_directory(earlier, current):
        return True
    try:
        if paid_repo_key(ctx, earlier) == paid_repo_key(ctx, current):
            return True
    except (OSError, ValueError):
        pass
    return pathlib.Path(earlier).is_dir() and source_is_system_repo(earlier, current)


def _anchor(ctx: Any, drive: Any, rid: str, now: dict, *, named: bool, excerpt: bool) -> dict:
    """One earlier review against the current subject (``subject_comparison``)."""
    from ouroboros.review_ledger import load_record
    from ouroboros.tools.review_binary_context import StagedDiffUnavailable
    from ouroboros.tools.review_subject import _git_bytes, _tree_delta_diff, _tree_delta_name_status
    from ouroboros.utils import truncate_within_limit
    from ouroboros.workspace_copies import same_directory

    anchor: dict = {"review_record_id": rid, "named": named}
    try:
        record = load_record(drive, rid)
    except (OSError, ValueError) as exc:
        return {**anchor, "relation": "unavailable", "reason": f"the record is unreadable ({type(exc).__name__})"}
    if not record:
        return {**anchor, "relation": "unavailable", "reason": "no such review record in this installation's ledger"}
    subject = record.get("subject") or {}
    anchor.update(surface=record.get("surface"), state=record.get("state"),
                  verdict=(record.get("verdict") or {}).get("aggregate"),
                  author_disposition=(record.get("author_decision") or {}).get("disposition") or "",
                  subject={key: subject.get(key) for key in ("root", "kind", "base", "head", "tree_sha")})
    old_tree, old_base, root = str(subject.get("tree_sha") or ""), str(subject.get("base") or ""), now["root"]
    if record.get("surface") not in _CHANGE_SURFACES or not old_tree:
        return {**anchor, "relation": "unavailable", "reason": "not a change review with a recorded tree"}
    if named and not _same_repository(ctx, str(subject.get("root") or ""), root):
        return {**anchor, "relation": "unavailable", "reason": "the named review is of another repository, or of a "
                "checkout no longer linked to this one"}
    if _git_bytes(root, ["cat-file", "-e", f"{old_tree}^{{tree}}"])[0] != 0:
        return {**anchor, "relation": "unavailable", "reason": f"its tree {old_tree} is not readable in {root}"}
    # The subject's identity is more than its bytes: equal trees judged as another kind, head,
    # surface, checkout or base were another subject, and are never called the same one.
    differs = [key for key, value in (("kind", now["kind"]), ("head", now["head"]))
               if str(subject.get(key) or "") != value]
    differs += [key for key, same in (("surface", record.get("surface") == now["surface"]),
                                      ("checkout", same_directory(subject.get("root"), root))) if not same]
    if old_tree == now["tree"]:
        differs += [] if old_base == now["base"] else ["base"]
        return {**anchor, "relation": "same_tree_other_subject" if differs else "same_subject", "differs": differs}
    try:
        limit = None
        if old_base != now["base"]:
            moved = {"from": old_base, "to": now["base"]}
            if old_base and _git_bytes(root, ["cat-file", "-e", f"{old_base}^{{commit}}"])[0] == 0:
                moved["upstream_paths"] = len(_tree_delta_name_status(root, old_base, now["base"]))
                limit = now["touched"] | {path for _status, path in _tree_delta_name_status(root, old_base, old_tree)}
            else:
                moved["unavailable"] = "the earlier base is not readable here: upstream changes are not separated"
            anchor["base_moved"] = moved
        rows = [row for row in _tree_delta_name_status(root, old_tree, now["tree"]) if limit is None or row[1] in limit]
        anchor.update(relation="changed", differs=differs, changed_count=len(rows),
                      changed=[f"{status}\t{path}" for status, path in rows[:_LISTED_PATHS]],
                      limited_to_touched=limit is not None, full_delta=f"git diff {old_tree} {now['tree']}")
        if excerpt and rows:
            text = _tree_delta_diff(root, old_tree, now["tree"], 1, [path for _status, path in rows[:_LISTED_PATHS]])
            anchor.update(excerpt=truncate_within_limit(text, _EXCERPT_CHARS), excerpt_chars=len(text))
    except (StagedDiffUnavailable, OSError) as exc:
        anchor.update(relation="unavailable", reason=f"the delta could not be read ({exc})")
    return anchor


def subject_comparison(ctx: Any, frozen: Any, heads: list, *, named: str = "") -> dict:
    """What changed since earlier reviews, frozen into the dispute input before dispatch.

    Anchors: every head of this checkout's own series (``series_heads``, the same subject
    included; a record of another checkout in the task's dispute earns no comparison) and the
    review the author named (``since_review``: any task or copy of this repository). Each keeps
    the earlier record's identity, surface, state and verdict label (which covered its own
    bytes only) apart from the author's recorded
    disposition, and its relation to the current subject: ``same_subject`` (same checkout,
    kind, base, head, tree and surface), ``same_tree_other_subject`` (equal bytes judged as
    another subject, ``differs`` naming how), ``changed`` (paths and a bounded excerpt; a
    moved base is stated apart and the delta limited to paths either subject changed) or
    ``unavailable`` with its reason. The whole subject stays under review: nothing here is
    a verdict, a review scope or a reuse identity. ``{}`` when there is nothing to compare."""
    from ouroboros.review_ledger import ledger_root

    order = list(dict.fromkeys([*([named] if named else []), *(str(rid) for rid in heads or [] if rid)]))
    if not order:
        return {}
    try:
        now = _current_subject(ctx, frozen)
    except Exception as exc:  # noqa: BLE001 -- a comparison gap, never a failed review
        return {"anchors": [], "gap": f"the current subject could not be identified ({type(exc).__name__}: {exc})",
                "named": named}
    drive, anchors, excerpts = ledger_root(ctx), [], 0
    for rid in order[:_COMPARED_ANCHORS]:
        try:
            anchor = _anchor(ctx, drive, rid, now, named=rid == named, excerpt=excerpts < _EXCERPTS)
        except Exception as exc:  # noqa: BLE001 -- brief material: a stated gap, never a failed wave
            anchor = {"review_record_id": rid, "named": rid == named, "relation": "unavailable",
                      "reason": f"the comparison could not be computed ({type(exc).__name__})"}
        excerpts += int(bool(anchor.get("excerpt")))
        anchors.append(anchor)
    return {"anchors": anchors, "not_compared": order[_COMPARED_ANCHORS:],
            "current": {key: now[key] for key in ("root", "kind", "base", "head", "tree", "surface")}}


def render_comparison(comparison: Any) -> str:
    """The seats' text of a frozen comparison: identical for packet and retrieving seats."""
    if not isinstance(comparison, dict) or not (comparison.get("anchors") or comparison.get("gap")):
        return ""
    lines = ["", "### Change since earlier reviews (host-computed; not a verdict, not a review scope)", "",
             "The whole current subject is under review. Each earlier verdict below covered only its own "
             "bytes and carries nothing over; an author disposition is the author's choice, not a reviewer verdict."]
    if comparison.get("gap"):
        lines.append(f"- Comparison unavailable: {comparison['gap']}.")
    for anchor in comparison.get("anchors") or []:
        old = anchor.get("subject") or {}
        head = (f"- Review {anchor.get('review_record_id')} ("
                + ("named by the author" if anchor.get("named") else "bound earlier in this task on this checkout")
                + (f"; surface {anchor.get('surface')}, state {anchor.get('state')}, verdict "
                   f"{anchor.get('verdict') or 'none'}" if anchor.get("surface") else "")
                + (f", author disposition {anchor['author_disposition']}" if anchor.get("author_disposition") else "")
                + (f"; its subject: {old.get('kind')} of {old.get('root')}, base {old.get('base')}, "
                   f"tree {old.get('tree_sha')}" if old else "") + "):")
        relation = anchor.get("relation")
        differs = f" (also differs: {', '.join(anchor['differs'])})" if anchor.get("differs") else ""
        if relation == "same_subject":
            body = ["  SAME SUBJECT: the same checkout, kind, base, head, tree and review surface; only the brief "
                    "or intent can differ."]
        elif relation == "same_tree_other_subject":
            body = [f"  SAME TREE, ANOTHER SUBJECT (differs: {', '.join(anchor.get('differs') or [])}): identical "
                    "bytes judged as another subject; nothing of that review carries over."]
        elif relation == "changed":
            moved = anchor.get("base_moved") or {}
            body = [f"  CHANGED: {anchor.get('changed_count')} paths differ"
                    + (", limited to paths either subject changed" if anchor.get("limited_to_touched") else "")
                    + f"{differs}: " + json.dumps(anchor.get("changed") or [])
                    + (f" (+{anchor['changed_count'] - len(anchor['changed'])} more)"
                       if anchor.get("changed_count", 0) > len(anchor.get("changed") or []) else "") + "."]
            if moved:
                body.append(f"  Base moved from {moved.get('from')} to {moved.get('to')}: "
                            + (f"{moved['upstream_paths']} upstream paths, not listed above."
                               if "upstream_paths" in moved else str(moved.get("unavailable") or "") + "."))
            body.append(f"  Full delta, for a seat that can read this repository: {anchor.get('full_delta')}.")
            if anchor.get("excerpt"):
                body += [f"  Delta excerpt ({anchor.get('excerpt_chars')} chars in full):",
                         *("    | " + line for line in str(anchor["excerpt"]).splitlines())]
        else:
            body = [f"  UNAVAILABLE: {anchor.get('reason') or 'no comparison'}; nothing is claimed unchanged."]
        lines += [head, *body]
    if comparison.get("not_compared"):
        lines.append("- Not compared (beyond the first " f"{_COMPARED_ANCHORS}): " + ", ".join(comparison["not_compared"]) + ".")
    return "\n".join(lines) + "\n"


def wave_history_input(drive_root: Any, facts: dict, subject: dict, record_id: str) -> dict:
    """Read the preparation binding at the existing ledger producer seam; the commit gate names in
    ``attempts_root`` the task's own data folder, which holds its attempt rows."""
    direct = facts.get("dispute_input")
    if isinstance(direct, dict):
        return copy.deepcopy(direct)
    retry = str(facts.get("retry_key") or (facts.get("structured") or {}).get("retry_key") or "")
    task, root, own = str(facts.get("task_id") or ""), subject.get("root"), facts.get("attempts_root") or None
    try:
        number, tool = facts.get("attempt"), facts.get("tool_name")
        rows = [a for a in (_attempts(drive_root, root, task, own) if root is not None else [])  # a subject's own checkout
                if (not retry or a.review_retry_key == retry) and (not tool or a.tool_name == tool)]
        candidates = [a for a in rows if record_id and a.review_record_id == record_id]
        if not candidates and tool and number:
            candidates = [a for a in rows if not a.review_record_id and a.attempt == number]
        inputs = [a.review_input for a in candidates if a.review_input]
        if inputs and all(bound == inputs[0] for bound in inputs):
            return copy.deepcopy(inputs[0])
        return {"previous_records": [], "gaps": [  # never heads rebuilt after dispatch: not what the seats were given
            _gap("wave preparation has no exact dispute-input binding", record_id=record_id)]}
    except (OSError, TypeError, ValueError) as exc:
        return {"previous_records": [], "gaps": [_gap(
            f"wave input binding could not be read ({type(exc).__name__})", record_id=record_id)]}


def _needs_original_run_answer(seat, raw=None):
    """Explicit history reads can fill a source gap, never recompute the seat's recorded verdict."""
    from ouroboros.review_ledger import seat_open

    held = seat.get("original_run_answer") or {}
    earlier = (held.get("earlier_assistant_output") or {}) if isinstance(held, dict) else {}
    if seat.get("operation_id") and earlier.get("retry") == "transient":
        return True
    evidence = ((raw or {}).get("usage") or {}).get("verdict_provenance") or {}
    if (seat.get("operation_id") and not held
            and (evidence.get("earlier_transcript_gap") or evidence.get("earlier_transcript_unknown"))):
        return True  # only the exact checkpoint can distinguish a retryable gap from a lasting one
    return bool(seat.get("operation_id") and (not held or isinstance(held, dict) and _unavailable(held)) and (
        seat.get("failure_code") == "provider_outcome_unknown" or (
            (seat.get("requested") or {}).get("route") == "agent_session"
            and (seat_open(seat) or seat.get("status") in {"error", "empty", "unanswered"}))))


_RUN_ANSWER_ROLE = "redacted_run_answer"  # a delivered final answer, kept as the masked copy it is
_EARLIER_ANSWER_ROLE = "redacted_earlier_assistant_output"  # its earlier assistant output, kept the same way


def _unavailable(answer):
    return answer.get("provenance") == "unavailable"


def _comparable(answer):
    """An answer's facts with its earlier answer named by its words, not by its text or the source that text became."""
    earlier = answer.get("earlier_assistant_output") if isinstance(answer, dict) else None
    if not isinstance(earlier, dict):
        return answer
    return {**answer, "earlier_assistant_output": {k: v for k, v in earlier.items() if k not in ("text", "source")}}


def retain_original_run_answers(ctx, attempt, record, result):
    """Append only separately attested native output, already masked by its reader, as the masked copy it is
    (``review_session_custody.answer_words``: the source's bytes are never confirmed); a run that kept only a preview
    leaves a named gap and no words. An earlier assistant output is kept beside it as its own masked source, or as its
    named gap; a source that could not be retained establishes nothing, so a later collection tries again. The record
    must bind this attempt: a commit gate's by the gate's staged binding, any other wave's by its frozen subject. The
    review decision keeps its own sources and quorum."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_operation import retained_original_run_answer

    drive = ledger.ledger_root(ctx)
    subject = result.get("subject") or {}
    fingerprints = record.get("fingerprints") or {}
    retry = fingerprints.get("retry_key") or attempt.review_retry_key
    contract = fingerprints.get("review_contract") or attempt.review_contract_fingerprint
    root_task = record.get("root_task_id") or attempt.root_task_id
    binding, recorded = str(attempt.pre_review_fingerprint or ""), str(fingerprints.get("binding") or "")
    bound = recorded == binding if record.get("surface") == "commit_gate" else (
        subject.get("diff_sha") == binding and recorded in ("", binding))
    if (not all((binding, retry, contract, root_task)) or not bound
            or any(saved and saved != exact for saved, exact in (
                (attempt.review_retry_key, retry), (attempt.review_contract_fingerprint, contract),
                (attempt.root_task_id, root_task)))):
        return None
    task, rid = attempt.task_id, result["record_id"]
    roster = {}
    for row in attempt.triad_raw_results or []:
        if isinstance(row, dict):
            roster.setdefault(row.get("slot_id") or row.get("slot"), []).append(row)
    found = {}
    for seat in result["rows"]:
        if not seat.get("operation_id"):
            continue
        sid, operation = seat["seat_id"], seat["operation_id"]
        matching = [r for r in roster.get(sid, []) if r.get("operation_id") == operation]
        if sid in roster and len(matching) != 1:
            continue
        raw = matching[0] if matching else {"slot_id": sid, "operation_id": operation}
        if not _needs_original_run_answer(seat, raw):
            continue
        try:
            answer = retained_original_run_answer(drive, task_id=task, surface="multi_model_review", row=raw,
                                                  retry_key=retry, root_task_id=root_task, review_contract=contract, usage_ctx=ctx)
        except (OSError, TypeError, ValueError, KeyError, RuntimeError):
            continue  # An unreadable or unbound source establishes no new fact.
        if not answer or _comparable(answer) == _comparable(seat.get("original_run_answer") or {}):
            continue  # nothing, or the words (or gap) the record already names
        earlier = answer.get("earlier_assistant_output") or {}
        if earlier.get("text"):
            earlier = dict(earlier)
            earlier["source"] = ledger.retain_text_source(drive, task, record_id=rid, seat_id=sid,
                                                           role=_EARLIER_ANSWER_ROLE, text=earlier.pop("text"))
            if earlier["source"]["status"] != "retained":
                continue
            answer["earlier_assistant_output"] = earlier
        if not _unavailable(answer):
            source = ledger.retain_text_source(drive, task, record_id=rid, seat_id=sid,
                                               role=_RUN_ANSWER_ROLE, text=answer.pop("text"))
            if source["status"] != "retained":
                continue
            answer["source"] = source
        found[(sid, operation)] = (answer, raw)
    if not found:
        return None

    def append(current):
        changed = False
        for seat in current["rows"]:
            answer, raw = found.get((seat["seat_id"], seat.get("operation_id")), (None, None))
            if (answer and _needs_original_run_answer(seat, raw) and current["subject"] == subject
                    and _comparable(answer) != _comparable(seat.get("original_run_answer") or {})):
                seat["original_run_answer"] = answer
                if answer.get("source") and answer["source"] not in seat.get("source_refs", []):
                    seat.setdefault("source_refs", []).append(answer["source"])
                if source := (answer.get("earlier_assistant_output") or {}).get("source"):
                    if source not in seat.get("source_refs", []):
                        seat.setdefault("source_refs", []).append(source)
                changed = True
        if not changed:
            raise ledger.RecordUnchanged()
        return current
    return ledger.revise_record(drive, rid, append)


def _read_back(ctx, task, seat, words, role):
    """``words`` with their text read back whole, ``None`` when their provenance, role, owner or the copy's own identity
    (``copy_sha256``/``copy_chars`` against the retained source) disagrees, or with a ``source_gap`` when unreadable."""
    from ouroboros import review_ledger as ledger

    source, named = words.get("source") or {}, words.get("copy_sha256")
    if (words.get("provenance") != "redacted_copy" or source.get("role") != role
            or source.get("task_id") != task or source.get("seat_id") != seat.get("seat_id")
            or not isinstance(named, str) or not named or (source.get("ref") or {}).get("sha256") != named
            or source.get("chars") != words.get("copy_chars")):
        return None
    try:
        return {**words, "text": ledger.read_source(ledger.ledger_root(ctx), task, source).decode("utf-8")}
    except (OSError, ValueError, KeyError) as exc:
        return {**words, "source_gap": str(exc)}


def read_original_run_answers(ctx, task, rows):
    """Read each retained run answer back whole, its earlier assistant output too. An entry whose provenance, role,
    operation, owner or the copy's own identity disagrees proves nothing and is dropped (an earlier answer's stays a
    named gap beside its final); an unreadable source stays a named gap, and so does a run that kept only a preview
    (``unavailable``), which carries no words to read."""
    for seat in rows:
        answer = seat.get("original_run_answer")
        if not answer:
            continue
        if answer.get("operation_id") != seat.get("operation_id"):
            seat.pop("original_run_answer")
            continue
        earlier = answer.get("earlier_assistant_output")
        if isinstance(earlier, dict) and earlier.get("source"):
            earlier = _read_back(ctx, task, seat, earlier, _EARLIER_ANSWER_ROLE) or {
                "source_gap": "the retained earlier assistant output failed its identity check"}
            answer = {**answer, "earlier_assistant_output": earlier}
        if _unavailable(answer):
            if {"source", "text"} & set(answer):
                seat.pop("original_run_answer")
            else:
                seat["original_run_answer"] = answer
            continue
        final = _read_back(ctx, task, seat, answer, _RUN_ANSWER_ROLE)
        if final is None:
            seat.pop("original_run_answer")
        else:
            seat["original_run_answer"] = final


# The prior-rounds section's own words beside the history it renders.
_HISTORY_WORDS = {
    "authored": "\n### Author's selected account of earlier review sources\n\n{view}\n",
    "paid": "\n### Earlier rounds as this paid wave's seats were given them\n\nEach seat's whole brief, its earlier "
            "rounds in it, is retained and read by its source:\n\n```json\n{briefs}\n```\n",
    "index": "\n### Recorded review dispute index\n\nA subject a review record repeats is written once in "
             "`record_subjects` (by `review_record_id`); a decision's `remark_field` names the field of its own "
             "`reason` that is its remark.\n\n```json\n{index}\n```\n",
}


def _scalars(value: Any) -> set:
    """Every string and number a JSON value holds (booleans and nulls are structure here)."""
    if isinstance(value, dict):
        return set().union(*(_scalars(item) for item in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_scalars(item) for item in value)) if value else set()
    if isinstance(value, bool) or value is None:
        return set()
    return {json.dumps(value, ensure_ascii=False)}


def _seat_words_once(rounds: list, rows: list) -> list:
    """The rounds a brief carries, each seat's raw answer said once (Astra R10): a source-bound answer whose every
    string and number its parsed parts (the decision rows' ``reason``) hold is the same words twice, so the round
    names its exact reader instead and the index keeps the operative words, readable by a seat without tools. Raw-only
    commentary (prose around the JSON, a field the parser drops) keeps the answer whole, as does an unbound one."""
    from ouroboros.review_history_view import _decision_ref, _reader
    from ouroboros.triad_review import _whole_json

    parsed: dict = {}
    for row in rows:
        if isinstance(row, dict) and row.get("decision_kind") == "review_part":
            parsed.setdefault((row.get("review_record_id"), row.get("seat_id")), []).append(row.get("reason"))
    shown = copy.deepcopy(rounds)
    for wave in shown:
        for seat in wave.get("reviewers") or [] if isinstance(wave, dict) else []:
            response = seat.get("response") if isinstance(seat, dict) else None
            text = response.get("text") if isinstance(response, dict) else None
            ref = _decision_ref((response or {}).get("source"))
            reasons = parsed.get((wave.get("review_record_id"), seat.get("seat_id")))
            value = _whole_json(text) if isinstance(text, str) and ref and reasons else None
            if value is not None and _scalars(value) and _scalars(value) <= _scalars(reasons):
                response.pop("text")
                response["same_words_as"] = "this seat's decision rows in the index below"
                response["read"] = _reader(response.get("source") or {}, ref)
    return shown


def _rounds_in_brief(rounds: list, repo_root: Any, named: set) -> list:
    """Whole rounds for the brief's own checkout and the review the author named; every other round of the task is
    its record, standing and the author's answer, its decisions verbatim in the index and its whole text behind their
    sources and the record's reader (Fable D5: a C11-sized dispute's letters exceed a counted seat's window; the
    decision list is what every seat reads whole). A round of no checkout or record (legacy) stays whole."""
    if repo_root is None:
        return rounds
    from ouroboros.review_state import make_repo_key

    own, shown = make_repo_key(pathlib.Path(repo_root)), []
    for wave in rounds:
        rid, root = (wave.get("review_record_id"), (wave.get("subject") or {}).get("root")) if isinstance(wave, dict) else (None, None)
        if not rid or not root or rid in named or make_repo_key(pathlib.Path(root)) == own:
            shown.append(wave)
            continue
        verdict = wave.get("verdict")
        shown.append({"review_record_id": rid, "surface": wave.get("surface"), "state": wave.get("state"),
                      "verdict": verdict.get("aggregate") if isinstance(verdict, dict) else verdict,
                      **({"author_rebuttal": wave["author_rebuttal"]} if wave.get("author_rebuttal") else {}),
                      "round": "another checkout's round: its decisions are verbatim in the index below, its whole "
                               "text behind their sources"})
    return shown


def render_review_history(history: Any, *, drive_root: Any, repo_root: Any, task_id: str = "") -> str:
    """The prior-rounds section — the ONE owner for every brief that carries history: the gate's packet,
    the retrieving seats' brief and the public builder, so a brief rebuilt outside the gate reads the
    history the seat was sent. This task's earlier rounds on every checkout reach the next wave: whole for
    the brief's own checkout (``repo_root``) and the review the author named, as their record, standing and
    the author's answer for the rest, every decision verbatim in the index (``_rounds_in_brief``); an
    unreadable source is a gap in the index, never an empty history. The index carries each repeated delivery once, as the author's resident rows
    do (``review_resident_rows._display_view``; the host's ``display`` marker is left out), and a seat's raw answer
    its parsed parts already hold is named by its reader, not repeated (``_seat_words_once``). Not a verdict gate."""
    from ouroboros.review_resident_rows import _display_view

    dispute = review_dispute_history(history, drive_root=drive_root, repo_root=None, task_id=task_id)
    comparison, parsed = dispute.get("comparison"), dispute["decision_rows"]  # the producer's words, before notes
    if task_id and drive_root is not None:
        from ouroboros.review_history_view import selected_review_history
        dispute = selected_review_history(dispute, drive_root=drive_root, task_id=task_id)["history"]
    from ouroboros.tools.review_helpers import build_review_history_section
    named = {a.get("review_record_id") for a in (comparison or {}).get("anchors") or [] if a.get("named")}
    section = build_review_history_section(_rounds_in_brief(_seat_words_once(dispute["rounds"], parsed), repo_root,
                                                            named))
    if dispute.get("paid_briefs"):
        section += _HISTORY_WORDS["paid"].format(briefs=json.dumps(dispute["paid_briefs"], ensure_ascii=False,
                                                                   sort_keys=True))
    if dispute.get("authored_view"):
        section += _HISTORY_WORDS["authored"].format(view=json.dumps(dispute["authored_view"], ensure_ascii=False,
                                                                     sort_keys=True))
    if dispute["decision_rows"] or dispute["gaps"]:
        index = _display_view({"status": dispute["status"], "decision_rows": dispute["decision_rows"],
                               "gaps": dispute["gaps"]})
        index.pop("display", None)
        section += _HISTORY_WORDS["index"].format(index=json.dumps(index, ensure_ascii=False, sort_keys=True,
                                                                   default=str))
    return section + render_comparison(comparison)


def review_decision_aliases(history: dict, entry: dict) -> list[tuple[list, Any]]:
    """The ledger-history producer owns the exact answer and aggregate projections.

    Unknown renderer shapes remain full; equal prose alone is never identity.
    """
    from ouroboros.review_history_view import _decision_ref, _decision_alias
    row, binding = entry["row"], entry["bound_decision"]
    source = _decision_ref(row.get("source"))
    alias, paths, kind = _decision_alias(binding), [], row["decision_kind"]
    for i, wave in enumerate(history.get("rounds") or []):
        if not isinstance(wave, dict):
            continue
        base = ["rounds", i]
        if kind == "author_decision":
            for j, decision in enumerate(wave.get("author_decisions") or []):
                if isinstance(decision, dict) and _decision_ref(decision.get("source_ref")) == source:
                    paths.append(([*base, "author_decisions", j, "rationale"], alias))
        if kind == "review_part" and wave.get("review_record_id") == row.get("review_record_id"):
            for j, seat in enumerate(wave.get("reviewers") or []):
                if seat.get("seat_id") == row.get("seat_id") and _decision_ref((seat.get("response") or {}).get("source")) == source:
                    answer = (seat.get("answers") or {}).get(row.get("part"))
                    if isinstance(answer, dict):
                        # These are the structured answer's semantic carriers; all other
                        # typed verdict/count/coverage fields retain their exact values.
                        for field in ("items", "findings", "discarded", "summary", "reason", "recommendation", "error"):
                            if field in answer:
                                value = answer[field]
                                if isinstance(value, list):
                                    # Item/verdict/severity/obligation identities remain inline.
                                    value = [{**{k: copy.deepcopy(v) for k, v in item.items()
                                                if k not in {"reason", "summary", "recommendation"}},
                                              "authored_view": alias} if isinstance(item, dict) else item for item in value]
                                else:
                                    value = alias
                                paths.append(([*base, "reviewers", j, "answers", row["part"], field], value))
                        # The aggregate verdict repeats the same normalized findings.
                        # Bind by exact structured value within this source-owned seat;
                        # never assign an unrelated finding merely by matching its prose.
                        items = [item for field in ("items", "findings", "discarded")
                                 for item in answer.get(field, []) if isinstance(item, dict)]
                        # commit_review's _review_entry view drops slot_id and adds
                        # tag=triad. Reconstruct that exact producer projection only.
                        commit_items = [{"severity": item.get("severity"), "item": item.get("item"),
                            "reason": item.get("reason"), "tag": "triad", "verdict": "FAIL",
                            **({"model": item["model"]} if item.get("model") else {}),
                            **({"obligation_id": item["obligation_id"]} if item.get("obligation_id") else {})}
                            for item in answer.get("findings", []) if item.get("verdict") == "FAIL"]
                        if answer.get("status") != "responded":
                            error = str(answer.get("error") or "")
                            model = (seat.get("requested") or {}).get("model") or ""
                            diagnostics = []
                            if error:
                                diagnostics.append((f"review_{row['part']}_unanswered", f"Part '{row['part']}' unanswered: {error}", model))
                            for item in answer.get("discarded") or []:
                                diagnostics.append((str(item.get("item", "?")),
                                    f"not counted ({row['part']} answer unanswered: {error or 'invalid'}); "
                                    f"the seat's {str(item.get('severity') or 'advisory')} FAIL said: {item.get('reason', '')}",
                                    item.get("model") or model))
                            commit_items.extend({"severity": "advisory", "item": item, "reason": reason,
                                "tag": "triad", "verdict": "FAIL", **({"model": model} if model else {})}
                                for item, reason, model in diagnostics)
                        verdict = wave.get("verdict")
                        if not isinstance(verdict, dict):
                            continue  # answer aliases above still apply; scalar verdict has no nested mirrors
                        for field in ("critical_findings", "advisory_findings", "additional_findings"):
                            for k, item in enumerate(verdict.get(field) or []):
                                original = dict(item) if isinstance(item, dict) else item
                                if (isinstance(original, dict) and original.get("seat_id") == row.get("seat_id")
                                        and original.get("part") == row.get("part")):
                                    original = {key: value for key, value in original.items() if key not in {"seat_id", "part"}}
                                if original in items or item in commit_items:
                                    paths.append(([*base, "verdict", field, k], {
                                        **{key: copy.deepcopy(value) for key, value in item.items()
                                           if key not in {"reason", "summary", "recommendation"}}, "authored_view": alias}))
    return paths


def history_material() -> list:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): the prior-rounds section's own
    words and the host's comparison with earlier reviews over placeholder anchors in every relation. Rounds,
    records, decisions and comparisons are data."""
    old = {"kind": "⟨kind⟩", "root": "⟨root⟩", "base": "⟨base⟩", "tree_sha": "⟨tree⟩"}
    anchors = [{"review_record_id": "⟨record⟩", "named": named, "surface": "⟨surface⟩", "state": "⟨state⟩",
                "verdict": "⟨verdict⟩", "author_disposition": "⟨disposition⟩", "subject": old, "relation": relation,
                "differs": ["⟨field⟩"], "changed": ["⟨path⟩"], "changed_count": 2, "limited_to_touched": True,
                "base_moved": moved, "full_delta": "⟨delta⟩", "excerpt": "⟨excerpt⟩", "excerpt_chars": 9,
                "reason": "⟨reason⟩"}
               for named in (True, False) for relation in ("same_subject", "same_tree_other_subject", "changed", "⟨other⟩")
               for moved in ({"from": "⟨from⟩", "to": "⟨to⟩", "upstream_paths": 1}, {"from": "⟨from⟩", "unavailable": "⟨why⟩"})]
    anchors.append({"review_record_id": "⟨record⟩", "relation": "same_subject"})
    return [*_HISTORY_WORDS.values(), render_comparison({"gap": "⟨gap⟩", "anchors": anchors, "not_compared": ["⟨record⟩"]})]
