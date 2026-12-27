"""Brings what an earlier version saved up to date at a start (state/migrations.json).

Visible lifecycle import of current boot state, never a reader fallback.

Run before producers on every startup door: ``ensure_current_store`` opens or creates
``state/current.sqlite`` (the one importer; legacy reconcile is a named job in
``store_import``), the admissible legacy cancel latches become intents, and the
boot admissions no document derives (drives present on disk, the one-time upgrade
receipts) join the owner-held rows, and legacy questions bind their publication
address once (a closed one whose card no room shows retires its closure note). ``state/migrations.json``
keeps the watermarks: store, cancel-latch, question-publication, question-flag, closures-owed-nowhere,
retired-set and prior-compatible-route generations, and what the child drives were last walked for
(``store_journal.prepare_children_once``). Every start also retires prior compatible routes
it no longer serves (``retire_unserved_prior_routes``).
``python -m ouroboros.startup_migrations`` is the explicit rebuild job, including
its historical seal audit (no audit watermark). An owner-held obligation set whose producer
this body retired (``RETIRED_SETS``) has no reader or remover left, so the first boot of its
generation deletes the rows an older body kept there. Its unsent outbox lines become exhausted
with ``producer_retired`` through the shared storage owner; payloads remain, no delivery is invented.
A stored format an older body wrote is imported here by its owner, never by a working reader: the
private-copy registry (``subagent_worktrees.import_legacy_registry``), whose mark is the old file's
absence from its working place, so a restored snapshot or an older body's write runs it again.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from pathlib import Path

from ouroboros.launch_roots import packaged_body, packaged_commit
from ouroboros.utils import append_jsonl, read_json_dict, update_json_locked, utc_now_iso

log = logging.getLogger(__name__)
SCHEMA_GENERATION = 7
QUESTION_PUBLICATIONS_GENERATION = 1
CLOSURES_OWED_NOWHERE_GENERATION = 1  # closures an earlier import's verdict owes nowhere, retired once
OWNER_QUESTION_FLAGS_GENERATION = 1  # reclassify positives written before the legacy-answer predicate
RETIRED_SETS = ("memory_max",)  # the lost-Max episode's one row, retired 29.10 with its producer
RETIRED_SETS_GENERATION = 2  # also retire the old episode's unsent outbox lines; generation 1 removed only its set
PRIOR_COMPATIBLE_ROUTES_GENERATION = 1  # the one snapshot of compatible routes an earlier body left serving


def watermarks(root) -> dict:
    path = Path(root) / "state" / "migrations.json"
    if not path.exists():
        return {}
    value = read_json_dict(path)
    if value is None:
        raise ValueError(f"migration watermarks unreadable: {path}")
    return value


def stamp(root, **facts):
    target = Path(root) / "state" / "migrations.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    return update_json_locked(target, lambda current: {**current, **facts}, strict_existing_dict=True)


def migrate_cancel_latches(root, *, candidates, generation=SCHEMA_GENERATION, rebuild=False):
    """Keep the compatibility watermark, but replay the indexed debt at every boot that sees it."""
    from ouroboros.cancel_intents import migrate_legacy_cancel_latches

    current = watermarks(root).get("cancel_latches_generation") == generation
    migrated = migrate_legacy_cancel_latches(root, candidates=candidates) if candidates else []
    if not current or rebuild:
        stamp(root, cancel_latches_generation=generation)
    return migrated


def _question_addresses(rows, needed):
    addresses = {}
    for row in rows:
        quiz = row.get("quiz")
        if row.get("type") != "quiz" or row.get("direction") != "out" or not isinstance(quiz, dict):
            continue
        key = (str(row.get("task_id") or ""), str(quiz.get("quiz_id") or ""))
        chat_id = row.get("chat_id")
        if key in needed and type(chat_id) is int:
            rooms = addresses.setdefault(key, set())
            if len(rooms) < 2:  # two already prove ambiguity
                rooms.add(chat_id)
    return addresses


def _legacy_question_publications(root, needed, *, indexed=False):
    """Import exact publication evidence once; current routing proves no history.

    Conflicting addresses or unstable history stay unknown. Ask-time chat and
    binding timestamps cannot establish whether a queued quiz was rebound.
    In indexed mode only an inconclusive SQL capture defers document handoff;
    unreadable negative evidence is represented by the individual verdicts.
    """
    if not needed:
        return {}, {}, False
    from ouroboros import dialogue_store as ds
    from ouroboros.memory import Memory
    from ouroboros.store import StoreError

    addresses, coverage, negative_gaps, negative_unreadable = {}, {}, [], False
    try:
        upper = ds.stream_end(root, "chat", strict_legacy=True)
        if indexed:  # ordinary startup reads only the addressed askers, never the chat chain
            captured = ds.range_coverage(root, "chat", upper=upper)
            if not captured["imported"]:
                return {}, {}, True
            if captured["gaps"]:
                # A skipped row might carry the only address or a conflicting one.
                # This is a stable, addressable debt, not evidence of no publication.
                coverage["gaps"] = [{"kind": "indexed_rows_skipped", "count": captured["gaps"]}]
            else:
                entries = ds.iter_probes(root, "chat", upper=upper, kind="quiz",
                                        keys=[("task_id", tid) for tid in sorted({tid for tid, _ in needed})])
                addresses = _question_addresses((entry.row for entry in entries), needed)
            coverage["snapshot_stable"] = True  # bounded import succeeded; check the stream end below
        else:
            rows, coverage = Memory(root).read_chat_generations(
                predicate=lambda row: row.get("type") == "quiz" and row.get("direction") == "out",
                include_consolidation=False, upper=upper)
            addresses = _question_addresses(rows, needed)
        if coverage.get("snapshot_stable") and not coverage.get("gaps"):
            from ouroboros.dialogue_import import legacy_replan_owed

            # The SQL end excludes rollback's file tail until cutover. Its rows can contradict a match.
            if ds.present(root) and legacy_replan_owed(Path(root)):
                coverage["snapshot_stable"] = False
            elif len(addresses) < len(needed):
                from ouroboros.dialogue_recall import consolidation_coverage

                try:
                    negative_gaps, _ = consolidation_coverage(Memory(root), imported=True, strict=True)
                except (OSError, ValueError, StoreError) as exc:
                    negative_unreadable = True
                    negative_gaps = [{"kind": "generation_unreadable", "error": type(exc).__name__}]
        coverage["snapshot_stable"] = bool(coverage.get("snapshot_stable")) and (
            ds.stream_end(root, "chat", strict_legacy=True) == upper)
    except (OSError, ValueError, StoreError) as exc:
        addresses, coverage = {}, {"snapshot_stable": True, "gaps": [
            {"kind": "generation_unreadable", "error": type(exc).__name__}]}
    gaps = coverage.get("gaps") or []
    unstable = not coverage.get("snapshot_stable")
    unreadable = any(gap.get("kind") == "generation_unreadable" for gap in gaps)
    skipped = any(gap.get("kind") in {"indexed_rows_skipped", "jsonl_malformed", "jsonl_non_object"} for gap in gaps)
    if indexed and (unstable or unreadable):
        return {}, {}, True  # no new verdict or delivery settlement from an inconclusive read
    publications = {key: next(iter(values)) for key, values in addresses.items()
                    if len(values) == 1 and not (unstable or unreadable or skipped)}
    unknowns = {}
    for tid, qid in needed:
        if (tid, qid) in publications:
            continue
        found = addresses.get((tid, qid))
        observed = gaps or (negative_gaps if not found else [])
        unknowns[f"question:{tid}:{qid}"] = {"task_id": tid, "quiz_id": qid,
            "reason": ("publication_history_unstable" if unstable else
                       "publication_history_unavailable" if unreadable or skipped or (not found and negative_unreadable) else
                       "publication_address_ambiguous" if found else "publication_address_missing"),
            **({"history_gaps": observed} if observed else {})}
    return publications, unknowns, bool(not indexed and unknowns and (unstable or unreadable or negative_unreadable or skipped))


_QUESTION_DOCUMENT = "question-document"
_QUESTION_REASONS = ("publication_address_ambiguous", "publication_address_missing",
                     "publication_history_unstable", "publication_history_unavailable")
_NON_INDEXED_HISTORY_GAPS = {"consolidation_cursor_missing", "consolidation_cursor_generation_missing",
                             "durable_consolidation_gap"}


def _question_key(identity, facts):
    if not isinstance(facts, dict):
        return None
    tid, qid = facts.get("task_id"), facts.get("quiz_id")
    if (isinstance(tid, str) and isinstance(qid, str) and tid and qid
            and identity == f"question:{tid}:{qid}" and facts.get("reason") in _QUESTION_REASONS):
        return tid, qid
    return None


def _legacy_ask(block, address):
    from ouroboros.owner_quiz import proven_publication, quiz_needs_retention

    if not _readable_question(block, address) or not quiz_needs_retention(block, address) or proven_publication(block) is not None:
        return False
    owed = block.get("delivery")
    return not (isinstance(owed, dict) and (owed.get("kind") == "publication" or owed.get("publication_pending")))


def _question_blocks(document):
    blocks = document.get("owner_quiz", {}) if document is not None else None
    return blocks if isinstance(blocks, dict) else None  # no task or malformed map proves nothing


def _readable_question(block, address):
    from ouroboros.owner_quiz import (DELIVERY_NO_TARGET, STATE_ANSWERED, STATE_CLOSED, STATE_EXPIRED_TERMINAL,
                                      STATE_OPEN, current_question, legacy_answer_without_delivery,
                                      legacy_delivery_diagnostic)

    if not isinstance(block, dict) or not isinstance(block.get("publication_evidence"), (str, type(None))):
        return False
    if legacy_answer_without_delivery(block, address) or (current_question(block) and legacy_delivery_diagnostic(block)):
        return True
    delivery = block.get("delivery")
    return (block.get("state") in (None, STATE_OPEN, STATE_EXPIRED_TERMINAL, STATE_ANSWERED, STATE_CLOSED)
            and (delivery is None or (isinstance(delivery, dict)
                 and delivery.get("kind") in ("publication", "answer", "closure")
                 and delivery.get("state") in ("owed", "delivered", DELIVERY_NO_TARGET)))
            and (block.get("state") != STATE_ANSWERED or delivery is not None or block.get("discharged_at")))


def _readable_questions(tid, quizzes):
    return quizzes is not None and all(_readable_question(block, (tid, qid)) for qid, block in quizzes.items())


def _active_questions(tid, quizzes):
    from ouroboros.owner_quiz import quiz_needs_retention

    return any(quiz_needs_retention(block, (tid, qid)) for qid, block in quizzes.items())


def _set_question_flag(txn, tid, active):
    txn.conn.execute("UPDATE tasks SET has_owner_questions=? WHERE task_id=? "
                     "AND has_owner_questions IS NOT ?", (int(active), tid, int(active)))


def settled_question_address_gaps(root, gaps):
    """Address debt of a verified terminal asker holds the question, not the boot script sweep."""
    from ouroboros import obligations as o, store
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.task_store import signature

    keys = {identity: key for identity, facts in gaps.items() if (key := _question_key(identity, facts))}
    if not keys:
        return set()
    tasks = {tid: o.read_gap_task(root, tid) for tid in {tid for tid, _ in keys.values()}}
    settled = {tid: (_question_blocks(document), stamp) for tid, (document, stamp) in tasks.items()
               if stamp is not None and document.get("status") in SETTLED_STATUSES}
    if not settled:
        return set()
    with store.open_store(root, write=False) as txn:
        return {identity for identity, (tid, qid) in keys.items() if tid in settled
                and (quizzes := settled[tid][0]) is not None and _legacy_ask(quizzes.get(qid), (tid, qid))
                and signature(root, tid, txn=txn) == settled[tid][1] and o.gap_holds(txn, identity, gaps[identity])}


def _question_verdicts(root, prior, signatures, needed, verdicts, *, indexed=False):
    """Commit fresh classifications against the exact question and incumbent claim, not just their ids."""
    from ouroboros import obligations as o, store
    from ouroboros.task_store import signature

    tasks = {tid: (_question_blocks(document), stamp) for tid in {facts["task_id"] for facts in verdicts.values()}
             for document, stamp in (o.read_gap_task(root, tid),)}
    written = {}
    if not tasks:
        return written
    with store.open_store(root, write=True) as txn:
        for key, facts in verdicts.items():
            tid, qid = facts["task_id"], facts["quiz_id"]
            quizzes, stamp = tasks[tid]
            existing = prior.get(key)
            if (stamp is None or stamp != signatures[tid] or quizzes is None
                    or store.machine_json(quizzes.get(qid)) != store.machine_json(needed[tid, qid])
                    or signature(root, tid, txn=txn) != stamp or not o.gap_holds(txn, key, existing)):
                continue
            if existing is not None and not _question_key(key, existing):
                continue  # another owner or damaged claim; never replace it with a publication verdict
            if existing and (indexed or facts["reason"] in {"publication_history_unstable", "publication_history_unavailable"}):
                # An addressed or failed full read cannot erase known gaps from the last full coverage.
                gaps = list(facts.get("history_gaps", ()))
                gaps.extend(gap for gap in (existing.get("history_gaps") or ()) if isinstance(gap, dict)
                            and gap.get("kind") in _NON_INDEXED_HISTORY_GAPS and gap not in gaps)
                if gaps:
                    facts = {**facts, "history_gaps": gaps}
            prior_verdict = {k: v for k, v in (existing or {}).items() if k != "claim"}
            if store.machine_json(prior_verdict) == store.machine_json(facts):
                written[key] = existing  # a stable verdict needs no fresh claim or durable write
            else:
                written[key] = o.put_gap(txn, key, facts)
    return written


def _hold_unclassified_questions(root, unreadable, uncommitted):
    """A classification without a committed verdict or an incumbent hold still needs a source."""
    if not (unreadable or uncommitted):
        return
    from ouroboros import obligations as o, store

    with store.open_store(root, write=True) as txn:
        missing = set(unreadable)
        for tid, qid in uncommitted:
            key = f"question:{tid}:{qid}"
            if not _question_key(key, txn.get_row("unknowns", key)):
                missing.add(tid)
        for tid in missing:
            key = f"{_QUESTION_DOCUMENT}:{tid}"
            if o.gap_holds(txn, key, None):
                o.put_gap(txn, key, {"task_id": tid, "reason": "question_document_unreadable"})
            elif not o.gap_task(key, txn.get_row("unknowns", key), _QUESTION_DOCUMENT, ()):
                raise store.StoreError(f"Question-document hold could not be established: {tid}")


def _settle_question_gaps(root, proven, docs, tasks, gaps, *, inactive=None):
    """Retire signed gaps; a coarse one requires current holds for every remaining legacy ask."""
    from ouroboros import obligations as o, store
    from ouroboros.task_store import signature

    for tid, identity in docs.items():
        document, stamp = tasks[tid]
        quizzes = _question_blocks(document)
        if stamp is None or not _readable_questions(tid, quizzes):
            continue
        needed = [f"question:{tid}:{qid}" for qid, block in quizzes.items() if _legacy_ask(block, (tid, qid))]
        if all(_question_key(key, gaps.get(key)) for key in needed):
            proven.append((tid, identity, stamp, needed))
    if not (proven or inactive):
        return 0
    retired, refreshed = 0, set()
    with store.open_store(root, write=True) as txn:
        for tid, identity, stamp, needed in proven:
            if (o.gap_holds(txn, identity, gaps[identity]) and signature(root, tid, txn=txn) == stamp
                    and all(o.gap_holds(txn, key, gaps[key]) for key in needed)):
                txn.delete_row("unknowns", identity)
                retired += 1
                if tid in refreshed:
                    continue
                refreshed.add(tid)
                quizzes = _question_blocks(tasks[tid][0])
                if _readable_questions(tid, quizzes):
                    _set_question_flag(txn, tid, _active_questions(tid, quizzes))
        # A full import or a flag repair already read these bodies, even without a gap.
        for tid, stamp in (inactive or {}).items():
            if tid not in refreshed and signature(root, tid, txn=txn) == stamp:
                _set_question_flag(txn, tid, False)
    return retired


def _clean_publication_miss(facts):
    return facts.get("reason") == "publication_address_missing" and not facts.get("history_gaps")


def recheck_question_gaps(root, gaps, *, indexed=True, closures_only=False, inactive=None):
    """Addressed recovery: rebind exact publications; unknown history and unpaid delivery still hold."""
    from ouroboros import obligations as o
    from ouroboros.owner_quiz import (delivery_dismissed, legacy_answer_without_delivery, proven_publication,
                                      question_delivery_settled, record_publication)

    keys = {identity: key for identity, facts in gaps.items() if (key := _question_key(identity, facts))
            and (not closures_only or _clean_publication_miss(facts))}
    docs = {facts["task_id"]: identity for identity, facts in gaps.items()
            if not closures_only and o.gap_task(identity, facts, _QUESTION_DOCUMENT, ())
            and facts.get("reason") == "question_document_unreadable"}
    tasks = {tid: o.read_gap_task(root, tid) for tid in set(docs) | {tid for tid, _ in keys.values()}}
    retired, deferred = 0, False
    if indexed:
        owed = {}
        for tid, (document, _stamp) in tasks.items():
            if (quizzes := _question_blocks(document)) is not None:
                owed.update({(tid, qid): block for qid, block in quizzes.items() if _legacy_ask(block, (tid, qid))
                             and (tid in docs or f"question:{tid}:{qid}" in keys)
                             and (not closures_only or block.get("state") == "closed")})
        publications, verdicts, deferred = _legacy_question_publications(root, owed, indexed=True) if owed else ({}, {}, False)
        written = _question_verdicts(root, gaps, {tid: stamp for tid, (_document, stamp) in tasks.items()},
                                     owed, verdicts, indexed=True)
        for (tid, qid), chat_id in publications.items():
            record_publication(root, tid, qid, chat_id, evidence="history", expected_block=owed[tid, qid])
        retired = _retire_closures_owed_nowhere(root, written, owed)
        for tid in {tid for tid, _ in publications} | {facts["task_id"] for facts in written.values()}:
            tasks[tid] = o.read_gap_task(root, tid)
        gaps = {**gaps, **written}
    proofs = []
    for identity, (tid, qid) in keys.items():
        document, stamp = tasks[tid]
        if (quizzes := _question_blocks(document)) is None:
            continue
        block = quizzes.get(qid)
        if qid not in quizzes or (_readable_question(block, (tid, qid)) and (
                proven_publication(block) is not None
                or (block.get("state") in {"answered", "closed"}
                    and (question_delivery_settled(block) or delivery_dismissed(block)))
                or (block.get("quiz_id") == qid and legacy_answer_without_delivery(block, (tid, qid))))):
            proofs.append((tid, identity, stamp, ()))
    # Current answers and bindings do not depend on the history probe.
    resolved = _settle_question_gaps(root, proofs, {} if deferred else docs, tasks, gaps, inactive=inactive)
    if closures_only:
        return retired  # the closure migration reports just the notes marked no_target
    return retired + resolved


def _repair_stale_question_flags(root):
    """Reclassify only indexed candidates, without settling or binding any delivery."""
    from ouroboros import obligations

    inactive = {}
    for tid in obligations.members(root, "owner_questions"):
        document, observed = obligations.read_gap_task(root, tid)
        quizzes = _question_blocks(document)
        if observed is not None and _readable_questions(tid, quizzes) and not _active_questions(tid, quizzes):
            inactive[tid] = observed
    _settle_question_gaps(root, proven=[], docs={}, tasks={}, gaps={}, inactive=inactive)
    stamp(root, owner_question_flags_generation=OWNER_QUESTION_FLAGS_GENERATION)


def migrate_question_publications(root, *, rebuild=False, legacy=False):
    """Questions asked without publication addressing bind it once, from the store's
    ``owner_questions`` members and exact chat evidence (a GET never migrates): those asked
    before it existed, and those an older body asked after a rollback (no delivery record and
    no ``question:`` row yet, discovered by the legacy reconcile job). The rest stay addressed ``question:`` unknowns, never a guessed
    Main; a moving or unreadable history earns one maintenance retry, and the explicit rebuild
    starts a fresh repair. Stamped boot uses addressed recovery, not a full history read."""
    from ouroboros import obligations, store
    from ouroboros.owner_quiz import proven_publication, record_publication

    marks = watermarks(root)
    current = marks.get("question_publications_generation") == QUESTION_PUBLICATIONS_GENERATION
    retry = marks.get("question_publication_retry") or {}
    if current and not (rebuild or legacy):
        if marks.get("owner_question_flags_generation") != OWNER_QUESTION_FLAGS_GENERATION:
            _repair_stale_question_flags(root)
        if retry.get("state") == "pending":
            from ouroboros import maintenance_jobs
            job = maintenance_jobs.job(root, "legacy_reconcile") or {}
            if not job or job.get("state") == "done":
                maintenance_jobs.record(root, "legacy_reconcile", state="pending", reason="question_publication_retry",
                                        cursor=None, done=0, total=None, error=None)
        if marks.get("closures_owed_nowhere_generation") == CLOSURES_OWED_NOWHERE_GENERATION:
            return {}
        retired = recheck_question_gaps(root, obligations.members(root, "unknowns"), closures_only=True)
        stamp(root, closures_owed_nowhere_generation=CLOSURES_OWED_NOWHERE_GENERATION)
        return {"retired": retired} if retired else {}
    prior = obligations.members(root, "unknowns")
    flagged = obligations.members(root, "owner_questions")
    tasks = set(flagged)
    tasks.update(facts["task_id"] for key, facts in prior.items() if _question_key(key, facts)
                 or obligations.gap_task(key, facts, _QUESTION_DOCUMENT, ()))
    signatures, needed, unreadable, inactive = {}, {}, set(), {}
    for tid in tasks:
        document, signatures[tid] = obligations.read_gap_task(root, tid)
        quizzes = _question_blocks(document)
        if not _readable_questions(tid, quizzes):
            unreadable.add(tid)
        elif tid in flagged and signatures[tid] is not None and not _active_questions(tid, quizzes):
            inactive[tid] = signatures[tid]
        for qid, block in quizzes.items() if isinstance(quizzes, dict) else ():
            if _legacy_ask(block, (tid, qid)):
                needed[tid, str(qid)] = block
    publications, unknowns, unsettled = _legacy_question_publications(root, needed)
    try:
        written = _question_verdicts(root, prior, signatures, needed, unknowns)
    except (OSError, store.StoreError):
        log.warning("Question address verdicts did not commit", exc_info=True)
        written = {}
    unconfirmed = set()
    for (tid, qid), chat_id in publications.items():
        try:
            block = record_publication(root, tid, qid, chat_id, evidence="history", expected_block=needed[tid, qid])
            if proven_publication(block) == chat_id:
                continue
        except (OSError, store.StoreError):
            log.warning("Question publication binding did not commit: %s/%s", tid, qid, exc_info=True)
        unconfirmed.add((tid, qid))
    uncommitted = unconfirmed | {(facts["task_id"], facts["quiz_id"])
                                 for key, facts in unknowns.items() if key not in written}
    _hold_unclassified_questions(root, unreadable, uncommitted)
    held = obligations.members(root, "unknowns")
    recheck_question_gaps(root, held, indexed=False, inactive=inactive)
    retired = _retire_closures_owed_nowhere(root, written, needed)
    attempts = (retry.get("attempts", 0) if current and not rebuild else 0) + 1
    stamp(root, question_publications_generation=QUESTION_PUBLICATIONS_GENERATION,
          owner_question_flags_generation=OWNER_QUESTION_FLAGS_GENERATION,
          closures_owed_nowhere_generation=CLOSURES_OWED_NOWHERE_GENERATION, question_publication_retry=(
        {"attempts": attempts, "state": "pending" if attempts < 2 else "rebuild_required"}
        if unsettled or unreadable or uncommitted else None))
    return {"bound": len(publications) - len(unconfirmed), "unknown": len(unknowns) + len(unreadable) + len(unconfirmed) - retired,
            **({"retired": retired} if retired else {})}


def _retire_closures_owed_nowhere(root, verdicts, expected_blocks) -> int:
    """Only fresh proofs paired with the exact captured question may retire a closure."""
    from ouroboros.owner_quiz import retire_closure_owed_nowhere

    retired = 0
    for key, facts in verdicts.items():
        if not (address := _question_key(key, facts)) or not _clean_publication_miss(facts):
            continue
        expected = expected_blocks[address]
        if expected.get("state") == "closed" and retire_closure_owed_nowhere(
                root, *address, verdict=facts, expected_block=expected):
            retired += 1
    return retired


def retire_sets(root, *, rebuild=False) -> int:
    """Delete the rows an older body kept in ``RETIRED_SETS``: the remover their gone producer was.
    Once per generation, stamped after success; a current stamp reads no row (the explicit rebuild
    repeats it, as after a return from an older body that kept such a row again). Returns the rows removed."""
    from ouroboros import obligations
    from ouroboros.terminal_outbox import retire_producer

    if not rebuild and watermarks(root).get("retired_sets_generation") == RETIRED_SETS_GENERATION:
        return 0
    retire_producer(root, delivery_prefix="memory_max:", system_type="memory_max_notice")
    removed = 0
    for name in RETIRED_SETS:
        for identity in obligations.members(root, name):
            obligations.remove(root, name, identity)
            removed += 1
    stamp(root, retired_sets_generation=RETIRED_SETS_GENERATION)
    return removed


def record_prior_compatible_routes(root, *, earlier_body: bool):
    """Once per install, at the first start of a body that asks consent before sending to a private compatible
    server which names no program: a compatible connection keeps its ``/v1`` at the endpoint a server answered
    it at under an earlier body (``llm_ollama_guard.record_prior_routes``).

    What proves such a route is that body's own record of the answer, found for a route this start's settings
    send now (``llm_ollama_guard.answered_before``, given ``llm_routing.resolve_target`` to build one route's
    target — a parameter, so the guard leaf never imports the router), in a data root that carried migration
    watermarks before this start (``earlier_body``: after a lost watermark a record may be this body's own).
    The settings prove nothing by being there, whether a saved document, one the launch points at or its
    variables: each may be new with
    this start. A document that cannot be read keeps nothing; a store that cannot be read defers the snapshot,
    unstamped, to a start that can read it — an imagined empty store is never taken for the absence of every
    earlier route. Stamped before the routes are stored, so no later
    start widens the snapshot: whatever it does not hold asks the owner's consent. Returns the routes kept,
    ``None`` when nothing was due."""
    from ouroboros import config

    if (watermarks(root).get("prior_compatible_routes_generation") == PRIOR_COMPATIBLE_ROUTES_GENERATION
            or Path(root).resolve() != Path(config.DATA_DIR).resolve()):
        return None
    if not earlier_body:
        stamp(root, prior_compatible_routes_generation=PRIOR_COMPATIBLE_ROUTES_GENERATION)
        return 0
    from ouroboros.llm_ollama_guard import answered_before, record_prior_routes, store_checked

    try:
        store_checked(root)
    except OSError:
        return None  # the one snapshot waits for a start that can read the store; the watermark stays unstamped
    stamp(root, prior_compatible_routes_generation=PRIOR_COMPATIBLE_ROUTES_GENERATION)
    from ouroboros.llm_routing import resolve_target

    return record_prior_routes(answered_before(config.load_settings(strict=True), root, resolve_target), root)


def retire_unserved_prior_routes(root) -> int:
    """Every start: a prior route whose connection this start no longer serves at that endpoint is retired
    (``llm_ollama_guard.retire_prior_routes``), so a connection removed or switched off between two starts
    does not hand its route to one made again under its name. A document that cannot be read retires
    nothing: its connections are unknown, not gone. Returns the routes retired."""
    from ouroboros import config

    if Path(root).resolve() != Path(config.DATA_DIR).resolve():
        return 0
    from ouroboros.llm_ollama_guard import retire_prior_routes
    from ouroboros.provider_connections import served_compatible_addresses

    return retire_prior_routes(lambda: served_compatible_addresses(_saved_settings_document()), root)


def _saved_settings_document():
    """The configured data root's settings document as saved, ``None`` for none; one that is present and cannot
    be read as an object raises ``settings_integrity.SettingsDocumentUnknown``."""
    from ouroboros import config
    from ouroboros.settings_integrity import read_settings_json_strict

    return read_settings_json_strict(config.SETTINGS_PATH, behind_writer=True)


def boot_admissions(root) -> dict:
    """Admit locations once, not handoffs: a terminal child may predate the canonical row.

    The importer overlays already recorded obligations on these discovery candidates.
    """
    from ouroboros.notice_receipts import import_upgrade_receipts
    from ouroboros.task_custody import own_child_drives

    root = Path(root)
    pending = {}
    for base in (root / "state/headless_tasks", root / "task_drives"):
        if base.exists():
            for path in base.iterdir():
                if path.is_dir() and not path.is_symlink():
                    tid = path.name
                    pending[tid] = {"task_id": tid, "discovery_only": True,
                                    "drives": [str(child) for child in own_child_drives(root, tid)]}
    return {"pending_drives": pending, "upgrade_notices": import_upgrade_receipts(root)}


def prepare_startup_state(root, *, rebuild=False, repo_dir=None, strict=True, initialize_journal=False):
    """Boot may continue with an unavailable store (every door then answers typed); the explicit
    repair reports its failure."""
    try:
        return _prepare_startup_state(root, rebuild=rebuild, repo_dir=repo_dir,
                                      initialize_journal=initialize_journal)
    except Exception as exc:
        log.error("Startup import failed; the current-facts store is unavailable", exc_info=True)
        try:
            append_jsonl(Path(root) / "logs/supervisor.jsonl", {"ts": utc_now_iso(), "type": "startup_migration",
                "phase": "failed", "job": "current_store", "error": type(exc).__name__})
        except Exception:
            log.error("Could not persist the startup migration failure", exc_info=True)
        if strict:
            raise
        return {"imported": False, "status": "unavailable"}


def _prepare_startup_state(root, *, rebuild, repo_dir=None, initialize_journal=False):
    from ouroboros.store import StoreError
    from ouroboros.store_import import ensure_current_store

    root = Path(root)
    copies = None
    try:  # first, so no other job's failure skips it; on a failure here the registry stays for the next boot
        from ouroboros.subagent_worktrees import import_legacy_registry
        copies = import_legacy_registry(root)
    except Exception as exc:
        log.warning("Legacy private-copy registry not imported; the next start repeats it", exc_info=True)
        copies = {"error": type(exc).__name__}
    try:
        earlier_body = bool(watermarks(root))  # before this start stamps anything: an earlier body ran here
    except ValueError:
        # A torn watermark file is rewritten empty: every job below then runs and restamps it.
        log.warning("Migration watermarks unreadable; rewriting them and re-running the lifecycle import")
        from ouroboros.utils import atomic_write_json
        atomic_write_json(root / "state" / "migrations.json", {}, trailing_newline=True)
        earlier_body = False  # what cannot be read proves no earlier route
    try:
        record_prior_compatible_routes(root, earlier_body=earlier_body)
    except Exception:
        log.warning("Prior compatible routes not recorded; a route missing from the snapshot asks consent", exc_info=True)
    try:
        retire_unserved_prior_routes(root)
    except Exception:
        log.warning("Prior compatible routes not checked against this start's connections; the next start or "
                    "settings write repeats it", exc_info=True)
    try:
        from ouroboros.composer_cognition import ensure_project_processing_migrated
        ensure_project_processing_migrated(root)
    except Exception:
        log.warning("Retired global processing migration for concrete Project rooms did not finish; "
                    "the next start repeats it", exc_info=True)
    started = time.monotonic()
    body = Path(repo_dir or Path(__file__).resolve().parents[1])
    try:
        head = packaged_commit(body) if packaged_body(body) else subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=body, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = ""  # unknown current body is recorded; never substitute the previous body's SHA
    report = ensure_current_store(root, rederive=rebuild, body_sha=head, initialize_journal=initialize_journal)
    if copies:
        report["private_copies"] = copies
    if rebuild:
        from ouroboros.delegate_custody_current import rebuild as rebuild_custody
        report["custody_open"] = rebuild_custody(root, replace=True)
        report.setdefault("cancel_latches", 0)  # the explicit store rebuild already replayed its latches
    if report["status"] in {"unchanged", "completed", "reconciled"}:
        from ouroboros import store_bindings

        try:  # before any reader: a failure is recorded in the store (bindings unavailable, never empty), the file stays
            state = report.pop("_bindings", None)  # read in the boot's own transaction when nothing changed there
            report["task_bindings"] = store_bindings.import_legacy(root, state=state if report["status"] == "unchanged" else None)
        except Exception as exc:
            log.warning("Task bindings import did not run; it reruns at the next start", exc_info=True)
            store_bindings.record_failure(root, exc)
            report["task_bindings"] = {"error": type(exc).__name__}
        try:
            migrate_cancel_latches(root, candidates=report.pop("_cancel_latches", {}), rebuild=rebuild)
        except (OSError, StoreError) as exc:
            if rebuild or report["status"] != "unchanged":
                raise  # do not recast an import or rebuild failure as a healthy publication
            log.warning("Legacy cancel-latch recheck deferred; recorded cancellation still holds", exc_info=True)
            report["cancel_latch_recheck_error"] = type(exc).__name__
        try:  # unstamped on failure: the next boot repeats it
            report["question_publications"] = migrate_question_publications(root, rebuild=rebuild)
        except Exception as exc:
            log.warning("Legacy question publication import failed; it reruns at the next start", exc_info=True)
            report["question_publications"] = {"error": type(exc).__name__}
        try:  # unstamped on failure: the next boot repeats it
            if removed := retire_sets(root, rebuild=rebuild):
                report["retired_rows"] = removed
        except Exception:
            log.warning("Retired obligation rows not removed; the next start repeats it", exc_info=True)
    append_jsonl(root / "logs/supervisor.jsonl", {"ts": utc_now_iso(), "type": "startup_migration",
        "phase": "completed", "job": "current_store", "counts": {key: value for key, value in report.items()
                                                                  if key != "drives"},
        "duration_seconds": time.monotonic() - started})
    return {"imported": report.get("status") == "completed", **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    report = prepare_startup_state(args.data_root, rebuild=True)
    from ouroboros.model_send_seal import reconcile_model_send_seals
    report["audit"] = reconcile_model_send_seals(args.data_root)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
