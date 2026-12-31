"""Result review — ``review_change(subject="result")``: does this task's result do what was asked?

One subject of the one review machinery: this module composes the subject (what was asked, the reply, what the
task produced, the host-attested verification) and the result brief; the wave itself (the panel, custody, the paid
stamp, $0 reuse, a rejoin, leaving on an addressed message, settlement, the ledger record) is ``review_change``'s
own. Every seat answers one question, judged on the result, and on the method only where the owner's words or
explicit choice fixed it: the work trace is not part of the subject. The subject is frozen once, at the call: its
exact text is retained and its sha is the wave's identity, so the same reply, material and request reuse the settled
record at $0. What the task produced, with each file's retained exact copy and the excerpts a packet seat reads
inline, is ``result_material``'s; retrieving seats read those copies, never a live path that may have changed since.

At delivery the author decides on the review it actually received (owner, 8 Nov 2026): a revised result is not
reviewed again unless the author asks, and delivering it is the author's own acceptance of exactly that subject beside
the reviewers' verdict of the version they saw. No review holds a delivery: Blocking left the product (#3296, #3418).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import pathlib
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.recorded_text import display_text, recorded_json
from ouroboros.result_material import RESULT_WORDS_SOURCE, answer_text, produced_material
from ouroboros.review_waiting import begin_review_wait
from ouroboros.tools.review_subject import FrozenSubject

log = logging.getLogger(__name__)

_FREEZE_SEC = 30.0  # the delivery waits for the writable seats' checking copy: a tree not frozen by then is unavailable
RESULT_LAYER = "result"
RESULT_KIND = "result"
RESULT_ROOT_KIND = "task_result"
RESULT_USER_TURN = "Review the task result against its request, as the instructions above describe."
RECEIVED = "result_review_received"  # llm_trace: {record id: outcome states a hold showed its author} (``_show``)
# The rules a result wave is judged by: this section of docs/CHECKLISTS.md, read from the install as every
# other review surface reads its own section (owner, 18.10: the rubric lives with the other checklists).
RESULT_CHECKLIST_SECTION = "Result Review Checklist"


def refuse_when_off() -> None:
    """Task review Off means no result review at all, whoever asks; change review and ordinary
    child critics stay available. A typed refusal before anything is built or paid."""
    from ouroboros.config import get_task_review_mode

    if get_task_review_mode() == "off":
        from ouroboros.tools.review_change import ReviewChangeArgumentError

        raise ReviewChangeArgumentError(
            "result review is off on this install (task review mode Off): no result review runs; "
            "change review and ordinary child critics stay available")


def result_rubric() -> str:
    """The ``Result Review Checklist`` section every result seat receives."""
    from ouroboros.tools.review_checklist import load_checklist_section

    return load_checklist_section(RESULT_CHECKLIST_SECTION)


def result_rules() -> Dict[str, Any]:
    """The rules a result wave is judged by, in the checklist facts' own shape: the record's provenance, never
    its reuse identity (``result_contract_fingerprint``)."""
    from ouroboros.tools.review_checklist import section_fingerprint

    return section_fingerprint(RESULT_CHECKLIST_SECTION)


# The result brief's own words: how it frames the author's goal and questions, named scope and answer to the
# previous review, in the brief's order, and what a retrieving seat must read and where.
_AUTHOR_WORDS = ("## The author's own goal and questions for this review", "## Scope the author names",
                 "## The author's answer to the previous review of this result")
_READ_SUBJECT = "The subject's exact text is retained at {source}; read it whole. "
_READ_IN_PLACE = ("Every produced file the subject names has the exact copy named beside it: read that copy, which holds the bytes this "
                  "subject names; its live path may have changed since. A symbolic link is its exact link text, named there whole. A file "
                  "without a retained copy is an unverified gap (the subject says why); unverified live-path contents are not proof. "
                  "A copy stands alone under its digest name: a page's links to its stylesheet, pictures or scripts do not resolve "
                  "there; any of those files the task produced is named in the subject under its own path.")
# A packet seat holds only the text. Every session seat reads the same brief: one on another computer receives the
# retained subject and copies it names, exactly, and its host path map (``result_host_sources``, #5066).
_PACKET_MEANS = ("You have no tools and cannot open any file: you have only the text below. A produced file marked \"no "
                 "excerpt\", and the part of a text file past its excerpt, were not shown to you.")
# What a seat on another computer was told before those files travelled to it. No brief sends it now; the contract of
# a panel naming no engine keeps it, so that panel's unchanged briefs keep the reviews already paid for.
_EARLIER_REMOTE = ("This session runs on another computer: the exact copies the subject names are on the Ouroboros "
                   "host, and only what lies inside the folder staged for you travelled there; a file you could not "
                   "open is a gap you name.")


def result_contract_fingerprint(*, remote: bool = False) -> str:
    """The review contract of a result wave's reuse identity (``commit_gate.commit_review_contract_fingerprint``
    over ``result_contract_words``)."""
    from ouroboros.tools.commit_gate import commit_review_contract_fingerprint

    own, packet, retrieving = result_contract_words(remote=remote)
    return commit_review_contract_fingerprint(own, packet=packet, retrieving=retrieving, layer=RESULT_LAYER, shape="array")


def result_contract_words(*, remote: bool = False) -> Tuple[list, list, list]:
    """``(every seat, packet, retrieving)``: the result brief's own text over fixed placeholders in these branches
    (the head with and without the author's words, the subject's frame of what was asked, produced and verified,
    the packet's and a retrieving seat's composition). The rubric (a guide), the request, the reply, the produced
    material and the receipts are data. A panel naming no remote engine keeps ``_EARLIER_REMOTE``'s variants: its
    seats' briefs are unchanged, and so is its identity."""
    from ouroboros.owner_words import reviewer_words_material
    from ouroboros.review_evidence_sections import readings_words_material
    from ouroboros.review_words import words_material
    from ouroboros.tools.review_multi_model import triad_stable_head

    heads = [_brief_head(goal=words, scope=words, review_rebuttal=words, rubric="⟨rubric⟩") for words in ("⟨words⟩", "")]
    produced = {"files": [{"path": "⟨path⟩", "kind": "⟨kind⟩", "sha256": "⟨sha⟩", "size": 1, **branch} for branch in (
                    {"retained": "⟨copy⟩"}, {"retained_gap": "⟨why⟩"}, {"link": "⟨link text⟩"},
                    *({"retained": "⟨copy⟩", **fact} for fact in ({"not_text": "⟨byte kind⟩"}, {"not_text": ""},
                                                                    {"unread": "⟨error⟩"})))],
                "issues": ["⟨issue⟩"], "effects": [{"tool": "⟨tool⟩", "receipt": "⟨receipt⟩", "host_notes": ["⟨note⟩"]}],
                "words_section": "⟨source words⟩", "contents_section": "⟨excerpts⟩"}
    own = [RESULT_CHECKLIST_SECTION, *heads, _SUBJECT_HEAD, *_ASK_WORDS.values(), *readings_words_material(),
           *reviewer_words_material(),
           *words_material(RESULT_WORDS_SOURCE), *(answer_text(reply=reply, produced=material, verification="⟨verification⟩")
             for reply, material in (("⟨reply⟩", produced), ("", {})))]
    retrieving = [_retrieving_task("⟨head⟩", source, "⟨subject⟩") for source in ("⟨source⟩", None)]
    if not remote:
        earlier = f"⟨head⟩\n\n{_READ_IN_PLACE} {_EARLIER_REMOTE}\n\n---\n\n# THE SUBJECT\n\n⟨subject⟩"
        retrieving = [retrieving[0], earlier, retrieving[1], earlier]
    else:
        from ouroboros.tools.review_brief_coupling import paged_review_text

        own.extend(paged_review_text("⟨text⟩", {"path": "⟨path⟩", "sha256": "⟨sha⟩"}, label=f"review {field}",
                                     delegated=False, mapped_path="⟨host path⟩") for field in ("prompt", "instructions"))
    return (own, [RESULT_USER_TURN, triad_stable_head(RESULT_LAYER, ""), _packet_prompt("⟨head⟩", "⟨subject⟩")],
            retrieving)


def latest_reply(ctx: Any) -> str:
    """The reply this task would deliver now (its retained delivery candidate), "" when none."""
    return str(getattr(getattr(ctx, "_delivery_candidate", None), "full_text", "") or "")


# How the subject frames what was asked and what was verified, around the host's records of both.
_ASK_WORDS = {"objective": "The objective above: {author}.", "claims": "claims the result is held to ({source}):",
              "support": " (support: {support})", "unavailable": "claims: unavailable ({error})",
              "none": "(the task states no request beyond its reply)",
              "no_receipts": "(no host-attested verification receipts)",
              "unreadable": "(verification receipts unreadable: {error})"}


def _ask(ctx: Any) -> str:
    """What was asked, host-attested: the task's own request fields (the objective with its author,
    ``owner_words.objective_author_line``), the claims it is held to (an ingress contract's, else the latest plan
    revision's), its owner's words and, beside them, the marks in force at this ask with author, the day each was
    marked and its target (a mark the work under review set itself says so; the room's late reviews follow as
    advice; an unreadable store is one line; ``review_evidence_sections.readings_lines``)."""
    from ouroboros.owner_words import objective_author_text, owner_words_text
    from ouroboros.review_evidence_sections import _accept_effective_claims, _accept_task_contract, readings_lines

    contract = _accept_task_contract(ctx)
    lines: List[str] = []
    for key in ("goal", "objective", "requirements", "interface", "expected_output"):
        value = contract.get(key)
        if value not in (None, "", [], {}):
            lines.append(f"{key}: {display_text(value) if isinstance(value, str) else recorded_json(value, default=str)}")
            if key == "objective":
                lines.append(_ASK_WORDS["objective"].format(author=objective_author_text(ctx)))
    try:
        claims, source, _exhibit = _accept_effective_claims(
            ctx, contract, getattr(ctx, "drive_root", None), str(getattr(ctx, "task_id", "") or ""))
    except Exception as exc:
        claims, source = [], ""
        lines.append(_ASK_WORDS["unavailable"].format(error=f"{type(exc).__name__}: {exc}"))
    if claims:
        lines.append(_ASK_WORDS["claims"].format(source=source or "task contract"))
        lines.extend(f"- {claim.get('claim') or claim}" + (_ASK_WORDS["support"].format(support=claim["support"])
                                                            if claim.get("support") else "")
                     for claim in claims if isinstance(claim, dict))
    words = owner_words_text(ctx, audience="reviewer")
    if words.strip():
        lines.append(words.strip())
    lines += readings_lines(ctx, str(getattr(ctx, "task_id", "") or ""))
    return "\n".join(map(display_text, lines)) or _ASK_WORDS["none"]


def _verification(ctx: Any) -> str:
    from ouroboros import outcomes, utils
    from ouroboros.review_evidence_sections import _accept_receipt_exhibits, _accept_verification_summary

    task_id = str(getattr(ctx, "task_id", "") or "")
    try:
        receipts = outcomes.read_context_verification_receipts(ctx, task_id) if task_id else []
    except Exception as exc:
        return _ASK_WORDS["unreadable"].format(error=f"{type(exc).__name__}: {exc}")
    if not receipts:
        return _ASK_WORDS["no_receipts"]
    return utils.json_dumps_utf8({"summary": _accept_verification_summary(receipts), "receipts": _accept_receipt_exhibits(receipts)},
                                 ensure_ascii=False, indent=1, default=str)


_SUBJECT_HEAD = "# Task result under review\n\n## What was asked\n\n"


def _retained_subject_text(ctx: Any, digest: str) -> str:
    """The exact retained text of this task's result subject ``digest`` (``subject_source``), else ``""``."""
    from ouroboros.artifacts import read_actor_source_bytes, task_artifact_dir_path

    task_id = str(getattr(ctx, "task_id", "") or "")
    if len(digest) != 64 or not task_id:
        return ""
    path = f"source_handles/tool_results/result-subject-{digest[:16]}-{digest}.txt"  # subject_source's own name
    try:
        size = (task_artifact_dir_path(ctx.drive_root, task_id) / path).stat().st_size
        data = read_actor_source_bytes(ctx.drive_root, task_id, {"kind": "task_source", "root": "artifact_store",
                                                                  "path": path, "sha256": digest, "size": size})
    except (OSError, ValueError, TypeError, KeyError):
        return ""
    return data.decode("utf-8", "replace") if hashlib.sha256(data).hexdigest() == digest else ""


def earlier_request_subject(ctx: Any, subject: Any, rows: Optional[List[Dict[str, Any]]] = None, *,
                            state: str) -> Optional[Tuple[Dict[str, Any], Any]]:
    """This task's newest result record of exactly this answer (the same ``tree_sha``: reply, produced material,
    verification) that judged an earlier request, in ``state`` ("pending": a review still running, collected, never
    rebought; "settled": a review of this answer before the owner's words changed), with its own frozen subject rebuilt
    from its retained text. A NOT_DISPATCHED one stands here as its record proves (``_refusal_stands``: a seat that may
    have been sent, or its own standing refusal), never a revised answer; one proven unsent that no longer stands is
    scanned past, and one unreadable now is still this answer's known review (``_earlier_request_record`` names it),
    never scanned past to seat a wave. A settled one whose retained text cannot be read keeps its indexed ``diff_sha``
    (its record is found by it; ``_request_changed_text`` then names every row of my human); a pending one cannot be
    rejoined without its text, so it yields ``(row, None)``: that same running review is still the one owed (its record
    id read at $0, a failed rejoin's explicit choice in ``_owed_wave``), never a reason to seat a second wave."""
    for row in rows if rows is not None else _result_rows(ctx):
        recorded = row.get("subject") or {}
        if (str(recorded.get("tree_sha") or "") != subject.tree_sha or row.get("state") != state
                or str(recorded.get("diff_sha") or "") == subject.diff_sha):
            continue
        if str((row.get("verdict") or {}).get("aggregate") or "") == "NOT_DISPATCHED":
            found = _read(ctx, str(row.get("record_id") or ""))
            if found is not None and not _refusal_stands(found):
                continue
        text = _retained_subject_text(ctx, str(recorded.get("diff_sha") or ""))
        if text.startswith(_SUBJECT_HEAD):
            return row, _historical_subject(subject, text, hashlib.sha256(text.encode("utf-8")).hexdigest())
        if state == "settled" and recorded.get("diff_sha"):
            return row, _historical_subject(subject, "", str(recorded["diff_sha"]))
        if state == "pending" and row.get("record_id"):
            return row, None
    return None


def _words_since(ctx: Any, earlier: str) -> List[str]:
    """My human's rows this run holds now that the earlier subject's request did not carry, each under its stamp as
    every section prints it (``owner_words.words_block``): told by the row's identity, never by likeness of words
    (``owner_relay.words_unseen_in``; what my human replied to is not theirs; a subject that cannot be read back
    names every row)."""
    from ouroboros import owner_relay, owner_words

    return [owner_words.words_block(row) for row in owner_relay.words_unseen_in(ctx, earlier)]


def _request_changed_text(ctx: Any, record: Dict[str, Any], *, outcome: bool = False) -> str:
    """Asked once (owner, 18.10): the only review of this exact answer judged an earlier request. ``outcome``:
    its author has not received that review yet, so its findings ride the same question, whole."""
    earlier = _retained_subject_text(ctx, str((record.get("subject") or {}).get("diff_sha") or ""))
    words = _words_since(ctx, earlier)
    aggregate = str((record.get("verdict") or {}).get("aggregate") or "")
    said = ("was reviewed" if aggregate != "NOT_DISPATCHED" else "had a review that was not sent" if _unsent(record)
            else "had a review that formed no verdict")  # a collected NOT_DISPATCHED is never said to be a review
    lines = [f"[Result review] This exact result {said} (record {record.get('record_id')}: {aggregate}) before "
             "what was asked last changed; its reviewers did not receive these owner input records:"]
    lines += [f"- {text}".replace("\n", "\n  ") for text in words] or [  # each whole and dated, every one
        "- (the request changed: its claims, contract, readings or the room's late reviews; no row of your human is new "
        "to that review)"]
    found = _outcome_lines(ctx, record) if outcome else []
    if found:
        lines += ["What that review found:", *found]
    lines.append("Do they change what was asked? If they do, revise the result, or ask for a review of the current "
                 "request with review_change(subject=\"result\"). If they do not, deliver again: the earlier review "
                 "stands for this result (its findings and enforcement apply as they are).")
    return "\n".join(lines)


def running_earlier_request(ctx: Any, subject: Any) -> Any:
    """The mind's own call of an unchanged answer whose review is still running under an earlier request
    collects that review (its frozen subject); else, its text lost too, the live subject stands (its own call)."""
    found = earlier_request_subject(ctx, subject, state="pending")
    return found[1] if found is not None and found[1] is not None else subject


@dataclasses.dataclass(frozen=True)
class FrozenResult(FrozenSubject):
    """A frozen result subject with what its text names from the inventory: each retained copy as ``(path, sha256,
    size)`` and the workspace the task changed ("" when none), for a seat on another computer
    (``result_host_sources``); never the wave's identity, which the text already binds."""

    copies: Optional[Tuple[Tuple[str, str, int], ...]] = dataclasses.field(default=(), compare=False)
    workspace: str = dataclasses.field(default="", compare=False)


def _historical_subject(subject: Any, text: str, digest: str, **changes: Any) -> Any:
    """A collection key, not fresh evidence. Its exact materials ride only in the recorded start."""
    if isinstance(subject, FrozenResult):
        changes["copies"] = None
    return dataclasses.replace(subject, diff_text=text, diff_sha=digest, **changes)


def result_subject(ctx: Any, request: Any, *, governance_root: Any, answer: Optional[str] = None,
                   produced: Optional[Dict[str, Any]] = None) -> Any:
    """The frozen result subject of this call (``FrozenResult``): its text, its sha as
    the wave's identity, and as root the folder its retrieving seats read (the workspace the task
    changed, else the folder holding the retained subject). ``answer`` is the host's delivery text
    (the Required floor); a mind's call names its reply in ``request.answer`` or reviews its latest."""
    from ouroboros.tools.review_change import ReviewChangeArgumentError
    from ouroboros.tools.review_subject import ReviewSubjectSpec

    reply = str(answer if answer is not None else (getattr(request, "answer", "") or latest_reply(ctx)) or "")
    produced = produced if produced is not None else produced_material(ctx)
    if not reply.strip() and not produced["files"] and not produced["effects"] and not produced.get("observed"):
        raise ReviewChangeArgumentError("subject=result has nothing to review: no reply and nothing this task produced")
    answer_part = answer_text(reply=reply, produced=produced, verification=_verification(ctx))
    answer_sha = hashlib.sha256(answer_part.encode("utf-8")).hexdigest()
    text = _SUBJECT_HEAD + _ask(ctx) + "\n\n" + answer_part  # what is asked now (see earlier_request_subject)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    source = subject_source(ctx, text)
    root = produced["workspace"] or (str(source.parent) if source else str(pathlib.Path(ctx.drive_root)))
    spec = ReviewSubjectSpec(root_kind=RESULT_ROOT_KIND, root=root, kind=RESULT_KIND, governance_root=str(governance_root),
                             surface="result", body_fact="unknown", body_how="", layer=RESULT_LAYER)
    return FrozenResult(spec=spec, diff_text=text, diff_sha=digest, tree_sha=answer_sha, parent_sha="",
                        name_status=tuple(("M", str(item["path"])) for item in produced["files"]),
                        copies=tuple(dict.fromkeys((str(item["retained"]), str(item["sha256"]), int(item["size"]))
                                                   for item in produced["files"] if item.get("retained"))),
                        workspace=str(produced["workspace"] or ""))


def subject_source(ctx: Any, text: str, *, loose: bool = False) -> Optional[pathlib.Path]:
    """The subject's exact text, retained once in the task's artifact store (write-once by digest:
    the same text is the same file); ``None`` when it could not be retained."""
    from ouroboros.artifacts import persist_exact_text_source, task_artifact_dir_path

    root, task_id = getattr(ctx, "drive_root", None), str(getattr(ctx, "task_id", "") or "")
    if root is None or not task_id:
        return None
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    exact, ref, gap = persist_exact_text_source(root, task_id, source_id=f"result-subject-{digest[:16]}", text=text,
                                                loose=loose)
    if gap or exact != text or not ref.get("path"):
        log.warning("result subject of %s not retained: %s", task_id, gap.get("reason") if gap else "readback mismatch")
        return None
    return task_artifact_dir_path(root, task_id) / str(ref["path"])


def _brief_head(*, goal: str, scope: str, review_rebuttal: str, rubric: Optional[str] = None) -> str:
    from ouroboros.triad_review import REVIEW_JSON_ARRAY_CONTRACT

    parts = ["## REVIEW INSTRUCTIONS", "", result_rubric() if rubric is None else rubric]
    for heading, words in zip(_AUTHOR_WORDS, (goal, scope, review_rebuttal)):
        if words.strip():
            parts += [heading, "", words.strip(), ""]
    return "\n".join([*parts, "## Your answer", "", REVIEW_JSON_ARRAY_CONTRACT])


def _packet_head(head: str) -> str:
    """The packet prompt's stable prefix, cached: the brief's head and the packet seat's means."""
    return f"{head}\n\n{_PACKET_MEANS}"


def _packet_prompt(head: str, subject_text: str) -> str:
    return f"{_packet_head(head)}\n\n---\n\n# THE SUBJECT\n\n{subject_text}"


def _retrieving_task(head: str, source: Any, subject_text: str) -> str:
    """Every retrieving seat's one brief: the retained subject's path when it was retained, the copies to read, and
    the subject inline below."""
    where = _READ_SUBJECT.format(source=source) if source else ""
    return f"{head}\n\n{where}{_READ_IN_PLACE}\n\n---\n\n# THE SUBJECT\n\n" + subject_text


def result_host_sources(ctx: Any, subject: Any, source: Any) -> Dict[str, Any]:
    """What a seat whose engine stages its start receives beside the brief (#5066): the retained subject text and
    the retained copies the inventory chose, read confined from this task's store and bound to their sha256 and size
    (``remote_workspace``), never a live path, a sibling or a folder. A neutral root supplies no files; a project
    supplies its ordinary workspace but no reserved review views or nested task store."""
    from ouroboros.artifacts import task_artifact_dir_path

    task_id = str(getattr(ctx, "task_id", "") or "")
    rows = [(str(source), subject.diff_sha, len(subject.diff_text.encode("utf-8")))] if source else []
    rows.extend(subject.copies or ())
    store = str(task_artifact_dir_path(ctx.drive_root, task_id)) if task_id else ""
    return {"_host_inputs": [{"path": path, "kind": "input", "type": "file", "root": store, "sha256": sha, "size": size}
                             for path, sha, size in dict.fromkeys(rows)] if store else [],
            "_result_source": {"neutral": not subject.workspace, "store": store, "drive": str(ctx.drive_root),
                               "task_id": task_id}}


def prepare_result_review(ctx: Any, subject: Any, *, goal: str = "", scope: str = "",
                          review_rebuttal: str = "") -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
    """The result wave assembled for ``review._dispatch_unified_review`` WITHOUT dispatching anything, in
    ``review._prepare_unified_review``'s return shape: every seat of the composed panel answers the one
    result question; a packet seat receives the subject inline, a retrieving seat its own brief naming the
    retained subject and the produced files to read in place."""
    from ouroboros.review_checking import SUBJECT_WORKTREE, wave_checking_source
    from ouroboros.reviewer_slot_config import commit_triad_delivery, row_plan_retrieves
    from ouroboros.tools.review_admission import seat_vectors
    from ouroboros.tools.review_helpers import review_drive_root
    from ouroboros.triad_review import REVIEW_JSON_ARRAY_CONTRACT

    try:
        row_plan = seat_vectors(commit_triad_delivery())
    except ValueError as exc:
        ctx._last_review_block_reason = "infra_failure"
        return None, f"⚠️ REVIEW_BLOCKED: invalid review pool configuration — {exc}", True
    count = len(row_plan.get("models") or [])
    row_plan["parts"] = [("result",)] * count
    head = _brief_head(goal=goal, scope=scope, review_rebuttal=review_rebuttal)
    remote = isinstance(subject, FrozenResult) and any(row_plan.get("engines") or [])
    if remote and (subject.copies is None or subject.copies and not getattr(ctx, "task_id", "")):
        ctx._last_review_block_reason = "degraded_source_unreachable"
        return None, "⚠️ REVIEW_BLOCKED: Remote result sources are not bound to this task's current start.", True
    source = subject_source(ctx, subject.diff_text, loose=True) if remote else subject_source(ctx, subject.diff_text)
    tasks, policies, shas = [""] * count, [None] * count, [""] * count
    task = _retrieving_task(head, source, subject.diff_text)
    digest = hashlib.sha256(task.encode("utf-8")).hexdigest()
    texts: Dict[str, str] = {}
    manifests: List[Dict[str, Any]] = []
    for index in range(count):
        if not row_plan_retrieves(row_plan, index):
            continue
        tasks[index], shas[index], texts[digest] = task, digest, task
        policies[index] = {"output_contract": REVIEW_JSON_ARRAY_CONTRACT, "output_shape": "array"}
        manifests.append({"slot_id": str(row_plan["slot_ids"][index]), "delivery": "retrieving", "parts": ["result"],
                          "brief_chars": len(task), "sha": {"brief": digest}})
    row_plan.update(session_tasks=tasks, session_policies=policies, brief_shas=shas)
    if texts and remote:
        row_plan["session_host_sources"] = result_host_sources(ctx, subject, source)
    routes = list(row_plan.get("routes") or [])
    accesses = list(row_plan.get("session_accesses") or [""] * len(routes))
    seats = [SimpleNamespace(route=route, session_access=access) for route, access in zip(routes, accesses)]
    packet = [str(row_plan["slot_ids"][index]) for index in range(count) if not row_plan_retrieves(row_plan, index)]
    prompt = _packet_prompt(head, subject.diff_text) if packet else ""
    return {
        "prompt": prompt, "stable_prefix_len": len(_packet_head(head)) if packet else 0,
        "models": row_plan["models"], "routes": routes, "row_plan": row_plan,
        "session_task": "", "target_repo": str(subject.spec.root),
        "task_evidence": {}, "preflight_execution": {}, "layer": RESULT_LAYER,
        "governance_manifest": [], "governance_packet_slots": packet,
        "checking_source": wave_checking_source(subject.spec.root, seats, data_root=review_drive_root(ctx),
                                                subject=SUBJECT_WORKTREE, within=_FREEZE_SEC),
        "retrieving_manifests": manifests, "brief_texts": texts, "user_turn": RESULT_USER_TURN,
    }, None, False


# --- The delivery step: binding, and the Required floor ------------------------------------------

def _is_root(ctx: Any) -> bool:
    from ouroboros.task_results import resolve_ctx_lineage

    return bool(resolve_ctx_lineage(ctx).get("is_root_task"))


def required_root_wave(ctx: Any) -> bool:
    """Host fact for panel composition: task review is Required and this task is a root.

    Auto, Off and a child stay on the free ``result`` surface. The model cannot
    supply this; ``compose_panel`` reads it from here.
    """
    from ouroboros.config import get_task_review_mode

    return get_task_review_mode() == "required" and _is_root(ctx)


def required_material(ctx: Any, llm_trace: Dict[str, Any], content: str,
                      produced: Optional[Dict[str, Any]] = None) -> str:
    """Why a result carries work the Required floor guarantees a review for (owner, 8 Nov 2026: created results
    plus an explicitly required review of the answer), else "": ``"observed_production"`` — a file or effect the
    task produced, or a host-observed production whose material capture failed (that failure is a named gap,
    never "nothing produced"); ``"answer_required"`` — the task contract's ``review_answer``; ``"answer_protocol"``
    — the answer line of an adapter's answer protocol (a benchmark's answer is its work product). The expected
    result a task was given is intent, and a plain prose request is the mind's own call, never production."""
    from ouroboros.contracts.task_contract import answer_protocol_active, review_answer_required
    from ouroboros.outcomes import selected_final_answer

    produced = produced if produced is not None else produced_material(ctx)
    if produced["files"] or produced["effects"] or produced.get("observed"):
        return "observed_production"
    if review_answer_required(ctx) and str(content or "").strip():
        return "answer_required"
    return "answer_protocol" if answer_protocol_active(ctx) and selected_final_answer(str(content or ""), llm_trace) else ""


def _result_rows(ctx: Any) -> List[Dict[str, Any]]:
    """This task's own result reviews, newest first (a child's under this root is never this answer's), wherever the
    index keeps them. Advisers alone (Cyber Pro) are heard by their caller and kept, never a review a delivery binds or
    awaits. What of the index could not be read (a file nobody could open: twice) stays named in
    ``ctx._result_rows_gaps``."""
    from ouroboros.review_history import DAMAGED_ROWS, task_rows
    from ouroboros.review_ledger import advisers_only, ledger_root

    rows, gaps, task_id = [], set(), str(getattr(ctx, "task_id", "") or "")
    for _ in range(2 if task_id else 0):  # a file being replaced heals at the second look
        try:
            rows, gaps = task_rows(ledger_root(ctx), task_id, surface="result")
        except Exception as exc:
            log.warning("result records of %s unreadable", task_id, exc_info=True)
            rows, gaps = [], {type(exc).__name__}
        if not gaps - DAMAGED_ROWS:
            break
    if unread := sorted(gaps - DAMAGED_ROWS):
        log.warning("result records of %s read in part: %s", task_id, ", ".join(unread))
    ctx._result_rows_gaps = sorted(gaps)
    return [row for row in rows if not advisers_only(row)]


def settled_result_record(ctx: Any, subject_sha: str, rows: Optional[List[Dict[str, Any]]] = None, *,
                          refusal: bool = False) -> Optional[Dict[str, Any]]:
    """This task's settled result review of exactly this subject (by the mind or the host), else ``None``; with
    ``refusal``, its retained NOT_DISPATCHED record instead (no allowance could buy it, or no counted verdict formed): the
    newest that still stands (``_refusal_stands``), else the newest, so an obsolete unsent one never hides an older one.
    One lookup, three answers: the record; ``None`` with the record id the index names but whose record cannot be read
    now (``_read``) left in ``ctx._result_review_unread`` (a known review, ``_unread_review``'s, never bought again: a
    mind's call and the host's floor may hold different rounds of the same content; never looked up a second time);
    ``None`` and ``""`` when this task holds none. An unreadable newer one is never passed over for an older one."""
    stale, ctx._result_review_unread = None, ""
    for row in rows if rows is not None else _result_rows(ctx):
        if (str((row.get("subject") or {}).get("diff_sha") or "") == subject_sha and row.get("state") == "settled"
                and (str((row.get("verdict") or {}).get("aggregate") or "") == "NOT_DISPATCHED") is refusal):
            record_id = str(row.get("record_id") or "")
            found = _read(ctx, record_id)
            if found is None:
                ctx._result_review_unread = record_id
                return None
            if not refusal or _refusal_stands(found):
                return found
            stale = stale or found
    return stale


def _read(ctx: Any, record_id: str) -> Optional[Dict[str, Any]]:
    """The record of a known id, read again once when a read fails (torn mid-write, its file briefly away), else
    ``None``: the id stays known (``_unread``), its absence is never concluded from one read."""
    from ouroboros import review_ledger as ledger

    for _ in range(2):
        try:
            found = ledger.load_record(ledger.ledger_root(ctx), record_id)
        except ValueError:
            found = None
        if found is not None:
            return found
    return None


def _unread(ctx: Any) -> str:
    """The known record the last ``settled_result_record`` (or ``_other_version``) lookup could not read, else ``""``."""
    return str(getattr(ctx, "_result_review_unread", "") or "")


def _indexed(rows: List[Dict[str, Any]], record_id: str) -> Dict[str, Any]:
    """The index row of ``record_id`` (its subject and verdict), else the bare id."""
    return next((row for row in rows if str(row.get("record_id") or "") == record_id), {"record_id": record_id})


def running_result_review(rows: List[Dict[str, Any]], subject_sha: str) -> str:
    """The record id of this task's result review of exactly this subject that is still running, else ``""``."""
    for row in rows:
        if (str((row.get("subject") or {}).get("diff_sha") or "") == subject_sha
                and row.get("state") == "pending" and row.get("record_id")):
            return str(row["record_id"])
    return ""


def _collect_running(ctx: Any, content: str, record_id: str, subject: Any) -> Dict[str, Any]:
    """Rejoin the running result review ``record_id``, buying no new wave: the same brief and frozen subject, under its
    recorded round (the record's identity never moves to material its seats did not see). A record unread now, or
    one naming no round, is a typed collection gap (``_owed_wave``), never an empty key that could seat a new wave."""
    from ouroboros.review_continuation import ContinuationRefused
    from ouroboros.tools.review_change import ReviewChangeArgumentError, run_review_change

    if subject is None:  # its frozen subject's retained text does not read now (``earlier_request_subject``)
        raise ReviewChangeArgumentError(f"the review named for collection (record {record_id}) cannot be rejoined: "
                                        "its retained subject does not read now")
    record = _read(ctx, record_id) or {}
    retry_key = str((record.get("fingerprints") or {}).get("retry_key") or "")
    if not retry_key:
        raise ReviewChangeArgumentError(f"the review named for collection (record {record_id}) cannot be read "
                                        "with its recorded round now")
    brief = dict(record.get("brief") or {})
    try:  # a continuation chosen on this round is sent first (``review_collection.repair_round``)
        return run_review_change(ctx, subject="result", answer=str(content or ""), goal=str(brief.get("goal") or ""),
                                 scope=str(brief.get("scope") or ""),
                                 author_questions=list(brief.get("author_questions") or []),
                                 reason="Collect the running review of this result", _frozen_result=subject,
                                 _rejoin_retry_key=retry_key)
    except ContinuationRefused as exc:  # recorded, not sent now: the review stays pending, never a new wave
        return {"state": "pending", "record_id": record_id, "continuation": exc.payload()}


def supersede_result_runs(llm_trace: Dict[str, Any], marker: str) -> None:
    """A new delivery candidate (a changed answer, or the same answer over changed evidence) is a new subject,
    on every rail: the result runs bound so far speak for an earlier one. Superseded, never deleted."""
    for run in llm_trace.get("review_runs") or []:
        if isinstance(run, dict) and run.get("surface") == RESULT_KIND and not run.get("superseded_by_revision"):
            run["superseded_by_revision"] = marker


def _supersede_other_result_runs(llm_trace: Dict[str, Any], subject_sha: str) -> None:
    """A result run of an earlier answer never speaks for this one: superseded, never deleted."""
    for run in llm_trace.get("review_runs") or []:
        if (isinstance(run, dict) and run.get("surface") == RESULT_KIND and run.get("binding_hash") != subject_sha
                and not run.get("superseded_by_revision")):
            run["superseded_by_revision"] = subject_sha


def _verdict_facts(record: Dict[str, Any]) -> Dict[str, Any]:
    """A bound run's verdict facts as ``record`` (or its index row) states them; a detail the snapshot does not carry
    (an index row keeps no reason and, beside resolvable sources, no findings) is unknown (``None``), never a zero."""
    verdict = dict(record.get("verdict") or {})
    aggregate = str(verdict.get("aggregate") or "")
    signal = aggregate if aggregate in {"PASS", "FAIL"} else "DEGRADED"
    return {"aggregate_signal": signal, "aggregate": aggregate, "degraded": signal == "DEGRADED",
            "reason": str(verdict["reason"] or "") if "reason" in verdict else None,
            "critical_count": len(verdict["critical_findings"] or []) if "critical_findings" in verdict else None,
            "dispatch_refusal": str((record.get("dispatch_refusal") or {}).get("kind") or ""),
            **({"unsent": True} if _unsent(record) else {})}  # beside the counted verdict, never instead of it


def _bind_review_run(llm_trace: Dict[str, Any], record: Dict[str, Any], subject_sha: str,
                     enforcement: str, *, earlier_request: bool = False, earlier_revision: bool = False) -> Dict[str, Any]:
    """The result review bound to the delivered answer, in the task's review runs the outcome axes read.
    ``earlier_request``: the mind judged that the owner's words since this review do not change what was
    asked, so the review of this exact answer stands for the current request too. ``earlier_revision``: the
    review judged an earlier version of this result and stands beside the delivered one as that version's
    (``reviewed_subject_sha``), never as a review of the delivered bytes (owner, 8 Nov 2026). ``unsent``: ``_unsent``."""
    from ouroboros.review_seat_outcome import outcome_identity

    runs = llm_trace.setdefault("review_runs", [])
    record_id = str(record.get("record_id") or "")
    bound = next((run for run in runs if isinstance(run, dict) and run.get("panel_id") == record_id), None)
    facts, outcomes = _verdict_facts(record), outcome_identity(record)
    aggregate = facts["aggregate"]
    for refused in (run for run in runs if aggregate != "NOT_DISPATCHED" and not earlier_revision and isinstance(run, dict)):
        if refused.get("aggregate") == "NOT_DISPATCHED" and refused.get("binding_hash") == subject_sha:
            refused["superseded_by_revision"] = record_id  # a review that ran answers what its $0 refusal could not
    reviewed = str((record.get("subject") or {}).get("diff_sha") or "")
    if bound is not None:
        if earlier_request or earlier_revision or reviewed == subject_sha:
            bound["binding_hash"] = subject_sha
        if earlier_request:
            bound["earlier_request"] = True
        if earlier_revision:
            bound.update(earlier_revision=True, reviewed_subject_sha=reviewed)
        elif reviewed == subject_sha:  # the exact subject it reviewed is delivered again
            for key in ("earlier_revision", "reviewed_subject_sha"):
                bound.pop(key, None)
        if bound.get("binding_hash") == subject_sha:
            bound.pop("superseded_by_revision", None)  # the exact subject it reviewed is current again
        if record.get("state") != "pending":
            bound.pop("pending_finish", None)  # the review an earlier delivery left running has settled
        # A genuinely new outcome under the same record (a continued seat, a late answer under the same
        # operation) refreshes the binding; the author's earlier informed finish read the old outcome.
        known, at = bound.get("outcomes"), len(llm_trace.get("tool_calls") or [])  # ``_told_last`` orders by ``at``
        if (known != outcomes) if known is not None else any(
                facts[k] is not None and bound.get(k) != facts[k] for k in ("aggregate", "critical_count", "reason")):
            bound.pop("unsent", None)
            bound.update(facts, verdict_at_call=at)
            bound.pop("informed_finish", None)
        bound["outcomes"] = outcomes
        return bound
    bound = {"surface": RESULT_KIND, "authority": "host_root", "panel_id": record_id, "record_id": record_id,
             "binding_hash": subject_sha, **facts, "enforcement": enforcement, "outcomes": outcomes,
             "verdict_at_call": len(llm_trace.get("tool_calls") or []),
             **({"earlier_request": True} if earlier_request else {}),
             **({"earlier_revision": True, "reviewed_subject_sha": reviewed} if earlier_revision else {})}
    runs.append(bound)
    return bound


def pending_review_choice_offered(ctx: Any) -> bool:
    """While a result review of this answer is still running, a root's mind may choose ``pending_review=finish``:
    deliver now, the reviewers settle later (``finish_task`` accepts that choice on a root only)."""
    return bool(getattr(ctx, "_result_review_pending", "")) and _is_root(ctx)


def _finishes_before_verdict(ctx: Any, content: str) -> bool:
    """The author chose to deliver while its review still runs: a root by the offered ``pending_review=finish``, a child,
    never offered it, by its reasoned finish of this answer (``_decided``); never the default."""
    if pending_review_choice_offered(ctx):
        return str(getattr(ctx, "_acceptance_pending_review_choice", "") or "") == "finish"
    return bool(getattr(ctx, "_result_review_pending", "")) and _decided(ctx, content)


def _finish_now(ctx: Any) -> str:
    """How this author delivers before the verdict (``_finishes_before_verdict``), in its handback."""
    return "pending_review=finish and a rationale" if pending_review_choice_offered(ctx) else "a rationale"


def _seat_gap_lines(rows: Any) -> List[str]:
    """One line per seat row naming a failed host preparation (its ``service_gap``), in the receipts' words."""
    from ouroboros.helper_receipt import service_gap_fact, service_gaps

    return [f"Reviewer seat {row.get('seat_id') or '?'}: {said}" for row in rows
            for said in service_gaps(service_gap_fact(row).get("service_gap"))]


def _open_seat_gap_suffix(rows: Any) -> str:
    """Pending handbacks show preparation gaps without saying an open seat is live."""
    from ouroboros.review_ledger import seat_open

    return "".join(f"\n{line}" for line in _seat_gap_lines(
        row for row in rows if isinstance(row, dict) and seat_open(row)))


def _outcome_lines(ctx: Any, record: Dict[str, Any], fresh: Optional[set] = None) -> List[str]:
    """A review's outcome, whole: every finding in the record's order (critical, advisory, then an added
    reviewer's, heard and never counted), each seat's failed host preparation (its ``service_gap``, as receipts say
    it) and why no verdict formed when none did. Nothing is cut; with ``fresh`` (``_fresh_seats``), the findings and
    gaps of seats already received are not repeated (a finding naming no seat still is)."""
    verdict = dict(record.get("verdict") or {})
    aggregate = str(verdict.get("aggregate") or "")
    lines = [f"- {finding.get('severity') or 'advisory'} ({finding.get('seat_id') or 'reviewer'}{note}): "
             f"{finding.get('item') or ''} {finding.get('reason') or ''}".rstrip()
             for name, note in (("critical_findings", ""), ("advisory_findings", ""),
                                ("additional_findings", "; added reviewer, heard, not counted"))
             for finding in verdict.get(name) or [] if isinstance(finding, dict)
             and (fresh is None or not finding.get("seat_id") or str(finding["seat_id"]) in fresh)]
    from ouroboros.tools.review_change import _result_with_stopped_offers

    lines += _seat_gap_lines(row for row in record.get("rows") or ()
                             if isinstance(row, dict) and (fresh is None or str(row.get("seat_id") or "") in fresh))
    from ouroboros.review_execution_projection import seat_marks_said
    from ouroboros.review_ledger import NOT_PERFORMED_PHRASES, ledger_root
    from ouroboros.review_seat_outcome import uncounted_answers

    lines += [f"{row['said']}\n{row['words']}".rstrip() for row in uncounted_answers(lambda: ledger_root(ctx), record, fresh)]
    lines += seat_marks_said(row for row in record.get("rows") or ()
                             if isinstance(row, dict) and (fresh is None or str(row.get("seat_id") or "") in fresh))
    if offers := _result_with_stopped_offers(ctx, record, reused=True)["continuable_seats"]:
        lines.append("Stopped reviewers you may continue: review_change(review_reference="
                     + json.dumps({"record_id": record.get("record_id"), "task_id": record.get("task_id"), "surface": "result"})
                     + ", continue_seats=" + json.dumps([{k: o[k] for k in ("seat_id", "operation_id")} for o in offers]) + ").")
    refusal = str((record.get("dispatch_refusal") or {}).get("message") or "")
    if aggregate == "NOT_DISPATCHED" and _unsent(record):
        lines.append(refusal or "No review was dispatched.")
    elif aggregate == "NOT_DISPATCHED":  # the counted verdict alone; the whole wave says whether anything was sent
        from ouroboros.review_state import review_participation

        sent = {"answered": ", though a reviewer answered", "sent": ", though it was sent to a reviewer"}.get(
            review_participation(record), ", and whether it reached a reviewer is unknown")
        lines += [*([refusal] if refusal else []), f"No verdict was formed{sent}; the record names each seat's state."]
    elif aggregate not in {"PASS", "FAIL"}:
        reason = str(verdict.get("reason") or "unknown")
        lines.append(f"No verdict was formed ({NOT_PERFORMED_PHRASES.get(reason, reason)}); the record names each seat's state.")
    return lines


def _findings_text(ctx: Any, record: Dict[str, Any], *, revised: bool = False, fresh: Optional[set] = None) -> str:
    """Hand back the whole outcome and what the author may do next (another wave is its own call); only a PASS or FAIL is
    said as a verdict: a wave proven unsent says so (``_unsent``), another NOT_DISPATCHED that no verdict formed without
    saying it was reviewed (an adviser may have answered, a send may be unknown), any other outcome that no verdict formed.
    ``fresh``: only the outcomes not shown before (``_outcome_lines``), said so."""
    aggregate, rid = str((record.get("verdict") or {}).get("aggregate") or ""), record.get("record_id")
    judged, version = aggregate in {"PASS", "FAIL"}, "an earlier version of your result" if revised else "your result"
    said = f": {aggregate}." if judged else f", but no verdict formed: {aggregate}."
    head = (f"[Result review] The review of {version} was not sent (record {rid}): {aggregate}." if _unsent(record)
            else f"[Result review] No verdict formed on the review of {version} (record {rid}): {aggregate}."
            if aggregate == "NOT_DISPATCHED"
            else f"[Result review] {version[0].upper() + version[1:]} was reviewed{'' if revised else ' before delivery'} (record {rid}){said}")
    if revised:
        head += " Your current result differs and was not reviewed" + ("; this verdict stays that version's." if judged else ".")
    if fresh is not None:
        head += " Below are only the outcomes that reached it since you last saw this review."
    lines = [head, *_outcome_lines(ctx, record, fresh)]
    lines.append("You decide: deliver it, or revise it (a revision is not reviewed again unless you ask); nothing is "
                 "delivered until you answer again."
                 if aggregate == "PASS" and not revised else
                 "You decide: revise the result, deliver it as it is" + ("" if aggregate == "PASS" else " with your reasons")
                 + " (finish_task rationale), or ask for another review with review_change(subject=\"result\"), which "
                 "may spend a paid review; a revised result is not reviewed again unless you ask, and delivering it is your own "
                 "acceptance beside this " + ("verdict" if judged else "outcome") + ". Nothing is delivered until you answer again.")
    return "\n".join(lines)


def _outcome_keys(record: Dict[str, Any]) -> set:
    """What a review concluded, by identity: each seat's actual outcome with its status, counted seats and
    added ones alike (``review_waiting.outcome_states``), else the record itself (a $0 refusal has no seat
    outcome). A revision that records cost keeps it; a new outcome under the same record changes it."""
    from ouroboros.review_waiting import outcome_states

    return set(outcome_states(record)) or {str(record.get("record_id") or "")}


def _outcome_received(ctx: Any, llm_trace: Dict[str, Any], record: Dict[str, Any]) -> bool:
    """Whether this exact outcome already reached its author whole: shown by this step's hold (``_result_review_shown``)
    or returned complete by a review tool with its ``review_waiting.publish_delivery`` receipt (no ``result_partial``;
    a $0 refusal, no seat's, is whole in it). A [Selected results] notice or readiness peek is no such delivery."""
    return _outcome_keys(record) <= _received_states(ctx, llm_trace, str(record.get("record_id") or ""))


def _fresh_seats(ctx: Any, llm_trace: Dict[str, Any], record: Dict[str, Any]) -> Optional[set]:
    """The seats whose closed outcome (each row's own ``outcome_states``) its author has not received, once some outcome
    of this record already reached it; ``None`` when none did (all of it is new). Received is never shown again."""
    from ouroboros.review_waiting import outcome_states

    seen = _received_states(ctx, llm_trace, str(record.get("record_id") or ""))
    if not seen & _outcome_keys(record):
        return None
    return {str(row.get("seat_id") or "") for row in record.get("rows") or () if isinstance(row, dict)
            and not set(outcome_states({**record, "rows": [row]})) <= seen}


def _received_states(ctx: Any, llm_trace: Dict[str, Any], record_id: str) -> set:
    """This step's shown states, every record's (readers compare them with one record's own), and this record's own."""
    return set(getattr(ctx, "_result_review_shown", None) or ()) | _own_receipts(llm_trace, record_id)


def _own_receipts(llm_trace: Dict[str, Any], record_id: str) -> set:
    """The outcome states of this record alone that reached its author whole: a review tool's ``review_delivery``
    receipt naming it, or a hold's kept under its id (``RECEIVED``; an older trace kept them on its bound run's
    ``received_states``). Another wave's never count. States prove that an answer arrived, never which verdict it
    carried: the verdict told is ``_told_last``'s (a hold, a bound run, or a receipt's own rendered ``verdict``)."""
    held = llm_trace.get(RECEIVED)
    entry = held.get(record_id) if isinstance(held, dict) else None
    seen = set(map(str, entry.get("states") or ())) if isinstance(entry, dict) else set(map(str, entry or ()))
    for call in llm_trace.get("tool_calls") or []:
        meta = call.get("tool_result_meta") if isinstance(call, dict) else None
        receipt = meta.get("review_delivery") if isinstance(meta, dict) else None
        if isinstance(receipt, dict) and not call.get("result_partial") and str(receipt.get("record_id") or "") == record_id:
            seen.update([*map(str, receipt.get("outcome_states") or ()), record_id])
    for run in llm_trace.get("review_runs") or ():
        if isinstance(run, dict) and run.get("panel_id") == record_id:
            seen.update(map(str, run.get("received_states") or ()))
    return seen


def _shown_verdict(llm_trace: Dict[str, Any], record_id: str) -> str:
    """The settled verdict a handback of this record named last (``_show``: its findings, a question about changed
    words, or a body unread now): ``""`` when the author saw it pending or never saw it whole. A review tool's whole
    response and a bound run name theirs apart; which was told last is ``_told_last``'s."""
    held = llm_trace.get(RECEIVED)
    entry = held.get(record_id) if isinstance(held, dict) else None
    return str(entry.get("verdict") or "") if isinstance(entry, dict) else ""


def _told_last(llm_trace: Dict[str, Any], record_id: str, run: Optional[Dict[str, Any]] = None) -> str:
    """The settled verdict of ``record_id`` its author was told last: a hold's (``_shown_verdict``), its bound run's,
    or a review tool's whole response (the ``verdict`` its ``review_delivery`` receipt rendered, or a ``review_status``
    that named this settled record's ``wave_record_verdict``, no row's words; a partial, older or verdict-less one
    names none), ordered by how many tool calls the trace held when each was set; a hold or run kept before that order
    existed precedes every ordered one, the run before the hold as before."""
    held = llm_trace.get(RECEIVED)
    told = [(-1, 0, "")]
    for rank, source, key in ((1, held.get(record_id) if isinstance(held, dict) else None, "verdict"),
                              (2, run, "aggregate")):
        if isinstance(source, dict) and source.get(key):
            at = source.get("verdict_at_call")
            told.append((at if isinstance(at, int) else -1, rank, str(source[key])))
    for index, call in enumerate(llm_trace.get("tool_calls") or ()):
        meta = call.get("tool_result_meta") if isinstance(call, dict) else None
        for key in ("review_delivery", "wave_record_verdict"):
            receipt = meta.get(key) if isinstance(meta, dict) else None
            if (isinstance(receipt, dict) and receipt.get("verdict") and not call.get("result_partial")
                    and str(receipt.get("record_id") or "") == record_id):
                told.append((index, 3, str(receipt["verdict"])))
    return max(told)[2]


def _verdict_received(ctx: Any, llm_trace: Dict[str, Any], record: Dict[str, Any]) -> bool:
    """Whether ``record``'s outcome reached its author whole (``_outcome_received``) and, but for a PASS, its verdict
    is the one told last (``_told_last``; read before a delivery binds it): a list of seat answers names no verdict,
    so no decision is taken over a FAIL its author was never told."""
    record_id = str(record.get("record_id") or "")
    run = next((item for item in llm_trace.get("review_runs") or () if isinstance(item, dict)
                and item.get("panel_id") == record_id), None)
    aggregate = str((record.get("verdict") or {}).get("aggregate") or "")
    return _outcome_received(ctx, llm_trace, record) and aggregate in {"PASS", _told_last(llm_trace, record_id, run)}


def _ready_first(ctx: Any, llm_trace: Dict[str, Any], record_id: str, hold: Any, record: Dict[str, Any], *,
                 uncollected: bool = False) -> bool:
    """Show the outcomes of ``record`` (one snapshot, read once by the caller) not yet received before a reasoned
    pending finish. A failed rejoin (``uncollected``) hands back its record snapshot and the collection gap even without
    new outcomes; an open seat does not prove a live reviewer."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_waiting import outcome_states

    seen = _received_states(ctx, llm_trace, record_id)
    rows = record.get("rows") or []
    closed = [row for row in rows if not ledger.seat_open(row)]
    ready = [row for row, state in zip(closed, outcome_states(record)) if state not in seen]
    if not ready and not uncollected:
        return False
    ctx._acceptance_pending_review_choice = ""  # the author chooses after this handback
    lead = (f"[Result review] Could not rejoin collection of the original review (record {record_id}). "
            "Unconfirmed reviewer outcomes remain unknown."
            if uncollected else
            f"[Result review] Review record {record_id}; unresolved seats: {len(rows) - len(closed)}.")
    detail = ("\nRecorded outcomes not yet shown to you:\n" + json.dumps(ready, ensure_ascii=False, indent=2, default=str)
              if ready else "")
    return _show(ctx, hold, lead + detail + f"\nFinish with {_finish_now(ctx)} to deliver now, or collect this same "
                 f"review again. {_DELIVERY_COST} Any late outcome remains owed."
                 + _open_seat_gap_suffix(rows),
                 record, "pending_ready" if ready else "pending", outcome=bool(ready), llm_trace=llm_trace,
                 names_verdict=False)  # this text lists seat answers, not a panel verdict


def _show(ctx: Any, hold: Any, text: str, record: Dict[str, Any], cause: str, *, outcome: bool = True,
          llm_trace: Optional[Dict[str, Any]] = None, names_verdict: bool = True) -> bool:
    """Deliver the handback before recording what it showed under this wave's id: the outcome states it rendered
    (``outcome``) and, apart from them, the settled verdict its text named (``names_verdict``), which is then the one
    its author was told last, a bound run's included. A list of seat outcomes does not show the panel's verdict, nor
    erase one the author saw earlier. A question about changed owner words, or a verdict whose record cannot be read
    now, names that verdict and certifies no newly rendered outcome."""
    ctx._completion_hold_cause = cause  # each hold names its cause to the delivery owner
    hold(text)
    rid = str(record.get("record_id") or "")
    settled = names_verdict and record.get("state") == "settled"
    said = str((record.get("verdict") or {}).get("aggregate") or "") if settled else ""
    if llm_trace is not None and (outcome or said):
        received = llm_trace.setdefault(RECEIVED, {})
        entry = received.get(rid) if isinstance(received.get(rid), dict) else {}
        at = len(llm_trace.get("tool_calls") or []) if said else entry.get("verdict_at_call")  # ``_told_last``'s order
        received[rid] = {"states": sorted({*(entry.get("states") or ()), *(_outcome_keys(record) if outcome else ())}),
                         "verdict": said or str(entry.get("verdict") or ""),
                         **({"verdict_at_call": at} if isinstance(at, int) else {})}
        for run in llm_trace.get("review_runs") or ():  # a run bound to an earlier verdict now holds the one told
            if said and isinstance(run, dict) and run.get("panel_id") == rid and run.get("aggregate") not in {
                    "", None, said}:
                run.pop("unsent", None)
                run.pop("informed_finish", None)  # that finish read the earlier verdict
                run.update(_verdict_facts(record), verdict_at_call=at)
    if outcome:
        from ouroboros.review_waiting import acknowledge_delivery, outcome_states

        shown = getattr(ctx, "_result_review_shown", None) or []
        ctx._result_review_shown = list(dict.fromkeys([*shown, *sorted(_outcome_keys(record))]))
        acknowledge_delivery(ctx, {"record_id": rid,
                                   "outcome_states": outcome_states(record)})
    return True


def _ceiling(refusal: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """The review ceiling in force, or the one a $0 refusal met (its ``dispatch_refusal.cap``) when it names it."""
    from ouroboros.review_cycles import review_max_cycles
    return (refusal.get("dispatch_refusal") or {}).get("cap", review_max_cycles()) if refusal else review_max_cycles()


def _unsent(record: Dict[str, Any]) -> bool:
    """Whether a settled NOT_DISPATCHED record proves its whole wave sent nothing: its own refusal, or a close with nothing
    dispatched over a retained roster, and no operation of any seat (an adviser's, one a Continue superseded) sent,
    answered or unresolved (``review_state.review_participation``). A counted verdict alone never proves it."""
    from ouroboros.review_state import review_participation

    verdict = record.get("verdict") or {}
    witnessed = bool(record.get("dispatch_refusal")) or (verdict.get("reason") == "nothing_dispatched" and any(
        isinstance(row, dict) for row in record.get("rows") or ()))
    return (record.get("state") == "settled" and verdict.get("aggregate") == "NOT_DISPATCHED" and witnessed
            and review_participation(record) == "refused")


def _refusal_stands(record: Dict[str, Any]) -> bool:
    """Whether a settled record of this subject still answers a Required finish. One whose wave may have sent anything (an
    adviser answered, a send observed or unresolved) stands as recorded, as does every verdict: never a second paid wave.
    Of a wave proven unsent (``_unsent``): a paid-cycle refusal while its ceiling is in force and any other refusal of its
    own stand; an earlier deadline reserve's is read anew and a reservation closed with nothing dispatched never stands."""
    if not _unsent(record):
        return True
    refusal = record.get("dispatch_refusal") or {}
    if refusal.get("kind") == "review_cycles_exhausted":
        return _ceiling(record) == _ceiling()
    return bool(refusal) and refusal.get("kind") != "deadline_reserve"


def _reserve_refused(ctx: Any, llm_trace: Dict[str, Any], outcome: Optional[Dict[str, Any]] = None) -> bool:
    """The deadline reserve began before the host's own wave (read now) or while it was prepared (its typed answer,
    ``review_change._refuse_deadline_reserve``; never a record reused at $0): nothing was asked. The ledger keeps that
    $0 record; root and Presence record this delivery's decision, never a reviewers' outcome bound, held or re-asked."""
    from ouroboros.deadline_utils import review_deadline_reserve_exhausted

    hit = review_deadline_reserve_exhausted(ctx) if outcome is None else None
    refusal = {} if outcome is None or outcome.get("reused") else outcome.get("dispatch_refusal") or {}
    words = (f"{hit['remaining_sec']:.1f}s remained before the deadline, inside the {hit['reserve_sec']:.0f}s finalization "
             "reserve") if hit else str(refusal.get("message") or "")
    if hit is None and refusal.get("kind") != "deadline_reserve":
        return False
    record_review_decision(llm_trace, "deadline_reserve", words, ctx=ctx)
    return True


def _acceptance(ctx: Any, subject_sha: str, record: Optional[Dict[str, Any]], *, pending: bool = False,
                unread_received: Optional[set] = None) -> Dict[str, Any]:
    """The author's own acceptance of the delivered result (owner, 8 Nov 2026): bound to its exact subject (the ask,
    the reply, the files and effects, the verification) and to the outcome it actually received, with the reason its
    completion gave. Exposure, never agreement; never a reviewer verdict and never carried to another subject.
    ``unread_received``: the record cannot be read now (``_unread_review``), so its outcomes are only the states that
    reached the author (possibly none) and ``outcome_detail`` says the rest of that record was not read."""
    rationale = str((getattr(ctx, "_completion_selected", None) or {}).get("rationale") or "").strip()
    outcomes = sorted(unread_received) if unread_received is not None else sorted(_outcome_keys(record)) if record else []
    return {"subject_sha": subject_sha, "record_ids": [str(record.get("record_id") or "")] if record else [],
            "outcomes": outcomes, **({"outcome_detail": "unread"} if unread_received is not None else {}),
            **({"rationale": rationale} if rationale else {}), **({"pending": True} if pending else {})}


def _after_refusal(ctx: Any, llm_trace: Dict[str, Any], subject_sha: str, refusal: Dict[str, Any],
                   shown: Optional[Dict[str, Any]] = None) -> bool:
    """A $0 refusal of this result's review (its allowance is spent; ``refusal`` as this step kept it) was already shown,
    and the mind delivers: its own informed decision, on that refusal's own run only, bound to the outcome it received
    when that record (``shown``, read now) is the run's."""
    refused_id = str(refusal.get("record_id") or "")
    run = next((item for item in llm_trace.get("review_runs") or [] if isinstance(item, dict)
                and item.get("surface") == RESULT_KIND and item.get("binding_hash") == subject_sha
                and not item.get("superseded_by_revision") and (not refused_id or item.get("record_id") == refused_id)),
               None)
    if run is not None and shown is not None and run.get("record_id") == shown.get("record_id"):
        run = _bind_review_run(llm_trace, shown, subject_sha, "advisory")  # its outcome as received, not a stale copy
        run["informed_finish"] = _acceptance(ctx, subject_sha, shown)
    elif run is not None:
        run["informed_finish"] = _acceptance(ctx, subject_sha, {"record_id": run.get("record_id")})
    return False


def record_review_decision(llm_trace: Dict[str, Any], trigger: str, reason: str = "", *, ctx: Any = None) -> None:
    """Configured mode and trigger, never mode as eligibility: the outcome derives that from bound reviews.
    This delivery replaces the decision, not those reviews or their verdicts."""
    from ouroboros.config import get_task_review_mode

    decision = llm_trace.setdefault("review_decision", {})
    decision.pop("eligibility", None)  # older delivery decisions put the mode in this field
    decision.update(mode=get_task_review_mode(), trigger=trigger)
    if reason:
        decision["reason"] = reason
    else:
        decision.pop("reason", None)


def _other_version(ctx: Any, subject: Any, rows: List[Dict[str, Any]], *, state: str, required: bool = False) -> Any:
    """This task's newest result review of another version of its result, in ``state``: a pending one as ``(row, its
    frozen subject)`` from its retained text (collectable), or ``(row, None)`` when that text cannot be read now
    (as ``earlier_request_subject``'s: still the review owed, never a second wave); a settled one of other bytes (another
    ``tree_sha``; the same bytes under changed words are ``earlier_request_subject``'s) as its record, its $0 refusal too
    (a revision keeps the review chosen for it, as after a FAIL; root, 9 Nov). An obsolete unsent record
    (``_refusal_stands``) never hides an older one, and answers only when nothing older does, never for Required. A settled
    one unreadable now is that known review: ``None`` with its id left in ``ctx._result_review_unread``
    (``_unread_review``), never a floor bought over it. Never a child's (``_result_rows``)."""
    stale = None
    if state == "settled":
        ctx._result_review_unread = ""
    for row in rows:
        recorded = row.get("subject") or {}
        if (row.get("state") != state or str(recorded.get("diff_sha") or "") == subject.diff_sha
                or (state == "settled" and str(recorded.get("tree_sha") or "") == subject.tree_sha)):
            continue
        if state == "settled":
            found = _read(ctx, str(row.get("record_id") or ""))
            if found is None:
                ctx._result_review_unread = str(row.get("record_id") or "")
                return None
            if _refusal_stands(found):
                return found
            stale = stale or found
            continue
        text = _retained_subject_text(ctx, str(recorded.get("diff_sha") or ""))
        if not text.startswith(_SUBJECT_HEAD):
            return row, None  # the running review still owed; rejoining it is a collection gap (``_owed_wave``)
        return row, _historical_subject(subject, text, hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                        tree_sha=str(recorded.get("tree_sha") or subject.tree_sha))
    return None if required else stale


def _earlier_request_record(ctx: Any, frozen: Any, rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The settled record behind ``earlier_request_subject``'s frozen subject: its verdict, else its NOT_DISPATCHED record
    while that stands (``_refusal_stands``). One unread now stays named in ``ctx._result_review_unread`` (``_unread``)."""
    ctx._result_review_unread = ""
    found = settled_result_record(ctx, frozen.diff_sha, rows)
    if found is None and not _unread(ctx):
        found = settled_result_record(ctx, frozen.diff_sha, rows, refusal=True)
    return found if found and _refusal_stands(found) else None


def _standing_older(ctx: Any, subject: Any) -> Optional[Dict[str, Any]]:
    """Read again once a collected round settled proven unsent and no longer standing: the review it hid, as the lookups
    find it without that round (of exactly this answer under earlier words, else of another version: a revision keeps
    the review chosen for it), so Required's floor is seated only when none stands; one of exactly this answer unread now
    stays named (``_unread``)."""
    ctx._result_review_unread = ""
    rows = _result_rows(ctx)
    found = earlier_request_subject(ctx, subject, rows, state="settled")
    if found is not None:
        return _earlier_request_record(ctx, found[1], rows)
    return _other_version(ctx, subject, rows, state="settled", required=True)


def _finish_or_ready(ctx: Any, llm_trace: Dict[str, Any], record_id: str, hold: Any, subject: Any,
                     reviewed: Dict[str, Any]) -> bool:
    """The author chose to finish while its review runs: ONE read of that record shows what reached it unseen
    (``_ready_first``, which holds), else that same snapshot is what the acceptance names (``_finish_pending``); an
    outcome that lands after this read stays owed, never named as received. A snapshot that settled since the index
    was read runs no longer: until its verdict reached the author (``_verdict_received``) it is handed back whole,
    naming that verdict, and the author decides after it; a list of its seats never stands for that verdict."""
    record = _read(ctx, record_id)
    if record and record.get("state") == "settled" and not _verdict_received(ctx, llm_trace, record):
        ctx._acceptance_pending_review_choice = ""  # the author chooses after this handback
        aggregate = str((record.get("verdict") or {}).get("aggregate") or "")
        tree = str(getattr(subject, "tree_sha", "") or "")
        revised = bool(tree) and str((record.get("subject") or {}).get("tree_sha") or tree) != tree
        fresh = _fresh_seats(ctx, llm_trace, record) if aggregate == "NOT_DISPATCHED" else None
        return _show(ctx, hold, _findings_text(ctx, record, revised=revised, fresh=fresh), record,
                     "revision" if revised else "pass" if aggregate == "PASS" else "findings", llm_trace=llm_trace)
    return (_ready_first(ctx, llm_trace, record_id, hold, record or {})
            or _finish_pending(ctx, llm_trace, record_id, subject, record, reviewed=reviewed))


def _finish_pending(ctx: Any, llm_trace: Dict[str, Any], record_id: str, subject: Any,
                    record: Optional[Dict[str, Any]] = None, *, reviewed: Optional[Dict[str, Any]] = None) -> bool:
    """A reasoned finish while the owed review still runs (owner, 8 Nov 2026; never the default): the author's
    acceptance of the exact subject beside no conclusion yet (Done with warnings); the late outcome stays owed. The PASS
    or FAIL told last is the run's (``_told_last``: one bound before a seat was continued, a handback's, or a review
    tool's whole response; its details unknown here), and the acceptance names the outcomes
    ``record`` (the snapshot ``_ready_first`` read) closed, never the bare id over them. The run keeps which version its
    reviewers judged (``record``'s subject, else ``reviewed``, its indexed one): another version's review stands beside
    the delivered one as that version's, a review of it under earlier words as that request's (``_bind_review_run``)."""
    runs = llm_trace.setdefault("review_runs", [])
    run = next((item for item in runs if isinstance(item, dict) and item.get("panel_id") == record_id), None)
    if run is None:
        run = {"surface": RESULT_KIND, "authority": "host_root", "panel_id": record_id, "record_id": record_id,
               "aggregate_signal": "", "aggregate": "", "degraded": False, "enforcement": "advisory"}
        runs.append(run)
    told = _told_last(llm_trace, record_id, run)
    if told in {"PASS", "FAIL"} and told != run.get("aggregate"):  # a later handback or tool response told another
        for key in ("reason", "critical_count", "unsent"):  # what was told states the verdict alone
            run.pop(key, None)
        run.update(aggregate_signal=told, aggregate=told, degraded=False,
                   verdict_at_call=len(llm_trace.get("tool_calls") or []))
    seen, tree = (record or {}).get("subject") or reviewed or {}, str(getattr(subject, "tree_sha", "") or "")
    judged = str(seen.get("diff_sha") or subject.diff_sha)
    for key in ("superseded_by_revision", "earlier_revision", "reviewed_subject_sha", "earlier_request"):
        run.pop(key, None)
    run.update(binding_hash=subject.diff_sha, pending_finish=True, **(
        {"earlier_revision": True, "reviewed_subject_sha": judged} if str(seen.get("tree_sha") or tree) != tree
        else {"earlier_request": True} if judged != subject.diff_sha else {}))
    run["informed_finish"] = _acceptance(ctx, subject.diff_sha, record or {"record_id": record_id}, pending=True)
    record_review_decision(llm_trace, "pending_finish", ctx=ctx)
    return False


def _unread_review(ctx: Any, hold: Any, llm_trace: Dict[str, Any], subject: Any, row: Dict[str, Any], *,
                   content: str, speech: bool = False) -> bool:
    """A settled review the index names (``row``: its id, subject and verdict) whose record cannot be read now
    (``_read``): still the known review of this answer, of it under earlier words, or of an earlier version, never an
    absent one (no wave is bought, Required's floor included) and never a running one (nothing settles it later: no
    late verdict is promised; an already-indexed record read on the Presence path owes no mark, while a fresh Required
    dispatch that settles unreadable owes ``left="unread"``, ``_presence_result_review``). Its indexed verdict is put before its author unless it is the one told
    last (``_told_last``: a handback's, its bound run's or a review tool's whole response naming a settled
    verdict), so one that settled anew is told even when its words were asked about already; the owner words its
    reviewers did not see are asked about once (``_result_review_request_asked``). A reasoned finish taken without it is
    no receipt, so the verdict is told once, then the next delivery decides. It then binds by that verdict, the outcome
    identities its run was received with kept,
    with the author's acceptance over only this record's states that reached it (``_own_receipts``, never another wave's;
    ``_acceptance(unread_received=)``; Presence ``speech``: bound, nothing put before it or held)."""
    record_id, recorded = str(row.get("record_id") or ""), row.get("subject") or {}
    aggregate, reviewed = str((row.get("verdict") or {}).get("aggregate") or ""), str(recorded.get("diff_sha") or "")
    revised = str(recorded.get("tree_sha") or subject.tree_sha) != subject.tree_sha
    run = next((item for item in llm_trace.get("review_runs") or [] if isinstance(item, dict)
                and item.get("panel_id") == record_id), None)
    same, pair = reviewed in {"", subject.diff_sha}, [record_id, subject.diff_sha]
    asked = getattr(ctx, "_result_review_request_asked", None) or []
    told_before = _told_last(llm_trace, record_id, run)
    told = aggregate == told_before if aggregate else pair in asked  # no indexed verdict: its gap is told once
    words_owed = not same and pair not in asked
    if not speech and (not told or words_owed):
        if pair not in asked:
            ctx._result_review_request_asked = [*asked, pair]  # asked once, as the readable record's question is
        anew = aggregate and not told and told_before
        gone = (f"It settled anew since you were told {told_before}. " if anew else "") + (
            "That review's record cannot be read now, so its findings cannot be shown here; this delivery "
            "awaits no later verdict from it.")
        settled = {**row, "state": "settled"}  # what this handback names is the verdict told last (``_show``)
        if words_owed and not revised:
            return _show(ctx, hold, _request_changed_text(ctx, row) + "\n" + gone, settled, "unread", outcome=False,
                         llm_trace=llm_trace)
        said = (f": {aggregate}." if aggregate in {"PASS", "FAIL"}
                else f", which formed no verdict: {aggregate or 'unknown'}.")  # a verdict only for a PASS or FAIL
        words = _words_since(ctx, _retained_subject_text(ctx, reviewed)) if words_owed else []
        lines = [f"[Result review] {'An earlier version of your result' if revised else 'Your result'} has a settled "
                 f"review (record {record_id}){said} {gone}" + (" Your current result differs and was not reviewed."
                                                               if revised else ""),
                 *(["Its reviewers did not see these words of your human; do they change what was asked?"]
                   if words else []),
                 *(f"- {text}".replace("\n", "\n  ") for text in words),
                 "You decide: revise the result, deliver it with your reasons (finish_task rationale), or ask for "
                 "another review with review_change(subject=\"result\"), which may spend a paid review. Nothing is "
                 "delivered until you answer again."]
        return _show(ctx, hold, "\n".join(lines), settled, "unread", outcome=False, llm_trace=llm_trace)
    signal = aggregate if aggregate in {"PASS", "FAIL"} else "DEGRADED"
    if run is None:
        run = {"surface": RESULT_KIND, "authority": "host_root", "panel_id": record_id, "record_id": record_id,
               "enforcement": "advisory"}
        llm_trace.setdefault("review_runs", []).append(run)
    if not run.get("aggregate") or (told and aggregate and run["aggregate"] != aggregate):  # the verdict told last
        for key in ("reason", "critical_count", "unsent"):  # this index row states none of them
            run.pop(key, None)
        run.update(aggregate_signal=signal, aggregate=aggregate, degraded=signal == "DEGRADED",
                   verdict_at_call=len(llm_trace.get("tool_calls") or []))
    run.update(binding_hash=subject.diff_sha, **({"earlier_revision": True, "reviewed_subject_sha": reviewed}
                                                 if revised else {"earlier_request": True} if not same else {}))
    for key in ("superseded_by_revision", "pending_finish"):
        run.pop(key, None)
    if not speech:  # the outcome states that actually reached it, never the bare id over findings it never read
        prior = run.get("informed_finish") if isinstance(run.get("informed_finish"), dict) else {}
        kept = set(prior.get("outcomes") or ()) if prior.get("subject_sha") == subject.diff_sha else set()
        run["informed_finish"] = _acceptance(ctx, subject.diff_sha, {"record_id": record_id},
                                             unread_received=(_own_receipts(llm_trace, record_id) | kept) - {record_id})
    return False


def _decided(ctx: Any, content: str) -> bool:
    """The author's own reasoned finish of exactly this answer in this delivery (``finish_task`` with a rationale),
    taken after what it had received: a held delivery clears it, and another answer never inherits it (its own words
    shown with a diagram repaired are still this answer, ``delivery_facts.selection_names``)."""
    from ouroboros.delivery_facts import selection_names

    chosen = getattr(ctx, "_completion_selected", None) or {}
    return chosen.get("action") == "finish" and bool(str(chosen.get("rationale") or "").strip()) and selection_names(
        ctx, chosen, content)


def _revised(ctx: Any, hold: Any, llm_trace: Dict[str, Any], subject: Any, record: Dict[str, Any], *,
             content: str = "", speech: bool = False) -> bool:
    """Deliver a result whose review judged an earlier version of it (owner, 8 Nov 2026): an unreceived outcome is
    shown first, owner words its reviewers did not see are asked about once (owner, 18.10), and a non-PASS one is put
    before the author once more unless its reasoned finish of this answer already chose (``_decided``); then that
    review is bound beside the delivered subject as an earlier version's, with the author's acceptance (an earlier
    PASS so accepted is Done with that label; Presence ``speech`` departed: nothing shown, asked or held). Rewording
    reminders share the review-cycle ceiling via the existing saved question list."""
    received, record_id = _verdict_received(ctx, llm_trace, record), str(record.get("record_id") or "")
    pair, aggregate = [record_id, subject.diff_sha], str((record.get("verdict") or {}).get("aggregate") or "")
    asked, words_asked = (getattr(ctx, name, None) or [] for name in ("_result_review_revision_asked",
                                                                      "_result_review_request_asked"))
    words = [] if speech or pair in words_asked else _words_since(ctx, _retained_subject_text(ctx, str((record.get(
        "subject") or {}).get("diff_sha") or "")))
    # Rewording alone must not buy endless free handbacks. Reuse the saved questions and the existing review cap;
    # unread outcomes and new owner words still reach the author, regardless of that allowance.
    cap = _ceiling()
    ask_revision = aggregate != "PASS" and pair not in asked and (cap is None or len(asked) < cap)
    if not speech and (not received or words or (ask_revision and not _decided(ctx, content))):
        ctx._result_review_revision_asked = [*asked, pair]
        ctx._result_review_request_asked = [*words_asked, pair] if words else words_asked
        said = ["Its reviewers did not see these words of your human; do they change what was asked?",
                *(f"- {text}".replace("\n", "\n  ") for text in words)] if words else []
        return _show(ctx, hold, "\n".join([_findings_text(ctx, record, revised=True), *said]), record,
                     "revision", outcome=not received, llm_trace=llm_trace)
    run = _bind_review_run(llm_trace, record, subject.diff_sha, "advisory", earlier_revision=True)
    run["informed_finish"] = _acceptance(ctx, subject.diff_sha, record)
    return False


def _presence_turn_speech(ctx: Any) -> bool:
    """A Presence turn delivering its own speech, known before any review: the host built the turn for one
    connector event and stamped its ``presence_event_identity`` (``presence_runner._build_task``; the carrier
    stamps it again). A promoted or follow-up root keeps only ``metadata.presence``
    (``dialogue_provenance.presence_root_carrier``) and is reviewed like any root, whatever completion its
    context holds: a focus records one (``_presence_completion``) only after this step
    (``place_reply.prepare_focus_reply``), for a promoted root of a place too."""
    metadata = getattr(ctx, "task_metadata", None)
    return isinstance(metadata, dict) and bool(metadata.get("presence_event_identity"))


def _presence_result_review(ctx: Any, content: str, llm_trace: Dict[str, Any], subject: Any,
                            record: Optional[Dict[str, Any]], *, owed: bool) -> bool:
    """Presence speech is never held. A Required review of its result still runs: its author departs at
    once (``review_pause.departed_binding``), nobody waits for the seats, and the outcome settles as a late
    mark in the room the work came from (#1738); a review that settled at once, and a $0 refusal (the result
    reviews' paid-cycle allowance is spent), are bound like any other. An outcome that settled unread, or whose record
    cannot be read now, owes that mark itself (``left="unread"``) until a saved whole receipt of it ends the duty
    (``review_waiting.acknowledge_delivery``)."""
    if record is None and owed:
        from ouroboros import review_pause
        from ouroboros.tools.review_change import ReviewChangeArgumentError, run_review_change

        if _reserve_refused(ctx, llm_trace):  # read before any request; its speech leaves
            return False
        begin_review_wait(ctx)
        try:
            with review_pause.receptive_author(review_pause.departed_binding(ctx)):
                outcome = run_review_change(ctx, subject="result", answer=str(content or ""), _frozen_result=subject,
                                            reason="Required: the host's review of a Presence result with produced work",
                                            _chosen_by="host")
        except ReviewChangeArgumentError as exc:  # its speech still leaves; the decision names why nothing was sent
            log.warning("Required result review of Presence %s not dispatched: %s", getattr(ctx, "task_id", ""), exc)
            record_review_decision(llm_trace, "not_dispatched", str(exc), ctx=ctx)
            return False
        if _reserve_refused(ctx, llm_trace, outcome):  # the reserve began while it was sending: its speech leaves
            return False
        rows = _result_rows(ctx)  # one index read for both questions
        record = settled_result_record(ctx, subject.diff_sha, rows) or (  # else its $0 refusal, read as delivery reads it
            settled_result_record(ctx, subject.diff_sha, rows, refusal=True)
            if outcome.get("state") != "pending" and not _unread(ctx) else None)
        if record is None and _unread(ctx):  # settled, unread now: bound by its indexed verdict, its mark owed below
            row = _indexed(rows, _unread(ctx))  # its custody key; an older row's wave id was that key
            review_pause.owe_unwaited_review(ctx, surface=RESULT_KIND, left="unread", record_id=_unread(ctx),
                                             retry_key=str(row.get("retry_key", row.get("review_wave_id")) or ""))
            return _unread_review(ctx, None, llm_trace, subject, row, content=str(content or ""), speech=True)
    if record is not None:
        earlier = str((record.get("subject") or {}).get("diff_sha") or "") != subject.diff_sha
        _bind_review_run(llm_trace, record, subject.diff_sha, "advisory", earlier_request=earlier)
        if _unsent(record) and _refusal_stands(record):  # an outcome a seat may have given owes its mark below
            ctx._result_review_refused = {**(getattr(ctx, "_result_review_refused", None) or {}), subject.diff_sha: {
                "ceiling": _ceiling(record), "record_id": str(record.get("record_id") or "")}}
        elif not _outcome_received(ctx, llm_trace, record):
            # ``waiting`` may hold only cursors. Keep an existing wave duty; otherwise owe its unread outcome.
            from ouroboros import review_pause

            review_pause.owe_unwaited_review(ctx, surface=RESULT_KIND, left="unread",
                                             record_id=str(record.get("record_id") or ""),
                                             retry_key=str((record.get("fingerprints") or {}).get("retry_key") or ""))
    return False


_DELIVERY_COST = "Sending a carried start, retrying it under its original key or a first Light reading may cost."


def _owed_wave(ctx: Any, content: str, llm_trace: Dict[str, Any], hold: Any, subject: Any, collect: Any, running: str,
               *, required: str, other: Any) -> Tuple[Optional[bool], Optional[Dict[str, Any]]]:
    """The one wave a delivery owes, through the same machinery as a mind's call: the running review (of this result or
    an earlier version, ``collect``) collected, else Required's floor seated by the host. ``(decision, None)`` when
    the delivery ends here (nothing dispatched; unresolved unless its author chose ``pending_review=finish``), else
    ``(None, its settled record)``, a $0 refusal included (the allowance is spent). A collected round no longer running
    (collected, or settled or out of custody after the lookup) is read again: one proven unsent that no longer stands
    (``_refusal_stands``) leaves Required's floor owed, seated once, unless a review it hid stands (``_standing_older``);
    after a failed rejoin, an unsettled or unreadable record is a collection gap, never re-bought. A collected record read
    settled is the one returned, never looked up again; a settled one the index names but that cannot be read now
    (``_unread``) is ``_unread_review``'s known review, never a wave and never awaited."""
    from ouroboros import review_pause
    from ouroboros.tools.review_change import ReviewChangeArgumentError, run_review_change

    def dispatch() -> Dict[str, Any]:
        return run_review_change(ctx, subject="result", answer=str(content or ""), _frozen_result=subject,
                                 reason="Required: the host's review of a result with produced work", _chosen_by="host")

    target, found = (collect if running else subject), None
    begin_review_wait(ctx)
    try:
        with review_pause.receptive_author(review_pause.receptive_binding(ctx)):
            try:
                outcome = _collect_running(ctx, content, running, collect) if running else dispatch()
            except ReviewChangeArgumentError:
                if not running:
                    raise
                outcome = {}  # collection could not rejoin; read the original record
            if running and outcome.get("state") != "pending":
                collected = _read(ctx, running) or {}
                settled = collected.get("state") == "settled"
                if not outcome and not settled:
                    return _ready_first(ctx, llm_trace, running, hold, collected, uncollected=True), None
                rejoined, outcome = bool(outcome), outcome or {"state": "settled", "record_id": running}
                if required and other is None and settled and not _refusal_stands(collected):
                    if (older := _standing_older(ctx, subject)) is not None:  # it binds as it would have without it
                        ctx._result_review_pending = ""
                        return None, older
                    if gap := _unread(ctx):  # the review it hid is known, unread now: never the floor
                        ctx._result_review_pending = ""
                        return _unread_review(ctx, hold, llm_trace, subject, _indexed(_result_rows(ctx), gap),
                                              content=str(content or "")), None
                    if _reserve_refused(ctx, llm_trace):  # read before the floor's own request
                        return False, None
                    outcome, target = dispatch(), subject
                elif settled and not rejoined:  # the known record itself, read once: never a lookup that loses it
                    found = collected
    except ReviewChangeArgumentError as exc:
        log.warning("Required result review of %s not dispatched: %s", getattr(ctx, "task_id", ""), exc)
        record_review_decision(llm_trace, "not_dispatched", str(exc), ctx=ctx)
        return False, None
    if outcome.get("state") == "pending":
        pending = ctx._result_review_pending = str(outcome.get("record_id") or "pending")
        if _finishes_before_verdict(ctx, str(content or "")):  # the version its reviewers judge: the wave's subject
            return _finish_or_ready(ctx, llm_trace, pending, hold, subject, {
                "diff_sha": getattr(target, "diff_sha", ""), "tree_sha": getattr(target, "tree_sha", "")}), None
        ctx._completion_hold_cause = "pending"
        unsent = (outcome.get("continuation") or {}).get("message")
        hold((f"[Result review] Your chosen continuation is recorded but was not sent ({unsent}). "
              "The next delivery can send that same choice without deciding it again."
              if unsent else "[Result review] The review of your result is still running (an addressed message or a "
              "seat still answering). Read what reached you; the next delivery can collect this same review.")
             + f" {_DELIVERY_COST} You may instead finish with {_finish_now(ctx)}; the reviewers then settle later."
             + _open_seat_gap_suffix(outcome.get("rows") or ()))
        return True, None
    ctx._result_review_pending = ""
    if _reserve_refused(ctx, llm_trace, outcome):  # the reserve began while the host's wave was prepared: it delivers
        return False, None
    if found is None:
        ctx._result_review_unread = ""
        found = settled_result_record(ctx, target.diff_sha)
        if found is None and not _unread(ctx) and outcome.get("record_id"):  # else its $0 refusal
            found = settled_result_record(ctx, target.diff_sha, refusal=True)
        if found is None and (gap := _unread(ctx)):
            return _unread_review(ctx, hold, llm_trace, subject, _indexed(_result_rows(ctx), gap),
                                  content=str(content or "")), None
    return None, found


def result_review_at_delivery(ctx: Any, content: str, llm_trace: Dict[str, Any],
                              hold: Any) -> bool:
    """The result review's one host step at a final delivery; ``True`` holds the delivery for another turn.

    Every mode but Off binds a settled result review of exactly this result into the task's review runs, which the
    outcome axes read. Required adds the floor (owner, 8 Nov 2026): a ROOT result with produced work (a file or
    effect, a host-observed production whose capture failed, an answer its contract requires reviewed, an adapter's
    answer line) that nobody reviewed yet is reviewed by the host (``chosen_by="host"``) through the same wave as a
    mind's own call. An outcome the mind has not received whole, a PASS included, is shown once with every finding
    (``hold(text)``, ``_outcome_received``). Then a PASS delivers, and any other outcome delivers on the mind's next
    decision, its acceptance bound to this exact subject. A revised result: ``_revised``. The wave a delivery owes
    (``_owed_wave``): a review still running, of this result or an earlier version, collected unless the mind
    chose to finish before its verdict (``_finishes_before_verdict``), else Required's floor; a settled review the index
    names but that cannot be read now is still the known one (``_unread_review``); a raised ceiling never buys an
    author's own refused review again. When the only review of this exact answer judged an earlier request, the new words are asked about once
    (owner, 18.10). A child is never forced a review; Presence speech is never held (``_presence_result_review``). Each
    delivery records why it reviewed or did not (``record_review_decision``)."""
    from ouroboros.config import get_task_review_mode
    from ouroboros.review_history import DAMAGED_ROWS

    if get_task_review_mode() == "off":
        record_review_decision(llm_trace, "mode_off", ctx=ctx)
        return False
    rows = _result_rows(ctx)
    produced = produced_material(ctx) if get_task_review_mode() == "required" and _is_root(ctx) else None
    required = required_material(ctx, llm_trace, content, produced=produced) if produced is not None else ""
    gaps = [] if rows else ctx._result_rows_gaps  # what may hide a review of this task: a file nobody could open is an
    partly = f"review records read in part: {', '.join(gaps)}" if gaps else ""  # unknown, a damaged row only a note
    if not required and not rows:
        record_review_decision(llm_trace, "records_unread" if set(gaps) - DAMAGED_ROWS else "no_production"
                               if produced is not None else "not_requested", partly, ctx=ctx)
        return False
    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.tools.review_change import ReviewChangeArgumentError

    try:
        subject = result_subject(ctx, SimpleNamespace(answer=""), governance_root=pathlib.Path(serving_repo_dir_for(ctx)),
                                 answer=str(content or ""), produced=produced)
    except ReviewChangeArgumentError as exc:
        record_review_decision(llm_trace, "nothing_to_review", str(exc), ctx=ctx)
        return False
    record_review_decision(llm_trace, required or "review_run", partly, ctx=ctx)
    _supersede_other_result_runs(llm_trace, subject.diff_sha)
    refused = getattr(ctx, "_result_review_refused", None) or {}
    ctx._result_review_unread = ""
    record = settled_result_record(ctx, subject.diff_sha, rows)
    gap = _unread(ctx)  # a known review of exactly this subject, unread now: one lookup, never a second discovery
    # A $0 refusal of exactly this subject not met yet (the mind's own call; a sibling spent the allowance) is bound below
    # like the host's own. A raised ceiling lets Required's floor run; an author's own review it never buys (root, 9 Nov).
    # One already shown (kept only for a wave proven unsent) answers the next delivery as the mind's decision while that
    # same record is what stands: a record read now whose wave may have sent anything (a mixed wave's adviser answering
    # late, an older step's keeping) is delivered by its own outcome identities instead.
    met = None if record or gap else settled_result_record(ctx, subject.diff_sha, rows, refusal=True)
    gap, shown = gap or _unread(ctx), None
    kept = refused.get(subject.diff_sha) if record is None else None
    if kept and not gap and (met is None or _unsent(met)) and str(kept.get("record_id") or "") in {
            "", str((met or kept).get("record_id") or "")}:  # a known review unread now outranks it, same id or not
        shown, met = met, None
    else:
        kept = None
    record = met if met and (not required or _refusal_stands(met)) else record
    if kept:
        if not _presence_turn_speech(ctx):
            return _after_refusal(ctx, llm_trace, subject.diff_sha, kept, shown)
        if kept.get("ceiling") == _ceiling():  # still spent: bound as it stands
            record = shown
    # The only review of this exact answer may have judged an earlier request (the owner's words changed since): one
    # running is collected under its own subject, a settled one asked about once (owner, 18.10). A review of an
    # earlier version still running is the one duty awaited (never a parallel wave); a settled one is ``_revised``'s.
    # A settled review the index names but that cannot be read now (``gap``: of this answer, of it under earlier words, or
    # of an earlier version) is ``_unread_review``'s known review: never bought again and never awaited.
    speech = _presence_turn_speech(ctx)
    running = running_result_review(rows, subject.diff_sha) if record is None and not gap else ""
    collect, earlier, other = subject, None, None
    if record is None and not running and not gap:
        if (pending := earlier_request_subject(ctx, subject, rows, state="pending")) is not None:
            running, collect = str(pending[0].get("record_id") or ""), pending[1]
        elif (settled := earlier_request_subject(ctx, subject, rows, state="settled")) is not None:
            earlier = _earlier_request_record(ctx, settled[1], rows)
            gap = "" if earlier is not None else _unread(ctx)
        elif (in_flight := _other_version(ctx, subject, rows, state="pending")) is not None:
            running, collect = str(in_flight[0].get("record_id") or ""), in_flight[1]
        else:
            other = _other_version(ctx, subject, rows, state="settled", required=bool(required))
            gap = "" if other is not None else _unread(ctx)
    if gap:
        return _unread_review(ctx, hold, llm_trace, subject, _indexed(rows, gap), content=str(content or ""),
                              speech=speech)
    if speech:  # its speech never waits for an outcome: the floor stands, nothing holds it
        if other is not None and _outcome_received(ctx, llm_trace, other):  # its author's
            return _revised(ctx, hold, llm_trace, subject, other, speech=True)
        return _presence_result_review(ctx, content, llm_trace, subject, record or earlier,
                                       owed=bool(required) and not running and earlier is None)
    if running:
        ctx._result_review_pending = running
        if _finishes_before_verdict(ctx, str(content or "")):
            return _finish_or_ready(ctx, llm_trace, running, hold, subject, _indexed(rows, running).get("subject") or {})
    if record is None and earlier is None and ((required and other is None) or running):
        if not running and _reserve_refused(ctx, llm_trace):  # read before any request
            return False
        decision, record = _owed_wave(ctx, content, llm_trace, hold, subject, collect, running, required=required, other=other)
        if decision is not None:
            return decision
    record = record or earlier
    if record is not None and str((record.get("subject") or {}).get("tree_sha") or subject.tree_sha) != subject.tree_sha:
        other, record = record, None  # the collected review judged another version of this result
    if record is None:
        return _revised(ctx, hold, llm_trace, subject, other, content=str(content or "")) if other is not None else False
    stands_for_earlier = str((record.get("subject") or {}).get("diff_sha") or "") not in {"", subject.diff_sha}
    record_id = str(record.get("record_id") or "")
    # What this step put before the mind is plain JSON (ids, [record, subject] pairs, refusals by subject), so a
    # same-ID continuation carries it in its saved state (``owner_wait.continuation_state``).
    if stands_for_earlier:
        asked = getattr(ctx, "_result_review_request_asked", None) or []
        if [record_id, subject.diff_sha] not in asked:
            # The one question carries that review's outcome too when its author has not received it yet.
            outcome = not _outcome_received(ctx, llm_trace, record)
            text = _request_changed_text(ctx, record, outcome=outcome)
            _show(ctx, hold, text, record, "earlier_request", outcome=outcome, llm_trace=llm_trace)
            ctx._result_review_request_asked = [*asked, [record_id, subject.diff_sha]]
            return True
        # Delivered again: the mind judged the new words leave what was asked as it was.
    received = _verdict_received(ctx, llm_trace, record)  # read before this binding moves its run
    run = _bind_review_run(llm_trace, record, subject.diff_sha, "advisory", earlier_request=stands_for_earlier)
    aggregate = str((record.get("verdict") or {}).get("aggregate") or "")
    if aggregate == "PASS":  # a PASS its author has not received is handed back once too (owner, 2 Nov)
        return False if received else _show(ctx, hold, _findings_text(ctx, record), record, "pass", llm_trace=llm_trace)
    if aggregate == "NOT_DISPATCHED" and _unsent(record):  # kept only for a wave proven to have sent nothing
        ctx._result_review_refused = {**(getattr(ctx, "_result_review_refused", None) or {}), subject.diff_sha: {
            "ceiling": _ceiling(record), "record_id": record_id}}
    if not received:  # a late adviser of a mixed wave adds its own outcome, never the ones already received again
        fresh = _fresh_seats(ctx, llm_trace, record) if aggregate == "NOT_DISPATCHED" else None
        return _show(ctx, hold, _findings_text(ctx, record, fresh=fresh), record, "findings", llm_trace=llm_trace)
    run["informed_finish"] = _acceptance(ctx, subject.diff_sha, record)  # the mind received it and delivered
    return False
