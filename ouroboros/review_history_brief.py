"""The prior-rounds section every review brief carries: the ONE renderer for the gate's packet, the retrieving
seats' brief and the public builder, so a brief rebuilt outside the gate reads the history the seat was sent.

It renders a dispute ``review_history`` read or prepared (a new wave's task-wide reading, a rejoin's paid view): each
seat's raw answer its parsed parts already hold named by its reader instead of repeated (``_seat_words_once``), whole
rounds for the brief's own checkout and the review the author named and the record, standing and author's answer for
the rest (``_rounds_in_brief``), the decision index without repeated deliveries, and the comparison frozen before
dispatch (``render_comparison``). Its own words are review-contract material (``history_material``). It reads and
renders; it decides nothing and gates nothing.
"""
from __future__ import annotations

import copy
import json
import pathlib
from typing import Any

from ouroboros.review_history import _COMPARED_ANCHORS, review_dispute_history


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


def _seat_words_once(rounds: list, rows: list, task_id: str = "") -> list:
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
                response["read"] = _reader(response.get("source") or {}, ref, task_id)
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
    section = build_review_history_section(_rounds_in_brief(_seat_words_once(dispute["rounds"], parsed, task_id), repo_root,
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
