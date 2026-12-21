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
from typing import Any

from ouroboros.review_history import _COMPARED_ANCHORS, checkout_key, review_dispute_history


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
             "`reason` that is its remark. In a round above, a seat's answer entry written `{{\"in_index\": item}}` "
             "is that seat's decision row below, verbatim; `read` opens the whole original.\n\n```json\n{index}\n```\n",
    "other_checkout": "another checkout's round: its decisions are verbatim in the index below, its whole text "
                      "behind their sources and the record's reader `read`",
    "other_checkout_letters": "another checkout's round: its decisions are verbatim in the index below, each of its "
                              "letters in `letters` with the reader this seat can use",
    # A seat that cannot open a retained letter (a packet seat has no tools; a store this seat's reader does not
    # reach) is told so, never handed a reader it cannot call (BIBLE P1).
    "not_readable": "not readable by this seat: the words that decide are verbatim in the index below",
    # Why a seat reads other checkouts' rounds shortened (A2_REWORK 12, Fable D5: whole unless it cannot hold them).
    # "Input limit", not "window": a packet seat's limit can be the review prompt budget below its window (Fable RA3).
    "shortened_unfit": "\nOther checkouts' rounds above are shortened because the whole reading does not fit this "
                       "seat's input limit: their decisions are verbatim in the index, their letters named with this "
                       "seat's reader.\n",
    "shortened_packet": "\nOther checkouts' rounds above are shortened because the whole reading does not fit the "
                        "smallest input limit among this packet's seats (one prompt serves them all): their decisions "
                        "are verbatim in the index, their letters named with this seat's reader.\n",
    "shortened_unknown": "\nOther checkouts' rounds above are shortened because this seat's window is not evidenced "
                         "(the conservative reading): their decisions are verbatim in the index, their letters named "
                         "with this seat's reader.\n",
}


def history_choice(history: Any, *, drive_root: Any, repo_root: Any, task_id: str = "", reader: Any = None) -> dict:
    """The two renderings a seat's fit chooses between (A2_REWORK 12, Fable D5: no blanket cap): ``whole``, every
    round whole, and ``short``, other checkouts' rounds shortened (``_rounds_in_brief``); ``shortened(reason)`` is
    the short one with the words that say why (``shortened_unfit``: measured against the seat's own input limit;
    ``shortened_packet``: the smallest among a packet's seats; ``shortened_unknown``: no number for its window, the
    conservative reading). Equal renderings leave nothing to choose."""
    whole = render_review_history(history, drive_root=drive_root, repo_root=None, task_id=task_id, reader=reader)
    short = render_review_history(history, drive_root=drive_root, repo_root=repo_root, task_id=task_id, reader=reader)
    return {"whole": whole, "short": short, "choice": whole != short}


def packet_reader(_source: Any) -> str:
    """A packet seat has no tools: every retained letter is named as not readable by it."""
    return _HISTORY_WORDS["not_readable"]


def shortened(choice: dict, reason: str) -> str:
    return choice["short"] + _HISTORY_WORDS[reason]


def _said_in(entry: Any, findings: list) -> bool:
    """A raw entry the index holds verbatim: every key of it, with an equal value, in one parsed finding of the same
    seat and part (a key the parser drops, a value it normalizes, keeps the entry whole)."""
    from ouroboros.review_resident_rows import _same_json

    return isinstance(entry, dict) and bool(entry) and any(
        isinstance(found, dict) and all(key in found and _same_json(value, found[key]) for key, value in entry.items())
        for found in findings)


def _seat_words_once(rounds: list, rows: list, task_id: str = "", reader: Any = None) -> list:
    """The rounds a brief carries, each seat's raw answer said once (Astra R10, RA2): in a source-bound answer that
    is whole JSON, an entry its parsed answer holds verbatim (``_said_in``, per part) is named there instead
    (``{"in_index": item}``), so the index keeps the operative words, readable by a seat without tools; every other
    entry, field and value (PASS rows, a field the parser drops, prose around the JSON) stays inline, and ``read``
    names the exact original by a reader this seat can call (``reader``). Only an answer the strict unique-key decoder
    reads is transformed (a duplicate key keeps the raw text: Astra RA3)."""
    from ouroboros.review_history_view import _decision_ref, _reader
    from ouroboros.triad_review import _whole_json

    parsed: dict = {}
    for row in rows:
        if isinstance(row, dict) and row.get("decision_kind") == "review_part" and isinstance(row.get("reason"), dict):
            parsed.setdefault((row.get("review_record_id"), row.get("seat_id"), row.get("part")), []).extend(
                row["reason"].get("findings") or [])
    shown = copy.deepcopy(rounds)
    shared = {(_decision_ref(c.get("source")) or {}).get("sha256") for wave in shown for c in _carriers(wave)
              if "same_content_as" in c}  # bytes another carrier points at stay exactly as they were
    for wave in shown:
        for seat in wave.get("reviewers") or [] if isinstance(wave, dict) else []:
            response = seat.get("response") if isinstance(seat, dict) else None
            text = response.get("text") if isinstance(response, dict) else None
            ref = _decision_ref((response or {}).get("source"))
            value = (_whole_json(text, unique_keys=True) if isinstance(text, str) and ref and ref["sha256"] not in shared
                     else None)
            parts = value if isinstance(value, dict) else {(seat.get("parts") or ["change"])[0]: value}
            said = 0
            for part, entries in parts.items():
                findings = parsed.get((wave.get("review_record_id"), seat.get("seat_id"), part), [])
                if isinstance(entries, list) and findings:
                    parts[part] = [{"in_index": e.get("item")} if _said_in(e, findings) else e for e in entries]
                    said += sum(_said_in(e, findings) for e in entries)
            if said:
                response["text"] = json.dumps(parts if isinstance(value, dict) else next(iter(parts.values())),
                                              ensure_ascii=False)
                response["entries_in_index"] = said
                response["read"] = (reader(response.get("source") or {}) if reader is not None
                                    else _reader(response.get("source") or {}, ref, task_id))
    return shown


def _carriers(wave: Any) -> list:
    """A round's retained texts: each seat's answer and the author's rebuttal."""
    if not isinstance(wave, dict):
        return []
    return [*(seat["response"] for seat in wave.get("reviewers") or []
              if isinstance(seat, dict) and isinstance(seat.get("response"), dict)),
            *([wave["author_rebuttal"]] if isinstance(wave.get("author_rebuttal"), dict) else [])]


def _rounds_in_brief(rounds: list, repo_root: Any, named: set, decided: set = frozenset(), reader: Any = None) -> list:
    """Whole rounds for the brief's own checkout and the review the author named; every other round of the task with
    settled decisions in the index (``decided``) is its record, standing, the author's answer and the record's reader, its
    decisions verbatim in the index and its whole text behind their sources (Fable D5: a C11-sized dispute's letters
    exceed a counted seat's window; the decision list is what every seat reads whole). A round of no checkout or
    record (legacy), or with no settled decision in the index (a pending round), stays whole. A text a kept round names as the same
    bytes as another's (``same_content_as``) is written back where that other round no longer shows it, so no paid
    letter or rebuttal is left without one inline copy (Astra RA2)."""
    if repo_root is None:
        return rounds
    own, shown = checkout_key(repo_root), []
    from ouroboros.review_history_view import _decision_ref

    texts = {(_decision_ref(c.get("source")) or {}).get("sha256"): c["text"]
             for wave in rounds for c in _carriers(wave) if "text" in c}
    for wave in rounds:
        rid, root = (wave.get("review_record_id"), (wave.get("subject") or {}).get("root")) if isinstance(wave, dict) else (None, None)
        if not rid or not root or rid in named or rid not in decided or checkout_key(root) == own:
            shown.append(wave)
            continue
        verdict = wave.get("verdict")
        shown.append({"review_record_id": rid, "surface": wave.get("surface"), "state": wave.get("state"),
                      "verdict": verdict.get("aggregate") if isinstance(verdict, dict) else verdict,
                      **({"author_rebuttal": wave["author_rebuttal"]} if wave.get("author_rebuttal") else {}),
                      **({"round": _HISTORY_WORDS["other_checkout"], "read": {"tool": "query_data", "arguments": {
                          "op": "json", "kind": "review_ledger", "ids": [rid]}}} if reader is None else {
                          "round": _HISTORY_WORDS["other_checkout_letters"], "letters": [
                              {"source": c.get("source"), "read": reader(c.get("source") or {})}
                              for c in _carriers(wave) if isinstance(c.get("source"), dict)]})})
    inline = {(_decision_ref(c.get("source")) or {}).get("sha256"): c.get("source") for wave in shown
              for c in _carriers(wave) if "text" in c}
    for carrier in (c for wave in shown for c in _carriers(wave) if "same_content_as" in c and "text" not in c):
        sha = (_decision_ref(carrier.get("source")) or {}).get("sha256")
        if sha not in inline and sha in texts:
            carrier["text"] = texts[sha]  # its own exact bytes, before any seat display is applied
            carrier.pop("same_content_as", None)
            inline[sha] = carrier.get("source")
        elif sha in inline:
            carrier["same_content_as"] = inline[sha]  # the copy this brief shows
    return shown


def _shown_sources(rounds: list, rows: list) -> list:
    """Every retained source a brief shows, as ``(holder, key)``: each seat's answer and the rebuttal (and what they
    name as the same bytes), a shortened round's letters, the author's decisions and historical feedback, an author's
    selected view folded over a body (``actor_authored_view``: ``selected_view`` and the ``original``), and the index
    rows' sources, an author group's ``{"source_ref", "field"}`` envelope among them."""
    holders = []
    for wave in rounds:
        if not isinstance(wave, dict):
            continue
        decisions = [decision for decision in wave.get("author_decisions") or [] if isinstance(decision, dict)]
        for carrier in [*_carriers(wave), *(wave.get("letters") or [])]:
            holders += [(carrier, "source"), (carrier, "same_content_as")]
        holders += [(decision, "source_ref") for decision in decisions]
        feedback = [entry for entry in wave.get("historical_feedback") or [] if isinstance(entry, dict)]
        holders += [(entry, "source") for entry in feedback]
        bodies = [entry.get("parsed_findings") for entry in feedback]
        bodies.extend(entry["result"].get("text") for entry in feedback if isinstance(entry.get("result"), dict))
        for holder in [*_carriers(wave), *decisions]:
            bodies.extend(holder.values())
        for value in bodies:
            if isinstance(value, dict) and value.get("representation") == "actor_authored_view":
                holders += [(value, "selected_view"), (value.get("original") or {}, "source_ref")]
    holders += [(row, "source") for row in rows if isinstance(row, dict)]
    return [(holder, key) for holder, key in holders if isinstance(holder.get(key), dict)]


def _requests(rounds: list, rows: list, task_id: str) -> list:
    """``(source, asked, how)`` for each shown source a reader can resolve: a ledger source (``ref`` and ``role``), a
    ``source_ref`` envelope (``how`` its envelope) or a bare task source (``how`` "bare")."""
    out = []
    for holder, key in _shown_sources(rounds, rows):
        source = holder[key]
        bare = source.get("source_ref") if isinstance(source.get("source_ref"), dict) else None
        if isinstance(source.get("ref"), dict) and "role" in source:
            out.append((source, source, None))
        elif bare is not None and isinstance(bare.get("ref"), dict) and "role" in bare:
            out.append((bare, bare, None))
        elif (bare or source).get("kind") == "task_source":
            ref = {k: v for k, v in (bare or source).items() if k != "read"}
            out.append((source, {"ref": ref, "role": str(source.get("field") or key), "task_id": str(
                source.get("task_id") or task_id)}, source if bare is not None else "bare"))
    return out


def _with_readers(rounds: list, rows: list, reader: Any, task_id: str = "") -> None:
    """Every retained source the brief shows gets this seat's reader in place of its owner's task-relative one (a
    Continue root's ``read_file`` resolves under another task; a delegated or packet seat has none). Each is asked
    once first (``render_review_history`` does it before any round is shortened), so a letter whose one address is
    missing reads by another address of the same bytes that opens (Astra RA4D, Carbon RA5F-F2b)."""
    shown = _requests(rounds, rows, task_id)
    for _source, asked, _how in shown:
        reader(asked)
    for source, asked, how in shown:
        if how is None:
            asked["ref"] = {key: value for key, value in asked["ref"].items() if key != "read"}
            asked["read"] = reader(asked)
        elif how == "bare":
            source.pop("read", None)
            source["read"] = reader(asked)
        else:
            how["source_ref"] = asked["ref"]
            how["read"] = reader(asked)


def reviewer_history(history: dict, *, drive_root: Any, task_id: str, operative_subject: Any = None) -> dict:
    """Give a new packet readable sources for just the accounts that apply to its history."""
    from ouroboros.review_history_view import _at, _bytes, _group_note_payload, selected_review_history

    def store(payload):
        from ouroboros.artifacts import store_actor_source_bytes

        return store_actor_source_bytes(drive_root, task_id, category="context_checkpoints", source_id="review-account",
                                        data=_bytes(payload), extension="json")

    def packet_accounts(shown, covered, texts, notes, transfers, groups):
        for group, note in groups:  # earlier membership has been verified against its original selected source
            group["source"] = {"field": "review_notes[0]", "source_ref": store({"review_notes": [_group_note_payload(note)]})}
        if texts:
            ref = store({"texts": texts, "covered": [body["binding"] for body in covered],
                         "review_notes": notes, "transfers": transfers})
            for body in covered:
                value = _at(shown, body["path"])
                if isinstance(value, dict) and value.get("representation") == "actor_authored_view":
                    value["selected_view"] = ref.copy()
            return ref

    try:
        return selected_review_history(history, drive_root=drive_root, task_id=task_id, operative_subject=operative_subject,
                                       packet_accounts=packet_accounts)["history"]
    except OSError:  # the excerpt could not be retained: give the reviewer the original decisions and letters
        return {**history, "status": "source_unavailable", "gaps": [*(history.get("gaps") or []),
                {"code": "REVIEW_ACCOUNT_SOURCE_UNAVAILABLE"}]}


def render_review_history(history: Any, *, drive_root: Any, repo_root: Any, task_id: str = "",
                          reader: Any = None) -> str:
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
    comparison = dispute.get("comparison")
    if task_id and drive_root is not None:
        dispute = reviewer_history(dispute, drive_root=drive_root, task_id=task_id)
    from ouroboros.tools.review_helpers import build_review_history_section
    named = {a.get("review_record_id") for a in (comparison or {}).get("anchors") or [] if a.get("named")}
    decided = {row.get("review_record_id") for row in dispute["decision_rows"]  # a settled decision, not an open one
               if isinstance(row, dict) and row.get("history_role") != "open"}
    # Shortening and shared bytes first, on the exact texts; then each seat's entries are named in the index only
    # where the rows the brief SHOWS (after the author's selection: a noted decision shows the note) hold them.
    for _source, asked, _how in _requests(dispute["rounds"], dispute["decision_rows"], task_id) if reader else ():
        reader(asked)  # every shown address once, before a round is shortened: equal bytes read by one that opens
    rounds = _seat_words_once(_rounds_in_brief(dispute["rounds"], repo_root, named, decided, reader),
                              dispute["decision_rows"], task_id, reader)
    if reader is not None:  # the seat's own readers for every source it is shown (``reader``: its transport's)
        _with_readers(rounds, dispute["decision_rows"], reader, task_id)
    section = build_review_history_section(rounds)
    if dispute.get("paid_briefs"):
        section += _HISTORY_WORDS["paid"].format(briefs=json.dumps(dispute["paid_briefs"], ensure_ascii=False,
                                                                   sort_keys=True))
    if authored := dispute.get("authored_view"):
        if reader is not None and isinstance(authored.get("source_ref"), dict):  # its exact source by this seat's reader
            bare = {key: value for key, value in authored["source_ref"].items() if key != "read"}
            authored = {**authored, "source_ref": bare, "read": reader({"ref": bare, "role": "authored_view",
                                                                        "task_id": task_id})}
        section += _HISTORY_WORDS["authored"].format(view=json.dumps(authored, ensure_ascii=False, sort_keys=True))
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
    words = [text.format(view="⟨view⟩", briefs="⟨briefs⟩", index="⟨index⟩") for text in _HISTORY_WORDS.values()]
    return [*words, render_comparison({"gap": "⟨gap⟩", "anchors": anchors, "not_compared": ["⟨record⟩"]})]  # as sent
