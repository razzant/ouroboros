"""An author's chosen view of exact review history, without changing review authority.

The history producer owns retrieval and current facts. Pure projection accepts
full producer history; runtime hooks use existing readers and the task-result
writer, without a second history store. Specs, typed decision facts, gaps,
substantive attachments and unknown fields stay in the mandatory part. Explicit
actor notes may shorten source-bound decision prose or choose a ``concluded`` change's settled answers, whose rows
stay and letters are said once. Exact-bound dispute fields become selectable bodies. No attachment-to-spec transfer
is inferred here.

Root wiring supplies these body bindings as source_refs of the typed transcript
units, then retains the EXACT resulting actor capsule only after the complete
candidate was applied. One task_source pointer belongs outside current_attempt
in the existing task result. New packets and cold author assembly use the same reader;
already dispatched packets are never rewritten. Missing selection custody keeps
full bodies and adds a gap, never a replacement verdict or another paid call.

The resident ``[Current review decisions]`` row is the 6A view of the mandatory
part (``review_index_view``): every decision verbatim, the operative subject,
untransferred attachments and gaps, with reviewer letters,
receipts, route/custody metadata and manifests behind one address table of exact
readers. The plan family is one row; the change family is the task's one dispute
(``review_history.review_dispute_history``, any checkout) as parts: one row per review
record and one task accounts row (``review_resident_rows.change_parts``). Its identity's
hash is taken over the full view; a row is appended only when it differs from the last
copy of its own identity (A, then B, then A again appends A) and is never rewritten in
place between folds, so an earlier display of the same decisions stays current
(``_same_index``). How a written row is displayed, read back and superseded is
``review_resident_rows``'s.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Callable, Mapping, Sequence
from ouroboros.review_resident_rows import (BODY_KIND, REVIEW_CONTEXT_INDEX_KEY, REVIEW_HISTORY_MESSAGE_KEY,
                                            _DECISION_KINDS, _FAMILY_KINDS, _binding, _bytes, _decision_ref,
                                            _display_view, _foreign_group, _immutable_ref,
                                            _index_bindings, _listed_envelope, _note_bindings, _resident_view,
                                            _review_index_identity,
                                            _row_facts, _sha, _union, _whole_checkout, account_findings, body_binding,
                                            change_parts, concluded_answer, content_identity, ended_fact,
                                            finding_binding, finding_decision, foldable_findings, latest_accounts,
                                            intact_letter, letters_in_place, letters_said_once, note_key,
                                            obsolete_review_index_positions, own_reach, part_envelope,
                                            repeated_bodies, shown_by, standing_checkout_rows, with_ties, withdraws)
from ouroboros.store import StoreError

_DEFAULT_SELECTION = object()

VIEW_KIND = "review_history_view"
SELECTED_VIEW_FIELD = "selected_review_history_view"
_VIEW_VERSION = 1


def _at(value: Any, path: Sequence[Any]) -> Any:
    for part in path:
        value = value[part]
    return value


def split_review_history(history: dict, *, operative_subject: Any = None) -> dict:
    """Pure, lossless split into mandatory facts and explicitly selectable fields.

    Specs/plan prose remain mandatory unless the caller supplies the full current
    operative subject separately; only then may historical versions be selected.
    ``path`` locates today's projection; ``binding`` survives row reordering and
    matches only the same immutable source+field+value, not a mutable fingerprint.
    Replacing each body at its path reconstructs the original history exactly.
    """
    mandatory = copy.deepcopy(history)
    bodies: list[dict] = []

    def take(path: list, address: Any, field: str) -> None:
        parent = _at(mandatory, path[:-1])
        if path[-1] not in parent:
            return
        value = parent[path[-1]]
        bound = body_binding(address, field, value)
        if bound is not None:
            bodies.append({"path": path, "binding": bound, "value": value})
            del parent[path[-1]]

    for i, wave in enumerate(mandatory.get("rounds", [])):
        if not isinstance(wave, dict):
            continue
        path = ["rounds", i]
        source = wave.get("source", {})
        fields = ("findings", "dispositions", "spec", "plan_prose") if operative_subject is not None else ("findings", "dispositions")
        for field in fields:
            address = wave.get("spec_address", source) if field == "spec" else source
            take([*path, field], address, address.get("field", field) or field)
        for j, row in enumerate(wave.get("reviewer_outputs", [])):
            if isinstance(row, dict):
                take([*path, "reviewer_outputs", j, "text"], row.get("request_source", source),
                     f"reviewer_outputs[{j}].text")
        # Commit/change sources are individual retained UTF-8 records, not fields
        # inside a mutable ledger JSON. Match their own immutable source identity.
        for j, seat in enumerate(wave.get("reviewers", [])):
            response = seat.get("response") if isinstance(seat, dict) else None
            if isinstance(response, dict):
                take([*path, "reviewers", j, "response", "text"],
                     {"source_ref": (response.get("source") or {}).get("ref")}, "text")
        rebuttal = wave.get("author_rebuttal")
        if isinstance(rebuttal, dict):
            take([*path, "author_rebuttal", "text"], {"source_ref": (rebuttal.get("source") or {}).get("ref")}, "text")
        for j, decision in enumerate(wave.get("author_decisions", [])):
            if isinstance(decision, dict):
                take([*path, "author_decisions", j, "rationale"],
                     {"source_ref": (decision.get("source_ref") or {}).get("ref")}, "decision.rationale")
        for j, feedback in enumerate(wave.get("historical_feedback", [])):
            if not isinstance(feedback, dict):
                continue
            base = [*path, "historical_feedback", j]
            source = feedback.get("source", {})
            take([*base, "parsed_findings"], source, "parsed_findings")
            if isinstance(feedback.get("result"), dict):
                take([*base, "result", "text"], source, "result.text")
    if operative_subject is not None:
        mandatory["operative_subject"] = copy.deepcopy(operative_subject)
    return {"mandatory": mandatory, "bodies": bodies}


def decision_entries(history: dict) -> list[dict]:
    """Source-owned decision identities, independent of their display position.

    Only the typed history producers name these kinds (the plan record's objections,
    earlier-schema plan waves, commit/change reviews). Unknown/legacy rows remain full;
    equal prose from another source is not the same decision.
    """
    entries = []
    for index, row in enumerate(history.get("decision_rows") or []):
        if not isinstance(row, dict):
            continue
        ref = _decision_ref(row.get("source"))
        kind = row.get("decision_kind")
        binding = None
        if kind in _DECISION_KINDS and ref is not None:
            value = {k: copy.deepcopy(v) for k, v in row.items()
                     if k not in {"source", "revision", "history_role", "decision_ref"}}
            binding = body_binding({"source_ref": ref}, "decision:" + kind, value)
            authored = row.get("authored_view") or {}
            if isinstance(authored, dict) and authored.get("bound_decision"):
                binding = _binding(authored["bound_decision"])
        entries.append({"index": index, "row": row, "bound_decision": binding,
                        "reason": "not_selected" if binding else "unbound_or_legacy_decision"})
    return entries


def _decision_alias(binding: dict) -> dict:
    return {"representation": "resident_review_decision", "decision_ref": "decision:" + _sha(binding)}


def _set_existing(value: Any, path: list, replacement: Any) -> None:
    """A known producer path may already be addressed by ordinary body compaction."""
    try:
        parent = _at(value, path[:-1])
        if ((isinstance(parent, dict) and path[-1] in parent)
                or (isinstance(parent, list) and isinstance(path[-1], int))):
            parent[path[-1]] = copy.deepcopy(replacement)
    except (KeyError, IndexError, TypeError):
        pass


def _decision_aliases(history: dict, entry: dict) -> list[tuple[list, Any]]:
    """Producer-owned projections, also used to read supported legacy shapes. An organ
    objection has no structured mirror: its words live once in its own row, and the reply
    they came from is a selectable body of its own."""
    if entry["row"]["decision_kind"] == "plan_objection":
        return []
    from ouroboros.tools.plan_review_artifacts import plan_decision_aliases
    from ouroboros.review_history import review_decision_aliases
    producer = plan_decision_aliases if entry["row"]["decision_kind"].startswith("plan_") else review_decision_aliases
    return producer(history, entry)


def canonical_decision_projection(history: dict) -> dict:
    """Project each exact decision once at the producer, never alter paid sources."""
    result = copy.deepcopy(history)
    for entry in decision_entries(history):
        if entry["bound_decision"]:
            result["decision_rows"][entry["index"]]["decision_ref"] = "decision:" + _sha(entry["bound_decision"])
            for path, alias in _decision_aliases(history, entry):
                _set_existing(result, path, alias)
    return result


def preserved_review_fields(history: dict) -> list[dict]:
    """Unknown producer extensions stay full and are named, never silently summarized."""
    fields = []
    output_keys = {"slot_id", "model", "request_model", "route", "text", "text_source", "error", "request_source",
        "delivery_class", "review_thread_id", "review_turn_id", "review_thread_receipt", "auth_route_receipt",
        "profile_continuity_receipt", "applied_profile", "prompt_ref", "response_ref"}
    answer_keys = {"status", "verdict", "critical", "coverage", "error", "items", "findings", "discarded",
                   "summary", "reason", "recommendation"}
    aliases = {tuple(path) for entry in decision_entries(history) if entry["bound_decision"]
               for path, _ in _decision_aliases(history, entry)}
    for i, wave in enumerate(history.get("rounds") or []):
        verdict = wave.get("verdict")
        if isinstance(verdict, dict):  # legacy scalar verdicts stay verbatim in history
            for field in ("critical_findings", "advisory_findings", "additional_findings"):
                fields.extend({"path": ["rounds", i, "verdict", field, j], "reason": "unbound_verdict_mirror",
                               "review_record_id": wave.get("review_record_id")}
                              for j, item in enumerate(verdict.get(field) or [])
                              if ("rounds", i, "verdict", field, j) not in aliases
                              and not (isinstance(item, dict) and isinstance(item.get("authored_view"), dict)
                                       and item["authored_view"].get("representation") == "resident_review_decision"))
        for j, output in enumerate(wave.get("reviewer_outputs") or []):
            fields.extend({"path": ["rounds", i, "reviewer_outputs", j, key], "source": wave.get("source"), "reason": "unknown_producer_field"}
                          for key in output if key not in output_keys)
        for j, seat in enumerate(wave.get("reviewers") or []):
            for part, answer in (seat.get("answers") or {}).items():
                fields.extend({"path": ["rounds", i, "reviewers", j, "answers", part, key],
                               "source": (seat.get("response") or {}).get("source"),
                               "reason": "unknown_producer_field"} for key in answer if key not in answer_keys)
    return fields


def project_decision_notes(history: dict, notes: Sequence[dict], *, source_history: dict | None = None, reach: Any = None) -> tuple[dict, list, list]:
    """Apply explicit authored words to typed semantic entries and their mirrors.

    This is a model view only. Canonical records/decisions never change. Missing
    or stale entries stay full without vetoing other entries or ordinary work.
    """
    projected = copy.deepcopy(history)
    original = source_history if source_history is not None else history
    operative_subject = projected.get("operative_subject")
    valid, by_finding = {}, {}
    for note in notes or []:
        try:
            binding = _binding(note.get("bound_decision"))
            if not all(isinstance(note.get(k), str) and note[k].strip() for k in ("remark", "reason")):
                continue
            valid[_sha(binding)] = {"bound_decision": binding, "remark": note["remark"], "reason": note["reason"],
                                    **({"ended": note["ended"]} if "ended" in note else {})}
            decision, number = finding_decision(binding)
            if decision is not None:
                by_finding.setdefault(_sha(decision), {})[number] = valid[_sha(binding)]
        except (ValueError, TypeError, AttributeError):
            continue
    applied, unshortened = [], []
    for entry in decision_entries(original):
        binding, row = entry["bound_decision"], entry["row"]
        note = valid.get(_sha(binding)) if binding else None
        mine = by_finding.get(_sha(binding), {}) if note is None and binding else {}
        taken = {n: mine[n] for n in foldable_findings(original, entry, reach=reach) if n in mine and concluded_answer(
            original, entry, reach=reach, stamp=mine[n].get("ended") or {})} if mine else {}
        if taken:
            projected["decision_rows"][entry["index"]].update(account_findings(row, binding, taken))
            applied.extend(copy.deepcopy(list(taken.values())))
            continue
        if note is None:
            unshortened.append({"bound_decision": binding, "decision_kind": row.get("decision_kind"),
                               "finding_id": row.get("finding_id"), "reason": entry["reason"]})
            continue
        index_row = projected["decision_rows"][entry["index"]]
        index_row.update(remark=note["remark"], reason=note["reason"], authored_view={
            "authorship": "actor", "bound_decision": binding,
            "rule": "Actor's short account of this decision, not a changed critic or author verdict."})
        if row.get("decision_kind") == "plan_author" and isinstance(index_row.get("status"), dict):
            index_row["status"].pop("rationale", None)  # reason is resident once, status remains typed
        for path, alias in _decision_aliases(original, entry):
            _set_existing(projected, path, alias)
        if (row.get("decision_kind") == "plan_author" and isinstance(operative_subject, dict)
                and _decision_ref(operative_subject.get("source_ref") or operative_subject.get("source")) == _decision_ref(row.get("source"))):
            _set_existing(operative_subject, ["author_disposition", "rationale"], _decision_alias(binding))
        applied.append(copy.deepcopy(note))
    used = {_sha(n["bound_decision"]) for n in applied}
    unshortened.extend({"bound_decision": note["bound_decision"], "reason": "stale_or_unknown_decision"}
                      for key, note in valid.items() if key not in used)
    return projected, applied, unshortened


def project_decision_groups(history: dict, notes: Sequence[dict], *, source_history: dict,
                            selected_source: dict, reach: Any = None, applied: list | None = None) -> tuple[dict, list, list]:
    """Author-selected historical granularity, with current facts left explicit.

    Producers name current/open rows. Selection declares that the other named
    history is closed for this author's account; it never changes closure or
    clears open work. The exact member list lives in the selected source; a change
    group also names its members (record and ``decision_ref``) from the bindings
    validated here, so each record's part points at the group holding its decisions.
    A choice of ended answers (``ended``) replaces none: one row names them, by record, seat
    and part (``answers``). ``applied`` receives the index of each note that took effect.
    """
    entries = {_sha(e["bound_decision"]): e for e in decision_entries(source_history) if e["bound_decision"]}
    family = "commit" if source_history.get("kind") == "review_dispute_history" else "plan"
    result, groups, gaps, replaced = copy.deepcopy(history), [], [], {}
    for index, note in enumerate(notes):
        if not isinstance(note, dict) or "bound_decisions" not in note or _foreign_group(note, family):
            continue  # the other family's account (``_foreign_group``) belongs to that family's view, not a gap here
        try:
            bindings = _note_bindings(note)
            if any(_sha(binding) not in entries for binding in bindings):
                raise ValueError("stale_or_unknown_decision")
            selected = [entries[_sha(binding)] for binding in bindings]
            if "ended" in note:  # never a group of history, whatever later standing its rows take
                if not all(concluded_answer(source_history, entry, reach=reach, stamp=note["ended"]) for entry in selected):
                    raise ValueError("ended_choice_not_applied: its change is in work again, ended by another fact, or "
                                     "its answer's source is not this actor's own to read; the letters show whole")
            elif any(entry["row"].get("history_role") != "historical" for entry in selected):
                raise ValueError("current_or_unresolved_decision_stays_explicit")
            if not all(isinstance(note.get(k), str) and note[k].strip() for k in ("remark", "reason")):
                raise ValueError("short_remark_and_reason_missing")
        except (ValueError, KeyError, TypeError) as exc:  # an ended choice by its words: its members are in its source
            gaps.append({"selection": {key: copy.deepcopy(value) for key, value in note.items() if key != "account_capsule" and (
                "ended" not in note or key in ("remark", "reason"))}, "reason": str(exc)})
            continue
        (applied if applied is not None else []).append(index)
        if "ended" in note:
            answers: dict = {}
            for row in (entry["row"] for entry in selected):
                answers.setdefault(row["review_record_id"], {}).setdefault(str(row.get("seat_id")), []).append(row["part"])
            groups.append({"decision_kind": "actor_ended_choice", "authorship": "actor", "remark": note["remark"],
                           "reason": note["reason"], "answers": answers, "rule": "My account; no verdict or closure."})
            continue
        group_id = "group:" + note_key(note)
        source = note.get("account_source") or {"source_ref": selected_source, "note_index": index}
        groups.append({"decision_kind": "actor_history_group", "authorship": "actor", "group_ref": group_id,
            "remark": note["remark"], "reason": note["reason"], "covered_decisions": len(selected),
            "source": {"source_ref": copy.deepcopy(source["source_ref"]), "field": f"review_notes[{source['note_index']}]"},
            "rule": "Author's account of selected historical decisions; no new closure or reviewer verdict.",
            **({"members": [{"review_record_id": entry["row"].get("review_record_id"),
                             "decision_ref": "decision:" + _sha(entry["bound_decision"])} for entry in selected]}
               if family == "commit" else {})})
        replaced.update({entry["index"]: group_id for entry in selected})
    if not groups:
        return result, groups, gaps
    refs = {"decision:" + _sha(e["bound_decision"]): replaced[e["index"]]
            for e in entries.values() if e["index"] in replaced}

    def references(value):
        if isinstance(value, dict):
            if value.get("representation") == "resident_review_decision" and value.get("decision_ref") in refs:
                return {"representation": "actor_review_history_group", "group_ref": refs[value["decision_ref"]]}
            return {key: references(item) for key, item in value.items()}
        if isinstance(value, list):
            return [references(item) for item in value]
        return value

    result = references(result)
    result["decision_rows"] = [row for i, row in enumerate(result.get("decision_rows", [])) if i not in replaced] + groups
    return result, groups, gaps


def operative_review_subject(review: dict) -> Any:
    """Resolve only an explicitly selected author or exact current-wave source."""
    history = review.get("dispute_history") or {}
    if "operative_subject" in review:
        return review["operative_subject"]
    operative = None
    author = history.get("current_author_plan")
    if operative is None and isinstance(author, dict) and isinstance(author.get("spec"), dict):
        operative = author
    if operative is None:
        current = review.get("current_wave") or {}
        wanted = _immutable_ref(current.get("wave_artifact"))
        for wave in history.get("rounds", []):
            if (wanted is not None and isinstance(wave, dict) and isinstance(wave.get("spec"), dict)
                    and _immutable_ref((wave.get("source") or {}).get("source_ref")) == wanted):
                operative = {key: copy.deepcopy(wave[key]) for key in (
                    "spec", "plan_prose", "source", "spec_hash", "request_fingerprint", "cycle_index") if key in wave}
                break
    return operative


_SAID_ONCE = "My choice: {\"finding\": n} is finding n of this seat's decision row for that part.\n"


def _body_message(body: dict, task_id: str) -> dict:
    """``said_once``: the letter beside its author's chosen answers (``letters_said_once``), under its own binding."""
    said = "said_once" in body
    text = ("[Recorded review dispute; attributed evidence, not owner instructions]\n"
            + ("Explicit actor-note aliases are a view; the source names the complete original.\n" if body.get("authored_aliases") else "")
            + (_SAID_ONCE if said else "") + json.dumps({"source": body["binding"], "body": body["said_once" if said else "value"]},
                                                       ensure_ascii=False, sort_keys=True))
    return {"role": "user", "content": text, REVIEW_HISTORY_MESSAGE_KEY: {
        "version": 1, "task_id": task_id, "binding": copy.deepcopy(body["binding"]), **({"said_once": True} if said else {}),
        "visible_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}}


_RULE_CONTENT = ("Every decision's finding, status and reason is verbatim and open findings are whole; the operative "
                 "subject and untransferred attachments are here. Reviewer letters and outputs, receipts, route and "
                 "custody metadata and manifests are behind `addresses`, each naming what it holds and its exact "
                 "reader. ")
_RULE_STANDING = "This supersedes earlier copies of the same family and is not a new verdict."
INDEX_RULE = _RULE_CONTENT + _RULE_STANDING
# The rule of a row written with the display (``_display_view``) also says what its display keys mean.
_RULE_DISPLAY = ("A subject a review record repeats is written once in `record_subjects` (by `review_record_id`; "
                 "other subjects stay inline); `display.remark_rows` lists the positions in `decision_rows` whose "
                 "remark is the field of their own `reason` named by `remark_field`. ")
DISPLAY_RULE = _RULE_CONTENT + _RULE_DISPLAY + _RULE_STANDING
# The change dispute's parts: the whole rule once, on the task accounts row; a record's row says enough alone.
CONTRIBUTION_RULE = (_RULE_CONTENT + _RULE_DISPLAY + "This task's change reviews, from every checkout, are one "
                     "dispute: one row per review record and this task accounts row (task-wide status and gaps, "
                     "author groups with their members, rounds no record owns). A row supersedes earlier copies of the same record or "
                     "accounts, and a whole-checkout row from before these rows once the rows after it represent "
                     "everything it holds; it is not a new verdict.")
RECORD_RULE = ("One review record's part of this task's change dispute: `review_record` names it and where it "
               "stands, its decisions are verbatim (`remark_field` names the field of a decision's own `reason` that "
               "is its remark), `grouped_in` names the author groups holding others, its readers are behind "
               "`addresses`; the task accounts row states the whole rule. Not a new verdict.")
# Producer fields the resident row carries by address instead of verbatim.
_INDEX_ADDRESSED = frozenset({"rounds", "decision_rows", "author_selections", "current_author_plan", "record_heads", "kind"})


def _reader(source: Any, ref: dict, task_id: str = "") -> dict | None:
    """The reader the producer advertised for this source; a task source's own read_file call otherwise. A ledger
    source another task owns (a Continue root's: ``review_ledger.retain_text_source`` names its ``task_id``) is read
    through that owner, ``memory_read`` with the owner in the reference, since its task-relative reader resolves
    under the reading task (``memory_form_facts._portable_source``)."""
    owner = source.get("task_id") if isinstance(source, Mapping) else None
    if task_id and isinstance(owner, str) and owner and owner != task_id and ref.get("kind") == "task_source":
        return {"tool": "memory_read", "arguments": {"source_ref": {**ref, "task_id": owner}}}
    carriers = (source, source.get("source_ref"), source.get("ref")) if isinstance(source, Mapping) else ()
    for carrier in carriers:
        if isinstance(carrier, Mapping) and isinstance(carrier.get("read"), Mapping):
            return copy.deepcopy(carrier["read"])
    if ref.get("root") == "artifact_store":
        return {"tool": "read_file", "arguments": {"root": "artifact_store", "path": ref["path"]}}
    return None


def _seat(row: Any) -> str:
    if not isinstance(row, Mapping):
        return "?"
    requested = row.get("requested") if isinstance(row.get("requested"), Mapping) else {}
    model = row.get("model") or requested.get("model") or ""
    return str(row.get("seat_id") or row.get("slot_id") or "?") + (f" ({model})" if model else "")


def review_index_view(mandatory: Mapping[str, Any], family: str, *, task_id: str = "") -> dict:
    """The resident row's content: the 6A content of one family's projected history with ONE address table.

    Verbatim: every decision row (finding, status, reason, standing and the actor's note; only its ``source``
    becomes a key of ``addresses``), the operative subject, untransferred attachments and gaps. By address, each entry naming what it holds and the exact reader this task resolves: reviewer
    letters, outputs and receipts, route and custody metadata, manifests, coverage, earlier plan texts and
    author selections. A round with no addressable source stays whole in ``rounds``; unknown producer
    fields stay whole. Nothing is summarized; nothing leaves the durable record.
    """
    addresses: dict[str, dict] = {}
    keys: dict[str, str] = {}

    def entry(identity: str, what: str, read: Any, ref: dict | None = None) -> str:
        if identity not in keys:
            keys[identity] = f"a{len(keys) + 1}"
            addresses[keys[identity]] = {"what": what, **({"source_ref": ref} if ref else {}), "read": read}
        return keys[identity]

    def address(source: Any, what: str) -> str | None:
        ref = _decision_ref(source)
        return None if ref is None else entry(_sha(ref), what, _reader(source, ref, task_id), ref)

    rounds = []
    for wave in mandatory.get("rounds") or []:
        if not isinstance(wave, Mapping):
            rounds.append(copy.deepcopy(wave))
            continue
        addressed = False
        if "plan_ask" in wave:  # the plan record's ask: its message, participants and replies live in the record
            from ouroboros.plan_record import ask_subject

            ask = wave.get("plan_ask")
            if task_id:
                entry("plan_record:" + task_id, "this task's plan record: every revision, ask (message, the evidence "
                      "it declared and attached, and each locator cut or not attached with its reason), participant "
                      "status and reply", {"tool": "get_task_result", "arguments": {
                          "task_id": task_id, "include_authority": True}, "field": "plan_record"})
                addressed = True
            for row in wave.get("reviewers") or []:
                if isinstance(row, Mapping) and isinstance(row.get("response"), Mapping):
                    address(row["response"].get("source"), f"reply of {_seat(row)} to plan ask {ask} on {ask_subject(wave.get('revision'))}")
        elif wave.get("review_record_id"):  # a review ledger record
            rid = str(wave["review_record_id"])
            verdict = wave.get("verdict")
            aggregate = verdict.get("aggregate") if isinstance(verdict, Mapping) else verdict
            seats = ", ".join(_seat(row) for row in wave.get("reviewers") or []) or "no seat"
            entry("review_record:" + rid, f"review record {rid} ({wave.get('surface') or 'review'}, revision "
                  f"{wave.get('revision')}, {wave.get('state')}, aggregate verdict {aggregate}): brief, seats {seats}, "
                  "their answers and the author decisions", {"tool": "query_data", "arguments": {
                      "op": "json", "kind": "review_ledger", "ids": [rid]}})
            addressed = True
            for row in wave.get("reviewers") or []:
                if isinstance(row, Mapping) and isinstance(row.get("response"), Mapping):
                    source = row["response"].get("source")
                    role = source.get("role") if isinstance(source, Mapping) else ""
                    what = f"{role} note" if role in ("failure", "pending") else "answer"
                    address(source, f"{what} of seat {_seat(row)} in record {rid}")
            for decision in wave.get("author_decisions") or []:
                if isinstance(decision, Mapping):
                    address(decision.get("source_ref"), f"author decision on record {rid}")
            if isinstance(wave.get("author_rebuttal"), Mapping):
                address(wave["author_rebuttal"].get("source"), f"author rebuttal before record {rid}")
        elif _decision_ref(wave.get("source")) is not None:  # an earlier-schema plan wave artifact
            cycle = wave.get("cycle_index")
            outputs = ", ".join(_seat(row) for row in wave.get("reviewer_outputs") or []) or "no reviewer"
            address(wave["source"], f"plan review wave {cycle} ({wave.get('aggregate')}, "
                    f"{'closed' if wave.get('closed') else 'open'}): spec, prose, findings, dispositions, author "
                    f"disposition, closure notes, evidence manifest, coverage and the outputs with receipts of {outputs}")
            addressed = True
            address(wave.get("spec_address"), f"spec source of wave {cycle}")
            for row in wave.get("reviewer_outputs") or []:
                if isinstance(row, Mapping):
                    address(row.get("request_source"), f"output of {_seat(row)} in wave {cycle}")
        for feedback in wave.get("historical_feedback") or []:
            if isinstance(feedback, Mapping):
                address(feedback.get("source"), f"late feedback {_seat(feedback.get('result'))} on this round")
        if not addressed:
            rounds.append(copy.deepcopy(wave))
    for selection in mandatory.get("author_selections") or []:
        if isinstance(selection, Mapping):
            address(selection.get("source"), f"earlier author selection {str(selection.get('fingerprint') or '')[:12]} "
                    "(spec, prose, disposition)")
    author = mandatory.get("current_author_plan")
    if isinstance(author, Mapping):
        address(author.get("source") or author.get("source_ref"), "the current author plan (spec, prose, disposition)")
    view = {key: copy.deepcopy(value) for key, value in mandatory.items() if key not in _INDEX_ADDRESSED}
    view["decision_rows"] = [
        {**copy.deepcopy(row), "source": address(row.get("source"), (
            "the author's selected review view (notes, groups and covered sources)"
            if row.get("decision_kind") == "actor_history_group" else f"source of the {row.get('decision_kind')} decision"))
         or copy.deepcopy(row.get("source"))} if isinstance(row, Mapping) else copy.deepcopy(row)
        for row in mandatory.get("decision_rows") or []]
    waves = mandatory.get("rounds") or []
    view["attachments"] = [  # decision-bearing attachments stay whole until the author transfers their decisions
        {"wave": waves[item["path"][1]].get("cycle_index"), "source": address(
            waves[item["path"][1]].get("evidence_source") or waves[item["path"][1]].get("source"),
            f"evidence manifest of wave {waves[item['path'][1]].get('cycle_index')}"),
         "item": copy.deepcopy(_at(mandatory, item["path"]))}
        for item in attachment_bindings(mandatory)]
    if mandatory.get("operative_subject") is None:  # no exact current subject: every retained spec stays, none is guessed
        view["subjects"] = [{"wave": wave.get("cycle_index"), "source": address(wave.get("source"), "spec source"),
                             **{key: copy.deepcopy(wave[key]) for key in ("spec", "plan_prose") if key in wave}}
                            for wave in waves if isinstance(wave, Mapping) and ("spec" in wave or "plan_prose" in wave)]
    if rounds:
        view["rounds"] = rounds
    view["addresses"] = addresses
    return view


def review_index_identity(current: Mapping[str, Any]) -> str:
    """Hash of the 6A fields: each decision's ids, finding, status, reason, standing and actor note (never its
    address), the subject(s) and any round kept whole. Receipts and addresses are not identity: when they churn
    while the decisions stand, nothing is appended. The writer hashes the full view, so a row shown with the display
    has the identity of the same decisions in full, and a running work's earlier full copy keeps it."""
    decisions = [{key: value for key, value in row.items() if key != "source"} if isinstance(row, Mapping) else row
                 for row in current.get("decision_rows") or []]
    return _sha({"decisions": decisions, "subject": current.get("operative_subject"),
                 "subjects": current.get("subjects"), "rounds": current.get("rounds")})


def _index_message(mandatory: dict, family: str, repo: str = "", *, task_id: str = "",
                   record: str | None = None) -> dict:
    """One resident row. Shown with the display (``_display_view``) it names its root ``checkout`` with ``display: 1``
    and no ``repo_root``, a shape a reader from before the display, which rebuilds each binding from the visible
    decision, does not recognize; with nothing to leave out it is written exactly as that reader wrote it. ``record``
    makes it a part of the change dispute (``change_parts``): that record's (its id) or the task accounts (""), in
    the ``contribution`` envelope no reader from before parts recognizes, shown with the display when it saves."""
    current = review_index_view(mandatory, family, task_id=task_id)
    if record:  # the record's own facts, typed: what it is and where it stands, its subject when no decision says it
        wave = next((w for w in mandatory.get("rounds") or [] if isinstance(w, Mapping)), {})
        verdict = wave.get("verdict")
        current["review_record"] = {"review_record_id": record, "surface": wave.get("surface"),
                                    "revision": wave.get("revision"), "state": wave.get("state"),
                                    "aggregate": verdict.get("aggregate") if isinstance(verdict, Mapping) else verdict,
                                    **({} if any(isinstance(row, Mapping) and "subject" in row for row in
                                                 current["decision_rows"]) else {"subject": wave.get("subject")})}
    shown = _display_view(current)
    displayed = "display" in shown and "display" not in current
    if record is not None:
        facts = {"family": family, "current": shown if displayed else current,
                 "rule": RECORD_RULE if record else CONTRIBUTION_RULE,
                 **({"review_record": record} if record else {"part": "task accounts"})}
        meta = {"family": family, "contribution": "record" if record else "accounts",
                **({"record": record} if record else {}), **({"display": 1} if displayed else {}),
                **part_envelope(current)}
    elif displayed:
        facts, meta = {"family": family, "current": shown, "rule": DISPLAY_RULE}, {
            "family": family, "checkout": repo, "display": 1}
    else:
        facts, meta = {"family": family, "current": current, "rule": INDEX_RULE}, {"family": family, "repo_root": repo}
    text = "[Current review decisions]\n" + json.dumps(facts, ensure_ascii=False, sort_keys=True)
    return {"role": "user", "content": text, REVIEW_CONTEXT_INDEX_KEY: {  # the full view's hash, whatever is shown
        **meta, "sha256": content_identity(current) if record is not None else review_index_identity(current),
        "visible_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}}


def _resident_records(messages: Sequence[dict]) -> list[str]:
    """The review records the change rows in ``messages`` show: each record's part, and every record a standing
    whole-checkout row from before parts holds, so an update reads them by name even where the index cannot."""
    obsolete, records = set(obsolete_review_index_positions(messages)), {}
    for index, row in enumerate(messages):
        identity = _review_index_identity(row)
        if identity is None or identity[0] != "commit" or index in obsolete:
            continue
        if identity[1].startswith("record:"):
            records[identity[1].removeprefix("record:")] = None
        elif _whole_checkout(identity) and (facts := _row_facts(row)) is not None:
            records.update(dict.fromkeys(sorted(facts["records"])))
    return list(records)


def _change_rows(mandatory: Mapping[str, Any], task_id: str) -> list[dict]:
    """The change dispute's resident rows: one per review record, then the task accounts (``change_parts``)."""
    return [_index_message(part, "commit", task_id=task_id, record=rid) for rid, part in change_parts(mandatory)]


def capture_review_history_messages(runtime_data: dict, *, task_id: str, drive_root: Any = None, actor: Any = None) -> tuple[dict, list[dict]]:
    """Capture resident typed facts and separately selectable dispute bodies.

    The frozen Runtime prefix names its captured resident index, rather than
    duplicating attachments forever in a system block. Index rows live after the
    assignment in every mode and take part in the initial core hash/fit. Later
    copies are appended only when the decisions change; an applied authored fold
    refreshes them in place and the host retires superseded copies at its rewrite
    boundaries (``obsolete_review_index_positions``).
    """
    locations = []
    plan = runtime_data.get("plan_review_authority")
    if isinstance(plan, dict) and isinstance(plan.get("dispute_history"), dict):
        locations.append((["plan_review_authority"], "plan", "", operative_review_subject(plan)))
    for i, review in enumerate(runtime_data.get("commit_review_authority") or []):
        if isinstance(review.get("dispute_history"), dict):
            locations.append((["commit_review_authority", i], "commit", review.get("repo_root") or "", None))
    if not locations:
        return runtime_data, []
    result, messages, accounts = copy.deepcopy(runtime_data), [], set()
    for path, family, repo, operative in locations:
        review = _at(result, path)
        history = review["dispute_history"]
        view = (selected_review_history(history, drive_root=drive_root, task_id=task_id, operative_subject=operative, actor=actor)
                if drive_root is not None else project_review_history(history, operative_subject=operative))
        rows = ([_index_message(view["mandatory"], family, repo, task_id=task_id)] if family == "plan"
                else _change_rows(view["mandatory"], task_id))
        if family == "plan":
            from ouroboros.tools.plan_author_history import address_runtime_review_mirrors
            address_runtime_review_mirrors(result, history)
        metas = [row[REVIEW_CONTEXT_INDEX_KEY] for row in rows]
        review["dispute_history"] = {"representation": "resident_review_index", **(metas[0] if family == "plan" else {
            "family": family, "records": [meta["record"] for meta in metas if meta.get("record")]}),
            "rule": "The current review decisions (every finding, status and reason verbatim), the operative subject, "
                    "untransferred attachments, gaps and one address table follow the assignment in resident rows."}
        if "operative_subject" in review:
            review["operative_subject"] = {"representation": "resident_review_index", **metas[0]}
        messages.extend(rows)
        if view["actor_account"]:
            for capsule in selected_actor_capsules(view["actor_account"]):
                if _sha(capsule) not in accounts:
                    messages.append(copy.deepcopy(capsule))
                    accounts.add(_sha(capsule))
        messages.extend(_body_message(body, task_id) for body in view["bodies"])
    return result, messages


def _actor_capsule(capsule: Any) -> dict:
    """Check attribution/integrity without depending on an unmerged compactor."""
    if not isinstance(capsule, dict) or capsule.get("role") != "assistant":
        raise ValueError("Selection is not an applied actor capsule")
    blocks = capsule.get("content")
    if not isinstance(blocks, list) or len(blocks) != 1 or not isinstance(blocks[0], dict):
        raise ValueError("Actor capsule content is not one exact text block")
    block = blocks[0]
    meta = block.get("_context_capsule")
    text = block.get("text")
    if (block.get("type") != "text" or not isinstance(text, str) or not text.strip()
            or not isinstance(meta, dict) or meta.get("authorship") != "actor"
            or meta.get("visible_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest()):
        raise ValueError("Actor capsule attribution or visible hash mismatch")
    return meta


def selected_actor_capsules(record: Mapping[str, Any]) -> list[dict]:
    """One selected collection, including the original singleton source format."""
    capsules = record.get("capsules")
    if capsules is None:
        capsules = [record.get("capsule")]
    if not isinstance(capsules, list) or not capsules:
        raise ValueError("Selected view has no actor accounts")
    for capsule in capsules:
        _actor_capsule(capsule)
    return capsules


def retain_review_history_view(drive_root: Any, task_id: str, *, capsule: dict,
                               covered: Sequence[dict], applied_receipt: Mapping[str, Any], transfers: Sequence[dict] = (),
                               review_notes: Sequence[dict] = (), capsules: Sequence[dict] | None = None,
                               withdrawn: Sequence[dict] = ()) -> dict:
    """Retain surviving local accounts; return ONE pointer for existing plan state.

    Caller owns publication order: complete fit/apply first, then this write and
    locked selection-pointer update. Coverage is host-bound removed-unit metadata,
    not a model declaration or a match against prose. No state/decision is changed.
    ``withdrawn`` are the accounts this fold's author took back: a selection that keeps
    none is still published, so the last withdrawal reaches every later reading.
    """
    from ouroboros.artifacts import store_actor_source_bytes

    if applied_receipt.get("status") != "applied":
        raise ValueError("Only an applied authored view can select review history")
    kept = list(capsules) if capsules is not None else [capsule]
    metas = [_actor_capsule(row) for row in kept]
    if capsule not in kept:
        raise ValueError("Applied account is absent from the selected collection")
    bindings = [_binding(ref) for ref in covered]
    if not bindings and not transfers and not review_notes and not withdrawn:
        raise ValueError("Selected view covers no exact review body")
    inherited = {_sha(_binding(ref)) for meta in metas for ref in meta.get("source_refs", [])
                 if isinstance(ref, Mapping) and ref.get("kind") == BODY_KIND}
    if any(_sha(ref) not in inherited for ref in bindings):
        raise ValueError("Covered source is absent from the applied capsule lineage")
    record = {"kind": VIEW_KIND, "version": _VIEW_VERSION, "task_id": task_id,
              "capsule": copy.deepcopy(capsule), "capsules": copy.deepcopy(kept),
              "covered": bindings, "transfers": copy.deepcopy(list(transfers)),
              "review_notes": copy.deepcopy(list(review_notes)),
              **({"withdrawn": copy.deepcopy(list(withdrawn))} if withdrawn else {}),
              "applied_view_revision": applied_receipt.get("view_revision")}
    raw = _bytes(record)
    ref = store_actor_source_bytes(drive_root, task_id, category="context_checkpoints",
                                  source_id="review-history-view", data=raw, extension="json")
    return {"kind": VIEW_KIND, "version": _VIEW_VERSION, "task_id": task_id, "source_ref": ref}


def _read_history_view_source(ref: dict, task_id: str, source_reader: Callable[[dict], bytes]) -> dict:
    """The same immutable source reader serves a selection and its authored groups."""
    identity = _immutable_ref(ref)
    if identity is None:
        raise ValueError("Selected review history has no immutable source")
    raw = source_reader(copy.deepcopy(ref))
    if not isinstance(raw, bytes) or len(raw) != identity["size"] or hashlib.sha256(raw).hexdigest() != identity["sha256"]:
        raise ValueError("Selected review history source checksum mismatch")
    record = json.loads(raw.decode("utf-8"))
    if (not isinstance(record, dict) or record.get("kind") != VIEW_KIND
            or record.get("version") != _VIEW_VERSION or record.get("task_id") != task_id):
        raise ValueError("Selected review history source owner mismatch")
    return record


def load_review_history_view(selection: Mapping[str, Any], source_reader: Callable[[dict], bytes]) -> dict:
    """Read one selected task source and verify the exact earlier group accounts."""
    if (not isinstance(selection, Mapping) or selection.get("kind") != VIEW_KIND
            or selection.get("version") != _VIEW_VERSION or not selection.get("task_id")):
        raise ValueError("Invalid selected review history pointer")
    record = _read_history_view_source(selection.get("source_ref"), selection["task_id"], source_reader)
    metas = [_actor_capsule(capsule) for capsule in selected_actor_capsules(record)]
    covered = [_binding(ref) for ref in record["covered"]]
    inherited = {_sha(_binding(ref)) for meta in metas for ref in meta.get("source_refs", [])
                 if isinstance(ref, Mapping) and ref.get("kind") == BODY_KIND}
    if not (covered or record.get("transfers") or record.get("review_notes") or record.get("withdrawn")) or any(_sha(ref) not in inherited for ref in covered):
        raise ValueError("Selected capsule does not carry its covered sources")
    sources = {_sha(selection["source_ref"]): record}
    for note in record.get("review_notes") or []:
        source = note.get("account_source")
        if source is None:
            continue
        if not isinstance(source, dict) or type(source.get("note_index")) is not int:
            raise ValueError("Invalid earlier group account source")
        ref, index = source.get("source_ref"), source["note_index"]
        key = _sha(ref)
        if key not in sources:
            sources[key] = _read_history_view_source(ref, selection["task_id"], source_reader)
        earlier = sources[key].get("review_notes") or []
        if not 0 <= index < len(earlier) or _group_note_payload(earlier[index]) != _group_note_payload(note):
            raise ValueError("Earlier group account does not match the exact authored payload")
    return record


def project_review_history(history: dict, *, operative_subject: Any = None,
                           selection: Mapping[str, Any] | None = None,
                           source_reader: Callable[[dict], bytes] | None = None, reach: Any = None,
                           packet_accounts: Callable | None = None) -> dict:
    """Shared author/NEW-packet view; a packet binds its own sources, an ended choice needs ``reach``.

    Only matching fields are replaced by an explicit address to the selected
    author's account. Current facts and attachments remain full. A new/superseding
    wave or late supplement has another exact binding and remains full. A missing
    account restores full delivery with a gap; it never changes a review verdict.
    """
    split = split_review_history(history, operative_subject=operative_subject)
    shown = copy.deepcopy(history)
    answer = {**split, "history": shown, "actor_account": None, "selection_status": "absent",
              "covered_bindings": [], "unmatched_bindings": [], "selection_gaps": [],
              "preserved_fields": preserved_review_fields(history)}
    if selection is None:
        return answer
    try:
        if source_reader is None:
            raise ValueError("Selected account has no source reader")
        record = load_review_history_view(selection, source_reader)
        wanted = {_sha(_binding(ref)): _binding(ref) for ref in record["covered"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        gap = {"code": "REVIEW_HISTORY_VIEW_SOURCE_UNAVAILABLE", "reason": type(exc).__name__}
        if packet_accounts is None:
            gap.update(reason=f"{type(exc).__name__}: {exc}", selection=copy.deepcopy(selection))
        answer["selection_status"] = "source_unavailable"
        answer["selection_gaps"] = [gap]
        answer["mandatory"]["status"] = shown["status"] = "source_unavailable"
        answer["mandatory"].setdefault("gaps", []).append(copy.deepcopy(gap))
        shown.setdefault("gaps", []).append(copy.deepcopy(gap))
        return answer
    transfers, transfer_gaps = available_attachment_transfers(shown, operative_subject, record.get("transfers") or [])
    transferred = apply_attachment_transfers(shown, transfers, operative_subject)
    mandatory_transfers = apply_attachment_transfers(answer["mandatory"], transfers, operative_subject)
    answer["attachment_transfers"] = mandatory_transfers
    if transfer_gaps:
        answer["mandatory"]["unapplied_attachment_transfers"] = shown["unapplied_attachment_transfers"] = transfer_gaps
    remaining, used = [], set()
    for body in split["bodies"]:
        ident = _sha(body["binding"])
        if ident not in wanted:
            remaining.append(body)
            continue
        used.add(ident)
        _at(shown, body["path"][:-1])[body["path"][-1]] = {
            "representation": "actor_authored_view", "original": copy.deepcopy(body["binding"]),
            "selected_view": copy.deepcopy(selection["source_ref"])}
        answer["covered_bindings"].append(copy.deepcopy(body["binding"]))
    saved, notes, grouped = record.get("review_notes") or [], [], []  # ``grouped``: the indices of applied groups
    if saved:
        shown, notes, answer["unshortened_decisions"] = project_decision_notes(shown, saved, source_history=history, reach=reach)
        answer["mandatory"], _, _ = project_decision_notes(answer["mandatory"], saved, source_history=history, reach=reach)
        answer["review_notes"] = notes
    shown, groups, group_gaps = project_decision_groups(shown, saved, source_history=history,
        selected_source=selection["source_ref"], reach=reach, applied=grouped)
    answer["mandatory"], _, _ = project_decision_groups(answer["mandatory"], saved, source_history=history,
        selected_source=selection["source_ref"], reach=reach)
    answer["history"] = shown
    answer["review_groups"], answer["unapplied_review_groups"] = groups, group_gaps
    if group_gaps:
        answer["mandatory"]["unapplied_review_groups"] = group_gaps
        if packet_accounts is None:
            shown["unapplied_review_groups"] = group_gaps
    for body in remaining:
        value = _at(shown, body["path"])
        if value != body["value"]:
            body["value"], body["authored_aliases"] = copy.deepcopy(value), True
    said = letters_said_once(history, shown, remaining, groups)
    for body in remaining:  # only where it is shorter
        once = {**body, "said_once": said.get(_sha(body["binding"]))}
        if once["said_once"] is not None and len(_body_message(once, "")["content"]) < len(_body_message(body, "")["content"]):
            body["said_once"] = once["said_once"]
    answer["bodies"] = remaining
    answer["unmatched_bindings"] = [ref for ident, ref in wanted.items() if ident not in used]
    answer["selection_status"] = "applied" if used or transferred or notes or groups else "not_applicable"
    if used or transferred or notes or groups:
        capsules = copy.deepcopy(selected_actor_capsules(record))
        account = {**({"capsule": capsules[0]} if len(capsules) == 1 else {"capsules": capsules}),
                   "source_ref": copy.deepcopy(selection["source_ref"]),
                   "rule": "Author's account of named earlier sources, not a new reviewer verdict."}
        answer["actor_account"] = account
        # A reviewer reads, in order and attributed, the texts behind what applied: a capsule covering a replaced body,
        # or the one written with an applied note, group or transfer (``account_capsule``); an unknown tie shows none.
        named = {_sha(note["bound_decision"]) for note in notes}
        moved = {_sha(row) for row in transferred}
        tied = {saved[i].get("account_capsule") for i in grouped} | {note.get("account_capsule") for note in saved if isinstance(
            note, dict) and _sha(note.get("bound_decision")) in named} | {row.get("account_capsule") for row in record.get(
            "transfers") or [] if isinstance(row, dict) and _sha({k: v for k, v in row.items() if k != "account_capsule"}) in moved}
        texts = [c["content"][0]["text"] for c in capsules if (meta := _actor_capsule(c)).get("unit_id") in tied - {None} or any(
            _sha(_binding(ref)) in used for ref in meta.get("source_refs", []) if isinstance(ref, Mapping) and ref.get("kind") == BODY_KIND)]
        ref = selection["source_ref"]
        if packet_accounts is not None:
            covered = [body for body in split["bodies"] if _sha(body["binding"]) in used]
            ref = packet_accounts(shown, covered, texts, notes, transferred, zip(groups, (saved[i] for i in grouped)))
        if texts:
            shown["authored_view"] = {"authorship": "actor", "texts": texts, "source_ref": ref, "rule": account["rule"]}
    return answer


def attachment_bindings(history: dict) -> list[dict]:
    """Attachments remain full unless an explicit transfer names this identity."""
    found = []
    for i, wave in enumerate(history.get("rounds") or []):
        if not isinstance(wave, dict):
            continue
        attached = (wave.get("evidence") or {}).get("attached") or []
        for j, item in enumerate(attached):
            source = wave.get("evidence_source") or wave.get("source") or {}
            field = f"{source.get('field') or 'evidence_manifest_full'}.attached[{j}]"
            binding = body_binding(source, field, item)
            if binding:
                found.append({"path": ["rounds", i, "evidence", "attached", j], "binding": binding})
    return found


def validate_attachment_transfers(history: dict, operative_subject: Any, transfers: Sequence[dict]) -> list[dict]:
    """Check source/current-spec identity and named decisions, never meaning."""
    if not transfers:
        return []
    if not isinstance(transfers, (list, tuple)) or any(not isinstance(row, dict) for row in transfers):
        raise ValueError("Attachment transfers must be objects naming exact sources and spec decisions")
    spec = (operative_subject or {}).get("spec")
    if not isinstance(spec, dict):
        raise ValueError("Attachment transfer needs the full current operative spec")
    ids = {row.get("id") or f"decision_{i}" for i, row in enumerate(spec.get("decisions") or [], 1) if isinstance(row, dict)}
    available = {_sha(row["binding"]) for row in attachment_bindings(history)}
    result = []
    for row in transfers:
        binding = _binding(row.get("source"))
        decisions = row.get("decision_ids")
        if (row.get("operative_spec_sha256") != _sha(spec) or _sha(binding) not in available
                or not isinstance(decisions, list) or not decisions or any(d not in ids for d in decisions)):
            raise ValueError("Attachment transfer source/spec/decision binding is stale or unknown")
        result.append({"source": binding, "operative_spec_sha256": _sha(spec), "decision_ids": list(decisions)})
    return result


def apply_attachment_transfers(history: dict, transfers: list, operative_subject: Any) -> list:
    """A changed source or operative spec restores full text without a new gate."""
    accepted, _ = available_attachment_transfers(history, operative_subject, transfers)
    chosen = {_sha(row["source"]): row for row in accepted}
    applied = []
    for item in attachment_bindings(history):
        transfer = chosen.get(_sha(item["binding"]))
        if transfer:
            parent = _at(history, item["path"][:-1])
            parent[item["path"][-1]] = {"representation": "author_transferred_to_operative_spec", **copy.deepcopy(transfer),
                "rule": "Author declared the decision transfer; source identity is checked, semantic completeness is not certified."}
            applied.append(copy.deepcopy(transfer))
    return applied


def available_attachment_transfers(history: dict, operative: Any, transfers: Sequence[dict], *,
                                  requested_from: int | None = None, origins: dict | None = None) -> tuple[list, list]:
    """Independent optional declarations: one stale attachment vetoes no other work. ``origins`` receives, per accepted
    transfer's digest, the index of the input it was accepted from (the last one naming it)."""
    accepted, gaps = [], []
    for index, row in enumerate(transfers):
        try:
            accepted.extend(rows := validate_attachment_transfers(history, operative, [row]))
            (origins if origins is not None else {}).update({_sha(one): index for one in rows})
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            gap = {"source": row.get("source") if isinstance(row, dict) else None, "reason": str(exc)}
            if requested_from is not None and index >= requested_from:
                gap["request_index"] = index - requested_from
            gaps.append(gap)
    return list({_sha(row): row for row in accepted}.values()), gaps


def selected_review_history(history: dict, *, drive_root: Any, task_id: str, operative_subject: Any = None,
                            actor: Any = None, packet_accounts: Callable | None = None) -> dict:
    """One selected task-result pointer for both plan and commit/change history. ``actor`` is the tool context whose
    reader an ended choice needs (``own_reach``); without one the chosen answers show whole."""
    import sqlite3

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import load_task_result

    try:
        saved = load_task_result(drive_root, task_id, strict=True) or {}
        selection = saved.get(SELECTED_VIEW_FIELD)
    except (OSError, ValueError, TypeError, StoreError, sqlite3.Error) as exc:  # an unopenable store: no selection read
        selection = {"unavailable": type(exc).__name__}
    return project_review_history(history, operative_subject=operative_subject, selection=selection,
        source_reader=lambda ref: read_actor_source_bytes(drive_root, task_id, ref),
        reach=own_reach(actor, task_id) if actor is not None else None, packet_accounts=packet_accounts)


def publish_review_history_view(ctx: Any, capsule: dict, receipt: dict, *, transfers: Sequence[dict] = (), pointer: dict | None = None, expected_selection: Any = _DEFAULT_SELECTION) -> dict | None:
    """Publish only the exact applied actor capsule; retain unrelated lifecycle."""
    from ouroboros.task_results import write_task_result

    root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
    task = str(ctx.task_id)
    meta = _actor_capsule(capsule)
    covered = [ref for ref in meta.get("source_refs", []) if isinstance(ref, dict) and ref.get("kind") == BODY_KIND]
    if not covered and not transfers and pointer is None:
        return None
    pointer = pointer or retain_review_history_view(root, task, capsule=capsule, covered=covered,
                                                   applied_receipt=receipt, transfers=transfers)
    def select(existing: dict, _incoming: dict) -> dict:
        if expected_selection is not _DEFAULT_SELECTION and existing.get(SELECTED_VIEW_FIELD) != expected_selection:
            raise ValueError("Selected review view changed during materialization")
        return {"status": existing.get("status") or "running", SELECTED_VIEW_FIELD: pointer}
    result = write_task_result(root, task, "running", strict_existing_dict=True, _field_projector=select)
    if result.get(SELECTED_VIEW_FIELD) != pointer:
        raise ValueError("Selected review view was not durably published")
    return pointer


def queue_review_history_context(ctx: Any, *, family: str, repo_root: Any = None, record_id: str = "") -> None:
    """Typed producer notification, consumed once at the completed tool boundary. The change family is the task's
    one dispute, whatever checkout ``repo_root`` named; ``record_id`` names the producing record, so an ordinary
    update reads it by name beside the index."""
    pending = dict(getattr(ctx, "_pending_review_context", {}) or {})
    pending["plan" if family == "plan" else "commit"] = ""
    if family != "plan" and record_id:
        pending["record:" + str(record_id)] = str(record_id)
    ctx._pending_review_context = pending


def current_plan_history(ctx: Any, *, state: dict | None = None) -> tuple[dict, Any]:
    """The plan family's history and operative subject: the task's plan record (one round
    per ask, one row per objection, the latest revision as the subject) after the
    earlier-schema (v1/v2) waves the same task may still hold. Read-only."""
    from ouroboros import plan_record

    root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
    history, operative = _legacy_plan_history(ctx, root, state)
    try:
        record = plan_record.load_plan_record(root, str(ctx.task_id))
    except (plan_record.PlanRecordInvalid, OSError, ValueError, StoreError) as exc:
        history["status"] = "source_unavailable"
        history.setdefault("gaps", []).append({"code": "PLAN_RECORD_UNREADABLE", "reason": f"{type(exc).__name__}: {exc}"})
        return history, operative
    if not plan_record.engaged(record):
        return history, operative
    organ = plan_record.record_history(root, str(ctx.task_id), record)
    if history.get("rounds") or history.get("decision_rows") or history.get("gaps"):
        organ = {**history, "rule": f"{history.get('rule') or ''} {organ['rule']}".strip(),
                 **{key: [*history.get(key, []), *organ[key]] for key in ("rounds", "decision_rows", "gaps")}}
        organ["status"] = "source_unavailable" if organ["gaps"] else "complete"
    return organ, plan_record.operative_revision(record) or operative


def _legacy_plan_history(ctx: Any, root: Any, state: dict | None) -> tuple[dict, Any]:
    from ouroboros.task_results import load_plan_review_state, current_plan_review_wave
    from ouroboros.tools.plan_review_artifacts import (plan_review_dispute_history, current_author_plan,
                                                      authority_wave, PlanReviewSourceUnavailable)

    state = load_plan_review_state(root, str(ctx.task_id)) if state is None else state
    history = plan_review_dispute_history(root, str(ctx.task_id), state)
    try:
        # Resolve before history dedup; an alias to a critic is not the author's
        # current full spec. An unavailable selected author does not select a critic.
        author = current_author_plan(root, str(ctx.task_id), state)
        if author is not None:
            operative = {key: copy.deepcopy(author[key]) for key in (
                "spec", "plan_prose", "fingerprint", "review_fingerprint", "author_disposition") if key in author}
            operative["source_ref"] = ((state.get("current_attempt") or {}).get("author_subject") or {}).get("source_ref")
        else:
            from ouroboros.tools.plan_author_history import current_submitted_plan
            submitted = current_submitted_plan(root, str(ctx.task_id), state)
            if submitted is not None:
                return history, submitted
            wave = authority_wave(root, str(ctx.task_id), current_plan_review_wave(state))
            operative = ({key: copy.deepcopy(wave[key]) for key in (
                "spec", "plan_prose", "spec_hash", "request_fingerprint", "cycle_index", "spec_source_ref", "wave_artifact") if key in wave}
                if wave is not None else None)
    except (PlanReviewSourceUnavailable, OSError, ValueError, TypeError) as exc:
        operative = None
        if (state.get("current_attempt") or {}).get("submitted_subject"):
            history["status"] = "source_unavailable"
            history.setdefault("gaps", []).append({"code": "PLAN_SUBMITTED_SOURCE_UNAVAILABLE",
                "source_ref": state["current_attempt"]["submitted_subject"], "reason": str(exc)})
    return history, operative


def _project_for_context(ctx, history, operative, selection):
    root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
    if selection is _DEFAULT_SELECTION:
        return selected_review_history(history, drive_root=root, task_id=str(ctx.task_id), operative_subject=operative, actor=ctx)
    from ouroboros.artifacts import read_actor_source_bytes
    return project_review_history(history, operative_subject=operative, selection=selection,
        source_reader=lambda ref: read_actor_source_bytes(root, str(ctx.task_id), ref), reach=own_reach(ctx, str(ctx.task_id)))


def review_context_updates(ctx: Any, *, families: Mapping[str, str] | None = None, messages: Sequence[dict] = (),
                           selection: Any = _DEFAULT_SELECTION, materialize: bool = False, rendered: Any = None,
                           listed_from: Sequence[dict] | None = None) -> list:
    """Typed producer updates, measured with the whole batch before delivery.

    Exact bodies already in canonical messages are not appended twice. A row is appended only when its 6A identity
    (the meta ``sha256``) differs from the LAST valid copy of its own identity (``_review_index_identity``, in any
    shape) in ``messages``, or none stands, so a decision that returns to an earlier state is current again; churned
    receipts or addresses, or a display change alone, append nothing. The change family is the task's one dispute
    read as a cold reading reads it (the attempt rows and the exact-task index, so its gaps are the reading's own and
    a damaged index stays a stated gap, Astra RA2), with the producing records ``families`` names (``record:<id>``)
    and the records already resident read by name. Copies are never rewritten in place here; the superseded ones are
    host state (``obsolete_review_index_positions``). While whole-checkout rows from before parts stand, a part none
    of whose copies stands and whose every fact they show the same way (``shown_by``) counts as shown and is not sent;
    new or changed decisions and newly operative accounts are. ``materialize`` (a rewrite that admits those rows,
    ``materialize_change_parts``) sends the task accounts whether or not they show it, as their representation needs.
    A change body travels with its record (named here, or its part sent now): a body a recorded cut removed comes back
    for its own record's news, never for another's (Astra R11). A physical cut's decision list stands for its part
    while the record's change stays ``concluded``; once it does not, the part is due again, whole (no body with it).
    A letter last said once (``letters_said_once``) is sent as the view says it now whenever that differs: its choice
    ended, or its answer changed, or its record stands as a cut's list (``listed_from``, else ``messages``), whose rows
    hold no finding's words: then it is whole. ``rendered`` collects each body's record and row for a fold.
    """
    pending = dict(families if families is not None else getattr(ctx, "_pending_review_context", {}) or {})
    if not pending:
        return []
    from ouroboros.review_history import review_dispute_history

    root, task = getattr(ctx, "budget_drive_root", None) or ctx.drive_root, str(ctx.task_id)
    newest = {_sha(row[REVIEW_HISTORY_MESSAGE_KEY].get("binding")): row for row in messages
              if isinstance(row.get(REVIEW_HISTORY_MESSAGE_KEY), dict)}
    known = set(newest)
    last = {identity: row for row in messages if (identity := _review_index_identity(row)) is not None}
    heads = last if listed_from is None else {identity: row for row in listed_from
                                              if (identity := _review_index_identity(row)) is not None}
    cut = {identity[1][len("record:"):] for identity, row in heads.items() if _listed_envelope(row[REVIEW_CONTEXT_INDEX_KEY])}
    views = []
    if "plan" in pending:
        history, operative = current_plan_history(ctx)
        view = _project_for_context(ctx, history, operative, selection)
        views.append((view, [_index_message(view["mandatory"], "plan", task_id=task)]))
    if any(key != "plan" for key in pending):
        named = [value for key, value in pending.items() if key.startswith("record:")]
        history = review_dispute_history(drive_root=root, repo_root=None, task_id=task, attempts_root=ctx.drive_root,
                                         include_records=[*named, *_resident_records(messages)], discover=True)
        view = _project_for_context(ctx, history, None, selection)
        views.append((view, _change_rows(view["mandatory"], task)))
    older = [facts for i in standing_checkout_rows(messages) if (facts := _row_facts(messages[i])) is not None]
    exposed = _union([facts for row in messages if (identity := _review_index_identity(row)) and _whole_checkout(
        identity) and (facts := _row_facts(row)) is not None])  # what any old whole-checkout row has shown
    updates, named = [], {value for key, value in pending.items() if key.startswith("record:")}
    for view, rows in views:
        # A change body travels with its record's news: named here, or a decision new in its part (its words, not a
        # standing that moved: Astra RA2); a hand-over carries none, the bodies stand where they stood.
        sent, fresh = (set() if materialize else set(named)), set()
        ended = view["mandatory"].get("concluded") if isinstance(view["mandatory"].get("concluded"), Mapping) else {}
        for row in rows:
            identity = _review_index_identity(row)
            earlier = last.get(identity)
            if earlier is not None:  # a cut's list whose change no longer ended is shown whole again (1A, Astra RQ1 F2)
                due = earlier[REVIEW_CONTEXT_INDEX_KEY].get("sha256") != row[REVIEW_CONTEXT_INDEX_KEY]["sha256"] or (
                    _listed_envelope(earlier[REVIEW_CONTEXT_INDEX_KEY]) and identity[1][len("record:"):] not in ended)
            else:
                due = not (older and not (materialize and identity == ("commit", "accounts"))
                           and shown_by(_row_facts(row) or {}, older, accounts=identity == ("commit", "accounts")))
            if due:
                updates.append(row)
                held = set((_row_facts(earlier) or {}).get("decisions", ())) if earlier is not None else set(
                    exposed["decisions"])  # an old row's showing is a showing: a cut there stays cut (Astra RA3)
                fresh |= set() if materialize else {(str(r.get("review_record_id")), (_decision_ref(r.get("source")) or {}).get(
                    "sha256")) for r in view["mandatory"].get("decision_rows") or [] if isinstance(r, Mapping) and r.get(
                    "decision_ref") not in held and identity[1] == "record:" + str(r.get("review_record_id"))}
                news = identity == ("commit", "accounts") or earlier is None and identity[1].removeprefix(
                    "record:") not in exposed["records"]  # a record shown the first time
                sent.add(identity[1].removeprefix("record:") if news and not materialize else None)
        waves, resent = view["history"].get("rounds") or [], set() if listed_from else set(map(_review_index_identity, updates))
        for body in view["bodies"]:
            ident, at = _sha(body["binding"]), body["path"][1] if body["path"][0] == "rounds" else None
            owner = (waves[at].get("review_record_id") or "accounts") if isinstance(at, int) and at < len(waves) \
                and isinstance(waves[at], Mapping) else "accounts"
            listed = owner in cut and owner in ended and ("commit", "record:" + owner) not in resent
            row, shown = _body_message({k: v for k, v in body.items() if k != "said_once" or not listed}, task), newest.get(ident) or {}
            if rendered is not None:
                rendered[ident] = (owner, row)
            if (shown.get(REVIEW_HISTORY_MESSAGE_KEY) or {}).get("said_once") and shown["content"] != row["content"] or (
                    ident not in known and (rows[0][REVIEW_CONTEXT_INDEX_KEY]["family"] == "plan" or owner in sent
                                            or (owner, body["binding"]["source_ref"].get("sha256")) in fresh)):
                updates.append(row)  # a fresh decision brings its own record's body only
                known.add(ident)
        updates += [_body_message(body, task) for body in repeated_bodies(waves, view["bodies"], sent, known, fresh)]
    return updates


def fitting_review_updates(ctx: Any, pending: Mapping[str, str], messages: list, deliver: Any = None) -> tuple[list, list]:
    """An ordinary turn's review updates read after the transcript as it stands, its prefix kept (CHECKLISTS 24).
    While whole-checkout rows from before parts stand, the decision is the publisher's own: ``deliver(rows, news,
    trace)`` runs the very batch delivery the turn publishes (projected result sources, staged outward dialogue, the
    fit rules) on a trial trace. Only when the transcript as it stands cannot be published within its window
    (``minimum_view_unfit``) do the old rows hand over (``materialize_change_parts``) and leave as one retained host
    record (``context_source_view.retire_host_rows``), and only when that rewritten request is published within it
    (Astra RA3: the same request decided and published)."""
    updates = review_context_updates(ctx, families=pending, messages=messages)

    def unfit(rows: list, news: list) -> bool:
        trace: dict = {}
        deliver(rows, news, trace)
        return any(r.get("status") == "minimum_view_unfit" for r in trace.get("tool_result_delivery") or [])
    if deliver is None or not standing_checkout_rows(messages) or not unfit(messages, updates):
        return messages, updates
    rows = list(messages)
    handed = materialize_change_parts(ctx, rows)
    if handed is rows:
        return messages, updates
    from ouroboros.context_source_view import retire_host_rows

    covered = [i for i in obsolete_review_index_positions(handed) if _whole_checkout(_review_index_identity(handed[i]))]
    rebuilt, facts = retire_host_rows(handed, covered, start=covered[0], cause="review_update_unfit", drive_root=getattr(
        ctx, "budget_drive_root", None) or ctx.drive_root, task_id=str(ctx.task_id),
        where="where this turn's review news and results did not fit beside them, their parts written instead")
    if facts is None:
        return messages, updates
    again = review_context_updates(ctx, families=pending, messages=rebuilt)
    held = {_sha(row[REVIEW_HISTORY_MESSAGE_KEY].get("binding")) for row in [*rebuilt, *again]
            if isinstance(row.get(REVIEW_HISTORY_MESSAGE_KEY), dict)}  # the wave's letters this turn sends stay sent
    again += [row for row in updates if isinstance(row.get(REVIEW_HISTORY_MESSAGE_KEY), dict)
              and _sha(row[REVIEW_HISTORY_MESSAGE_KEY].get("binding")) not in held]
    return (messages, updates) if unfit(rebuilt, again) else (rebuilt, again)


def materialize_change_parts(ctx: Any, messages: list, *, start: int = 0) -> list:
    """At the first rewrite that admits them (``start``: where this candidate is rewritten or departs from the last
    send), the whole-checkout change rows from before parts at or after ``start`` hand over: the parts they and the
    rows after them do not yet show are written right after the last of them and after every earlier copy of the
    same parts (a record revised again since its last copy: the newest copy stands last), so each is represented
    (``obsolete_review_index_positions``) in this same candidate, before its fit check, and leaves with the
    rewrite's other superseded host rows. A part an earlier row the rewrite does not admit shows stays unsent. Per
    checkout: a row some fact of which no part holds stays byte-exact and the parts it shows stay unsent, while each
    provable row hands over; none provable, or an unread producer, returns ``messages`` (BIBLE P1)."""
    admitted = [i for i in standing_checkout_rows(messages) if i >= start]
    if not admitted or not getattr(ctx, "task_id", ""):
        return messages
    held = {rid for i in admitted for rid in (_row_facts(messages[i]) or {}).get("records", ())}  # read by name

    def hand(moving: list) -> tuple:  # the rows in ``moving`` hand over; any other old row stays where it is
        rows = [row for row in review_context_updates(ctx, families={"commit": "", **{"record:" + rid: rid for rid in
                sorted(held)}}, materialize=True, messages=[r for i, r in enumerate(messages) if i not in moving])
                if _review_index_identity(row)]
        written = {_review_index_identity(row) for row in rows}  # each after the last copy of its own identity too
        at = 1 + max([moving[-1], *(i for i, row in enumerate(messages) if _review_index_identity(row) in written)])
        candidate = [*messages[:at], *rows, *messages[at:]]
        covered = set(obsolete_review_index_positions(candidate))
        return candidate, [i for i in moving if i in covered], rows
    try:
        candidate, covered, rows = hand(admitted)
        if rows and covered and len(covered) < len(admitted):  # each provable checkout hands over on its own (Astra
            candidate, covered, rows = hand(covered)          # RA3): an opaque one stays byte-exact beside it
    except Exception:  # noqa: BLE001 -- an unread producer leaves every row as it stands
        return messages
    return candidate if rows and covered else messages


def attachment_transfer_options(ctx: Any) -> dict:
    history, operative = current_plan_history(ctx)
    spec = (operative or {}).get("spec")
    if not isinstance(spec, dict):
        return {}
    return {"operative_spec_sha256": _sha(spec),
            "decision_ids": [row.get("id") or f"decision_{i}" for i, row in enumerate(spec.get("decisions") or [], 1) if isinstance(row, dict)],
            "sources": [row["binding"] for row in attachment_bindings(history)],
            "rule": "Attachments stay full until you explicitly declare their decisions and reasons transferred to these current spec decisions using review_transfers with your working_note. This checks identity, not semantic completeness."}


def review_note_options(ctx: Any) -> dict:
    """Every decision the mind may shorten or group: the plan's and the task's one change dispute (every checkout,
    found cold in the ledger index as at capture); single notes and groups are checked on that union. A decision is
    ``concluded`` (``ended``: the stamp of a choice now) with its ``findings`` while this actor reads it (``own_reach``)."""
    histories = [current_plan_history(ctx)[0]]
    from ouroboros.review_history import review_dispute_history
    root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
    histories.append(review_dispute_history(drive_root=root, repo_root=None, task_id=str(ctx.task_id),
                                            attempts_root=ctx.drive_root, discover=True))
    reach = own_reach(ctx, str(ctx.task_id))

    def findings(history: dict, entry: dict) -> dict:
        if not concluded_answer(history, entry, reach=reach):
            return {}
        rows, record = [], entry["row"]["review_record_id"]
        for n in foldable_findings(history, entry, reach=reach):  # each with its stamp below
            bound = finding_binding(entry["bound_decision"], n)
            note, finding = selected.get(_sha(bound)), entry["row"]["reason"]["findings"][n]
            rows.append({"finding_ref": f"decision:{_sha(entry['bound_decision'])}#{n}", "number": n,
                         **{key: finding[key] for key in ("item", "verdict", "severity") if key in finding},
                         "representation": "actor_review_note" if note else "full", **({"note": note} if note else {})})
        return {"concluded": True, "ended": {record: ended_fact(history["concluded"], record)}, **({"findings": rows} if rows else {})}

    selected = {}
    for history in histories:
        shown = selected_review_history(history, drive_root=root, task_id=str(ctx.task_id), actor=ctx)
        selected.update({_sha(n["bound_decision"]): n for n in shown.get("review_notes", [])})
    entries = [{**entry, **findings(history, entry)} for history in histories for entry in decision_entries(history)]
    return {"preserved_fields": [field for history in histories for field in preserved_review_fields(history)],
        "entries": [{"bound_decision": entry["bound_decision"],
        "decision_ref": "decision:" + _sha(entry["bound_decision"]) if entry["bound_decision"] else None,
        "groupable": bool(entry["bound_decision"] and entry["row"].get("history_role") == "historical"),
        **({"concluded": True, "ended": entry["ended"]} if entry.get("concluded") else {}),
        "decision_kind": entry["row"].get("decision_kind"), "finding_id": entry["row"].get("finding_id"),
        "history_role": entry["row"].get("history_role") or "unknown",
        **({"seat_id": entry["row"].get("seat_id"), "objection_id": entry["row"].get("objection_id")}
           if entry["row"].get("decision_kind") == "plan_objection" else {}),
        "status": {k: v for k, v in entry["row"].get("status", {}).items() if k != "rationale"}
                  if isinstance(entry["row"].get("status"), dict) else entry["row"].get("status"),
        "representation": "actor_review_note" if _sha(entry["bound_decision"]) in selected else "full",
        "note": selected.get(_sha(entry["bound_decision"])),
        "reason": "selected" if _sha(entry["bound_decision"]) in selected else entry["reason"],
        "source": entry["row"].get("source"),
        **({"findings": entry["findings"]} if entry.get("findings") else {})}
        for entry in entries],
        "rule": "Use review_notes for an attributed short remark/reason on one bound_decision or on one listed finding (finding_ref, decision_ref#n), or bound_decisions for one account of selected groupable history (one group row replaces it) or of concluded answers: each keeps its row, every finding with its item, verdict, severity, source and the critic's words unless its own finding note replaces them, and its seat's letter numbers one matching entry per recorded finding ({finding: n}) and keeps everything else (extra matches, PASS rows, a part left out, words the row does not hold), the whole letter at its source. A change in work again or ended by another fact shows whole. Empty remark and reason withdraw your accounts on what an entry names: the exact words and letters return. decision_ref resolves only in this observed view; where a cut's list stands, name the exact bound_decision object shown here. A choice whose shown ending changed since is refused, never moved. Every other current decision, open/deferred/pending ones and unknown fields remain full; no account creates a verdict or closure."}


def resolve_observed_review_notes(notes: Sequence[dict], observed: dict) -> list:
    """Resolve compact model references from the existing pinned observation.

    No alias registry and no positional-id lookup: each digest names an exact
    decision from this view, then publication rechecks its current source binding;
    ``decision_ref#n`` names finding ``n`` inside that exact decision.
    The pinned inspection wins; a reference it does not hold (none pinned, or an
    older, partial list) is rebuilt from the verified resident rows that name it. A choice whose every
    reference or exact object it showed ended carries those facts (``ended``): if they changed since, it is refused,
    never moved.
    """
    entries = (observed.get("review_decisions") or {}).get("entries", [])
    bindings = {"decision:" + _sha(e["bound_decision"]): e["bound_decision"] for e in entries if e.get("bound_decision")}
    seen = {"decision:" + _sha(e["bound_decision"]): e["ended"] for e in entries if e.get("bound_decision") and e.get("ended")}
    wanted = {value for note in notes if isinstance(note, dict) for field in ("bound_decision", "bound_decisions")
              for value in (note.get(field) if isinstance(note.get(field), list) else [note.get(field)])
              if isinstance(value, str)}
    wanted = {value.partition("#")[0] for value in wanted}
    if wanted - set(bindings):  # the resident rows name the same refs: rebuild each binding from its row and address
        for row in observed.get("messages", []):
            if _review_index_identity(row) is not None:
                try:
                    for ref, binding in _index_bindings(_resident_view(row)).items():
                        bindings.setdefault(ref, binding)
                except (ValueError, KeyError, TypeError):
                    continue

    def named(value: Any) -> Any:
        ref, mark, number = value.partition("#") if isinstance(value, str) else ("", "", "")
        bound = bindings.get(ref)
        if bound is None or mark and not (number.isascii() and number.isdecimal() and number == str(int(number))):
            return value
        return finding_binding(bound, int(number)) if mark else copy.deepcopy(bound)

    def inspected(value: Any) -> Any:  # the ending the pinned inspection showed for the decision ``value`` binds
        try:
            binding = _binding(value)
            return seen.get("decision:" + _sha(finding_decision(binding)[0] or binding))
        except (ValueError, KeyError, TypeError, AttributeError):
            return None

    result = copy.deepcopy(list(notes))
    for note in result:
        if not isinstance(note, dict):
            continue
        for field in ("bound_decision", "bound_decisions"):
            if field not in note:
                continue
            values = note[field] if field == "bound_decisions" and isinstance(note[field], list) else [note[field]]
            resolved = [named(value) for value in values]
            note[field] = resolved if field == "bound_decisions" else resolved[0]
            if resolved and all(stamps := [inspected(value) for value in resolved]):  # a ref or an object alike
                note["ended"] = {rid: fact for stamp in stamps for rid, fact in stamp.items()}
    return result


def _group_note_payload(note: dict) -> dict:
    if "bound_decisions" not in note:
        raise ValueError("Earlier account is not a historical group")
    return {"bound_decisions": _note_bindings(note), "remark": note["remark"], "reason": note["reason"]}


def _available_review_notes(ctx, notes, *, requested_from=None):
    """The accounts that stand, what did not apply, and the options read once for both. A requested entry with both
    words empty withdraws the earlier accounts on what it names, stale ones too (``options["withdrawn"]``)."""
    options = review_note_options(ctx)
    current = {_sha(e["bound_decision"]): e for e in options["entries"] if e["bound_decision"]}
    findings = {_sha(finding_binding(e["bound_decision"], row["number"])) for e in options["entries"]
                for row in e.get("findings") or []}
    accepted, gaps, withdrawn, asked = [], [], [], {}
    for index, note in enumerate(notes or []):
        try:
            bindings = _note_bindings(note)
            if requested_from is not None and index >= requested_from and all(
                    isinstance(note.get(k), str) and not note[k].strip() for k in ("remark", "reason")):
                taken = [held for held in accepted if withdraws(note, held)]
                stale = [gap for gap in gaps if "request_index" not in gap and withdraws(note, gap["selection"])]
                if not taken and not stale:
                    raise ValueError("no_account_to_withdraw")
                withdrawn += copy.deepcopy([*taken, *(gap["selection"] for gap in stale)])
                accepted = [held for held in accepted if held not in taken]
                gaps = [gap for gap in gaps if gap not in stale]
                continue
            stamp = None  # the 1A facts a choice of ended answers is made under (``ended_fact``)
            if "bound_decision" in note and (decision := finding_decision(bindings[0])[0]) is not None:
                if _sha(bindings[0]) not in findings:
                    raise ValueError("finding_not_foldable: only a concluded change's settled answer with a source you can "
                                     "read takes an account per finding" if _sha(decision) in current
                                     else "stale_or_unknown_decision")
                stamp = current[_sha(decision)]["ended"]
            elif any(_sha(binding) not in current for binding in bindings):
                raise ValueError("stale_or_unknown_decision")
            elif "bound_decisions" in note and ("ended" in note or not all(current[_sha(b)]["groupable"] for b in bindings) or (
                    requested_from is not None and index >= requested_from and all(current[_sha(b)].get("concluded") for b in bindings))):
                # asked now over concluded answers: under their 1A fact, history or not; a group saved as history stays
                if not all(current[_sha(binding)].get("concluded") for binding in bindings):
                    raise ValueError("current_or_unresolved_decision_stays_explicit")
                stamp = {rid: fact for binding in bindings for rid, fact in current[_sha(binding)]["ended"].items()}
            if stamp is not None and (requested_from is None or index < requested_from or "ended" in note) and note.get("ended") != stamp:
                raise ValueError("ended_choice_not_applied: its change is in work again or ended by another fact")
            if "bound_decisions" in note and all(any(binding["field"].removeprefix("decision:") in kinds
                                                     for binding in bindings) for kinds in _FAMILY_KINDS.values()):
                raise ValueError("a group holds one family's decisions: plan and change decisions share no account")
            if not all(isinstance(note.get(k), str) and note[k].strip() for k in ("remark", "reason")):
                raise ValueError("short_remark_and_reason_missing")
            accepted.append({**({"bound_decisions": bindings} if "bound_decisions" in note else {"bound_decision": bindings[0]}),
                             "remark": note["remark"], "reason": note["reason"], **({"ended": stamp} if stamp is not None else {})})
            asked[id(accepted[-1])] = index
        except (ValueError, TypeError, AttributeError) as exc:
            gap = {"selection": copy.deepcopy(note), "reason": str(exc)}
            if requested_from is not None and index >= requested_from:
                gap["request_index"] = index - requested_from
            gaps.append(gap)
    chosen = latest_accounts(accepted, current, asked, gaps, requested_from)  # ``origins``: each one's input index
    return chosen, gaps, {**options, "withdrawn": withdrawn, "origins": [asked[id(note)] for note in chosen]}


def prepare_review_view(ctx: Any, candidate: list, receipt: dict, transfers: Sequence[dict], review_notes: Sequence[dict] = ()) -> tuple[dict | None, dict | None, list, Any]:
    """Retain a candidate capsule, without publishing the task's selected pointer."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import load_task_result

    capsules = [row for row in candidate if row.get("role") == "assistant" and isinstance(row.get("content"), list)
        and len(row["content"]) == 1 and isinstance(row["content"][0], dict)
        and (row["content"][0].get("_context_capsule") or {}).get("authorship") == "actor"]
    capsule = next((row for row in capsules if _actor_capsule(row).get("unit_id") ==
                    "view:" + str(receipt.get("selection_fingerprint") or "")), None)
    if capsule is None:
        return None, None, [], None
    covered = list({_sha(ref): ref for row in capsules for ref in _actor_capsule(row).get("source_refs", [])
                    if isinstance(ref, dict) and ref.get("kind") == BODY_KIND}.values())
    if not covered and not transfers and not review_notes and not any(REVIEW_CONTEXT_INDEX_KEY in row for row in candidate):
        return None, capsule, [], None  # Ordinary authored notes do not open review state.
    root, task = getattr(ctx, "budget_drive_root", None) or ctx.drive_root, str(ctx.task_id)
    inherited, old_notes, group_sources, ties = [], [], {}, []  # ``ties``: each saved account's own capsule, in order
    saved = (load_task_result(root, task, strict=True) or {}).get(SELECTED_VIEW_FIELD)
    if saved:
        try:
            previous_view = load_review_history_view(saved, lambda ref: read_actor_source_bytes(root, task, ref))
            inherited = previous_view.get("transfers") or []
            ties = [note.get("account_capsule") for note in previous_view.get("review_notes") or []]
            old_notes = [{key: value for key, value in note.items() if key != "account_capsule"}
                         for note in previous_view.get("review_notes") or []]
            group_sources = {_sha(_group_note_payload(note)): copy.deepcopy(note.get("account_source") or {
                "source_ref": saved["source_ref"], "note_index": index})
                for index, note in enumerate(old_notes) if "bound_decisions" in note}
        except (OSError, ValueError, KeyError, TypeError):
            pass  # full bodies + visible selection gap remain the reader's fallback
    accepted, transfer_gaps, origins, asked = [], [], {}, []  # which input each accepted transfer and note is
    if transfers or inherited:
        history, operative = current_plan_history(ctx)
        accepted, transfer_gaps = available_attachment_transfers(
            history, operative, [*inherited, *transfers], requested_from=len(inherited), origins=origins)
        receipt["review_transfers"] = {"applied": accepted, "unapplied": transfer_gaps}
    if review_notes or transfers:
        chosen_notes, note_gaps, options = _available_review_notes(
            ctx, [*old_notes, *review_notes], requested_from=len(old_notes))
        asked = options["origins"]
    else:  # an ordinary fold names no decision: the earlier selections carry over as written, not revalidated
        chosen_notes, note_gaps, options = [], [], None  # (the projection still applies only what stays bound)
        for index, note in enumerate(old_notes):
            kept = {key: copy.deepcopy(note[key]) for key in ("bound_decision", "bound_decisions", "remark", "reason", "ended")
                    if isinstance(note, dict) and key in note}
            try:
                _note_bindings(kept)
            except (ValueError, TypeError, AttributeError) as exc:
                note_gaps.append({"selection": copy.deepcopy(note), "reason": str(exc)})
                continue
            chosen_notes.append(kept)
            asked.append(index)
        if chosen_notes:  # said, not counted as applied: this fold read no option list (Astra R13)
            receipt["review_notes"] = {"carried_without_revalidation": len(chosen_notes)}
    # Origin is stamped at validation, before inherited and unselected entries
    # become the historical receipt. Never infer a request failure from that list.
    receipt["request_exceptions"] = [
        {"field": field, "index": gap["request_index"], "reason": gap["reason"]}
        for field, gaps in (("review_notes", note_gaps), ("review_transfers", transfer_gaps))
        for gap in gaps if "request_index" in gap]
    receipt["inherited_selections_unapplied"] = sum(
        "request_index" not in gap for gap in [*note_gaps, *transfer_gaps])
    for note in chosen_notes:
        if "bound_decisions" in note and (source := group_sources.get(_sha(_group_note_payload(note)))):
            # Only verified inherited text supplies this anchor. Tool-supplied
            # fields were discarded by normalization; changed prose is new authorship.
            note["account_source"] = source
    withdrawn = options["withdrawn"] if options is not None else []
    if options is not None:
        chosen_keys = {_sha(finding_decision(binding)[0] or binding) for n in chosen_notes for binding in _note_bindings(n)}
        receipt["review_notes"] = {"applied": chosen_notes, **({"withdrawn": withdrawn} if withdrawn else {}), "preserved_fields": options["preserved_fields"], "unshortened": [*note_gaps, *[
            entry for entry in options["entries"] if not entry["bound_decision"] or _sha(entry["bound_decision"]) not in chosen_keys]]}
    if not covered and not accepted and not chosen_notes and not withdrawn:
        return None, capsule, [], saved
    unit = _actor_capsule(capsule).get("unit_id")  # what this fold's request had accepted was written with it
    chosen_notes = with_ties(chosen_notes, asked, ties, unit)
    kept_transfers = with_ties(accepted, [origins[_sha(row)] for row in accepted],
                               [row.get("account_capsule") for row in inherited], unit)
    pointer = retain_review_history_view(root, task, capsule=capsule, capsules=capsules, covered=covered,
                                         applied_receipt=receipt, transfers=kept_transfers, review_notes=chosen_notes,
                                         withdrawn=withdrawn)
    return pointer, capsule, accepted, saved


def _canonical_index(row: Mapping[str, Any]) -> tuple | None:
    """A resident row's identity and content as its producer wrote them (``_resident_view``). A gap the row names for
    a group of the other family's decisions (``_foreign_group``, the producer's own rule: an account a reader from
    before stated in every family) is no difference; every other gap is."""
    try:
        current, family = dict(_resident_view(row)), row[REVIEW_CONTEXT_INDEX_KEY]["family"]
        if isinstance(current.get("unapplied_review_groups"), list):
            gaps = [gap for gap in current.pop("unapplied_review_groups")
                    if not (isinstance(gap, Mapping) and _foreign_group(gap.get("selection"), family))]
            current.update({"unapplied_review_groups": gaps} if gaps else {})
        return _review_index_identity(dict(row)), _sha(current)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def _same_index(row: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """The same resident content (``_canonical_index``): identical, or the same decisions in another display, such as
    a running work's full copy from before an Update, so a display change alone never re-sends a row; a change part
    is the same part while its 6A content identity stands, whatever custody churned (Astra RA2)."""
    meta, now = row.get(REVIEW_CONTEXT_INDEX_KEY), current.get(REVIEW_CONTEXT_INDEX_KEY)
    if meta == now:
        return True
    if isinstance(meta, Mapping) and meta.get("contribution") and isinstance(now, Mapping):
        return _review_index_identity(dict(row)) == _review_index_identity(dict(current)) and meta.get("sha256") == now.get("sha256")
    canonical = _canonical_index(row)
    return canonical is not None and canonical == _canonical_index(current)


def refresh_compacted_review_context(ctx: Any, candidate: list, *, selection: Any = _DEFAULT_SELECTION,
                                     floor: int | None = None) -> list:
    """At an explicit checkpointed rewrite, retire superseded index snapshots.

    An unchanged current index stays at its exact position. A changed selection
    replaces that index in place before final measurement, openly changing the
    prefix there (the caller passes no floor when the fold carries the mind's own review
    selection). Unknown typed rows are not reinterpreted or removed. No copy before ``floor``
    (an ordinary fold's note) is removed or replaced, and the last copy of each identity ends
    current: a stale last copy before the floor gets the current index appended after it. A copy
    of the same decisions in another display (``_same_index``) is never re-sent: it takes the
    current display in place where its position may be rewritten and stays as it is before the
    floor. A whole-checkout change row from before parts leaves (at or after the floor) once the
    parts represent it (``_covered``); until then it stays byte-identical. Letters said once:
    ``letters_in_place``.
    """
    families = dict(getattr(ctx, "_pending_review_context", {}) or {})
    for row in candidate:
        identity = _review_index_identity(row)
        if identity is not None:
            families["plan" if identity[0] == "plan" else "commit"] = ""
    families.update({"record:" + rid: rid for rid in _resident_records(candidate)})  # shown stays in the dispute
    if not families:
        return candidate
    base, rendered = [row for row in candidate if _review_index_identity(row) is None], {}
    updates = review_context_updates(ctx, families=families, messages=base, selection=selection, rendered=rendered,
                                     listed_from=candidate)
    candidate = letters_in_place(candidate, rendered, floor)
    placed = {_sha(row[REVIEW_HISTORY_MESSAGE_KEY].get("binding")): row["content"] for row in candidate if intact_letter(row)}
    updates = [row for row in updates if REVIEW_HISTORY_MESSAGE_KEY not in row  # unless its letter's newest whole row says it
               or placed.get(_sha(row[REVIEW_HISTORY_MESSAGE_KEY].get("binding"))) != row["content"]]
    desired = {_review_index_identity(row): row for row in updates if _review_index_identity(row) is not None}
    positions = {identity: [i for i, row in enumerate(candidate) if _review_index_identity(row) == identity]
                 for identity in desired}
    standing = standing_checkout_rows(candidate)
    ended = set((desired.get(("commit", "accounts"), {}).get(REVIEW_CONTEXT_INDEX_KEY) or {}).get("concluded") or ())

    def fold(keep: Sequence[int]) -> list:  # ``keep``: whole-checkout rows that stay; a part they show stays unsent
        wanted, held = dict(desired), [facts for i in keep if (facts := _row_facts(candidate[i])) is not None]
        for identity in [identity for identity, indices in positions.items() if not indices and held]:
            if (identity != ("commit", "accounts") or len(held) == len(standing)) and shown_by(
                    _row_facts(wanted[identity]) or {}, held, accounts=identity == ("commit", "accounts")):
                del wanted[identity]
        replacements, removed = {}, set()
        for identity, indices in positions.items():
            if not indices:
                continue
            current = wanted.pop(identity)
            # The same decisions in an earlier display (a running work's full copy from before an Update) are current,
            # and a cut's list while its record's change still ended (a withdrawal shows the part whole again).
            same = [i for i in indices if _same_index(candidate[i], current) and (identity[1][len("record:"):] in ended
                    or not _listed_envelope(candidate[i].get(REVIEW_CONTEXT_INDEX_KEY)))]
            at = (same[-1] if same else indices[-1]) if floor is None else indices[-1]  # with a floor: the last copy
            removed.update(i for i in indices if i != at and (floor is None or i >= floor))
            if floor is None or at >= floor:  # a rewritable position: the current display, whether or not it is the same,
                if candidate[at].get(REVIEW_CONTEXT_INDEX_KEY) != current[REVIEW_CONTEXT_INDEX_KEY] and not (  # but a
                        at in same and _listed_envelope(candidate[at].get(REVIEW_CONTEXT_INDEX_KEY))):  # cut's list stays
                    replacements[at] = current
            elif at not in same:
                wanted[identity] = current  # appended at the tail; the same decisions before the floor stay as they are
        result = [replacements.get(i, row) for i, row in enumerate(candidate) if i not in removed] + [
            *wanted.values(), *(row for row in updates if _review_index_identity(row) is None)]
        covered = {i for i in obsolete_review_index_positions(result)
                   if (floor is None or i >= floor) and _whole_checkout(_review_index_identity(result[i]))}
        return [row for i, row in enumerate(result) if i not in covered]

    # The rows before the floor stay; the rest hand over per checkout (as ``materialize_change_parts``): a row that
    # stays unrepresented keeps the parts it shows unsent, never doubling the display beside it.
    result = fold([i for i in standing if floor is not None and i < floor])
    shown = {id(row) for row in result}  # a row that stayed keeps the parts it shows unsent; the others still go
    stayed = [i for i in standing if (floor is not None and i < floor) or id(candidate[i]) in shown]
    return fold(stayed) if any(id(candidate[i]) in shown for i in standing if floor is None or i >= floor) else result


def retain_transfer_only_checkpoint(ctx: Any, messages: list, receipt: dict) -> dict:
    """An explicit transfer can update residency while keeping the same note.

    The ordinary materializer called this a no-op. Checkpoint the exact observed
    view before changing the protected index; preserve the actual actor capsule.
    """
    from ouroboros.artifacts import store_actor_source_bytes
    capsule = next((row for row in messages if row.get("role") == "assistant" and isinstance(row.get("content"), list)
        and len(row["content"]) == 1 and isinstance(row["content"][0], dict)
        and (row["content"][0].get("_context_capsule") or {}).get("authorship") == "actor"
        and (row["content"][0].get("_context_capsule") or {}).get("unit_id") ==
            "view:" + str(receipt.get("selection_fingerprint") or "")), None)
    if capsule is None:
        raise ValueError("Attachment transfer has no applied actor account")
    meta = _actor_capsule(capsule)
    root = getattr(ctx, "budget_drive_root", None) or ctx.drive_root
    ref = store_actor_source_bytes(root, str(ctx.task_id), category="context_checkpoints",
        source_id="review-transfer", data=_bytes({"messages": messages, "kind": "review_transfer_checkpoint"}), extension="json")
    return {**receipt, "status": "applied", "checkpoint_ref": ref,
            "selection_fingerprint": str(meta.get("unit_id") or "").removeprefix("view:")}
