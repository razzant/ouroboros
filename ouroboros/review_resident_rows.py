"""The resident ``[Current review decisions]`` rows in a transcript: their display, identity and standing.

``review_history_view`` writes these rows from a projected review history (``review_index_view``, ``_index_message``);
this leaf owns what a written row is. Repeated deliveries leave its display without changing what it says
(``_display_view``): a review record's repeated subject once (``record_subjects``), and a review part's remark that
is a field of its own reason named by ``remark_field``, the rows so named listed in the marker ``display``. A row so
written names its root ``checkout`` in the display envelope (``display: 1``), not ``repo_root``, so a reader from
before the display, which rebuilds bindings from the visible decisions, recognizes none; a row with nothing to leave
out is written as that reader wrote it. The envelope alone decides how a row is read (``_resident_view``). Both
shapes are one identity (family, root) (``_review_index_identity``), and every copy but the newest of an identity is
superseded host state (``obsolete_review_index_positions``) that the host retires at its rewrite boundaries.

The change family is the task's one dispute (owner 6A, 09.10) kept as parts (``change_parts``): one row per review
record and one task accounts row, each in an envelope (``contribution``, no ``repo_root``, no ``checkout``) that no
reader from before parts recognizes, so a rolled-back reader never retires records as copies of one row. A
whole-checkout change row written before parts is superseded once the parts standing after it represent what it holds,
or, wherever it stands (an older binary's row after a rollback), once the standing parts show all of it the same way.
Under physical pressure a record part whose change the task accounts name concluded may be shown as its decision list
(``decision_list_row``, ``display: 2``): the record's standing copy here, an unknown row to every reader before it.
The rows compare decisions by their exact source bindings (``_binding``, ``_note_bindings``) and tell one family's
author group from the other's (``_foreign_group``), so those primitives live here too. Transcript identity only:
nothing here reads producer state, so the renewal, the physical cut, the departure and the facts row read rows
without the projection.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Mapping, Sequence

REVIEW_CONTEXT_INDEX_KEY = "_review_context_index"
BODY_KIND = "review_history_body"
_HEX = frozenset("0123456789abcdef")
# A review part's remark is the first of these fields of its answer (``review_history.review_dispute_history``).
_REMARK_FIELDS = ("items", "findings", "summary")
# The view keys of the display; a producer view that already has one is shown whole.
_DISPLAY_KEYS = ("display", "record_subjects")


def _bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_bytes(value)).hexdigest()


def _hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def _immutable_ref(value: Any) -> dict | None:
    """Identity only: display readers/absolute aliases do not change the source."""
    if not isinstance(value, Mapping) or not _hash(value.get("sha256")):
        return None
    if not isinstance(value.get("path"), str) or not value["path"]:
        return None
    size = value.get("size", value.get("bytes"))
    if type(size) is not int or size < 0:
        return None
    return {"kind": value.get("kind", "legacy_wave"), "root": value.get("root", ""),
            "path": value["path"], "size": size, "sha256": value["sha256"]}


def body_binding(source: Mapping[str, Any], field: str, value: Any) -> dict | None:
    """Bind a logical field to its immutable wave/supplement AND its exact value.

    ``source`` is C's {source_ref, field, read, file} address or a bare source ref.
    The returned object can ride the existing unit/capsule ``source_refs`` list.
    Unbound legacy inline material remains full; a cycle id is never a source.
    """
    ref = _immutable_ref(source.get("source_ref", source)) if isinstance(source, Mapping) else None
    if ref is None or not isinstance(field, str) or not field:
        return None
    return {"kind": BODY_KIND, "source_ref": ref, "field": field, "content_sha256": _sha(value)}


def repeated_bodies(waves: Sequence[Any], bodies: Sequence[dict], sent: set, known: set,
                    fresh: set = frozenset()) -> list[dict]:
    """The bodies a record shown now (``sent``), or a decision new in its part (``fresh``: record and source digest, a
    late reviewer's letter), owes in its own name: a seat's answer or the author's rebuttal whose bytes an earlier
    carrier holds (``same_content_as``) while that carrier's body is neither resident nor sent (``known``: a cut took
    it). The new reviewer or author gets its own attributed copy, never the cut one's (Astra RA4D G6, RA5F F8)."""
    first = {}
    for body in bodies:
        first.setdefault((body["binding"].get("source_ref") or {}).get("sha256"), body)
    owed = []
    for at, wave in enumerate(waves):
        if not isinstance(wave, Mapping) or (wave.get("review_record_id") not in sent and not any(
                record == wave.get("review_record_id") for record, _sha_ in fresh)):
            continue
        for path, carrier in [*((["reviewers", j, "response"], seat.get("response")) for j, seat in enumerate(
                wave.get("reviewers") or []) if isinstance(seat, Mapping)), (["author_rebuttal"], wave.get("author_rebuttal"))]:
            if not isinstance(carrier, Mapping) or "same_content_as" not in carrier:
                continue
            ref = (carrier.get("source") or {}).get("ref") or {}
            if wave.get("review_record_id") not in sent and (wave.get("review_record_id"), ref.get("sha256")) not in fresh:
                continue  # only the late letter itself, not the record's other carriers
            shared = first.get(ref.get("sha256"))
            bound = shared and _sha(shared["binding"]) not in known and body_binding({"source_ref": ref}, "text",
                                                                                         shared["value"])
            if bound and _sha(bound) not in known:
                owed.append({"path": ["rounds", at, *path, "text"], "binding": bound, "value": shared["value"]})
                known.add(_sha(bound))
    return owed


def _binding(value: Any) -> dict:
    if not isinstance(value, Mapping) or value.get("kind") != BODY_KIND:
        raise ValueError("Invalid review body binding")
    ref = _immutable_ref(value.get("source_ref"))
    if ref is None or not isinstance(value.get("field"), str) or not value["field"] or not _hash(value.get("content_sha256")):
        raise ValueError("Incomplete review body source identity")
    return {"kind": BODY_KIND, "source_ref": ref, "field": value["field"],
            "content_sha256": value["content_sha256"]}


def _note_bindings(note: dict) -> list[dict]:
    if not isinstance(note, dict) or ("bound_decision" in note) == ("bound_decisions" in note):
        raise ValueError("Name one bound_decision or a group of bound_decisions")
    values = note.get("bound_decisions") if "bound_decisions" in note else [note["bound_decision"]]
    if not isinstance(values, list) or not values:
        raise ValueError("Decision group needs exact source bindings")
    bindings = [_binding(value) for value in values]
    return list({_sha(binding): binding for binding in bindings}.values())


# The decision kinds each family's producers name: the plan's, and a change review's (``review_dispute_history``).
_FAMILY_KINDS = {"plan": frozenset({"plan_objection", "plan_finding", "plan_author", "plan_closure"}),
                 "commit": frozenset({"review_part", "author_decision"})}
_DECISION_KINDS = _FAMILY_KINDS["plan"] | _FAMILY_KINDS["commit"]


def _foreign_group(note: Any, family: str) -> bool:
    """A group that is wholly the other family's account: every member's decision kind (its binding's
    ``decision:<kind>`` field) is that family's, as plan objections beside a change review or change decisions beside
    the plan. Any other group is this family's, so a stale or unresolved one (a member reopened on a newer source, a
    record unreadable now) stays a gap; an unreadable group is never proven foreign."""
    try:
        other = _FAMILY_KINDS["commit" if family == "plan" else "plan"] if family in _FAMILY_KINDS else None
        return bool(other) and all(binding["field"] in {"decision:" + kind for kind in other}
                                   for binding in _note_bindings(note))
    except (ValueError, TypeError, AttributeError):
        return False


def _same_json(left: Any, right: Any) -> bool:
    """Canonical JSON equality, as source bindings compare (``true`` is not ``1``); no canonical form equals nothing."""
    try:
        return _bytes(left) == _bytes(right)
    except (TypeError, ValueError):
        return False


def _display_view(view: Mapping[str, Any]) -> dict:
    """A view without repeated deliveries (BIBLE P1): the subject of a review record (a non-empty string id whose
    two or more rows all carry one canonical subject) once in ``record_subjects``, and a review part's remark that is
    canonically a field of its own ``reason`` named by ``remark_field``, the rows so named listed in the marker
    ``display``. ``_expanded_view`` is its exact inverse for a row the writer put in the display envelope
    (``_resident_view``), so nothing a decision says, its source binding or a saved note changes. A row with its own
    ``remark_field``, another kind or any other shape stays whole; a view that already has a display key, or has
    nothing to leave out, is returned whole."""
    rows = view.get("decision_rows")
    if any(key in view for key in _DISPLAY_KEYS) or not isinstance(rows, list):
        return dict(view)
    members: dict = {}
    for row in rows:
        rid = row.get("review_record_id") if isinstance(row, Mapping) else None
        if isinstance(rid, str) and rid:
            members.setdefault(rid, []).append(row)
    subjects = {rid: group[0]["subject"] for rid, group in members.items() if len(group) > 1  # a repeat, or inline
                and all("subject" in row and _same_json(row["subject"], group[0]["subject"]) for row in group)}
    compact, aliased = [], []
    for index, row in enumerate(rows):
        if isinstance(row, Mapping):
            rid, reason = row.get("review_record_id"), row.get("reason")
            row = {key: value for key, value in row.items()
                   if not (key == "subject" and isinstance(rid, str) and rid in subjects)}
            if (row.get("decision_kind") == "review_part" and "remark" in row and "remark_field" not in row
                    and isinstance(reason, Mapping)):
                field = next((name for name in _REMARK_FIELDS if name in reason
                              and _same_json(reason[name], row["remark"])), None)
                if field is not None:
                    del row["remark"]
                    row["remark_field"] = field
                    aliased.append(index)
        compact.append(row)
    if not subjects and not aliased:
        return dict(view)
    return {**view, "decision_rows": compact, **({"record_subjects": subjects} if subjects else {}),
            "display": {"version": 1, "remark_rows": aliased}}


def _expanded_view(current: Mapping[str, Any]) -> Mapping[str, Any]:
    """The view exactly as its producer wrote it: a display under the marker ``display`` (``_display_view``) is
    restored, and only when displaying the restored view gives back the same canonical bytes; else it is verbatim."""
    if not isinstance(current.get("display"), Mapping) or current["display"].get("version") != 1:
        return current
    view = {key: value for key, value in current.items() if key not in _DISPLAY_KEYS}
    try:  # any shape the display did not write fails here or in the check below and is read verbatim
        subjects = current.get("record_subjects") or {}
        view["decision_rows"] = rows = [dict(row) if isinstance(row, Mapping) else row
                                        for row in current["decision_rows"]]
        for row in rows:
            rid = row.get("review_record_id") if isinstance(row, dict) else None
            if isinstance(rid, str) and rid in subjects and "subject" not in row:
                row["subject"] = copy.deepcopy(subjects[rid])
        for index in current["display"]["remark_rows"]:
            rows[index]["remark"] = copy.deepcopy(rows[index]["reason"][rows[index].pop("remark_field")])
    except (KeyError, IndexError, TypeError, AttributeError):
        return current
    return view if _same_json(_display_view(view), current) else current


def _compact_envelope(meta: Any) -> bool:
    """The writer put this row in the display envelope: its meta ``display`` is exactly the integer 1."""
    return isinstance(meta, Mapping) and type(meta.get("display")) is int and meta["display"] == 1


def _listed_envelope(meta: Any) -> bool:
    """A physical cut wrote this row as a concluded record's decision list (``decision_list_row``): ``display`` is
    exactly the integer 2."""
    return isinstance(meta, Mapping) and type(meta.get("display")) is int and meta["display"] == 2


def _resident_view(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """A resident row's view as its producer wrote it. The envelope decides: a row in the display envelope is
    expanded (``_expanded_view``); any other row is read verbatim, whatever its content looks like."""
    current = json.loads(row["content"].partition("\n")[2])["current"]
    return _expanded_view(current) if _compact_envelope(row.get(REVIEW_CONTEXT_INDEX_KEY)) else current


def change_parts(mandatory: Mapping[str, Any]) -> list[tuple[str, dict]]:
    """The task's change dispute as resident parts, in the producer's order: ``(record id, part)`` for each review
    record (its round, its own decisions and ``grouped_in``, the author groups holding some of them), then
    ``("", accounts)``: every other field (task-wide status and gaps, author groups with their members, rounds and
    decisions no record owns, unknown fields). Nothing is dropped: the parts together hold the mandatory part."""
    rounds: dict = {}
    for wave in mandatory.get("rounds") or []:
        rid = wave.get("review_record_id") if isinstance(wave, Mapping) else None
        rounds.setdefault(rid if isinstance(rid, str) and rid else "", []).append(wave)
    rows: dict = {}
    for row in mandatory.get("decision_rows") or []:
        rid = row.get("review_record_id") if isinstance(row, Mapping) else None
        own = isinstance(rid, str) and rid and rid in rounds and row.get("decision_kind") != "actor_history_group"
        rows.setdefault(rid if own else "", []).append(row)
    accounts = {key: value for key, value in mandatory.items() if key not in ("rounds", "decision_rows")}
    accounts.update(rounds=rounds.pop("", []), decision_rows=rows.pop("", []))
    grouped: dict = {}  # record -> the author groups holding some of its decisions (the groups' validated members)
    for row in accounts["decision_rows"]:
        if isinstance(row, Mapping) and row.get("decision_kind") == "actor_history_group":
            for member in row.get("members") or []:
                if isinstance(member, Mapping):
                    grouped.setdefault(member.get("review_record_id"), set()).add(row.get("group_ref"))
    return [*((rid, {"rounds": waves, "decision_rows": rows.get(rid, []),
                     **({"grouped_in": sorted(grouped[rid])} if grouped.get(rid) else {})})
              for rid, waves in rounds.items()), ("", accounts)]


def _without(value: Any, *keys: str) -> Any:
    return {key: item for key, item in value.items() if key not in keys} if isinstance(value, Mapping) else value


def content_identity(view: Mapping[str, Any]) -> str:
    """A part's 6A identity: the hash of every fact it shows except custody, which churns while the facts stand (the
    address table, each decision's and attachment's address key, the record revision). So a new or repaired gap, an
    obligation opened or resolved, a pending record settling (``review_record``: its state and aggregate verdict,
    with or without decisions), a standing that moved or an author group's change appends the part, and a receipt,
    address or revision churning alone appends nothing. Read before the writer's display (``_index_message``), so a
    ``display`` or ``record_subjects`` here is the producer's own field and counts like any other (Astra RA2)."""
    facts = {key: value for key, value in view.items() if key != "addresses"}
    facts["decision_rows"] = [_without(row, "source", "revision") for row in view.get("decision_rows") or []]
    if isinstance(view.get("attachments"), list):
        facts["attachments"] = [_without(item, "source") for item in view["attachments"]]
    if "review_record" in view:
        facts["review_record"] = _without(view["review_record"], "revision")
    return _sha(facts)


def _review_index_identity(row: dict) -> tuple[str, str] | None:
    """``(family, root)`` of a valid resident row, in either shape: the ``repo_root`` a row without the display
    names, or the ``checkout`` of a row in the display envelope (``_compact_envelope``), so the two shapes supersede
    each other; ``("commit", "record:<id>")`` and ``("commit", "accounts")`` for the change dispute's parts
    (``contribution``), a record's decision list (``_listed_envelope``) being that record's standing copy too; any
    other tag is an unknown row, never retired (as every reader before the list holds the list)."""
    meta, text = row.get(REVIEW_CONTEXT_INDEX_KEY), row.get("content")
    if (not isinstance(meta, dict) or meta.get("family") not in {"plan", "commit"} or not _hash(meta.get("sha256"))
            or not isinstance(text, str)
            or meta.get("visible_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest()):
        return None
    listed = _listed_envelope(meta) and meta.get("contribution") == "record"
    if "display" in meta and not (_compact_envelope(meta) or listed):  # a tag no writer emits: unknown, never retired
        return None
    part = meta.get("contribution")
    if part is not None:
        record = meta.get("record")
        if meta["family"] == "commit" and part == "record" and isinstance(record, str) and record:
            return "commit", "record:" + record
        return ("commit", "accounts") if meta["family"] == "commit" and part == "accounts" else None
    root = meta.get("checkout") if _compact_envelope(meta) else meta.get("repo_root")
    return (meta["family"], root) if isinstance(root, str) else None


def _whole_checkout(identity: tuple[str, str]) -> bool:
    """A change row written before parts: one checkout's whole dispute."""
    return identity[0] == "commit" and identity[1] != "accounts" and not identity[1].startswith("record:")


def _comparable(item: Any, checkout: Any = None) -> Any:
    """An item as rows compare it: a whole-checkout row's item names inside (its ``subject`` or ``source``) the
    checkout its row's identity states, as the task's dispute names it on each item, so an equal item of another
    checkout is another fact (Astra RA3: two attempt-1 gates of two checkouts)."""
    if not isinstance(item, Mapping) or not checkout:
        return item
    return {key: {**value, "checkout": value.get("checkout", checkout)} if key in ("subject", "source")
            and isinstance(value, Mapping) else value for key, value in item.items()}


# The accounts' own state: the latest reading states it whole, as a newer accounts copy supersedes an older one, so a
# whole-checkout row's earlier value of it is no item the parts must hold (a gap repaired, an obligation resolved, an
# author group applied since), and an ordinary turn sends the accounts whenever their value differs from what the
# standing rows say (``shown_by``).
_ACCOUNT_STATE = frozenset({"gaps", "open_obligations", "unapplied_review_groups", "unapplied_attachment_transfers",
                            "concluded"})


def row_facts(view: Mapping[str, Any], checkout: Any = None) -> dict:
    """What a change-family row shows (a producer's view, ``_resident_view``), by kind of fact: its bound decisions
    (``decision_ref`` -> its words and standing), the decisions with no binding, the review records it names (its
    ``review_record`` or a ledger reader in its address table, with the reader's account of the record but its
    revision: ``lines``), the author groups (``group_ref`` -> the account, and its members) and the groups its record
    is in, the fields it holds (``keys``) with every field's items, and whether a source is unavailable. A seat's
    answer to one part of one record has a place (``places``: ``decision_ref`` -> record, seat, part) and the record
    revision that answered it (``revisions``), which only a later revision's answer in that place takes over. A gap a
    row states for an author group of the plan's decisions (``_foreign_group``) is the plan's fact."""
    facts: dict = {"decisions": {}, "places": {}, "revisions": {}, "unbound": set(), "records": set(), "lines": {},
                   "record_revisions": {},
                   "groups": {}, "group_members": {}, "members": set(), "grouped": set(view.get("grouped_in") or []),
                   "keys": set(), "other": {}, "unavailable": view.get("status") == "source_unavailable"}
    for row in view.get("decision_rows") or []:
        if isinstance(row, Mapping) and row.get("decision_kind") == "actor_history_group":
            ref = str(row.get("group_ref"))
            facts["groups"][ref] = _sha(_without(row, "source", "members"))
            facts["group_members"][ref] = {str(m.get("decision_ref")) for m in row.get("members") or []
                                           if isinstance(m, Mapping)}
            facts["members"] |= facts["group_members"][ref]
        elif isinstance(row, Mapping) and isinstance(row.get("decision_ref"), str):
            facts["decisions"][row["decision_ref"]] = _sha(_without(row, "source", "revision"))
            if row.get("decision_kind") == "review_part":
                facts["places"][row["decision_ref"]] = (row.get("review_record_id"), row.get("seat_id"), row.get("part"))
                facts["revisions"][row["decision_ref"]] = row.get("revision")
        else:
            facts["unbound"].add(_sha(_comparable(_without(row, "source", "revision"), checkout)))
    for entry in (view.get("addresses") or {}).values():
        read = entry.get("read") if isinstance(entry, Mapping) else None
        arguments = read.get("arguments") if isinstance(read, Mapping) else None
        if isinstance(arguments, Mapping) and read.get("tool") == "query_data" and arguments.get("kind") == "review_ledger":
            for rid in arguments.get("ids") or []:
                facts["records"].add(str(rid))
                facts["lines"][str(rid)] = _record_line(entry.get("what"), str(rid))
                number = str(entry.get("what") or "").partition(", revision ")[2].partition(",")[0]
                facts["record_revisions"][str(rid)] = int(number) if number.isdigit() else None
    if isinstance(view.get("review_record"), Mapping):
        facts["records"].add(str(view["review_record"].get("review_record_id")))
        facts["record_revisions"][str(view["review_record"].get("review_record_id"))] = view["review_record"].get("revision")
    for key, value in view.items():
        if key in ("decision_rows", "addresses", "review_record", "grouped_in", "status"):
            continue  # a display key left after ``_resident_view`` is the producer's own field: a fact like others
        facts["keys"].add(key)
        items = value if isinstance(value, list) else [value]
        if key == "unapplied_review_groups":
            items = [gap for gap in items if not (isinstance(gap, Mapping) and _foreign_group(gap.get("selection"), "commit"))]
        facts["other"][key] = {_sha(_comparable(_without(item, "source") if key == "attachments" else item, checkout))
                               for item in items}
    return facts


def _record_line(what: Any, rid: str) -> Any:
    """The account a ledger reader gives of its record (``review_history_view.review_index_view``: surface, revision,
    state, aggregate verdict, seats) without the revision, which custody churns while the record stands."""
    head = f"review record {rid} ("
    if not isinstance(what, str) or not what.startswith(head) or ", revision " not in what:
        return what
    surface, _, rest = what[len(head):].partition(", revision ")
    return head + surface + ", " + rest.partition(", ")[2]


_FACTS: dict = {}  # (visible sha256, bound checkout) -> ``row_facts``: a bound row's text never changes, read once
_FACTS_HELD = 512


def _row_facts(row: Mapping[str, Any]) -> dict | None:
    """``row_facts`` of a valid resident row, memoized by its visible hash and the checkout its envelope binds (two
    old rows of equal text on two checkouts are two sets of facts, Astra RA4D); None when its view cannot be read."""
    try:
        identity = _review_index_identity(dict(row))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    checkout = identity[1] if identity and _whole_checkout(identity) else None
    key = (row[REVIEW_CONTEXT_INDEX_KEY]["visible_sha256"], checkout)
    if key not in _FACTS:
        try:
            facts = row_facts(_resident_view(row), checkout)
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
        while len(_FACTS) >= _FACTS_HELD:
            _FACTS.pop(next(iter(_FACTS)))
        _FACTS[key] = facts
    return _FACTS[key]


def _union(rows: Sequence[dict]) -> dict:
    union: dict = {"decisions": {}, "places": {}, "unbound": set(), "records": set(), "lines": {}, "groups": {},
                   "record_revisions": {},
                   "members": set(), "grouped": set(), "keys": set(), "other": {},
                   "unavailable": any(row["unavailable"] for row in rows)}
    for row in rows:
        for key in ("decisions", "groups", "lines"):
            union[key].update(row[key])
        for rid, revision in row["record_revisions"].items():  # each record's latest shown revision
            held = union["record_revisions"].get(rid, -1)
            union["record_revisions"][rid] = max(revision, held) if type(revision) is int and type(held) is int else None
        for ref, place in row["places"].items():  # each place's latest answered revision
            revision, held = row["revisions"].get(ref), union["places"].get(place, -1)
            union["places"][place] = max(revision, held) if type(revision) is int and type(held) is int else None
        for key in ("unbound", "records", "members", "grouped", "keys"):
            union[key] |= row[key]
        for key, items in row["other"].items():
            union["other"].setdefault(key, set()).update(items)
    return union


def represented(old: dict, later: Sequence[dict]) -> bool:
    """Whether the parts standing after a whole-checkout row (``later``, their ``row_facts``) represent every fact the
    row holds: each bound decision (held by a part, a member of a group a part holds, or a seat's answer whose same or
    later revision a part holds in its place), each decision with no binding, each review record (a part of its
    own), each author group (held, or every member of it held: the author's newer selection replaced or dissolved
    it), each field it holds and every item of the fields that are not the accounts' own state (``_ACCOUNT_STATE``:
    the latest accounts state it): legacy rounds, attachments, subjects, unknown fields. A fact nothing after it shows
    is not represented, so the row and its exact reader stay."""
    union = _union(later)
    held = set(union["decisions"]) | union["members"]

    def placed(ref: str) -> bool:
        revision, latest = old["revisions"].get(ref), union["places"].get(old["places"].get(ref))
        return type(revision) is int and type(latest) is int and latest >= revision

    return (all(ref in held or placed(ref) for ref in old["decisions"])
            and old["unbound"] <= union["unbound"] and old["records"] <= union["records"]
            and all(type(r) is not int or type(union["record_revisions"].get(rid)) is int  # the same record at its
                    and union["record_revisions"][rid] >= r for rid, r in old["record_revisions"].items())  # revision
            and all(ref in union["groups"] or bool(members) and members <= held
                    for ref, members in old["group_members"].items())
            and old["keys"] - _ACCOUNT_STATE <= union["keys"]
            and all(items <= union["other"].get(key, set()) for key, items in old["other"].items()
                    if key not in _ACCOUNT_STATE))


def shown_by(part: dict, older: Sequence[dict], *, accounts: bool = False) -> bool:
    """Whether standing whole-checkout rows (``older``, their ``row_facts``) already show every fact a part shows the
    same way, so an ordinary turn need not send it while they stand: each decision with its words and standing, each
    author group with its account and each group the record is in, each decision with no binding, the record with
    its reader's account of it (surface, state, aggregate verdict, seats; ``lines``), every other field's items, and
    for the task ``accounts`` their own state exactly (``_ACCOUNT_STATE`` and whether a source is unavailable): a
    repaired gap or a resolved obligation is news the old rows contradict. A record's part with neither a decision
    nor a group shows its state alone, which no older row states typed: it is not shown."""
    union = _union(older)
    if not older or (part["records"] and not (part["decisions"] or part["grouped"])):
        return False
    if accounts and (part["unavailable"] != union["unavailable"] or any(
            part["other"].get(key, set()) != union["other"].get(key, set()) for key in _ACCOUNT_STATE)):
        return False
    return (part["records"] <= union["records"] and part["unbound"] <= union["unbound"]
            and all(union["lines"].get(rid) == line for rid, line in part["lines"].items())
            and all(union["decisions"].get(ref) == sha for ref, sha in part["decisions"].items())
            and all(union["groups"].get(ref) == sha for ref, sha in part["groups"].items())
            and part["grouped"] <= set(union["groups"])
            and all(items <= union["other"].get(key, set()) for key, items in part["other"].items())
            and (union["unavailable"] or not part["unavailable"]))


def part_standing(view: Mapping[str, Any]) -> dict:
    """A part's typed counts for its meta (the facts row reads these, never the text): its decisions by standing, and
    the author groups it holds."""
    counts = {"current": 0, "historical": 0, "open": 0, "groups": 0}
    for row in view.get("decision_rows") or []:
        if isinstance(row, Mapping):
            key = "groups" if row.get("decision_kind") == "actor_history_group" else row.get("history_role")
            if key in counts:
                counts[key] += 1
    return counts


def part_envelope(view: Mapping[str, Any]) -> dict:
    """A part's typed meta beside its identity: ``standing`` (``part_standing``) and, on the task accounts, the ids of
    the records whose change the producer says ended (``concluded``: ``review_doctrine.concluded_records``), which the
    physical cut reads without decoding a row (``concluded_parts``)."""
    concluded = view.get("concluded")
    return {"standing": part_standing(view),
            **({"concluded": sorted(concluded)} if isinstance(concluded, Mapping) and concluded else {})}


def concluded_parts(messages: Sequence[dict]) -> dict:
    """``{position: (record id, how it ended)}`` of each standing record part (the newest copy of its identity) whose
    change the newest task accounts row names concluded in its meta, not yet a decision list: what a physical cut may
    show as its decision list (``decision_list_row``). ``how`` is that accounts row's own fact for the record, read from
    the bound row (``{}`` where it cannot be read). The meta decides; no row is read for meaning."""
    latest = {identity: index for index, row in enumerate(messages)
              if (identity := _review_index_identity(row)) is not None and identity[0] == "commit"}
    at = latest.get(("commit", "accounts"))
    named = messages[at][REVIEW_CONTEXT_INDEX_KEY].get("concluded") if at is not None else None
    if not isinstance(named, list):
        return {}
    try:
        how = _resident_view(messages[at]).get("concluded")
    except (ValueError, KeyError, TypeError, AttributeError):
        how = None
    how = how if isinstance(how, Mapping) else {}
    return {latest[part]: (rid, how[rid] if isinstance(how.get(rid), Mapping) else {}) for rid in named
            if isinstance(rid, str) and (part := ("commit", "record:" + rid)) in latest
            and not _listed_envelope(messages[latest[part]][REVIEW_CONTEXT_INDEX_KEY])}


# A review part's decision a physical cut lists has only these fields; any other keeps it whole (``_listed_decision``).
_LISTED_DECISION_KEYS = frozenset({"review_record_id", "revision", "subject", "decision_kind", "seat_id", "part",
                                   "history_role", "source", "remark", "status", "reason", "decision_ref"})
_FINDING_FACTS = ("item", "verdict", "severity", "obligation_id")  # a finding's typed identity, never its words
LIST_HEADING = "[Review decision list]"
LIST_RULE = ("A physical cut of this window shows this concluded record's decisions as their list (`concluded` says what "
             "record in the data ended its change): each settled seat answer by its seat, part, standing, status and, "
             "per finding, its checklist item, verdict and severity; my notes, author decisions and every open decision "
             "stay whole. The reviewer's words for an answer are at the address its `text` names, the whole record at "
             "its ledger reader in `addresses`, and the whole earlier row at `whole_row` in the cut's checkpoint. "
             "Not a new verdict, and no reason line the reviewers did not write.")


def _listed_decision(decision: Any, record: Mapping[str, Any], addresses: Mapping[str, Any]) -> dict | None:
    """A settled seat answer's list entry, or None where the decision stays whole: an open one, the mind's note
    (``authored_view``), an author decision or another kind, an answer that is not one typed object whose ``findings``
    are objects, a field outside the review part's shape, or a source with no reader in ``addresses``. The entry keeps
    its identity, seat, part, standing and status, per finding its typed facts (``_FINDING_FACTS``), and at ``text`` the
    address of the answer; a record id, revision or subject the record states once leaves the entry."""
    reason = decision.get("reason") if isinstance(decision, Mapping) else None
    findings = reason.get("findings") if isinstance(reason, Mapping) else None
    if (not isinstance(findings, list) or "discarded" in reason or decision.get("decision_kind") != "review_part"
            or decision.get("history_role") not in ("current", "historical") or set(decision) - _LISTED_DECISION_KEYS
            or not isinstance(decision.get("source"), str) or decision["source"] not in addresses
            or not all(isinstance(finding, Mapping) for finding in findings)):
        return None
    entry = {key: decision[key] for key in ("decision_ref", "decision_kind", "seat_id", "part", "history_role", "status")
             if key in decision}
    entry.update(remark=[{key: finding[key] for key in _FINDING_FACTS if key in finding} for finding in findings],
                 text=decision["source"])
    entry.update({key: decision[key] for key in ("review_record_id", "revision", "subject")
                  if key in decision and not _same_json(decision[key], record.get(key))})
    return entry


def decision_list_row(row: Mapping[str, Any], *, source: Mapping[str, Any], position: int,
                      concluded: Any = None) -> dict | None:
    """The decision list a physical cut shows in place of a concluded record's part (owner 1A, 28.11, after the list
    of 09.10: the decision list never leaves the window, texts go by address): every field of the part as written, each
    settled seat answer as its list entry (``_listed_decision``) and every other decision whole, the address table, how
    the change ended (``concluded``) and where the whole earlier row stands in the cut's checkpoint ``source``
    (``whole_row``, its pre-cut ``position``). A pure projection of the row's own bound view: nothing is read from the
    ledger, nothing is worded by the host. The envelope (``display: 2``) keeps the part's identity, standing and full
    ``sha256``: this reader holds the list as the record's standing copy (nothing is sent again until a decision changes),
    a reader from before it an unknown row it never retires. None for a row that is no record part or is a list."""
    meta = row.get(REVIEW_CONTEXT_INDEX_KEY)
    identity = _review_index_identity(dict(row))
    if identity is None or not identity[1].startswith("record:") or _listed_envelope(meta):
        return None
    try:
        view = dict(_resident_view(row))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    record, addresses, decisions = view.get("review_record"), view.get("addresses"), view.get("decision_rows")
    if (not isinstance(record, Mapping) or record.get("review_record_id") != meta["record"]
            or not isinstance(addresses, Mapping) or not isinstance(decisions, list)):
        return None
    record = dict(record)
    if "subject" not in record:  # the record's subject once, as its decisions state it
        record.update(next(({"subject": d["subject"]} for d in decisions if isinstance(d, Mapping) and "subject" in d), {}))
    if isinstance(concluded, Mapping) and "rationale" in concluded:  # the author's words stay once, in the accounts
        concluded = {**{key: value for key, value in concluded.items() if key != "rationale"},
                     "rationale_at": "the task accounts' concluded"}
    view.update(review_record=record, decision_rows=[_listed_decision(d, record, addresses) or d for d in decisions],
                whole_row={"checkpoint": dict(source), "position": position}, **({"concluded": concluded} if concluded else {}))
    text = LIST_HEADING + "\n" + json.dumps({"family": "commit", "review_record": meta["record"], "current": view,
                                             "rule": LIST_RULE}, ensure_ascii=False, sort_keys=True)
    return {"role": "user", "content": text, REVIEW_CONTEXT_INDEX_KEY: {
        **{key: meta[key] for key in ("family", "contribution", "record", "standing", "sha256") if key in meta},
        "display": 2, "visible_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}}


def standing_checkout_rows(messages: Sequence[dict]) -> list[int]:
    """Positions of the whole-checkout change rows from before parts that still stand (none superseded yet)."""
    obsolete = set(obsolete_review_index_positions(messages))
    return [index for index, row in enumerate(messages) if index not in obsolete
            and (identity := _review_index_identity(row)) is not None and _whole_checkout(identity)]


def _covered(messages: Sequence[dict], at: int, latest: Mapping[tuple, int]) -> bool:
    """The whole-checkout row at ``at`` is represented by the parts whose newest copies stand after it, the task
    accounts among them (``represented``), or, wherever they stand, by the standing parts that show every fact it
    shows the same way (``shown_by`` too: an older binary after a rollback appends its row after parts that already
    show all of it, Astra RA3). An unreadable row, or one with a fact no standing part shows so, never is."""
    parts = {index: _row_facts(messages[index]) for identity, index in latest.items()
             if identity[0] == "commit" and not _whole_checkout(identity)}
    old = _row_facts(messages[at])
    if old is None or None in parts.values() or ("commit", "accounts") not in latest:
        return False  # no reading of the row without the task accounts
    later, standing = [facts for index, facts in parts.items() if index > at], list(parts.values())
    return ((latest[("commit", "accounts")] > at and represented(old, later))
            or (represented(old, standing) and shown_by(old, standing, accounts=True)))


def obsolete_review_index_positions(messages: Sequence[dict]) -> tuple[int, ...]:
    """The superseded copies of the resident review rows, as sorted positions: every valid copy of one identity
    (``_review_index_identity``) except the newest in ``messages``, and a whole-checkout change row from before parts
    once the parts after it represent it, or the standing parts show all of it the same way (``_covered``).

    The newest copy is never named; a row whose visible text no longer matches its
    binding is unknown and stays whole. Superseded copies are typed host state: the
    host retires them at its rewrite boundaries after retaining their exact rows: an
    applied fold and a renewal keep the whole transcript checkpoint, while a recovery
    pass after a provider refusal (``host_copies``) and a departure keep only the rows
    they remove, with their positions; ``refresh_compacted_review_context`` does the
    same at an applied authored fold. Transcript identity only, never a read of
    producer state.
    """
    latest, obsolete = {}, []
    for index, row in enumerate(messages):
        identity = _review_index_identity(row)
        if identity is not None:
            if identity in latest:
                obsolete.append(latest[identity])
            latest[identity] = index
    obsolete += [index for identity, index in latest.items()
                 if _whole_checkout(identity) and _covered(messages, index, latest)]
    return tuple(sorted(obsolete))


def decisions_split(messages: Sequence[dict]) -> str:
    """The facts row's split of the resident review decisions, typed from the change rows' meta and identity alone
    (no text decoded, Astra RA2): the newest copy of each part gives ``records R; current X, earlier Y`` (open and
    author groups when there are any, and how many records a physical cut shows as their decision list), and each
    whole-checkout row from before parts still resident is named uncounted. "" when no standing part carries counts."""
    latest = {identity: index for index, row in enumerate(messages)
              if (identity := _review_index_identity(row)) is not None and identity[0] == "commit"}
    totals, records, untyped, listed = {"current": 0, "historical": 0, "open": 0, "groups": 0}, 0, 0, 0
    for identity, index in latest.items():
        counts = messages[index][REVIEW_CONTEXT_INDEX_KEY].get("standing")
        if isinstance(counts, Mapping):
            records += identity[1].startswith("record:")
            listed += _listed_envelope(messages[index][REVIEW_CONTEXT_INDEX_KEY])
            for key in totals:
                totals[key] += counts[key] if type(counts.get(key)) is int else 0
        elif _whole_checkout(identity):
            untyped += 1
    if not records and not totals["groups"]:
        return ""
    text = (f"records {records}" + (f" ({listed} as their decision list)" if listed else "")
            + f"; current {totals['current']}, earlier {totals['historical']}")
    text += (f", open {totals['open']}" if totals["open"] else "") + (f", author groups {totals['groups']}" if totals["groups"] else "")
    return text + (f"; {untyped} earlier whole-checkout row{'s' if untyped > 1 else ''} uncounted" if untyped else "")
