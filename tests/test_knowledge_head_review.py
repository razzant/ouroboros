"""A deliberate review of a global note's head: what records one, what the cheap reader says of it, how it is undone."""
from __future__ import annotations

import json
import os
import re
from dataclasses import replace

import pytest

from ouroboros import knowledge as store
from ouroboros import knowledge_versions as versions
from ouroboros.tools.registry import ToolContext, ToolRegistry

FRONT = "---\ntype: note\n---\n"
HEAD = "# Harbour\n\nBerth 4 is closed for repairs.\nOpen berths: 1, 2.\n\n"
PAST = "## History\n\nBerth 4 closed in spring.\n"
SOURCES = ["room:42 rows 120-188", "https://harbour.example/notice/7"]
NO_REVIEW = {"coverage": "none_recorded", "head_edits_since": None, "review": None}
UNCONFIRMED = " · not confirmed: its call did not finish, or the note's record was lost since"


@pytest.fixture
def harbour(tmp_path):
    address = store.resolve_knowledge_address(tmp_path, "work/harbour", "global")
    assert store.write_knowledge_note(address, FRONT + HEAD + PAST, writer="turn", focus={"task_id": "first"}).ok
    return address


def _call(address, mode="edit", *, task_id="keeper", **arguments):
    """One ``knowledge_write`` as a model sends it, against the revision it has just read unless it names another."""
    root = address.shelf.parent.parent
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    registry.set_context(ToolContext(repo_dir=root, drive_root=root, task_id=task_id))
    arguments = {"topic": address.topic, "scope": address.scope, "mode": mode, "expected_revision": _revision(address),
                 **arguments}
    return registry.execute_result("knowledge_write", {name: value for name, value in arguments.items() if value is not None})


def _revision(address):
    return store.read_knowledge_note(address).revision


def _fact(address):
    return versions.head_review(address, _revision(address))


def _rows(address):
    return [json.loads(line) for line in versions.journal_path(address).read_bytes().splitlines()]


def _read(address, **arguments):
    """One ``knowledge_read`` as a model sends it."""
    root = address.shelf.parent.parent
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    registry.set_context(ToolContext(repo_dir=root, drive_root=root, task_id="reader"))
    return registry.execute("knowledge_read", {"topic": address.topic, "scope": address.scope, **arguments})


def _header(address):
    """The review line of a whole read, or none."""
    lines = [line for line in _read(address).splitlines() if line.startswith("[Head review] ")]
    assert len(lines) <= 1
    return lines[0] if lines else ""


def _listed(address):
    """Every review the note's history lists, newest first: the sources it names and whether it stands confirmed."""
    lines = [line for line in _read(address, view="history").splitlines() if line.startswith("- head review · ")]
    return [(json.loads(re.search(r"by the host\) (\[.*?\]) · head ", line)[1]), UNCONFIRMED not in line) for line in lines]


def _refuse(*_args, **_kwargs):
    raise OSError("no space left")


def test_a_reviewed_edit_is_told_from_any_other_edit_and_one_call_puts_the_body_back(harbour):
    before = harbour.path.read_bytes()
    assert _fact(harbour) == NO_REVIEW and not _header(harbour)
    revised = "# Harbour\n\nBerth 4 opened on 2 May (room:42).\nOpen berths: 1, 2, 4.\n\n"
    reply = _call(harbour, edits=[
        {"old_str": "Berth 4 is closed for repairs.", "new_str": "Berth 4 opened on 2 May (room:42)."},
        {"old_str": "1, 2.", "new_str": "1, 2, 4."}], reviewed_against=SOURCES, reason="The notice says it opened.")
    assert reply.status == "ok" and harbour.path.read_text(encoding="utf-8") == FRONT + revised + PAST
    fact = _fact(harbour)
    commit = _rows(harbour)[-1]
    assert commit["publication"] == "head_reviewed"
    assert fact == {"coverage": "counted", "head_edits_since": 0, "review": {
        "revision": _revision(harbour), "review_id": commit["review_id"], "ts": commit["ts"], "task_id": "keeper",
        "writer": "turn",
        "focus": commit["focus"], "reason": "The notice says it opened.", "reviewed_against": SOURCES,
        "old_head_chars": len(HEAD), "new_head_chars": len(revised)}}
    said = f"Head review recorded: {versions.head_review_text(fact)}"
    assert said in reply.text and _header(harbour) == f"[Head review] {versions.head_review_text(fact)}"
    for part in (commit["ts"], "focus ", json.dumps(SOURCES), f"head {len(HEAD)} → {len(revised)} chars",
                 f"revision {_revision(harbour)}", "reason: The notice says it opened.", "head edits since: 0"):
        assert part in said, part

    undo = reply.meta["knowledge_revert"]["arguments"]
    restored = _call(harbour, **undo)
    assert restored.status == "ok" and harbour.path.read_bytes() == before
    assert "Head edits since its last review (" + commit["ts"] + "): 1, this one included." in restored.text
    # Bytes the review never saw do not become its text: it keeps naming the revision it left.
    assert _fact(harbour) == {**fact, "head_edits_since": 1} and fact["review"]["revision"] != _revision(harbour)

    assert _call(harbour, "append", content="Later words.\n", expected_revision=None).status == "ok"
    after = harbour.path.read_bytes()
    late = _call(harbour, **undo)
    assert late.status == "error" and "revision_conflict" in late.text and harbour.path.read_bytes() == after


def test_a_head_checked_and_left_as_it_is_takes_no_text_authorship(harbour):
    held, written = harbour.path.read_bytes(), list(versions.NoteHistory(harbour))
    stamp = harbour.path.stat().st_mtime_ns
    before = versions.publication_view_stamp(harbour)
    reply = _call(harbour, reviewed_against=SOURCES)
    assert reply.status == "ok" and reply.text.startswith("✅ Knowledge 'work/harbour' reviewed (edit).")
    assert not {"knowledge_revert", "knowledge_previous", "knowledge_read_previous"} & set(reply.meta)
    assert harbour.path.read_bytes() == held and harbour.path.stat().st_mtime_ns == stamp
    assert list(versions.NoteHistory(harbour)) == written and len(_rows(harbour)) == len(written) + 1
    # A running work that holds this head hears nothing: no text of it changed.
    assert versions.publication_edits(harbour, before[0], versions.publication_view_stamp(harbour)[0],
                                      current=_revision(harbour)) == []
    review = _fact(harbour)["review"]
    assert (review["old_head_chars"], review["new_head_chars"], review["revision"]) == (
        len(HEAD), len(HEAD), _revision(harbour)) and "reason" not in review
    again = _call(harbour, reviewed_against=["room:42 rows 189-200"], reason="Two more rows, nothing new.")
    assert again.status == "ok" and _fact(harbour)["review"]["reviewed_against"] == ["room:42 rows 189-200"]


@pytest.mark.parametrize("left, kept", [
    (["room:1"], ["room:1"]), (["room:1", "room:2", "room:3"], ["room:1", "room:2"]),
], ids=["a dropped name", "an added name"])
def test_a_review_finishes_anothers_names_and_never_becomes_their_author(harbour, monkeypatch, left, kept):
    """One author's YAML landed and its index did not, so its names were never recorded. Another author reviews that
    very text: the review is no version and offers no undo, the names standing both in the text and in the last record
    are recorded for this revision under no signature, and a name only the text holds waits for a write that sets it
    (red: the dropped name made the review a second version of the same bytes, signed by the reviewer)."""
    def names(listed):
        return "---\nclaims: " + json.dumps(listed) + "\n---\n"

    assert _call(harbour, content=names(["room:1", "room:2"])).status == "ok"
    with monkeypatch.context() as broken:
        broken.setattr(store, "rebuild_knowledge_index", _refuse)
        assert "publication_incomplete" in _call(harbour, content=names(left), task_id="mover").text
    held, written = harbour.path.read_bytes(), list(versions.NoteHistory(harbour))
    with monkeypatch.context() as alone:
        alone.setattr(versions, "write_tail", _refuse)  # no version: nothing looks up a base for one
        reply = _call(harbour, reviewed_against=SOURCES, task_id="checker")
    assert reply.status == "ok" and reply.text.startswith("✅ Knowledge 'work/harbour' reviewed (edit).")
    assert not {"knowledge_revert", "knowledge_previous", "knowledge_read_previous"} & set(reply.meta)
    assert harbour.path.read_bytes() == held and list(versions.NoteHistory(harbour)) == written
    assert versions.find_version(harbour, _revision(harbour))[1]["task_id"] == "mover"
    published, review = _rows(harbour)[-2:]
    assert (published["publication"], published["active_claims"]) == ("claims_published", kept)
    assert not {"task_id", "writer", "focus"} & set(published)
    assert (review["publication"], review["task_id"]) == ("head_reviewed", "checker")
    assert _listed(harbour) == [(SOURCES, True)]
    record = json.loads(versions.claim_record_path(harbour.shelf, harbour.topic).read_bytes())
    assert (record["active_claims"], record["revision"]) == (kept, _revision(harbour))
    # Its author's own call again records every name it sends.
    assert _call(harbour, content=names(left), task_id="mover").status == "ok"
    assert set(store.active_claims(harbour.shelf.parent.parent)) == set(left)


def test_a_note_opened_under_another_spelling_shows_its_own_review(harbour):
    """Where the volume folds case, ``Work/Harbour`` opens this note and says what its record says; elsewhere none."""
    assert _call(harbour, reviewed_against=SOURCES).status == "ok" and _header(harbour)
    other = replace(harbour, topic="Work/Harbour")
    assert _header(other) == (_header(harbour) if other.path.exists() else "")


def test_nothing_but_named_sources_makes_a_write_a_review(harbour):
    assert _call(harbour, old_str="closed for repairs", content="closed").status == "ok"
    same = _call(harbour, old_str="closed.", content="closed.", reason="Checked against the notice.")
    assert "unchanged (edit)" in same.text
    empty = _call(harbour, old_str="closed.", content="shut.", reviewed_against=[])
    assert empty.status == "ok" and empty.meta["ignored_arguments"] == [
        "reviewed_against=[] ignored: an empty list names no source; no review is recorded"]
    assert _fact(harbour) == NO_REVIEW
    assert not any(line.startswith(("Head review", "Head edits")) for line in empty.text.splitlines())
    assert not versions.claim_record_path(harbour.shelf, harbour.topic).exists()


def test_only_a_changed_head_text_counts_after_a_review(harbour):
    fenced = "```\n## not a heading\n```\n"
    assert _call(harbour, old_str="Open berths: 1, 2.\n", content="Open berths: 1, 2.\n" + fenced,
                 reviewed_against=SOURCES).status == "ok"
    edits = lambda: _fact(harbour)["head_edits_since"]  # noqa: E731
    quiet = [("append", {"content": "Tide tables moved.\n"}), ("edit", {"old_str": "in spring", "content": "in March"}),
             ("edit", {"summary": "Which berths are open."}), ("edit", {"old_str": "1, 2", "content": "1, 2"}),
             ("archive", {"reason": "Winter."}), ("restore", {})]
    for mode, arguments in quiet:
        reply = _call(harbour, mode, **arguments)
        assert reply.status == "ok" and edits() == 0 and "last review" not in reply.text, (mode, reply.text)
    reviewed = _revision(harbour)
    counted = [{"old_str": "1, 2", "content": "1, 3"},  # the same length
               {"old_str": "## not a heading", "content": "## still not one"},  # a fenced line ends no head
               {"old_str": "Berth 4 is closed", "content": "## Berth 4\nIt is closed"}]  # the head ends above it now
    for expected, arguments in enumerate(counted, 1):
        reply = _call(harbour, **arguments)
        assert edits() == expected and f"): {expected}, this one included." in reply.text
    assert _call(harbour, "revert", version=reviewed).status == "ok" and edits() == len(counted) + 1


def test_a_change_past_the_writer_leaves_the_count_unknown_until_the_next_review(harbour):
    assert _call(harbour, reviewed_against=SOURCES).status == "ok"
    counted, held, stat = _fact(harbour), harbour.path.read_bytes(), harbour.path.stat()
    gap = {**counted, "coverage": "gap", "head_edits_since": None}
    harbour.path.write_bytes(held.replace(b"Open berths: 1, 2.", b"Open berths: 1."))
    assert _fact(harbour) == gap and "head edits since: unknown (the count may be incomplete)" in _header(harbour)
    harbour.path.write_bytes(held)  # the counted bytes again: what stood in between was a change all the same
    assert _fact(harbour) == gap
    if os.name != "nt":  # edited in place, its time set back: Windows reports no change time that would tell
        os.utime(harbour.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert _fact(harbour) == gap
    copy = harbour.path.with_suffix(".copy")  # the counted bytes with their time, in another file
    copy.write_bytes(held)
    os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(copy, harbour.path)
    assert harbour.path.stat().st_mtime_ns == stat.st_mtime_ns and _fact(harbour) == gap
    later = _call(harbour, old_str="1, 2.", content="none.")
    assert "): unknown, the count may be incomplete." in later.text
    assert _fact(harbour) == gap  # a later counted write cannot make an unknown number known
    assert _call(harbour, reviewed_against=["room:42 rows 201-210"]).status == "ok"
    assert (_fact(harbour)["coverage"], _fact(harbour)["head_edits_since"]) == ("counted", 0)


@pytest.mark.parametrize("stop", ["count", "index"])
def test_uncounted_edits_that_bring_the_counted_bytes_back_leave_a_gap(harbour, monkeypatch, stop):
    """Two head edits whose count did not land (its record was refused, or the call ended before it) end on the very
    bytes the record counted: neither the reader nor the next write takes the old number for exact."""
    assert _call(harbour, reviewed_against=SOURCES).status == "ok"
    counted, held = _fact(harbour), harbour.path.read_bytes()
    gap = {**counted, "coverage": "gap", "head_edits_since": None}
    owner, name, status = ((versions.utils, "atomic_write_json", "ok") if stop == "count"
                           else (store, "rebuild_knowledge_index", "error"))
    with monkeypatch.context() as broken:
        broken.setattr(owner, name, _refuse)
        for old, new in (("1, 2.", "1."), ("1.", "1, 2.")):
            assert _call(harbour, old_str=old, content=new).status == status and _fact(harbour) == gap
    assert harbour.path.read_bytes() == held
    assert _call(harbour, old_str="1, 2.", content="1, 3.").status == "ok" and _fact(harbour) == gap
    assert _call(harbour, reviewed_against=["room:42 rows 201-210"]).status == "ok"
    assert _fact(harbour)["head_edits_since"] == 0


@pytest.mark.parametrize("fault", ["note", "index", "journal", "record"])
def test_a_publication_that_did_not_finish_is_no_review(harbour, monkeypatch, fault):
    """The note's bytes, its index, the review's own row and the record land in this order; whichever fails, the
    write is no review for the reader, the history says so of a row that landed alone, and the landed text never
    borrows the review before it."""
    assert _call(harbour, reviewed_against=SOURCES).status == "ok"
    first, held = _fact(harbour), _revision(harbour)
    failed, again = ["room:42 rows 201-210"], ["room:42 rows 201-211"]
    with monkeypatch.context() as broken:
        if fault == "journal":
            real = versions.utils.append_jsonl
            broken.setattr(versions.utils, "append_jsonl", lambda path, row, **kwargs: (
                False if row.get("publication") == "head_reviewed" else real(path, row, **kwargs)))
        else:
            owner, name = {"note": (store, "write_bytes_atomic"), "index": (store, "rebuild_knowledge_index"),
                           "record": (versions.utils, "atomic_write_json")}[fault]
            broken.setattr(owner, name, _refuse)
        reply = _call(harbour, old_str="1, 2.", content="1.", reviewed_against=failed)
    assert reply.status == "error" and "publication_incomplete. No head review was recorded." in reply.text
    landed = fault != "note"
    assert (_revision(harbour) != held) is landed
    assert _fact(harbour) == ({**first, "coverage": "gap", "head_edits_since": None} if landed else first)
    past = [*([(failed, False)] if fault == "record" else []), (SOURCES, True)]
    assert _listed(harbour) == past
    assert _call(harbour, reviewed_against=again).status == "ok" and _listed(harbour) == [(again, True), *past]
    assert (_fact(harbour)["review"]["reviewed_against"], _fact(harbour)["head_edits_since"]) == (again, 0)


@pytest.mark.parametrize("order", [("lost", "kept"), ("kept", "lost")])
def test_two_reviews_with_one_time_are_told_apart_by_which_of_them_landed(harbour, monkeypatch, order):
    """The clock gives both reviews the same time; the one whose record was refused stays unconfirmed in the history."""
    monkeypatch.setattr(store, "utc_now_iso", lambda: "2026-05-02T08:00:00+00:00")
    for name in order:
        with monkeypatch.context() as broken:
            if name == "lost":
                broken.setattr(versions.utils, "atomic_write_json", _refuse)
            assert _call(harbour, reviewed_against=[name]).status == ("error" if name == "lost" else "ok")
    rows = [row for row in _rows(harbour) if row.get("publication") == "head_reviewed"]
    assert len({row["ts"] for row in rows}) == 1 and len({row["review_id"] for row in rows}) == 2
    assert _listed(harbour) == [([name], name == "kept") for name in reversed(order)]


@pytest.mark.parametrize("writer,arguments,status", [
    ("commit_head_review", {"reviewed_against": ["a later check"]}, "error"),
    ("commit_head_review", {"old_str": "1, 2.", "content": "1."}, "ok"),
    ("_project_claim_record", {"old_str": "1, 2.", "content": "1."}, "error"),
], ids=["a review", "a count", "the names"])
def test_a_record_that_cannot_be_read_now_keeps_what_it_holds(harbour, monkeypatch, writer, arguments, status):
    """The recorded names, their links and the last review share one record. A write that cannot read it replaces none
    of them and confirms nothing it did not record; the next write goes on from what stands there."""
    names = "---\nclaims: ['room:1']\nsources: [{source: 'conversation:chat/example/team', to: 'room:1'}]\n---\n"
    assert _call(harbour, content=names).status == _call(harbour, reviewed_against=SOURCES).status == "ok"
    record, real = versions.claim_record_path(harbour.shelf, harbour.topic), getattr(versions, writer)

    def shared():
        return [json.loads(record.read_bytes()).get(key) for key in ("active_claims", "active_sources", "head_review")]

    def unreadable(_path, *, strict=False):
        if strict:
            raise PermissionError("another program holds it")

    def blind(*args):
        with monkeypatch.context() as broken:
            broken.setattr(versions.utils, "json_snapshot", unreadable)
            return real(*args)

    held, fact, review = shared(), _fact(harbour), "reviewed_against" in arguments
    assert all(held) and fact["coverage"] == "counted"
    with monkeypatch.context() as patch:
        patch.setattr(versions, writer, blind)
        reply = _call(harbour, **arguments)
    assert reply.status == status and ("No head review was recorded." in reply.text) is review
    assert status == "error" or "unknown, the count may be incomplete." in reply.text
    assert shared() == held
    assert _fact(harbour) == (fact if review else {**fact, "coverage": "gap", "head_edits_since": None})
    assert _call(harbour, "append", content="Later.\n").status == "ok"
    assert store.active_claims(harbour.shelf.parent.parent) == {"room:1": [harbour]}


def test_an_ordinary_write_lands_when_its_count_cannot(harbour, monkeypatch):
    assert _call(harbour, reviewed_against=SOURCES).status == "ok"
    with monkeypatch.context() as broken:
        broken.setattr(versions.utils, "atomic_write_json", _refuse)
        reply = _call(harbour, old_str="1, 2.", content="1.")
    assert reply.status == "ok" and b"Open berths: 1." in harbour.path.read_bytes()
    assert _fact(harbour)["coverage"] == "gap"


def test_the_reader_opens_the_small_record_alone_however_long_the_journal(harbour, monkeypatch):
    assert _call(harbour, reviewed_against=SOURCES).status == "ok"
    revision, fact = _revision(harbour), _fact(harbour)
    other = store.resolve_knowledge_address(harbour.shelf.parent.parent, "work/other", "global")
    for number in range(12):
        assert store.write_knowledge_note(other, f"Row {number}.\n" + "x" * 400, mode="append").ok
    journal = versions.journal_path(harbour)
    review_at = journal.read_bytes().index(b'"head_reviewed"')
    monkeypatch.setattr(versions, "WRITE_TAIL_BYTES", 1024)
    assert journal.stat().st_size - review_at > 4 * versions.WRITE_TAIL_BYTES

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the whole journal is not read here")

    versions.utils._JSON_SNAPSHOTS.clear()  # a process that has read nothing yet
    with monkeypatch.context() as cold:
        for owner, name in ((versions, "_journal_lines"), (store, "read_knowledge_note")):
            cold.setattr(owner, name, forbidden)
        assert versions.head_review(harbour, revision) == fact
    # A note that names no situation stays out of the whole-journal read its record would bring a claimed note.
    monkeypatch.setattr(versions, "_claim_publication", forbidden)
    assert _call(harbour, old_str="1, 2.", content="1.").status == "ok" and _fact(harbour)["head_edits_since"] == 1


def test_an_unreadable_record_is_named_and_stops_no_write(harbour):
    assert _call(harbour, reviewed_against=SOURCES).status == "ok"
    versions.claim_record_path(harbour.shelf, harbour.topic).write_bytes(b"{ torn")
    unreadable = {"coverage": "unreadable", "head_edits_since": None, "review": None}
    assert _fact(harbour) == unreadable and _header(harbour) == "[Head review] unknown: this note's record cannot be read"
    assert _call(harbour, old_str="1, 2.", content="1.").status == "ok" and _fact(harbour) == unreadable
    assert _call(harbour, reviewed_against=SOURCES).status == "ok" and _fact(harbour)["coverage"] == "counted"


@pytest.mark.parametrize("mode,arguments,said", [
    ("append", {"content": "More.\n"}, "reviewed_against goes with mode=edit of body text, or alone"),
    ("overwrite", {"content": "# New\n"}, "reviewed_against goes with mode=edit of body text, or alone"),
    ("edit", {"summary": "Berths."}, "reviewed_against goes with mode=edit of body text, or alone"),
    ("edit", {"content": "---\nclaims: ['room:1']\n---\n"}, "reviewed_against goes with mode=edit of body text, or alone"),
    ("edit", {"content": "Loose text."}, "omit content to revise only the head review"),
    ("edit", {"reviewed_against": [" "]}, "none of them blank"),
    ("edit", {"reviewed_against": "room:42"}, "is a list naming each source"),
    ("edit", {"expected_revision": None}, "revision_required"),
    ("edit", {"expected_revision": "0" * 64}, "revision_conflict"),
    ("edit", {"topic": "work/absent"}, "edit_source_missing"),
])
def test_a_review_that_cannot_stand_is_refused_and_writes_nothing(harbour, mode, arguments, said):
    root = harbour.shelf.parent
    files = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    reply = _call(harbour, mode, **{"reviewed_against": SOURCES, **arguments})
    assert reply.status == "error" and said in reply.text, reply.text
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == files


def test_only_an_active_readable_global_head_is_reviewed(harbour):
    root = harbour.shelf.parent.parent
    project = store.resolve_knowledge_address(root, "work/harbour", "project:pier")
    assert store.write_knowledge_note(project, HEAD).ok
    assert "no work holds a project note's head" in _call(project, reviewed_against=SOURCES).text
    assert _call(harbour, "archive", reason="Winter.").status == "ok"
    archived = _call(harbour, reviewed_against=SOURCES)
    assert "head_review_refused" in archived.text and "it is archived" in archived.text and HEAD not in archived.text
    harbour.path.write_bytes(b"---\nsummary: [\n---\n" + HEAD.encode())
    assert "its metadata does not parse" in _call(harbour, reviewed_against=SOURCES).text
    assert _fact(harbour) == _fact(project) == NO_REVIEW


def test_a_review_and_the_recorded_names_keep_each_other_in_one_record(harbour):
    root, room = harbour.shelf.parent.parent, "---\nclaims: ['room:1']\n---\n"
    assert _call(harbour, reviewed_against=SOURCES).status == "ok" and store.active_claims(root) == {}
    assert _call(harbour, content=room).status == "ok"
    fact = _fact(harbour)
    assert store.active_claims(root) == {"room:1": [harbour]}
    assert (fact["coverage"], fact["head_edits_since"], fact["review"]["reviewed_against"]) == ("counted", 0, SOURCES)
    with store.knowledge_write_lock(harbour.shelf):
        versions.rebuild_claim_record(harbour)
    assert _fact(harbour) == fact
    assert _call(harbour, old_str="1, 2.", content="1.", reviewed_against=["room:1"]).status == "ok"
    assert store.active_claims(root) == {"room:1": [harbour]} and _fact(harbour)["review"]["reviewed_against"] == ["room:1"]
    assert _call(harbour, content="---\nclaims: []\n---\n").status == "ok"
    assert store.active_claims(root) == {} and _fact(harbour)["coverage"] == "counted"


def test_a_link_a_reviewed_head_lost_is_named_and_the_undo_brings_it_back(harbour):
    pilots = store.resolve_knowledge_address(harbour.shelf.parent.parent, "people/pilots", "global")
    assert store.write_knowledge_note(pilots, "Who is on watch.\n").ok
    linked = "Pilots on watch: [pilots](../people/pilots.md).\n"
    assert _call(harbour, "overwrite", content="---\nclaims: ['room:1']\n---\n" + linked + HEAD + PAST).status == "ok"
    tidied = _call(harbour, old_str=linked, content="", reviewed_against=SOURCES)
    assert tidied.status == "ok" and "Released by this head: people/pilots" in tidied.text
    restored = _call(harbour, **tidied.meta["knowledge_revert"]["arguments"])
    assert restored.status == "ok" and "Newly carried by this head: people/pilots" in restored.text
    assert linked in harbour.path.read_text(encoding="utf-8")


def test_the_history_lists_every_review_among_the_versions_it_followed(harbour):
    assert _call(harbour, reviewed_against=["first check"]).status == "ok"
    assert _call(harbour, old_str="1, 2.", content="1.", reviewed_against=["second check"], reason="Berth 2 closed.").status == "ok"
    assert _call(harbour, "append", content="Later.\n").status == "ok"
    listing = _read(harbour, view="history")
    assert "3 recorded version(s)" in listing
    lines = [line for line in listing.splitlines() if line.startswith("- ")]
    kinds = ["second check" if "second check" in line else "first check" if "first check" in line else "version"
             for line in lines]
    assert kinds == ["version", "second check", "version", "first check", "version"]
    assert all("named by its author, not checked by the host" in line for line in lines if "- head review · " in line)
    assert _listed(harbour) == [(["second check"], True), (["first check"], True)]
    versions.claim_record_path(harbour.shelf, harbour.topic).unlink()  # lost: only a review a later one names stays sure
    assert _listed(harbour) == [(["second check"], False), (["first check"], True)] and _fact(harbour) == NO_REVIEW
    assert _call(harbour, reviewed_against=["third check"]).status == "ok"
    assert _listed(harbour) == [(["third check"], True), (["second check"], False), (["first check"], True)]
