"""``start_task(project_name=…, claim_note=…)``: the one note a start links to the room it creates.

Real here: the tool and its published result, the saved intent, the copies of the sender's files, the preparation on its
own thread, the supervisor's admission, the line or the letter the sender reads, the queue row, the first request built
from that row and the copy-back of a forked drive's result. Doubles: the clone's network, the started work itself, and
the event bus between processes, which this file pumps by hand."""
from __future__ import annotations

import json
import pickle
import queue as stdqueue
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ouroboros import knowledge, knowledge_versions, projects_registry, promotion_source
from ouroboros.artifacts import task_artifact_dir_path
from ouroboros.headless import copy_child_task_result
from ouroboros.promotion_intent import promotion_intent_notice, reconcile_promotion_intents
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.control_routing import _start_task
from ouroboros.tools.tool_context import ToolContext
from supervisor import events_project_routing, steering, workers
from tests._held_notes_world import _held, _plan, _write
from tests._held_notes_world import world as world
from tests._sent_acts import returned, told
from tests._swarm_host import ImmediateThread
from tests._swarm_host import host as host

SENDER = "opener"
WAIT = 60  # a bound for one preparation thread, not a judgment about its speed
REMOTE = "https://example.invalid/harbour.git"
ROADS = {"ordinary": {"workspace": "none"}, "cloned": {"source": REMOTE}}
MARCH, APRIL = "The harbour freezes in March.", "The harbour freezes in April."


class Bus(stdqueue.Queue):
    """The bus is another process's queue: what comes off it is a copy, never the object that was put there."""

    def put(self, event, *args, **kwargs):
        super().put(pickle.loads(pickle.dumps(event)), *args, **kwargs)


class Desk:
    """A supervisor with one idle worker, and a running work that starts others through it. ``queued``: per queue row,
    the claims recorded at the moment it was written. ``arriving`` runs before a start's first pass, ``returning``
    before the pass after its preparation."""

    def __init__(self, host, world, monkeypatch, tmp_path):
        self.world, self.root, self.repo = world, host.root, world[0].repo_dir
        self.ctx, self.pending, self.bus = host.ctx, host.pending, Bus()
        self.queued, self.clones, self.inbox = {}, [], tmp_path / "inbox"
        self.arriving = self.returning = lambda: None
        self.inbox.mkdir()
        write_task_result(self.root, SENDER, "running", chat_id=1, root_task_id=SENDER, delegation_role="root")
        host.running[SENDER] = {"task": {"id": SENDER, "root_task_id": SENDER, "chat_id": 1}, "attempt": 1}
        enqueue = self.ctx.enqueue_task

        def observed(task, *args, **kwargs):
            self.queued[task["id"]] = self.recorded()
            return enqueue(task, *args, **kwargs)

        def clone(git_url, dest_name="", **_roots):
            folder = tmp_path / "clones" / dest_name
            folder.mkdir(parents=True)
            self.clones.append(git_url)
            return str(folder), "", ""

        self.ctx.REPO_DIR, self.ctx.enqueue_task = self.repo, observed
        monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: self.bus)
        monkeypatch.setattr("ouroboros.project_sources.clone_project_repo", clone)

    def turn(self, *uploads):
        ctx = ToolContext(repo_dir=self.repo, drive_root=self.root, task_id=SENDER, current_chat_id=1,
                          task_metadata={"chat_attachment_uploads": list(uploads)}, event_queue=self.bus)
        ctx.task_attempt, ctx._active_builtin_tool_result = 1, None  # the slot a directly called verb publishes to
        return ctx

    def upload(self, name, *, gone=False, **spec):
        """One file of the message the sender answers, as its door names it; ``gone``: nothing stands at that path."""
        path = self.inbox / name
        if not gone:
            path.write_text(f"{name}\n", encoding="utf-8")
        return {"path": str(path), "label": name, **spec}

    def copies(self, name):
        """Every copy of that file under the data root, whichever drive holds it."""
        return list(self.root.rglob(name))

    def send(self, name="Harbour", *, note=None, turn=None, **fields):
        if note is not None:
            fields["claim_note"] = {"topic": note.address.topic, "expected_revision": note.revision}
        return _start_task(turn or self.turn(), "Sort the harbour papers.", title="Harbour papers", project_name=name, **fields)

    def handle(self, event):
        return events_project_routing._handle_promote_chat_to_task(dict(event), self.ctx)

    def finish(self):
        """The pass after the preparation that is running now."""
        continuation = self.bus.get(timeout=WAIT)
        self.returning()
        return self.handle(continuation)

    def land(self):
        """The next start on the bus, through every pass it takes: what the supervisor recorded of it."""
        event = self.bus.get_nowait()
        self.arriving()
        if self.handle(event)["status"] == "preparing":
            self.finish()
        return load_task_result(self.root, event["task_id"])["promotion_admission"]

    def end(self, row):
        """The queued work is taken up, runs on the drive its admission gave it and ends; a forked drive's result is
        copied back over the row the admission wrote."""
        drive = Path(row.get("drive_root") or self.root)
        self.pending.remove(row)
        for root in {self.root, drive}:
            write_task_result(root, row["id"], "running", task_attempt=1, started_at="2026-12-22T10:00:00+00:00")
        write_task_result(drive, row["id"], "completed", result="Sorted.", _terminal_observed=True)
        if drive != self.root:
            copy_child_task_result(self.root, row)
        assert load_task_result(self.root, row["id"])["status"] == "completed"

    def drained(self):
        """All the bus holds, taken off it, by name. A start that landed in a room it created leaves Main's one row about
        that room there; a second row, or a second pass of a start, would stand beside it."""
        events = [self.bus.get_nowait() for _ in range(self.bus.qsize())]
        return [(event["type"], event.get("delivery_id") or event.get("task_id")) for event in events]

    def preparing(self, event):
        """How many preparations of this start run now. Asked before the bus: one that has ended put its pass there."""
        return [thread.name for thread in threading.enumerate()].count(f"promote-source-{event['task_id'][:12]}")

    def letter(self):
        """The last letter a start that did not land brought back to the work that sent it."""
        steering.return_letters(self.ctx)
        return returned(self.root, SENDER)[-1]

    def recorded(self, topic="harbour"):
        """The names a write recorded for the note and its YAML still holds: what a start is matched against."""
        return {name for name, notes in knowledge.active_claims(self.root).items()
                if any(note.topic == topic for note in notes)}

    def room(self, project_id="harbour"):
        return f"room:{projects_registry.get_project(self.root, project_id)['chat_id']}"

    def files(self):
        """Every byte a refused start could have left: notes, their journal and records, the registry, task results."""
        return {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*")
                if path.is_file() and path.suffix != ".lock" and "sqlite" not in path.name}


@pytest.fixture
def desk(host, world, monkeypatch, tmp_path):  # ``host`` first: it creates the data root ``world`` fills
    return Desk(host, world, monkeypatch, tmp_path)


def _claim(note, *names):
    """The way on a refusal names: an ordinary edit of the note's own claims list, by the turn, at its revision."""
    result = knowledge.write_knowledge_note(
        note.address, "---\n" + yaml.safe_dump({"claims": list(names)}) + "---\n", "edit", note.revision, writer="turn")
    assert result.ok, result.reason
    return result.current


@pytest.mark.parametrize("road", ["ordinary", "default folder", "attached", "cloned"])
def test_the_claim_is_recorded_before_the_queue_row_and_the_first_request_opens_with_the_note(desk, tmp_path, road):
    _write(desk.world, "pilots", "Ask the pilots before noon.", claims=())
    note, turn = _write(desk.world, "harbour", f"{MARCH} See [pilots](pilots.md)."), desk.turn()
    (tmp_path / "papers").mkdir()

    said = desk.send(note=note, turn=turn, **(
        {"source": str(tmp_path / "papers")} if road == "attached" else {} if road == "default folder" else ROADS[road]))

    assert said.startswith("Queued to start: separate task ") and desk.recorded() == {"room:1"}
    assert desk.land()["status"] == "scheduled"
    [row], room, current = desk.pending, desk.room(), knowledge.read_knowledge_note(note.address)
    assert desk.queued == {row["id"]: {"room:1", room}}, "the claim stands before the work is queued"
    assert row["_opening_claim"] == {"topic": "harbour", "chat_id": row["chat_id"]} and room == f"room:{row['chat_id']}"
    assert bool(desk.clones) == (road == "cloned")
    assert bool((row.get("metadata") or {}).get("workspace_autoprovisioned")) == (road == "default folder")
    first = _held(_plan(desk.world, task=row))
    assert MARCH in first and "Ask the pilots before noon." in first, "the chosen head and the one step it links"
    desk.end(row)  # the work is over before its sender looks for the first time: its landing is told all the same
    [line] = told(desk.root, turn)
    assert line.startswith(f"- promote_chat_to_task → Harbour papers ({row['id']}): scheduled ("), line
    assert (f"this start registered Project 'harbour' as {room}; note 'harbour' claims {room} "
            f"(revision {current.revision}))") in line, line
    assert set(re.findall(r"room:-?\d+", line)) == {room} and line.count(current.revision) == 1, line
    assert told(desk.root, turn) == [], "a landing is told once"
    # One ordinary write of the turn that chose it: the body's bytes stay, the history names who did it.
    assert current.raw.endswith(note.raw[note.source.body_span.start_byte:])
    assert current.metadata["claims"] == ["room:1", room]
    _offset, written = next(iter(knowledge_versions.NoteHistory(note.address)))
    assert (written["writer"], written["task_id"], written["focus"]["task_id"]) == ("turn", SENDER, SENDER)
    assert written["old_sha256"] == note.revision and written["active_claims"] == ["room:1", room]


@pytest.mark.parametrize("case, why", [
    ("stale", "is now revision"), ("absent", "there is no global note 'absent'"), ("archived", "is archived"),
    ("unrecorded", "hold ['room:4242'], which no write recorded"), ("record", "cannot be read"),
    ("registered", "is already registered as room:"), ("deleted", "is reserved by a deleting Project"),
    ("registry", "the Project registry cannot be read"), ("unnamed", "links the room that project_name creates"),
    ("shape", "must hold exactly topic and expected_revision"), ("withheld", "may not call it"),
])
def test_an_unusable_choice_is_refused_at_once_before_anything_exists(desk, case, why):
    note = _write(desk.world, "harbour", MARCH)
    choice, name, turn = {"topic": "harbour", "expected_revision": note.revision}, "Harbour", desk.turn()
    if case == "stale":
        _write(desk.world, "harbour", APRIL, revision=note.revision)
    elif case == "absent":
        choice["topic"] = "absent"
    elif case == "archived":
        archived = knowledge.write_knowledge_note(note.address, "", "archive", note.revision, writer="turn", reason="Done.")
        choice["expected_revision"] = archived.current.revision
    elif case == "unrecorded":  # a name an outside hand put into the YAML: this start must not publish it
        note.address.path.write_bytes(note.raw.replace(b"- room:1\n", b"- room:1\n- room:4242\n"))
        choice["expected_revision"] = knowledge.read_knowledge_note(note.address).revision
    elif case == "record":
        knowledge_versions.claim_record_path(note.address.shelf, "harbour").write_text("{", encoding="utf-8")
    elif case in {"registered", "deleted"}:
        projects_registry.create_project(desk.root, "harbour", name="Harbour")
        if case == "deleted":
            projects_registry.begin_project_deletion(desk.root, "harbour")
    elif case == "registry":
        projects_registry.create_project(desk.root, "orchard", name="Orchard")
        (desk.root / "state/projects.json").write_text("{", encoding="utf-8")
    elif case == "unnamed":
        name = ""
    elif case == "shape":
        choice["room"] = "room:1"
    elif case == "withheld":
        turn.task_contract = {"disabled_tools": ["knowledge_write"]}
    # A name alone looks for a free id before its note is read: these two have tests of their own below.
    addressed = {"project_id": "harbour"} if case in {"deleted", "registry"} else {}
    before = desk.files()

    answer = desk.send(name, turn=turn, claim_note=choice, workspace="none", **addressed)

    assert answer.startswith("⚠️ TOOL_ARG_ERROR (start_task): ") and why in answer, answer
    assert answer.endswith("Nothing was created or scheduled.")
    result = turn._active_builtin_tool_result
    assert (result.status, result.code, result.meta["operation_outcome"]) == (
        "error", "TOOL_ARG_ERROR", "completed_no_effect")
    assert desk.files() == before and desk.bus.empty() and not turn.unconfirmed_routing_acts


@pytest.mark.parametrize("lifecycle", ["deleting", "deleted"])
def test_the_name_of_a_deleted_room_opens_a_new_one_and_only_that_one_is_linked(desk, lifecycle):
    """A deleted room keeps its id and chat, not its name: the claim must name the room this start made."""
    projects_registry.create_project(desk.root, "harbour", name="Harbour")
    projects_registry.begin_project_deletion(desk.root, "harbour")
    if lifecycle == "deleted":
        projects_registry.complete_project_deletion(desk.root, "harbour")
    old = projects_registry.get_reserved_project(desk.root, "harbour", strict=True)
    desk.send(note=_write(desk.world, "harbour", MARCH), workspace="none")

    assert desk.land()["status"] == "scheduled"
    [row] = desk.pending
    made = projects_registry.get_project(desk.root, row["project_id"])
    assert made["id"] != "harbour" and made["name"] == "Harbour" and made["chat_id"] != old["chat_id"]
    assert row["chat_id"] == row["_opening_claim"]["chat_id"] == made["chat_id"]
    assert desk.recorded() == {"room:1", desk.room(made["id"])} and MARCH in _held(_plan(desk.world, task=row))
    assert projects_registry.get_reserved_project(desk.root, "harbour", strict=True) == old, "the old room is untouched"


def test_a_name_whose_registry_cannot_be_read_starts_nothing(desk):
    """The registry says which id the name takes, so this start ends there, before its note is looked at."""
    note, turn = _write(desk.world, "harbour", MARCH), desk.turn()
    projects_registry.create_project(desk.root, "orchard", name="Orchard")
    (desk.root / "state/projects.json").write_text("{", encoding="utf-8")
    before = desk.files()

    answer = desk.send(note=note, turn=turn, workspace="none")

    assert answer.startswith("⚠️ PROMOTE_REJECTED: project lookup failed ("), answer
    assert answer.endswith("). Nothing was scheduled."), answer
    assert desk.files() == before and desk.bus.empty() and not turn.unconfirmed_routing_acts


@pytest.mark.parametrize("road", ROADS)
def test_a_choice_that_aged_before_its_preparation_creates_nothing(desk, road):
    note, edits, sent = _write(desk.world, "harbour", MARCH), [], [desk.upload("plan.txt"), desk.upload("tide.txt")]
    desk.arriving = lambda: edits.append(_write(desk.world, "harbour", APRIL, revision=note.revision))
    desk.send(note=note, turn=desk.turn(*sent), **ROADS[road])
    # The same bytes stand already where one of its copies would go: they are used as they are, and are none of its own.
    standing = task_artifact_dir_path(desk.root, desk.bus.queue[0]["task_id"]) / "attachments" / "tide.txt"
    standing.parent.mkdir(parents=True)
    standing.write_text("tide.txt\n", encoding="utf-8")

    assert desk.land()["reason"] == "note_claim_unrecorded"
    letter = desk.letter()
    assert ("its chosen note could not be linked to the new project: nothing was created: "
            f"note 'harbour' is now revision {edits[0].revision}, ") in letter, letter
    assert projects_registry.get_project(desk.root, "harbour") is None
    assert not desk.clones and not desk.pending and desk.recorded() == {"room:1"}
    assert not desk.copies("plan.txt") and standing.is_file(), "a refusal takes away its own copies, and only them"
    assert all(Path(spec["path"]).is_file() for spec in sent)


@pytest.mark.parametrize("road", ROADS)
def test_a_start_whose_only_file_is_gone_makes_neither_clone_nor_room_nor_claim(desk, road):
    note = _write(desk.world, "harbour", MARCH)
    desk.send(note=note, turn=desk.turn(desk.upload("plan.txt", gone=True)), **ROADS[road])

    assert desk.land()["reason"] == "attachment_admission_rejected" and not desk.pending
    letter = desk.letter()
    assert "plan.txt: rejected (reason=source_missing" in letter and "this start registered" not in letter, letter
    assert projects_registry.get_project(desk.root, "harbour") is None and not desk.clones
    assert knowledge.read_knowledge_note(note.address).raw == note.raw and desk.recorded() == {"room:1"}


@pytest.mark.parametrize("road", ROADS)
def test_a_start_with_one_file_gone_lands_with_the_copy_made_before_its_room(desk, road):
    sent = [desk.upload("plan.txt"), desk.upload("tide.txt", gone=True)]
    note, turn = _write(desk.world, "harbour", MARCH), desk.turn(*sent)
    desk.returning = Path(sent[0]["path"]).unlink  # its admission has only the copy made before the preparation
    desk.send(note=note, turn=turn, **ROADS[road])

    assert desk.land()["status"] == "scheduled"
    [row], [copy] = desk.pending, desk.copies("plan.txt")
    assert [(file["label"], file["status"], file["reason"]) for file in row["attachments"]] == [
        ("plan.txt", "staged", ""), ("tide.txt", "rejected", "source_missing")]
    assert copy.samefile(row["attachments"][0]["abs_path"]) and copy.read_text(encoding="utf-8") == "plan.txt\n"
    assert desk.recorded() == {"room:1", desk.room()}
    [line] = told(desk.root, turn)
    assert "files not staged: tide.txt (source_missing)" in line, line


def test_inherited_files_that_are_all_gone_hold_up_neither_the_start_nor_its_claim(desk):
    """Files of the row a start answers (``owner_relay.source_upload_specs``) are named as missing, never a refusal."""
    note = _write(desk.world, "harbour", MARCH)
    gone = desk.upload("plan.txt", gone=True, inherited=True, path_only=True)
    desk.send(note=note, turn=desk.turn(gone), workspace="none")

    assert desk.land()["status"] == "scheduled"
    [row] = desk.pending
    assert [(file["status"], file["reason"]) for file in row["attachments"]] == [("rejected", "source_missing")]
    assert desk.recorded() == {"room:1", desk.room()} and MARCH in _held(_plan(desk.world, task=row))


@pytest.mark.parametrize("road", ROADS)
def test_an_edit_that_came_in_after_the_room_stops_this_start_alone_and_names_the_way_on(desk, monkeypatch, road):
    note, edits = _write(desk.world, "harbour", MARCH), []
    create = projects_registry.create_project

    def interleaved(*args, **kwargs):
        row = create(*args, **kwargs)
        if not edits:
            edits.append(_write(desk.world, "harbour", APRIL, revision=note.revision))
        return row

    monkeypatch.setattr(projects_registry, "create_project", interleaved)
    desk.send(note=note, **ROADS[road])
    assert desk.land()["reason"] == "note_claim_unrecorded"

    [edited], room, letter = edits, desk.room(), desk.letter()
    assert (f"this start registered Project 'harbour' as {room}, but note 'harbour' is not confirmed to claim it: "
            f"note 'harbour' is now revision {edited.revision}, ") in letter, letter
    assert not desk.pending and desk.recorded() == {"room:1"}
    assert knowledge.read_knowledge_note(note.address).raw == edited.raw, "the edit that came in is kept"

    # The same call again makes no second room and links none by its name: it says where the first one is.
    again = desk.send(note=edited, **ROADS[road])
    assert f"Project 'harbour' is already registered as {room}" in again and desk.bus.empty(), again
    way_on = ("read that note as it stands (knowledge_read(topic='harbour', scope='global')), send its YAML claims "
              f"list alone, {room} added and its other names kept, with knowledge_write(topic='harbour', "
              "scope='global', mode='edit', expected_revision=<the revision just read>), then "
              "start_task(project_id='harbour') without claim_note")
    for said in (letter, again):
        assert way_on in said, said

    # The way on both name: one ordinary edit at the exact address, then a start in that room.
    _claim(edited, "room:1", room)
    desk.send("", project_id="harbour", workspace="none")
    assert desk.land()["status"] == "scheduled"
    [row] = desk.pending
    assert APRIL in _held(_plan(desk.world, task=row)) and len(desk.clones) == (road == "cloned")


def test_bytes_that_came_back_after_an_edit_do_not_publish_again_what_it_dropped(desk, monkeypatch):
    """The note shows the chosen revision once more, so only the claims recorded last, read under the shelf lock, tell."""
    note, write = _write(desk.world, "harbour", MARCH, claims=("room:1", "room:2")), knowledge.write_knowledge_note

    def overtaken(*args, **kwargs):
        if "expected_claims" in kwargs:  # this start's own write, after its last look at the note
            _claim(note, "room:1")
            note.address.path.write_bytes(note.raw)
        return write(*args, **kwargs)

    monkeypatch.setattr(knowledge, "write_knowledge_note", overtaken)
    desk.send(note=note, workspace="none")

    assert desk.land()["reason"] == "note_claim_unrecorded" and not desk.pending
    letter = desk.letter()
    assert f"as {desk.room()}, but" in letter and "hold ['room:2'], which no write recorded" in letter, letter
    assert knowledge.read_knowledge_note(note.address).raw == note.raw and desk.recorded() == {"room:1"}


def test_a_claim_whose_publication_broke_off_is_told_as_it_stands_and_the_way_on_finishes_it(desk, monkeypatch):
    note = _write(desk.world, "harbour", MARCH)

    def full(_address):
        raise OSError("disk full")

    desk.send(note=note, workspace="none")
    with monkeypatch.context() as disk:
        disk.setattr(knowledge, "rebuild_knowledge_index", full)
        assert desk.land()["reason"] == "note_claim_unrecorded" and not desk.pending

    room, partial, letter = desk.room(), knowledge.read_knowledge_note(note.address), desk.letter()
    assert (f"its write ended publication_incomplete: its YAML now lists ['room:1', '{room}'], "
            "and no record of that claim is confirmed") in letter, letter
    assert partial.metadata["claims"] == ["room:1", room] and desk.recorded() == {"room:1"}, "named, not recorded"
    _claim(partial, "room:1", room)
    desk.send("", project_id="harbour", workspace="none")
    assert desk.land()["status"] == "scheduled" and MARCH in _held(_plan(desk.world, task=desk.pending[0]))


@pytest.mark.parametrize("road, moment", [
    ("ordinary", "arriving"), ("ordinary", "checked"), ("attached", "checked"), ("cloned", "checked"),
    ("ordinary", "creating"), ("attached", "creating"), ("cloned", "creating"),
])
def test_a_room_another_act_registered_meanwhile_is_never_linked(desk, monkeypatch, tmp_path, road, moment):
    note, create = _write(desk.world, "harbour", MARCH), projects_registry.create_project
    check, asked, stood = promotion_source.claim_refusal, [], []
    registry, papers = desk.root / "state/projects.json", tmp_path / "papers"
    papers.mkdir()

    def another_act():  # its room has no folder yet: this start's own source could still be attached to it
        if not stood:
            create(desk.root, "harbour", name="Harbour")
            stood.append(registry.read_bytes())

    def checked(*args):
        asked.append(check(*args))
        if len(asked) == 2:  # the tool asked first; now the preparation has, and nothing is registered yet
            another_act()
        return asked[-1]

    def overtaken(*args, **kwargs):
        another_act()
        return create(*args, **kwargs)

    if moment == "arriving":
        desk.arriving = another_act
    elif moment == "checked":
        monkeypatch.setattr(promotion_source, "claim_refusal", checked)
    else:
        monkeypatch.setattr(projects_registry, "create_project", overtaken)
    desk.send(note=note, **({"source": str(papers)} if road == "attached" else ROADS[road]))

    assert desk.land()["reason"] == "note_claim_unrecorded" and not desk.pending
    letter = desk.letter()
    assert f"Project 'harbour' is already registered as {desk.room()}" in letter, letter
    assert "this start registered" not in letter, letter
    assert projects_registry.get_project(desk.root, "harbour")["working_dir"] == ""
    assert [registry.read_bytes()] == stood, "another act's room keeps every byte: no folder, source or trust of ours"
    assert knowledge.read_knowledge_note(note.address).raw == note.raw and desk.recorded() == {"room:1"}
    # Only a room that appeared while the clone ran leaves that clone behind, and the letter says where.
    left = str(tmp_path / "clones" / "harbour") in letter
    assert left == bool(desk.clones) == ((road, moment) == ("cloned", "creating")), letter


def test_an_independent_start_is_admitted_while_a_claim_waits_for_its_note(desk, monkeypatch):
    note, write, reached = _write(desk.world, "harbour", MARCH), knowledge.write_knowledge_note, threading.Event()
    monkeypatch.setattr(knowledge, "write_knowledge_note", lambda *args, **kwargs: reached.set() or write(*args, **kwargs))
    with knowledge.knowledge_write_lock(note.address.shelf):  # another writer holds the shelf
        desk.send(note=note, workspace="none")
        event = desk.bus.get_nowait()
        assert desk.handle(event)["status"] == "preparing" and reached.wait(WAIT), "its claim has come to the held shelf"
        desk.send("Orchard", workspace="none")
        assert desk.land()["status"] == "scheduled"
        assert [row["project_id"] for row in desk.pending] == ["orchard"]
        assert desk.drained() == [("send_message", "project-start:orchard")]
        # The same event again meets its own reservation: no second preparation, room or write.
        assert desk.handle(event)["status"] == "preparing" and desk.preparing(event) == 1 and desk.bus.empty()

    assert desk.finish()["status"] == "scheduled"
    assert [row["project_id"] for row in desk.pending] == ["orchard", "harbour"]
    assert desk.queued[event["task_id"]] == {"room:1", desk.room()}
    assert desk.drained() == [("send_message", "project-start:harbour")]
    assert desk.handle(event)["replayed"] and desk.bus.empty()


@pytest.mark.parametrize("phase", ["prepared", "admitting"])
def test_a_restart_keeps_the_choice_and_writes_nothing_twice(desk, phase):
    note = _write(desk.world, "harbour", MARCH)
    desk.send(note=note, workspace="none")
    event = desk.bus.get_nowait()
    if phase == "admitting":
        assert desk.handle(event)["status"] == "preparing"
        desk.bus.get(timeout=WAIT)  # the room and its claim are recorded; the process ends before the work is queued
    linked, tid = knowledge.read_knowledge_note(note.address), event["task_id"]

    report = reconcile_promotion_intents(desk.root, protected=set())

    notice = promotion_intent_notice(tid, load_task_result(desk.root, tid))
    assert not desk.pending and knowledge.read_knowledge_note(note.address).raw == linked.raw
    if phase == "prepared":
        assert report == {"not_started": [tid], "held": []} and linked.raw == note.raw
        retry = json.loads(notice.partition("start_task(")[2].rpartition("). Nothing")[0])
        assert retry["claim_note"] == {"topic": "harbour", "expected_revision": note.revision}
        _start_task(desk.turn(), **retry)  # the printed call works as it stands
        assert desk.land()["status"] == "scheduled" and len(desk.pending) == 1
        assert desk.recorded() == {"room:1", desk.room()}
    else:
        assert report == {"not_started": [], "held": [tid]} and "held for reconciliation" in notice
        assert desk.recorded() == {"room:1", desk.room()}
        again = desk.send(note=linked, workspace="none")
        assert f"already registered as {desk.room()}" in again and desk.bus.empty()


@pytest.mark.parametrize("stop, why", [("pool", "closed for this test"), ("twin", "this task already exists"),
                                       ("hand-off", "division by zero"), ("queue", "division by zero")])
def test_a_start_that_stops_after_its_claim_tells_its_sender_what_stands(desk, monkeypatch, stop, why):
    note = _write(desk.world, "harbour", MARCH)
    desk.send(note=note, turn=desk.turn(desk.upload("plan.txt")), workspace="none")
    tid = desk.bus.queue[0]["task_id"]
    if stop == "hand-off":  # its own thread cannot publish the pass after the preparation
        monkeypatch.setattr(events_project_routing, "threading", SimpleNamespace(Thread=ImmediateThread))
        monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: SimpleNamespace(put=lambda _event: 1 / 0))
        assert desk.handle(desk.bus.get_nowait())["status"] == "preparing"
    else:
        if stop == "pool":
            desk.returning = lambda: monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "closed for this test")
        elif stop == "twin":  # another work runs under its id by now
            desk.returning = lambda: desk.ctx.RUNNING.update({tid: {"task": {"id": tid}, "attempt": 1}})
        else:
            desk.ctx.enqueue_task = lambda *_a, **_k: 1 / 0
        desk.land()

    letter, room = desk.letter(), desk.room()
    assert ("did not start" if stop in {"pool", "twin"} else "cannot tell whether task") in letter, letter
    assert why in letter, letter
    assert f"this start registered Project 'harbour' as {room}; note 'harbour' claims {room} (revision " in letter, letter
    assert not desk.pending and desk.recorded() == {"room:1", room}
    # A proved refusal takes its copies away. Where another work may hold that id, or nobody can tell, they stay.
    assert len(desk.copies("plan.txt")) == (0 if stop == "pool" else 1)


@pytest.mark.parametrize("omitted", [None, "", {}, {"topic": "", "expected_revision": " "}])
def test_a_start_without_a_choice_takes_no_preparation_and_touches_no_note(desk, omitted):
    note = _write(desk.world, "harbour", MARCH)
    said = desk.send(claim_note=omitted, workspace="none")
    # Leaving it out says nothing; an empty value it was given is named as ignored.
    assert [line for line in said.splitlines() if line.startswith("claim_note=")] == ([] if omitted is None else [
        f"claim_note={omitted!r} ignored: it names no note, so this start links none"]), said

    event = desk.bus.get_nowait()
    assert "claim_note" not in event and "claim_author" not in event
    assert desk.handle(event)["status"] == "scheduled" and not desk.preparing(event), "admitted in one pass"
    assert desk.drained() == [("send_message", "project-start:harbour")]
    assert knowledge.read_knowledge_note(note.address).raw == note.raw and desk.recorded() == {"room:1"}
    assert not _held(_plan(desk.world, task=desk.pending[0])), "a note is held only where its claims say so"
