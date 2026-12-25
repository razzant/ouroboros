"""A Plan session seat under a managed deployment runs on the work engine, which never reaches this computer's task
store: each source it reads by file (a paged turn, the room snapshot, a retained exhibit a read-only seat reads, a
body plan's books) gets a copy in the task's ``plan-sources`` session scratch under the staging root, each distinct
file once in one placement per admitted ask and only for the session seats it sends, or the seat is told why there is
none, in words naming no path of this computer, before anything is sent. A start the executor refused before it ran
is such a gap; a Stop is not. The task's own file stays where every other reader finds it. The work domain is a double
at its boundary (``managed``, the scratch allocation, ``import_tree``); behind it runs the chain a delegate's managed
inputs take (``delegate_readonly_inputs._work_delivery``)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros import (
    dialogue_store,
    execution_domain,
    plan_record,
    work_domain,
    workspace_executor,
    workspace_preflight,
)
from ouroboros.artifacts import store_actor_source_bytes, task_artifact_dir_path
from ouroboros.dialogue_evidence import read_room_source
from ouroboros.review_execution import ReviewRouteKind, ReviewRouteUnavailable, SessionInvocation
from ouroboros.review_session_preparation import PLAN_SOURCES_KEY, plan_work_copy, prepare_review_session_request
from ouroboros.review_substrate import ReviewSlot
from ouroboros.subagents import delegated_run_shape
from ouroboros.tools import plan_ask, plan_dialogue, plan_packet
from ouroboros.tools.plan_evidence import own_source_retention
from ouroboros.tools.shell_process import CommandAdmissionClosed
from tests._plan_harness import _slots
from tests._plan_harness import harness as _plan_harness
from tests._plan_tool_calls import _write

harness = _plan_harness  # the Plan fixture, for the asks below

TASK = "t-plan"
QUESTION = "Ж" * 11_000  # longer than the engine's whole turn text below: the prompt pages
SNAPSHOT = "".join(json.dumps(row) + "\n" for row in (
    {"chat_id": 7, "label": "Room", "rows": 2, "coverage": {}},
    {"stream": "chat", "author": "owner", "ts": "2026-12-17T10:00:00Z", "text": "Keep the agreed outline"},
    {"stream": "chat", "author": "ouroboros", "ts": "2026-12-17T10:01:00Z", "text": "Noted"}))
# The seats an ask may hold: a read-only session reads exhibits by file; a writable one gets them through its own
# checking instructions (``plan_packet.evidence_delivery``); an API seat reads its packet.
READER = SimpleNamespace(route=ReviewRouteKind.AGENT_SESSION, session_access="readonly")
WRITER = SimpleNamespace(route=ReviewRouteKind.AGENT_SESSION, session_access="workspace_write")
API = SimpleNamespace(route=ReviewRouteKind.API_CHAT)
# What a seat is told when the executor refused its copy: the reason, never the error's own text, which may name a path
# of this computer (its log keeps it).
REFUSED = "no copy where the work engine reads: the work engine refused the copy before starting it (WorkDomainRefused)"


def test_a_managed_session_reads_the_asks_own_books_from_their_copies(monkeypatch, tmp_path):
    """Neon: a managed body plan's session seat carried both books inline (807 KB), so under an unknown window's
    400 000 ceiling none of the recent conversation fit. It reads the copies of the ask's one capture placed where the
    work engine runs, as a retrieving seat reads the serving checkout, and DESIGN's map names that copy. While a copy is
    missing the books stay inline (its transport pages them) and no file of the serving checkout is named for reading.
    Packet and native seats keep their prompts."""
    from ouroboros.tools.plan_ask import StablePrompts
    from ouroboros.tools.plan_body_pack import body_governance

    design = "# DESIGN\n\n## Room\n\nplain\n"
    files = {"BIBLE.md": "Exact constitution\n", "docs/DESIGN.md": design,
             "docs/ARCHITECTURE.md": "# Body\n\nThe map.\n\n## Chapters\n\n- [1. Runtime](architecture/01-runtime.md)\n",
             "docs/architecture/01-runtime.md": "# 1. Runtime\n\nThe loop.\n\n## Parts\n\nThe needed chapter.\n",
             "docs/DEVELOPMENT.md": "# Change\n\nHow.\n\n## Chapters\n\n- [Naming](development/01-naming.md)\n",
             "docs/development/01-naming.md": "# Naming\n\nPlain names.\n\n## Rule\n\nThe needed rule.\n",
             "ouroboros/domains.toml": ('[domains]\nD01 = "Core"\n\n[references]\nD01 = ["docs/architecture/01-runtime.md"]\n'
                                        '"prompts/" = ["docs/development/01-naming.md"]\n\n[modules]\n"ouroboros/loop.py" = "D01"\n')}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8", newline="\n")
    pack = body_governance(tmp_path, lambda root, path: (root / path).read_text(encoding="utf-8"),
                           ["ouroboros/loop.py", "prompts/SYSTEM.md"])
    prompts, books = StablePrompts("ROW", pack), pack.books()
    assert set(books) == {"BIBLE.md", "ARCHITECTURE.md", "DEVELOPMENT.md", "DESIGN.md"}
    assert b"The needed chapter." in books["ARCHITECTURE.md"] and b"The needed rule." in books["DEVELOPMENT.md"]
    placed = {name: f"/staging/scratch/obs-1/w/0123456789abcdef/{name}" for name in books}
    read = prompts.work_engine(placed)
    assert "MANDATORY FULL READS" in read and f"- `{placed['BIBLE.md']}`: the constitution\n" in read
    assert f"- `{placed['ARCHITECTURE.md']}`, chapter \"1. Runtime\": owns 1 of the declared files\n" in read
    assert f"- `{placed['DEVELOPMENT.md']}`, chapter \"Naming\": owns 1 of the declared files\n" in read  # each in its own book
    assert f"Source: {placed['DESIGN.md']}." in read and "- Room — lines 3-5" in read  # the map of the copy it opens
    assert not any(text in read for text in ("Exact constitution", "The needed chapter.", str(tmp_path)))
    assert 'root="system_repo"' not in read + prompts.retrieving()  # a hosted session has no such tool
    for missing in ("DESIGN.md", "DEVELOPMENT.md", "BIBLE.md"):
        inline = prompts.work_engine({name: path for name, path in placed.items() if name != missing})
        assert all(text in inline for text in ("Exact constitution", "The needed chapter.", "The needed rule.", "attached DESIGN"))
        assert "MANDATORY FULL READS" not in inline and "Navigation only." in inline
        assert str(tmp_path) not in inline and "/staging/" not in inline
    assert f"`{tmp_path / 'BIBLE.md'}`" in prompts.retrieving() and "Exact constitution" in prompts.packet()


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A managed deployment at its boundary: the session scratch the work domain allocates, unpacked as written."""
    folder = tmp_path / "work" / "staging" / "scratch" / "obs-fixture" / "w"
    folder.mkdir(parents=True)
    owners, imports = [], []

    def scratch(owner, execution, private=False):
        owners.append(pathlib.Path(owner))
        return folder

    def import_tree(destination, members):
        imports.append(sorted(rel for rel, _data, _mode in members))
        for rel, data, _mode in members:
            target = pathlib.Path(destination) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bytes(data))

    monkeypatch.setattr(work_domain, "managed", lambda: True)
    monkeypatch.setattr(workspace_preflight, "_session_scratch", scratch)
    monkeypatch.setattr(work_domain, "import_tree", import_tree)
    return SimpleNamespace(folder=folder, owners=owners, imports=imports)


def _page(tmp_path):
    """One read-only plan seat's thread turn whose question exceeds the engine's declared turn text."""
    root, data, facts = tmp_path / "project", tmp_path / "data", {}
    root.mkdir(exist_ok=True)
    invocation = SessionInvocation(task_id=TASK, surface="plan_review", slot_id="s", timeout_sec=90, access="readonly",
                                   use_thread=True, instructions="Read the plan.", source_delivery=facts)
    route = SimpleNamespace(route_id="test-harness", model="model", effort="", profile_id="")
    request = prepare_review_session_request(
        invocation, route, prompt=QUESTION, root=str(root), thread_id="thread", schema_asked=False, source_root=data,
        shape=delegated_run_shape(False, "readonly"), input_limit={"prompt_budget": 5_000})
    return root, data, facts, request


def _manifest(data):
    """An ask's room snapshot and one exhibit retained behind its preview, as the ask's preparation holds them."""
    raw = SNAPSHOT.encode("utf-8")
    ref = store_actor_source_bytes(data, TASK, category="context_checkpoints", source_id="plan-dialogue-7",
                                   data=raw, extension="jsonl", loose=True)
    own = plan_dialogue._source_view(data, TASK, {
        "chat_id": 7, "label": "Room", "captured_at": "2026-12-17T10:02:00Z", "coverage": {},
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "text": SNAPSHOT}, ref)
    exhibit = b"common line\n" * 50 + b"the retained tail\n"
    held = own_source_retention(data, TASK)(exhibit)
    row = {"locator": "app/exhibit.txt", "kind": "path", "sha256": hashlib.sha256(exhibit).hexdigest(),
           "bytes": len(exhibit), "attached_bytes": 120, "text": exhibit[:120].decode(), **held}
    return {"declared": ["app/exhibit.txt"], "attached": [row], "omissions": [], "own_dialogue": own}, exhibit


def _refused_by_the_executor(monkeypatch):
    """The executor's own ``network: none`` check went unanswered (``docker inspect`` timed out) before the unpack's
    start: ``execution_domain._network_none`` refuses it, marked as nothing started (``attached_launch``)."""
    def inspect(container_name):
        raise subprocess.TimeoutExpired(["docker", "inspect", container_name], 10)

    def unpack(destination, members):
        execution_domain._network_none(SimpleNamespace(container_name="work-1"))

    monkeypatch.setattr(workspace_executor, "_assert_docker_network_none", inspect)
    monkeypatch.setattr(work_domain, "import_tree", unpack)


def test_a_paged_plan_turn_is_read_from_its_copy_where_the_work_engine_runs(tmp_path, work):
    root, data, facts, request = _page(tmp_path)
    source = facts["turn_sources"]["prompt"]
    page = task_artifact_dir_path(data, TASK) / source["path"]  # the task keeps the exact source
    placed = pathlib.Path(source["work_copy"])
    assert placed.parent.parent == work.folder and work.imports == [[f"{placed.parent.name}/{placed.name}"]]
    assert placed.name == page.name == f"review-turn-prompt-{source['sha256']}.txt"
    assert placed.read_bytes() == page.read_bytes() == QUESTION.encode("utf-8")
    assert f"Read the file `{placed}` with your file tools" in request["prompt"] and str(page) not in request["prompt"]
    owner = data / "task_drives" / TASK / "session_scratch_owners" / PLAN_SOURCES_KEY
    note = json.loads((data / "state" / "session_scratch" / TASK / f"{PLAN_SOURCES_KEY}.json").read_text("utf-8"))
    assert owner.is_dir() and work.owners == [owner.resolve()] and pathlib.Path(note["owner"]) == owner.resolve()
    assert not any(root.iterdir())
    _root, _data, again, _request = _page(tmp_path)  # another seat's or turn's page: its own folder, none rewritten
    later = pathlib.Path(again["turn_sources"]["prompt"]["work_copy"])
    assert later.parent != placed.parent and later.read_bytes() == placed.read_bytes()


@pytest.mark.parametrize("failure", [
    work_domain.WorkDomainRefused("this deployment's execution domain names no staging_root"),
    work_domain.WorkDomainUnsettled("the work domain's unpack: exit unconfirmed"),
    subprocess.TimeoutExpired(["tar"], 5),
], ids=["refused", "unsettled", "timed-out"])
def test_a_page_the_work_engine_cannot_get_refuses_its_seat_before_any_send(tmp_path, work, monkeypatch, failure):
    def unpack(destination, members):
        raise failure

    monkeypatch.setattr(work_domain, "import_tree", unpack)
    with pytest.raises(ReviewRouteUnavailable) as refused:
        _page(tmp_path)
    assert refused.value.code == "degraded_source_unreachable"
    assert "where the work engine reads it" in str(refused.value)


def test_a_start_the_executor_refused_is_a_refused_copy_never_a_crash(tmp_path, work, monkeypatch):
    """R3: an unanswered ``network: none`` check raised a plain ``RuntimeError`` (marked ``process_not_started``)
    through the copy, which no caller expected. It is the work domain's typed refusal: the optional room and exhibit
    copies become named gaps while the ask goes on for every seat (a packet seat reads as before), and a page refuses
    its seat before any send."""
    _refused_by_the_executor(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    with pytest.raises(work_domain.WorkDomainRefused) as refused:
        plan_work_copy(tmp_path / "data", TASK, project, {"a.txt": b"a"})
    cause = refused.value.__cause__
    assert type(cause) is RuntimeError and cause.process_not_started is True  # the executor's own refusal, kept
    assert "could not be checked (TimeoutExpired); nothing was started" in str(cause)
    assert isinstance(cause.__cause__, subprocess.TimeoutExpired)
    data = tmp_path / "data"
    manifest, _exhibit = _manifest(data)
    copied, books = plan_dialogue.session_copies(data, TASK, manifest, str(project), [READER, API], {"BIBLE.md": b"B"})
    own, row = copied["own_dialogue"], copied["attached"][0]
    assert "session_file" not in own and "session_file" not in row and books == {}  # a book unplaced stays inline
    assert own["session_gap"] == row["session_gap"] == REFUSED
    assert own["file"] == manifest["own_dialogue"]["file"]
    assert f"ask for ranges of `{row['file']}`" in plan_packet.render_evidence(copied, delivery="packet")
    with pytest.raises(ReviewRouteUnavailable) as page:
        _page(tmp_path)
    assert page.value.code == "degraded_source_unreachable" and "WorkDomainRefused" in str(page.value)


@pytest.mark.parametrize("failure", [
    CommandAdmissionClosed("Stop closed this work-domain command before it started"),
    RuntimeError("a failure nothing marked as not started"),
], ids=["stop", "unmarked"])
def test_a_stop_or_an_unmarked_failure_passes_through_the_copy_as_it_is(tmp_path, work, monkeypatch, failure):
    def unpack(destination, members):
        raise failure

    monkeypatch.setattr(work_domain, "import_tree", unpack)
    data = tmp_path / "data"
    manifest, _exhibit = _manifest(data)
    with pytest.raises(RuntimeError) as copied:
        plan_dialogue.session_copies(data, TASK, manifest, str(tmp_path / "project"), [READER])
    assert copied.value is failure
    with pytest.raises(RuntimeError) as paged:
        _page(tmp_path)
    assert paged.value is failure


def test_a_managed_session_reads_the_room_and_exhibits_from_their_copies(tmp_path, work):
    data, project = tmp_path / "data", tmp_path / "project"
    project.mkdir()
    manifest, exhibit = _manifest(data)
    copied, books = plan_dialogue.session_copies(data, TASK, manifest, str(project), [READER])
    own, row = copied["own_dialogue"], copied["attached"][0]
    snapshot, retained = pathlib.Path(own["session_file"]), pathlib.Path(row["session_file"])
    assert books == {}  # an ordinary plan places no book
    assert snapshot.read_bytes() == SNAPSHOT.encode("utf-8") and retained.read_bytes() == exhibit
    assert snapshot.parent == retained.parent and snapshot.parent.parent == work.folder  # the ask's one placement
    assert work.imports == [sorted(f"{snapshot.parent.name}/{path.name}" for path in (snapshot, retained))]
    assert (snapshot.name, retained.name) == (pathlib.PurePosixPath(own["source_ref"]["path"]).name,
                                              pathlib.PurePosixPath(row["ref"]["path"]).name)
    # This computer's address stays what other readers name; the caller's manifest is left as it was.
    assert own["file"] == manifest["own_dialogue"]["file"] and "session_file" not in manifest["own_dialogue"]
    _conversation, section, _facts = plan_dialogue.RoomReading(own, managed=True).view(0)
    assert f"a session reads `{snapshot}`;" in section and own["file"] not in section
    # Before its copy is placed (a preview, the seats an ask was admitted with) a managed session is named none.
    _conversation, before, _facts = plan_dialogue.RoomReading(manifest["own_dialogue"], managed=True).view(0)
    assert "a session reads a copy placed where the work engine runs when the ask is sent;" in before
    assert own["file"] not in before
    assert f"Read `{retained}` if reachable in your session" in plan_packet.render_evidence(copied, delivery="session")
    assert f"ask for ranges of `{row['file']}`" in plan_packet.render_evidence(copied, delivery="packet")
    assert not any(project.iterdir())


def test_an_ask_copies_each_distinct_file_once_and_only_what_its_seats_read_by_file(tmp_path, work):
    data = tmp_path / "data"
    manifest, _exhibit = _manifest(data)
    twice = {**manifest, "attached": [manifest["attached"][0], {**manifest["attached"][0], "locator": "app/again.txt"}]}
    copied, _books = plan_dialogue.session_copies(data, TASK, twice, str(tmp_path / "project"), [READER, WRITER, API])
    first, second = copied["attached"]
    assert first["session_file"] == second["session_file"]  # the same retained bytes carry one name: one copy
    assert len(work.imports) == 1 and len(work.imports[0]) == 2  # the room and that exhibit, in one import
    # A writable seat reads exhibits through its own checking instructions: only the room is copied for it, and a body
    # plan's books go in the same import, each named where it was placed.
    work.imports.clear()
    books = {"BIBLE.md": b"Exact constitution", "ARCHITECTURE.md": b"The assembled chapters",
             "DESIGN.md": b"# DESIGN\n"}
    writers, placed = plan_dialogue.session_copies(data, TASK, twice, str(tmp_path / "project"), [WRITER, API], books)
    snapshot = pathlib.Path(writers["own_dialogue"]["session_file"])
    assert writers["attached"] == twice["attached"]
    assert work.imports == [sorted(f"{snapshot.parent.name}/{name}" for name in (snapshot.name, *books))]
    assert {name: pathlib.Path(path).read_bytes() for name, path in placed.items()} == books
    assert {pathlib.Path(path).parent for path in placed.values()} == {snapshot.parent}


def test_a_source_the_work_engine_cannot_get_is_named_never_offered_as_read(tmp_path, work, monkeypatch):
    """The seat is told why it has no copy in words naming no path of this computer: neither its own file, which it
    cannot reach, nor the service path the refusal's text holds."""
    def unpack(destination, members):
        raise work_domain.WorkDomainRefused(f"{tmp_path / 'staging'} is not mapped into the work domain; "
                                            "nothing was started")

    monkeypatch.setattr(work_domain, "import_tree", unpack)
    data = tmp_path / "data"
    manifest, _exhibit = _manifest(data)
    copied, _books = plan_dialogue.session_copies(data, TASK, manifest, str(tmp_path / "project"), [READER])
    own, row = copied["own_dialogue"], copied["attached"][0]
    assert "session_file" not in own and "session_file" not in row
    assert own["session_gap"] == row["session_gap"] == REFUSED
    _conversation, section, _facts = plan_dialogue.RoomReading(own, managed=True).view(0)
    assert f"a session cannot reach it ({REFUSED})" in section and str(tmp_path) not in section
    told = plan_packet.render_evidence(copied, delivery="session")
    assert f"Not in your session ({REFUSED}): ask for ranges of it" in told and "if reachable" not in told
    assert str(tmp_path) not in told


def test_a_seat_without_its_room_copy_is_named_no_file_it_cannot_reach(tmp_path, monkeypatch):
    from ouroboros import model_slots
    from ouroboros.tools.plan_packet import PLAN_REPLY_CONTRACT

    real = model_slots.model_role_option_with_owner  # no window is known for this seat
    monkeypatch.setattr(model_slots, "model_role_option_with_owner", lambda key, role, **k: (
        (0, role) if key == model_slots.MODEL_CONTEXT_WINDOWS_KEY else real(key, role, **k)))
    manifest, _exhibit = _manifest(tmp_path / "data")
    own = manifest["own_dialogue"]
    seat = ReviewSlot(slot_id="seat", model="fixture-model", effort="high", role_hint="plan reviewer",
                      route=ReviewRouteKind.AGENT_SESSION, session_target="cursor=fixture-model")

    def delivered(room, *, managed=False):
        return plan_dialogue.dialogue_slot_inputs(
            [seat], system_prompt="g", user_content="plan", session_task="plan", slot_messages={},
            manifest={**manifest, "own_dialogue": room}, native_mandatory_chars=4, session_root=str(tmp_path),
            task_id=TASK, output_contract=PLAN_REPLY_CONTRACT,
            room=plan_dialogue.RoomReading(room, managed=managed))["dialogue_delivery"]["seat"]

    copy = "/staging/scratch/obs-1/w/0123456789abcdef/room.jsonl"
    assert delivered(own)["file"] == own["file"]  # unmanaged: the session reads the task's own file
    assert delivered(own, managed=True)["file"] == ""  # managed, before its copy is placed: none yet
    assert delivered({**own, "session_file": copy}, managed=True)["file"] == copy
    missing = delivered({**own, "session_gap": REFUSED}, managed=True)
    assert missing["file"] == "" and missing["session_gap"] == REFUSED


def test_a_copy_carries_the_verified_stored_bytes_and_a_changed_source_is_named(tmp_path, work):
    data = tmp_path / "data"
    manifest, _exhibit = _manifest(data)
    manifest["own_dialogue"] = {**manifest["own_dialogue"], "text": "not the recorded snapshot"}
    pathlib.Path(manifest["attached"][0]["file"]).write_bytes(b"changed after it was retained\n")
    copied, _books = plan_dialogue.session_copies(data, TASK, manifest, str(tmp_path / "project"), [READER])
    own, row = copied["own_dialogue"], copied["attached"][0]
    assert pathlib.Path(own["session_file"]).read_bytes() == SNAPSHOT.encode("utf-8")  # the store's, not the text
    assert "session_file" not in row
    assert row["session_gap"].startswith(
        "no copy where the work engine reads: its retained source no longer verifies (")
    assert "Not in your session (" in plan_packet.render_evidence(copied, delivery="session")


def test_a_task_id_no_drive_folder_may_carry_is_refused_before_anything_is_placed(tmp_path, work):
    data = tmp_path / "data"
    with pytest.raises(ValueError, match="task_id must match"):
        plan_work_copy(data, "plan review", tmp_path / "project", {"a.txt": b"a"})
    assert not data.exists() and work.owners == [] and work.imports == []


def test_unmanaged_or_without_a_session_seat_nothing_is_copied(tmp_path, monkeypatch):
    data = tmp_path / "data"
    manifest, _exhibit = _manifest(data)
    copied, books = plan_dialogue.session_copies(data, TASK, manifest, str(tmp_path / "project"), [READER],
                                                 {"BIBLE.md": b"B"})
    assert copied is manifest and books == {}
    root, data, facts, request = _page(tmp_path)  # unmanaged: the session reads the task's own file
    source = facts["turn_sources"]["prompt"]
    assert "work_copy" not in source
    assert f"Read the file `{task_artifact_dir_path(data, TASK) / source['path']}` with your" in request["prompt"]
    monkeypatch.setattr(work_domain, "managed", lambda: True)
    monkeypatch.setattr(work_domain, "import_tree", lambda *args: pytest.fail("no session seat reads these files"))
    for slots in ([API], []):
        copied, books = plan_dialogue.session_copies(data, TASK, manifest, str(tmp_path / "project"), slots,
                                                     {"BIBLE.md": b"B"})
        assert copied is manifest and books == {}


def test_a_plan_capture_keeps_the_exact_text_without_decoding_it_back(tmp_path):
    dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "text": "Keep this premise"})
    whole, plan = read_room_source(tmp_path, 1), read_room_source(tmp_path, 1, with_rows=False)
    assert (plan["text"], plan["sha256"], plan["bytes"]) == (whole["text"], whole["sha256"], whole["bytes"])
    assert whole["rows"] == [json.loads(line) for line in whole["text"].split("\n")[1:-1]]
    assert plan["rows"] == len(whole["rows"]) == 1  # the header's count, not a second decoded copy of the room
    unqualified = plan_dialogue.plan_chat_reader(tmp_path, TASK)("1")
    assert unqualified["text"] == whole["text"] and unqualified["rows"] == 1


# ---------------------------------------------------------------- copies belong to an admitted ask's session seats

SPENT = {"sess1": {"failure_code": "subscription_window_exhausted", "reset_at": "2030-01-02T00:00:00+00:00"}}


def _managed_room(harness, monkeypatch, *, health=None, **ctx_options):
    """An API seat and a read-only session seat over a room holding one conversation row, the lanes' health as given."""
    monkeypatch.setattr("ouroboros.tools.plan_review_runtime.plan_panel_health_snapshot",
                        lambda _slots: dict(health or {}))
    harness.state["slots"] = _slots(("api1", "m/a"), ("sess1", "cursor=grok", "session"))
    ctx = harness.make_ctx(**ctx_options)
    ctx.current_chat_id = 1
    dialogue_store.append(harness.drive, "chat", {"direction": "in", "chat_id": 1, "ts": "2026-12-17T10:00:00Z",
                                                  "text": "Keep the agreed outline"})
    return ctx


def _prepared(harness, ctx, *, attach=(), **options):
    return plan_ask.prepare_ask(ctx, record=plan_record.empty_record(), revision=None, ask="council", message="Look.",
                                attach=list(attach), reviewer_effort="", state_root=harness.drive, task_id="task-1", **options)


def test_an_ask_that_sends_no_session_places_no_copy(harness, work, monkeypatch):
    """R4 (Astra): the room and the exhibits were copied where the work engine reads them before assembly, lane health
    and the budget, so a refused ask left a work copy no seat would read. A refused ask places none, nor does one whose
    session seat is spent while its healthy API seat goes alone."""
    sub = harness.install({})
    ctx = _managed_room(harness, monkeypatch)
    with monkeypatch.context() as refused:
        refused.setattr("ouroboros.tools.review_helpers.review_wave_budget_gate", lambda *_a, **_k: {
            "binding_axis": "global", "remaining_usd": 0.0, "estimated_wave_usd": 1.0, "global_limit_usd": 5.0,
            "global_known_usd": 5.0})
        text, _result = _write(ctx, ask="council")
    assert "PLAN_ASK_SKIPPED_BUDGET" in text and sub.calls == []
    assert work.imports == [] and work.owners == []
    monkeypatch.setattr("ouroboros.tools.plan_review_runtime.plan_panel_health_snapshot", lambda _slots: dict(SPENT))
    _write(ctx, ask="council")
    assert [slot.slot_id for slot in sub.calls[0]["slots"]] == ["api1"]
    assert work.imports == [] and work.owners == []
    assert not (harness.drive / "task_drives" / "task-1" / "session_scratch_owners" / PLAN_SOURCES_KEY).exists()


def test_an_admitted_ask_places_the_copy_its_session_reads_and_a_preview_places_none(harness, work, monkeypatch):
    """A preview puts no service file address in the session brief. The admitted ask stages the room and exhibit
    together and fits the session against their addresses; the API seat keeps its delivery and admission request."""
    ctx = _managed_room(harness, monkeypatch)
    # Both captures include their time in the API request. Vary only the session placement.
    monkeypatch.setattr("ouroboros.dialogue_evidence.utc_now_iso", lambda: "2026-12-17T10:01:00Z")
    exhibit = b"Opening of the exhibit.\n" * 2_000 + b"Retained tail.\n"  # exceeds the 40,000-byte inline bound
    (harness.workspace / "notes.md").write_bytes(exhibit)
    preview = _prepared(harness, ctx, attach=["notes.md"], place_copies=False)
    assert work.imports == [] and work.owners == []
    sent = _prepared(harness, ctx, attach=["notes.md"])
    [members] = work.imports
    own = sent.manifest["own_dialogue"]
    [row] = sent.manifest["attached"]
    placed, placed_exhibit = own["session_file"], row["session_file"]
    assert set(members) == {pathlib.Path(path).relative_to(work.folder).as_posix() for path in (placed, placed_exhibit)}
    assert hashlib.sha256(pathlib.Path(placed).read_bytes()).hexdigest() == own["sha256"]
    assert pathlib.Path(placed_exhibit).read_bytes() == exhibit
    session, before = sent.delivery["slot_session_tasks"]["sess1"], preview.delivery["slot_session_tasks"]["sess1"]
    assert f"a session reads `{placed}`;" in session and "Keep the agreed outline" in session
    assert "a session reads a copy placed where the work engine runs when the ask is sent;" in before
    assert own["file"] not in session and own["file"] not in before
    assert f"Read `{placed_exhibit}` if reachable in your session" in session
    assert "Work-engine copy pending" in before and "Opening of the exhibit." in before
    assert "Retained tail." not in before and "Retained tail." not in session
    assert all(path not in before for path in (row["file"], placed_exhibit))
    assert row["file"] not in session
    assert sent.delivery["dialogue_delivery"]["sess1"]["file"] == placed
    assert preview.delivery["dialogue_delivery"]["sess1"]["file"] == ""
    for key in ("slot_messages", "slot_prompt_chars", "dialogue_delivery"):
        assert sent.delivery[key]["api1"] == preview.delivery[key]["api1"], key
    assert sent.delivery["request_policy"] == preview.delivery["request_policy"]
    assert placed not in json.dumps(sent.delivery["slot_messages"]["api1"])


def test_a_body_plans_session_reads_its_books_from_the_room_copys_placement(harness, work, monkeypatch):
    """Neon, through the ask: the session seat of an admitted body plan reads BIBLE and the composed Architecture from
    copies placed in the room's one import, never inline or at the serving checkout; its API seat keeps them inline."""
    ctx = _managed_room(harness, monkeypatch, active_workspace=False)
    ctx.task_contract["context_requires_self_body_docs"] = True
    preview = _prepared(harness, ctx, place_copies=False)
    before = preview.delivery["slot_session_tasks"]["sess1"]
    assert "## BIBLE.md (constitution" in before and "## `docs/ARCHITECTURE.md`: the whole book" in before
    assert work.imports == [] and work.owners == []
    sent = _prepared(harness, ctx)
    [members] = work.imports
    placed = {pathlib.PurePosixPath(member).name: str(work.folder / member) for member in members}
    assert sent.body and {"BIBLE.md", "ARCHITECTURE.md"} < set(placed) and len(placed) == 3  # the books and the room
    assert pathlib.Path(placed["BIBLE.md"]).read_bytes() == (harness.system / "BIBLE.md").read_bytes()
    session = sent.delivery["slot_session_tasks"]["sess1"]
    assert "own body) — MANDATORY FULL READS" in session and "## BIBLE.md (constitution" not in session
    assert f"`{placed['BIBLE.md']}`" in session and f"`{placed['ARCHITECTURE.md']}`" in session
    serving = str(sent.system_root / "BIBLE.md")  # what a native seat on this computer reads
    assert f"`{serving}`" in sent.session_prompt and serving not in session and "Keep the agreed outline" in session
    assert "## BIBLE.md (constitution" in sent.system_prompt
