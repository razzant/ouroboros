"""A Plan session seat under a managed deployment runs on the work engine, which never reaches this computer's task
store: each source it reads by file (a paged turn, the room snapshot, a retained exhibit) gets a copy in the task's
``plan-sources`` session scratch under the staging root, or the seat is told why there is none, before anything is
sent. The task's own file stays where every other reader finds it. The work domain is a double at its boundary
(``managed``, the scratch allocation, ``import_tree``); behind it runs the chain a delegate's managed inputs take
(``delegate_readonly_inputs._work_delivery``)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store, work_domain, workspace_preflight
from ouroboros.artifacts import store_actor_source_bytes, task_artifact_dir_path
from ouroboros.dialogue_evidence import read_room_source
from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation
from ouroboros.review_session_preparation import PLAN_SOURCES_KEY, prepare_review_session_request
from ouroboros.subagents import delegated_run_shape
from ouroboros.tools import plan_dialogue, plan_packet
from ouroboros.tools.plan_evidence import own_source_retention

TASK = "t-plan"
QUESTION = "Ж" * 11_000  # longer than the engine's whole turn text below: the prompt pages
SNAPSHOT = "".join(json.dumps(row) + "\n" for row in (
    {"chat_id": 7, "label": "Room", "rows": 2, "coverage": {}},
    {"stream": "chat", "author": "owner", "ts": "2026-12-17T10:00:00Z", "text": "Keep the agreed outline"},
    {"stream": "chat", "author": "ouroboros", "ts": "2026-12-17T10:01:00Z", "text": "Noted"}))


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A managed deployment at its boundary: the session scratch the work domain allocates, unpacked as written."""
    folder = tmp_path / "work" / "staging" / "scratch" / "obs-fixture" / "w"
    folder.mkdir(parents=True)
    owners = []

    def scratch(owner, execution, private=False):
        owners.append(pathlib.Path(owner))
        return folder

    def import_tree(destination, members):
        for rel, data, _mode in members:
            target = pathlib.Path(destination) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bytes(data))

    monkeypatch.setattr(work_domain, "managed", lambda: True)
    monkeypatch.setattr(workspace_preflight, "_session_scratch", scratch)
    monkeypatch.setattr(work_domain, "import_tree", import_tree)
    return SimpleNamespace(folder=folder, owners=owners)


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


def test_a_paged_plan_turn_is_read_from_its_copy_where_the_work_engine_runs(tmp_path, work):
    root, data, facts, request = _page(tmp_path)
    source = facts["turn_sources"]["prompt"]
    page = task_artifact_dir_path(data, TASK) / source["path"]  # the task keeps the exact source
    placed = pathlib.Path(source["work_copy"])
    assert placed.parent.parent == work.folder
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


def test_a_managed_session_reads_the_room_and_exhibits_from_their_copies(tmp_path, work):
    data, project = tmp_path / "data", tmp_path / "project"
    project.mkdir()
    manifest, exhibit = _manifest(data)
    copied = plan_dialogue.session_copies(data, TASK, manifest, str(project))
    own, row = copied["own_dialogue"], copied["attached"][0]
    snapshot, retained = pathlib.Path(own["session_file"]), pathlib.Path(row["session_file"])
    assert snapshot.read_bytes() == SNAPSHOT.encode("utf-8") and retained.read_bytes() == exhibit
    assert snapshot.parent.parent == retained.parent.parent == work.folder and snapshot.parent != retained.parent
    assert (snapshot.name, retained.name) == (pathlib.PurePosixPath(own["source_ref"]["path"]).name,
                                              pathlib.PurePosixPath(row["ref"]["path"]).name)
    # This computer's address stays what other readers name; the caller's manifest is left as it was.
    assert own["file"] == manifest["own_dialogue"]["file"] and "session_file" not in manifest["own_dialogue"]
    _conversation, section, _facts = plan_dialogue.RoomReading(own).view(0)
    assert f"a session reads `{snapshot}`;" in section and own["file"] not in section
    assert f"Read `{retained}` if reachable in your session" in plan_packet.render_evidence(copied, delivery="session")
    assert f"ask for ranges of `{row['file']}`" in plan_packet.render_evidence(copied, delivery="packet")
    assert not any(project.iterdir())


def test_a_source_the_work_engine_cannot_get_is_named_never_offered_as_read(tmp_path, work, monkeypatch):
    def unpack(destination, members):
        raise work_domain.WorkDomainRefused("this deployment's execution domain names no staging_root")

    monkeypatch.setattr(work_domain, "import_tree", unpack)
    data = tmp_path / "data"
    manifest, _exhibit = _manifest(data)
    copied = plan_dialogue.session_copies(data, TASK, manifest, str(tmp_path / "project"))
    own, row = copied["own_dialogue"], copied["attached"][0]
    assert "session_file" not in own and "session_file" not in row
    assert "staging_root" in own["session_gap"] and "staging_root" in row["session_gap"]
    _conversation, section, _facts = plan_dialogue.RoomReading(own).view(0)
    assert "a session cannot reach it (" in section and own["file"] not in section
    told = plan_packet.render_evidence(copied, delivery="session")
    assert "Not in your session (" in told and "staging_root" in told and "if reachable" not in told


def test_a_copy_carries_the_verified_stored_bytes_and_a_changed_source_is_named(tmp_path, work):
    data = tmp_path / "data"
    manifest, _exhibit = _manifest(data)
    manifest["own_dialogue"] = {**manifest["own_dialogue"], "text": "not the recorded snapshot"}
    pathlib.Path(manifest["attached"][0]["file"]).write_bytes(b"changed after it was retained\n")
    copied = plan_dialogue.session_copies(data, TASK, manifest, str(tmp_path / "project"))
    own, row = copied["own_dialogue"], copied["attached"][0]
    assert pathlib.Path(own["session_file"]).read_bytes() == SNAPSHOT.encode("utf-8")  # the store's, not the text
    assert "session_file" not in row and "verification" in row["session_gap"]
    assert "Not in your session (" in plan_packet.render_evidence(copied, delivery="session")


def test_unmanaged_or_without_a_session_seat_nothing_is_copied(tmp_path, monkeypatch):
    data = tmp_path / "data"
    manifest, _exhibit = _manifest(data)
    assert plan_dialogue.session_copies(data, TASK, manifest, str(tmp_path / "project")) is manifest
    root, data, facts, request = _page(tmp_path)  # unmanaged: the session reads the task's own file
    source = facts["turn_sources"]["prompt"]
    assert "work_copy" not in source
    assert f"Read the file `{task_artifact_dir_path(data, TASK) / source['path']}` with your" in request["prompt"]
    monkeypatch.setattr(work_domain, "managed", lambda: True)
    monkeypatch.setattr(work_domain, "import_tree", lambda *args: pytest.fail("no session seat reads these files"))
    assert plan_dialogue.session_copies(data, TASK, manifest, "") is manifest


def test_a_plan_capture_keeps_the_exact_text_without_decoding_it_back(tmp_path):
    dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "text": "Keep this premise"})
    whole, plan = read_room_source(tmp_path, 1), read_room_source(tmp_path, 1, with_rows=False)
    assert (plan["text"], plan["sha256"], plan["bytes"]) == (whole["text"], whole["sha256"], whole["bytes"])
    assert whole["rows"] == [json.loads(line) for line in whole["text"].split("\n")[1:-1]]
    assert plan["rows"] == len(whole["rows"]) == 1  # the header's count, not a second decoded copy of the room
    unqualified = plan_dialogue.plan_chat_reader(tmp_path, TASK)("1")
    assert unqualified["text"] == whole["text"] and unqualified["rows"] == 1
