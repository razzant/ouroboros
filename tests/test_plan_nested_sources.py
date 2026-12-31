"""Plan readings over genuine Git projects (#4195); no model is called and the engine is a double at its boundary."""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import claudexor_daemon
from ouroboros import review_checking as rc
from ouroboros.config import CLAUDEXOR_DELEGATED_WORKSPACE_ROOT_MIN_VERSION
from ouroboros.review_checking import session_checking, wave_checking_source
from ouroboros.review_thread_continuity import DELEGATED_REVIEW_THREAD_MIN_VERSION
from ouroboros.subagents import delegated_run_shape
from ouroboros.tools import plan_ask
from ouroboros.tools.plan_delivery import reading_seats
from tests._review_session_route_shared import FakeGateway, _terminal_detail
from tests._review_session_route_shared import fake_route as _fake_route
from tests.test_plan_task_tool import CLEAN, _call, _own_store, _record, _reply, _slots, _user_text, _write
from tests.test_plan_task_tool import harness as _harness

harness, fake_route = _harness, _fake_route


def _git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
        stderr=subprocess.PIPE).strip()


def _repo(root, filename=None, raw=b""):
    root.mkdir(exist_ok=True)
    _git(root, "init", "-q")
    if filename:
        (root / filename).write_bytes(raw)
        _git(root, "add", filename)
        _git(root, "commit", "-qm", "fixture")
        return _git(root, "rev-parse", "HEAD").decode()


def _author_state(p, app):
    """Everything of the author's a plan reading must leave as it was: both indexes, the shared info/exclude, the
    nested repository's objects."""
    exclude = p / ".git" / "info" / "exclude"
    return ([(q / ".git" / "index").read_bytes() for q in (p, app)],
            exclude.read_bytes() if exclude.exists() else None, _git(app, "count-objects", "-v"))


def _project(p):
    """The project #4195 met: dirty and untracked outer files, a registered submodule, a committed and an unborn
    unregistered repository, and one started over an outer-tracked folder. Exhibit B is what gets attached."""
    _repo(p, "outer.txt", b"outer HEAD\n")
    app, scaffold, module = p / "app", p / "scaffold", p / "module"
    a, b, c = (b"common line\n" * 4000 + mark + b"\n" for mark in (b"A-head-tail", b"B-attached-tail", b"C-live-tail"))
    head = _repo(app, "exhibit.txt", a)
    _repo(scaffold)
    (scaffold / "unborn.txt").write_bytes(b"unattached scaffold\n")
    _git(p, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(app), "registered")
    module.mkdir()
    (module / "placeholder.txt").write_bytes(b"outer-tracked placeholder\n")
    _git(p, "add", "module/placeholder.txt")
    _git(p, "commit", "-qm", "register submodule and placeholder")
    _repo(module)  # an unregistered repository started over a folder the outer index tracks
    (module / "inner-only.txt").write_bytes(b"the inner repository's own file\n")
    (p / "outer.txt").write_bytes(b"outer dirty\n")
    (p / "untracked.txt").write_bytes(b"ordinary outer new file\n")
    (app / "exhibit.txt").write_bytes(b)
    (app / "select.txt").write_bytes(b"secretly unselected label\npublic selection B\nnever deliver this tail\n")
    (app / "helper.py").write_bytes(b"# never attached\n")
    return SimpleNamespace(app=app, module=module, head=head, b=b, c=c, before=_author_state(p, app),
                           excluded=[{"path": "app", "reason": "nested_repository", "head": head},
                                     {"path": "module", "reason": "nested_repository", "head": None},
                                     {"path": "scaffold", "reason": "nested_repository", "head": None}])


ATTACH = ["app/exhibit.txt", "app/select.txt::lines=2-2"]


def _delivered(told, ref):
    """The address the seat was told for one retained exhibit."""
    return Path(re.search(rf"sha256={ref['sha256']}: read .(\S+?\.txt).", told).group(1))


def test_first_reading_copies_outer_tree_and_delivers_only_exact_attachment_scope(harness):
    p = harness.workspace
    project = _project(p)
    slot, = _slots(("sess1", "cursor=grok", "session"))
    slot = replace(slot, session_access="workspace_write")
    harness.state["slots"] = [slot]
    transport = harness.install({})
    ctx = harness.make_ctx()
    _call(ctx, ask="council", message="Which option?", attach=ATTACH)
    record = _record(harness)
    assert not record["revisions"]
    rows = record["asks"][0]["attached"]
    request = transport.calls[0]["request"]
    assert request.session_root == str(p)
    assert "retained attachment address in your checking instructions" in request.slot_session_tasks[slot.slot_id]
    assert rows[0]["sha256"] == rows[0]["ref"]["sha256"] == sha256(project.b).hexdigest()
    assert rows[1]["ref"]["sha256"] == sha256(b"public selection B\n").hexdigest()

    # The later checking copy is not the authoritative attachment source; its freeze runs every Git command bounded.
    (project.app / "exhibit.txt").write_bytes(project.c)
    (project.app / "select.txt").write_bytes(b"changed later\n")
    from supervisor import git_ops

    bounded, run = [], git_ops._run_git_process_bounded
    harness.monkeypatch.setattr(git_ops, "_run_git_process_bounded",
                                lambda cmd, **kw: bounded.append((cmd[1], kw["timeout"])) or run(cmd, **kw))
    source = wave_checking_source(request.session_root, [slot], data_root=harness.drive, plan_reading=True)
    assert {verb for verb, _ in bounded} >= {"ls-files", "update-index", "write-tree"}
    assert {timeout for _, timeout in bounded} == {rc._FREEZE_GIT_SEC}
    assert source["plan_excluded"] == project.excluded
    source["plan_attachment_sources"] = request.policy["plan_attachment_sources"]  # the coordinator's step, by hand
    delivery = {}
    binding = session_checking(SimpleNamespace(engine_version=CLAUDEXOR_DELEGATED_WORKSPACE_ROOT_MIN_VERSION),
                               custody_drive=harness.drive, task_id=ctx.task_id, operation_id="first-reading",
                               root=str(p), source=source, shape=delegated_run_shape(False, "workspace_write"),
                               delivery_facts=delivery)
    area = Path(binding["execution"]["workspaceRoot"])
    assert (area / "outer.txt").read_bytes() == b"outer dirty\n"
    assert (area / "untracked.txt").read_bytes() == b"ordinary outer new file\n"
    assert (area / "module" / "placeholder.txt").read_bytes() == b"outer-tracked placeholder\n"
    assert not (area / "module" / "inner-only.txt").exists() and not (area / "module" / ".git").exists()
    assert _git(area, "ls-files", "-s", "registered").startswith(f"160000 {project.head} ".encode())
    assert not (area / "app").exists() and not (area / "scaffold").exists()
    assert "scaffold" in binding["instructions"] and "separate snapshots" in binding["instructions"]
    delivered = delivery["plan_attachments"]
    assert [Path(row["path"]).read_bytes() for row in delivered] == [project.b, b"public selection B\n"]
    assert all(row["sha256"] in binding["instructions"] and row["path"] in binding["instructions"] for row in delivered)
    assert "these addresses are for this turn" in binding["instructions"]
    assert len(list((area / ".review-drive" / ctx.task_id).iterdir())) == 2
    assert _author_state(p, project.app) == project.before
    assert not (project.module / ".git" / "index").exists() and not (p / ".review-drive").exists()

    # An ordinary subsequent ask may attach a selected range of the retained B,
    # without consulting the live project path or the older nested Git commit.
    stored = harness.drive / "task_results" / "artifacts" / ctx.task_id / rows[0]["ref"]["path"]
    packet_slot, = _slots(("packet", "m/a"))
    harness.state["slots"] = [packet_slot]
    _call(ctx, ask="council", attach=[f"{stored}::tail=20"])
    packet = transport.calls[1]["request"].slot_messages["packet"][-1]["content"]
    assert "No file tools: ask for ranges" in _user_text(packet)
    [later] = _record(harness)["asks"][1]["attached"]
    assert later["sha256"] == sha256(project.b).hexdigest()
    assert later["ref"]["sha256"] == sha256(project.b[-20:]).hexdigest()


class _Engine(FakeGateway):
    """The engine's thread API at its boundary, scripted: every seat has its own thread, a turn keeps its request and
    the files its copy holds when the seat starts reading; a run succeeds with a clean reply unless ``details`` scripts
    another detail or the error its read raises."""

    def __init__(self):
        super().__init__()
        self.engine_version = DELEGATED_REVIEW_THREAD_MIN_VERSION
        self.threads, self.turns, self.keys, self.details = [], [], {}, {}

    def ask_input_limits(self, *, capabilities=None):  # a 20,000-character transport text budget: the long first prompt is paged
        return {"fake-review": {"prompt_budget": 20_000}}

    def create_thread(self, request, *, idempotency_key):
        self.threads.append(dict(request))
        return {"id": f"thread-{len(self.threads)}"}

    def start_thread_turn(self, thread_id, request, *, idempotency_key):
        area = Path(self.threads[int(thread_id.removeprefix("thread-")) - 1]["workspaceRoot"])
        files = {path.relative_to(area).as_posix(): path.read_bytes() for path in area.rglob("*")
                 if path.is_file() and path.relative_to(area).parts[0] != ".git"}
        run_id = self.keys.setdefault(str(idempotency_key), f"run-{len(self.keys) + 1}")
        self.turns.append({"thread": thread_id, "run": run_id, "request": dict(request), "area": area, "files": files})
        return {"runId": run_id, "turnId": f"turn-{run_id}"}

    def get_thread(self, thread_id):
        return {"id": thread_id, "turns": [{"id": f"turn-{turn['run']}", "runId": turn["run"]} for turn in self.turns
                                           if turn["thread"] == thread_id]}

    def get_run(self, run_id, **_kw):
        detail = self.details.get(run_id) or _terminal_detail(CLEAN)
        if isinstance(detail, Exception):
            raise detail
        return detail


@pytest.fixture
def engine(harness, fake_route, monkeypatch):
    gateway = _Engine()
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway)
    return gateway


def _eventually(read, ok, what):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        value = read()
        if ok(value):
            return value
        time.sleep(0.05)
    raise AssertionError(f"{what} never happened: {read()}")


def test_a_first_ask_reaches_a_writable_thread_seat_through_the_coordinator(harness, engine):
    """#4195 review: the real plan ask, coordinator, freeze and thread-turn assembly in one pass, the engine a double.
    The seat's copy holds outer edits and the recorded gitlink, never an unregistered repository's files; its
    instructions name what was left out and where this ask's exhibits are, whose bytes are exactly the retained ones;
    the long prompt is paged whole to the task's own store, read at its absolute path, and nothing of it lands in the
    copy or the project; the author's indexes and shared info/exclude stay as they were."""
    from ouroboros import delegate_custody as custody
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewSlot
    from ouroboros.tools.plan_review_runtime import PLAN_REVIEW_MAX_TOKENS

    p = harness.workspace
    project = _project(p)
    harness.state["slots"] = [ReviewSlot(
        slot_id="w1", model="fake-review=fake-small", effort="high", role_hint="plan reviewer", subagent_id="w1",
        route=ReviewRouteKind.AGENT_SESSION, session_target="fake-review=fake-small", session_access="workspace_write",
        max_tokens=PLAN_REVIEW_MAX_TOKENS, default_temperature=0.2)]
    ctx = harness.make_ctx()
    _call(ctx, ask="council", message="Which option?", attach=ATTACH)
    row = _eventually(lambda: _record(harness)["asks"][0]["participants"][0],
                      lambda participant: participant.get("status") != "pending", "the seat's reply settling")
    assert row["status"] == "answered", row
    rows = _record(harness)["asks"][0]["attached"]
    turn, = engine.turns
    told, prompt, files, area = turn["request"]["instructions"], turn["request"]["prompt"], turn["files"], turn["area"]
    assert area != p and engine.threads[0]["workspace"] == "delegated"
    assert (files["outer.txt"], files["untracked.txt"]) == (b"outer dirty\n", b"ordinary outer new file\n")
    assert files["module/placeholder.txt"] == b"outer-tracked placeholder\n"
    assert not any(name.startswith(("app/", "scaffold/", "module/inner-only")) for name in files)
    assert _git(area, "ls-files", "-s", "registered").startswith(f"160000 {project.head} ".encode())
    marker = "Not copied as on disk (project-relative): "
    assert json.JSONDecoder().raw_decode(told, told.index(marker) + len(marker))[0] == project.excluded
    exhibits = [_delivered(told, row["ref"]).relative_to(area.resolve()).as_posix() for row in rows]
    assert [files[name] for name in exhibits] == [project.b, b"public selection B\n"]
    key, = engine.keys  # the start's work order, saved before its send, records the same exhibits as placed
    recorded = custody.invocation_record(harness.drive, key)["work_order_source_request"]["plan_attachments"]
    assert [(saved["sha256"], saved["status"], Path(saved["path"])) for saved in recorded] == [
        (row["ref"]["sha256"], "ready", _delivered(told, row["ref"])) for row in rows]
    pointer = re.search(r"sha256 `([0-9a-f]{64})`\.\nRead the file `([^`]+)` with your file tools", prompt)
    assert pointer, prompt[:600]
    digest, paged = pointer.groups()
    page, store = Path(paged), (harness.drive / "task_results" / "artifacts" / ctx.task_id).resolve()
    assert page.is_absolute() and page.resolve().is_relative_to(store)
    assert page.name == f"review-turn-prompt-{digest}.txt"
    raw = page.read_bytes()
    assert sha256(raw).hexdigest() == digest and "public selection B" in raw.decode("utf-8")
    assert not any(Path(name).name == page.name or content == raw for name, content in files.items())
    assert _author_state(p, project.app) == project.before and not (p / ".review-drive").exists()


@pytest.mark.parametrize(("planned", "third"), [(False, "running"), (True, "unreadable")],
                         ids=["reading-third-still-runs", "write-and-ask-third-cannot-be-read"])
def test_the_next_ask_links_replies_finished_after_their_sender_died(harness, engine, monkeypatch, planned, third):
    """#5387: three writable seats were started and their process died before its barrier, so their rows hold the
    addresses of the starts and no run; two of the runs have finished since. With no read in between, the next ask links
    both replies at $0 before it is composed: both seats are called on their own threads and each reads the other's
    words, while the third stays owed and sits out until the ask after its run ends, where both read its words too.
    Doubled: the engine at its boundary, each worker's death at its first read, the restarted body's custody session
    and the later asks' transport."""
    from ouroboros import process_custody, review_custody, review_execution
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_operation import controller_state

    class WorkerLost(BaseException):
        pass

    def lose_worker(*_args, **_kw):
        raise WorkerLost

    def lose_before_barrier(*, slots, run_slot, **_kw):
        for slot in slots:  # the real worker records, sends and binds its start, then dies at its first read of the run
            with pytest.raises(WorkerLost):
                run_slot(slot, f"started-{slot.slot_id}", {}, None, None)
        raise WorkerLost

    def seats(ask):
        return {row["seat_id"]: row for row in _record(harness)["asks"][ask]["participants"]}

    _repo(harness.workspace, "outer.txt", b"outer\n")
    harness.state["slots"] = [
        replace(slot, session_target="fake-review=fake-small", session_access="workspace_write")
        for slot in _slots(*((seat, "fake-review=fake-small", "session") for seat in ("w1", "w2", "w3")))]
    with monkeypatch.context() as death:
        death.setattr(review_custody, "run_custodied_review_slots", lose_before_barrier)
        death.setattr(review_execution, "_poll_session_terminal", lose_worker)
        with pytest.raises(WorkerLost):
            (_write if planned else _call)(harness.make_ctx(), ask="council", message="Which option?")
    monkeypatch.setattr(process_custody, "current_custody_session_id", lambda: "the restarted body")
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: engine)
    for seat, row in seats(0).items():
        assert (row["status"], row["operation_id"]) == ("pending", f"started-{seat}"), row
        assert row["pending_invocation_id"] and not row.get("delegated_run_id"), row
        assert not row.get("recovery_binding"), row  # only the original prompt and START bind this pre-barrier seat
        assert controller_state(row["review_controller"]) == "dead"
    assert [turn["thread"] for turn in engine.turns] == ["thread-1", "thread-2", "thread-3"]

    engine.details = {
        "run-1": _terminal_detail(_reply("W1 would keep the title.")),
        "run-2": _terminal_detail(_reply("W2 would drop the title.")),
        "run-3": {"running": {"summary": {"state": "running"}, "lastSeq": 1},
                  "unreadable": ClaudexorUnavailable("claudexor_unavailable", "the engine gave no answer")}[third]}
    decisions, collect = [], plan_ask.collect_plan_participant
    monkeypatch.setattr(plan_ask, "collect_plan_participant",
                        lambda *args, **kw: decisions.append(kw["decide_claim"]) or collect(*args, **kw))
    transport, cold = harness.install({}), harness.make_ctx()
    cold.task_attempt = 2
    text, _result = _call(cold, ask="council", message="Second look.",
                          **({"plan": "Outline first, then add a closing slide."} if planned else {}))
    first = seats(0)
    assert [first[seat]["status"] for seat in ("w1", "w2", "w3")] == ["answered", "answered", "pending"], first
    assert first["w3"]["delegated_run_id"] == "run-3" and not first["w3"].get("unresolved"), first["w3"]
    assert "w1 in ask a1 (answered)" in text and "w2 in ask a1 (answered)" in text
    request = transport.calls[0]["request"]
    assert [slot.slot_id for slot in transport.calls[0]["slots"]] == ["w1", "w2"]
    assert request.session_threads == {"w1": "thread-1", "w2": "thread-2"}
    assert "W2 would drop the title." in request.slot_session_tasks["w1"]
    assert "W1 would keep the title." in request.slot_session_tasks["w2"]
    held = seats(1)["w3"]
    assert held["status"] == "not_dispatched" and "may still be reading a1" in held["not_dispatched_reason"], held
    assert text.count("no finished reply read yet") == 1

    engine.details["run-3"] = _terminal_detail(_reply("W3 would add a chart."))
    _call(cold, ask="council", message="Third look.")
    assert seats(0)["w3"]["status"] == "answered"  # linked by the run id its row already held
    assert [slot.slot_id for slot in transport.calls[1]["slots"]] == ["w1", "w2", "w3"]
    third_ask = transport.calls[1]["request"]
    assert third_ask.session_threads["w3"] == "thread-3"
    assert all("W3 would add a chart." in third_ask.slot_session_tasks[seat] for seat in ("w1", "w2"))
    assert decisions == [False] * 4  # three seats observed for the second ask, one for the third; no start was decided
    assert (len(engine.turns), engine.start_requests, engine.cancels) == (3, [], [])  # nothing sent or stopped again


@pytest.mark.parametrize("has_ours", [True, False], ids=["stage-2", "no-stage-2"])
def test_an_unmerged_gitlink_freezes_at_our_side_and_leaves_the_authors_conflict(tmp_path, has_ours):
    """The copy takes stage 2 when present, otherwise it omits that path. The author's conflict and resolved link stay."""
    p = tmp_path / "project"
    _repo(p, "a.txt", b"a\n")
    base, ours, theirs, kept = "1" * 40, "2" * 40, "3" * 40, "4" * 40
    _git(p, "update-index", "--add", "--cacheinfo", f"160000,{ours},sub", "--cacheinfo", f"160000,{kept},kept")
    _git(p, "commit", "-qm", "two gitlinks")
    stages = [f"160000 {base} 1", *([f"160000 {ours} 2"] if has_ours else []), f"160000 {theirs} 3"]
    conflict = f"0 {'0' * 40}\tsub\n" + "".join(f"{stage}\tsub\n" for stage in stages)
    subprocess.run(["git", "-C", str(p), "update-index", "--index-info"], check=True, input=conflict.encode())
    index = (p / ".git" / "index").read_bytes()
    source = rc.freeze_checking_source(p, data_root=tmp_path / "data", plan_reading=True)
    assert source["plan_excluded"] == [{"path": "sub", "reason": "unmerged_gitlink", "index": stages}]
    assert _git(p, "ls-tree", source["tree"], "sub", "kept").decode().splitlines() == [
        f"160000 commit {kept}\tkept", *([f"160000 commit {ours}\tsub"] if has_ours else [])]
    assert "stage-2 (our) row if present and is omitted otherwise" in rc.checking_instructions(str(p), source)
    assert (p / ".git" / "index").read_bytes() == index and len(_git(p, "ls-files", "-u").splitlines()) == len(stages)


def test_a_writable_seat_still_reading_an_earlier_ask_sits_the_next_one_out(harness):
    """An API answer under the same id doesn't release an earlier checking reader; a pending in-place reader
    doesn't hold a new checking copy. The other seats proceed and the old reader's own settlement releases the hold."""
    from ouroboros.tools.plan_review_runtime import _plan_row_from_actor

    writer, reader, packet = _slots(("w1", "m/w", "session"), ("r1", "m/r", "session"), ("p1", "m/p"))
    writer = replace(writer, session_access="workspace_write")
    harness.state["slots"] = [writer, reader, packet]
    ctx = harness.make_ctx()
    sub = harness.install({"w1": {"operation_state": "in_flight"}, "r1": {"operation_state": "in_flight"}})
    _call(ctx, ask="council", message="first")
    first = _record(harness)["asks"][0]
    assert {row["seat_id"]: row["status"] for row in first["participants"]} == {
        "w1": "pending", "r1": "pending", "p1": "answered"}
    api, = _slots(("w1", "m/via-api"))
    harness.state["slots"] = [api, reader, packet]
    sub.answers.pop("w1")  # the same id answers on its interim route, independently of the original operation
    _call(ctx, ask="council", message="interim API route")
    interim = {row["seat_id"]: row for row in _record(harness)["asks"][1]["participants"]}
    assert (interim["w1"]["status"], interim["w1"]["slot"]["route"], interim["r1"]["status"]) == (
        "answered", "api_chat", "pending")

    harness.state["slots"] = [writer, replace(reader, session_access="workspace_write"), packet]
    sub.answers.pop("r1")  # its new writable ask answers, the in-place ask has not
    _call(ctx, ask="council", message="both now writable")
    skipped = {row["seat_id"]: row for row in _record(harness)["asks"][2]["participants"]}["w1"]
    assert skipped["status"] == "not_dispatched" and first["ask_id"] in skipped["not_dispatched_reason"]
    assert [slot.slot_id for slot in sub.calls[2]["slots"]] == ["r1", "p1"]
    actor = {"slot_id": "w1", "status": "ok", "raw_text": CLEAN, "operation_id": "op-w1-1", "usage": {}}
    settled = _plan_row_from_actor(actor, writer)
    plan_ask.record_reply(ctx, state_root=harness.drive, task_id=ctx.task_id, ask_id=first["ask_id"], seat_id="w1",
                          row=settled)
    _call(ctx, ask="council", message="original reader settled")
    assert [slot.slot_id for slot in sub.calls[3]["slots"]] == ["w1", "r1", "p1"]
    unknown = {"asks": [{"ask_id": "a1", "participants": [{"seat_id": "w1", "status": "pending", "unresolved": True}]},
                        {"ask_id": "a2", "participants": [{"seat_id": "w1", "status": "pending", "route": "api_chat"}]},
                        {"ask_id": "a3", "participants": [{"seat_id": "w1", "status": "not_dispatched"}]}]}
    why = reading_seats(unknown, [SimpleNamespace(seat_id="w1", slot=writer)])["w1"]
    assert "a1" in why and "outcome unknown" in why
    assert not reading_seats(unknown, [SimpleNamespace(seat_id="w1", slot=reader)])
    # Its reply came back and only the link failed: the seat reads nothing, and the reason says so.
    returned = {"asks": [{"ask_id": "a1", "participants": [
        {"seat_id": "w1", "status": "pending", "settlement_deferred": True}]}]}
    why = reading_seats(returned, [SimpleNamespace(seat_id="w1", slot=writer)])["w1"]
    assert "its reply to a1 returned but was not linked yet" in why and "still be reading" not in why

    # Read-only configuration alone isn't proof of an in-place read if the turn retained the same checking thread.
    old = {"seat_id": "w1", "status": "answered", "slot": plan_ask.frozen_seat(writer), "review_thread_id": "copy-thread"}
    pending = {**old, "status": "pending", "slot": plan_ask.frozen_seat(replace(writer, session_access="readonly"))}
    continued = {"asks": [{"ask_id": "a1", "participants": [old]}, {"ask_id": "a2", "participants": [pending]}]}
    selected = [SimpleNamespace(seat_id="w1", slot=writer)]
    assert "a2" in reading_seats(continued, selected)["w1"]
    pending["review_thread_id"] = "in-place-thread"
    assert not reading_seats(continued, selected)


def test_a_continued_read_only_turn_holds_the_copy_by_the_thread_its_ask_chose(harness):
    """#4195: a read-only turn that an earlier version sent into the checking copy's thread still reads that copy. Its
    row keeps the thread chosen when its ask was prepared, apart from the one a reply reports, so neither a later answer
    to an earlier ask nor an empty pending echo moves it: the writable seat sits out until that turn settles. Rewritten
    copies of the row: another thread holds nothing, and a continued row recorded before the field may still read."""
    from ouroboros.tools.plan_review_runtime import _plan_row_from_actor

    writer, packet = _slots(("w1", "m/w", "session"), ("p1", "m/p"))
    writer = replace(writer, session_access="workspace_write")
    reader = replace(writer, session_access="readonly")
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "physical_attempt_state": "settled", "cost": 0.0,
             "review_thread_id": "copy-thread"}
    harness.state["slots"] = [writer]
    sub = harness.install({"w1": {"raw_text": CLEAN, "usage": usage}})
    ctx = harness.make_ctx()
    _call(ctx, ask="council", message="a writable turn binds its copy's thread")
    harness.state["slots"] = [reader]
    sub.answers["w1"] = {"operation_state": "in_flight"}
    with harness.monkeypatch.context() as earlier:  # it continued the thread the last answer named, whoever wrote there
        earlier.setattr(rc, "next_turn_thread", lambda *_args: ("copy-thread", {}))
        _call(ctx, ask="council", message="read-only, still reading")
        _call(ctx, ask="council", message="read-only again")
    assert [call["request"].session_threads for call in sub.calls] == [{}, {"w1": "copy-thread"}, {"w1": "copy-thread"}]
    rows = [ask["participants"][0] for ask in _record(harness)["asks"]]
    assert [(row["status"], row["continued_thread"], row["review_thread_id"]) for row in rows] == [
        ("answered", "", "copy-thread"), ("pending", "copy-thread", ""), ("pending", "copy-thread", "")]

    def settle(ask_id, operation_id, **actor):
        actor = {"slot_id": "w1", "status": "ok", "raw_text": CLEAN, "operation_id": operation_id, "usage": {}, **actor}
        plan_ask.record_reply(ctx, state_root=harness.drive, task_id=ctx.task_id, ask_id=ask_id, seat_id="w1",
                              row=_plan_row_from_actor(actor, reader))

    settle("a2", "op-w1-2")  # the earlier ask answers after a3 was sent, naming no thread
    settle("a3", "op-w1-3", raw_text="", operation_state="in_flight")  # an empty pending echo of the reading turn
    harness.state["slots"] = [writer, packet]
    _call(ctx, ask="council", message="writable again")
    held = _record(harness)["asks"][3]["participants"][0]
    assert held["status"] == "not_dispatched" and "a3" in held["not_dispatched_reason"]
    assert [slot.slot_id for slot in sub.calls[3]["slots"]] == ["p1"]

    record, selected = _record(harness), [SimpleNamespace(seat_id="w1", slot=writer)]
    reading = record["asks"][2]["participants"][0]
    assert (reading["status"], reading["continued_thread"]) == ("pending", "copy-thread")
    reading["continued_thread"] = "in-place-thread"
    assert not reading_seats(record, selected)
    del reading["continued_thread"]
    assert "a3" in reading_seats(record, selected)["w1"]

    settle("a3", "op-w1-3")
    _call(ctx, ask="council", message="the reader settled")
    assert [slot.slot_id for slot in sub.calls[4]["slots"]] == ["w1", "p1"]


def test_a_native_reader_reads_retained_cr_text_exactly_with_its_own_read_file(harness):
    """read_file shows CR and CRLF as LF, so retained text holding CR carries an exact view beside it: what read_file
    itself shows of that view decodes, line for line, to the retained bytes (#4195 review)."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.tools.registry import ToolRegistry

    ctx = harness.make_ctx(active_workspace=False)
    ctx.project_id = "p1"
    drv = _own_store(ctx, "task_drive")
    cr, lf, tab, vt, nel, sep = (chr(code) for code in (13, 10, 9, 11, 0x85, 0x2028))
    text = ("crlf line" + cr + lf + "lone CR" + cr + "mid " + sep + " sep " + nel + " nel " + vt + " tab" + tab
            + chr(34) + chr(92) + lf + "last line")
    raw = text.encode("utf-8")
    (drv / "mixed.log").write_bytes(raw)
    native, = _slots(("n1", "m/native"))
    harness.state["slots"] = [replace(native, subagent_id="native-reader", native_retrieval_override=True)]
    transport = harness.install({})
    _write(ctx, ask="council", attach=[f"{drv / 'mixed.log'}::bytes=0-{len(raw) - 1}"])
    row, = _record(harness)["asks"][0]["attached"]
    assert read_actor_source_bytes(harness.drive, ctx.task_id, row["ref"]) == raw
    told = transport.calls[0]["request"].slot_session_tasks[native.slot_id]
    assert row["exact_ref"]["path"] in told and row["ref"]["path"] not in told
    registry = ToolRegistry(repo_dir=harness.system, drive_root=harness.drive)
    registry.set_context(ctx)
    plain = registry.execute("read_file", dict(row["ref"]["read"]["arguments"]))
    assert "lone CR" in plain and cr not in plain  # why the view exists
    shown = registry.execute("read_file", dict(row["exact_ref"]["read"]["arguments"]))
    rows = [line.split(tab, 1)[1] for line in shown.split(lf) if re.match(" *[0-9]+" + tab, line)]
    assert len(rows) == 3 and "".join(json.loads(line) for line in rows).encode("utf-8") == raw
