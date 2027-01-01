"""Scope markers, recorded groups and the one census/reap (issue #1772, Directive 1).

Real children are confined to this test process's own spawns and ended by exact pid;
nothing here reads or signals another installation. The macOS platform-binary case is
the incident shape: ``/bin/sleep`` shows no environment under ``ps -E`` with SIP, so it
is ended through its recorded group, while a node child is ended through the marker.
"""
from __future__ import annotations

import copy
import errno
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ouroboros import platform_layer as _pl
from ouroboros import process_census as pc
from ouroboros import process_scope as ps
from tests._launch_stop_shared import marked_member, synthetic_birth

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the environment census is POSIX-only")


def _sleeper(env=None, *, argv=None, new_session=True) -> subprocess.Popen:
    env = {**os.environ, **(env or {})}
    return subprocess.Popen(argv or [sys.executable, "-c", "import time; time.sleep(120)"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                            start_new_session=new_session)


def _end(*procs: subprocess.Popen) -> None:
    for proc in procs:
        if proc.poll() is None:
            try:
                os.kill(proc.pid, 9)
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


def _gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not ps.measure_birth(pid):
            return True
        time.sleep(0.05)
    return not ps.measure_birth(pid)


def _group(proc: subprocess.Popen) -> dict:
    return {"pgid": os.getpgid(proc.pid), "leader_pid": proc.pid, "leader_birth": ps.measure_birth(proc.pid)}


# --------------------------------------------------------------------------- markers

def test_marker_grammar_and_roles():
    for prefix in (ps.INSTALL_SCOPE_PREFIX, ps.TASK_SCOPE_PREFIX, ps.RUN_SCOPE_PREFIX):
        name = ps.mint_marker(prefix)
        assert ps.is_scope_name(name) and name.startswith(prefix) and len(name) == len(prefix) + 32
    assert ps.mint_marker(ps.TASK_SCOPE_PREFIX) != ps.mint_marker(ps.TASK_SCOPE_PREFIX)
    assert not ps.is_scope_name("OURO_TASK_SCOPE_/tmp/root")  # a path is never a marker
    assert not ps.is_scope_name("OURO_PROC_CONTAINER_" + "a" * 32)  # the gate token is another grammar
    with pytest.raises(ValueError):
        ps.mint_marker("lower_scope_")


def test_shedding_keeps_the_installation_marker_and_drops_shorter_lived_ones():
    install, task, run = (ps.mint_marker(p) for p in (ps.INSTALL_SCOPE_PREFIX, ps.TASK_SCOPE_PREFIX, ps.RUN_SCOPE_PREFIX))
    env = {install: "1", task: "1", run: "1", "PATH": "/bin", "OURO_PROC_CONTAINER_" + "f" * 32: "1"}
    shed = ps.shed_scopes(env)
    assert install in shed and task not in shed and run not in shed
    assert shed["PATH"] == "/bin" and "OURO_PROC_CONTAINER_" + "f" * 32 in shed  # non-grammar keys untouched
    assert ps.scope_entries(env) == {install: "1", task: "1", run: "1"}
    assert ps.installation_scope_entries(env) == {install: "1"}
    assert ps.scope_entries({task: "0"}) == {}  # the value is exactly "1"


def test_installation_marker_is_persisted_stable_and_unique_per_root(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert ps.installation_marker(a, create=False) == ""
    first = ps.installation_marker(a)
    assert first.startswith(ps.INSTALL_SCOPE_PREFIX) and ps.installation_marker(a) == first
    record = json.loads(ps.installation_scope_path(a).read_text(encoding="utf-8"))
    assert record["marker"] == first and record["created_at"]
    assert ps.installation_marker(b) != first
    env: dict = {}
    assert ps.plant_installation_scope(a, env) == first and env == {first: "1"}


def test_a_damaged_scope_record_starts_anew_so_the_server_and_the_tasks_commands_still_start(tmp_path):
    """Neither record can name anybody once it is damaged; refusing would keep the server down and stop every command
    of the task. A record that merely could not be read is left alone (tests/test_jsonl_utils.py)."""
    for path, mint in ((ps.installation_scope_path(tmp_path), lambda: ps.installation_marker(tmp_path)),
                       (ps.task_scope_path(tmp_path, "work"), lambda: ps.task_scope_marker(tmp_path, "work"))):
        before = mint()
        path.write_text('{"marker": ', encoding="utf-8")
        after = mint()
        assert ps.is_scope_name(after) and after != before and mint() == after


def test_a_server_whose_scope_record_cannot_be_read_starts_and_its_panic_still_finds_what_it_planted(tmp_path, monkeypatch):
    """The record is left as it is; Panic's own look at it finds nothing either and must not call the scope unplanted."""
    recorded = ps.installation_marker(tmp_path)
    record = ps.installation_scope_path(tmp_path)
    whole, real = record.read_bytes(), Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                        if self == record else real(self, *a, **k))
    monkeypatch.setattr(ps, "_PLANTED", {})
    outer = ps.mint_marker(ps.INSTALL_SCOPE_PREFIX)  # a server started inside another installation inherits its marker
    environ = {outer: "1"}
    monkeypatch.setattr(ps.os, "environ", environ)
    own = ps.plant_installation_scope(tmp_path)
    assert ps.is_scope_name(own) and own not in (recorded, outer) and set(environ) == {outer, own}
    assert ps.installation_marker(tmp_path, create=False) == own  # what ``panic_scope_census`` asks
    assert record.read_bytes() == whole


def test_panic_finds_the_marker_a_server_planted_through_a_link_to_its_data_folder(tmp_path, monkeypatch):
    """Panic asks by the folder's pinned real name, and the record could not be read at the start."""
    folder, link = tmp_path / "volume", tmp_path / "data"
    folder.mkdir()
    try:
        link.symlink_to(folder, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    ps.installation_marker(folder)
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                        if self.name == ps.INSTALLATION_SCOPE_FILE else real(self, *a, **k))
    monkeypatch.setattr(ps, "_PLANTED", {})
    monkeypatch.setattr(ps.os, "environ", {})
    own = ps.plant_installation_scope(link)
    assert own and ps.installation_marker(link, create=False) == own == ps.installation_marker(folder.resolve(), create=False)


# --------------------------------------------------------------------------- census and reap

def test_census_reads_pid_pgid_birth_and_visible_markers():
    marker = ps.mint_marker(ps.TASK_SCOPE_PREFIX)
    child = _sleeper({marker: "1"})
    try:
        rows = ps.census([marker])
        assert rows is not None and child.pid in rows
        row = rows[child.pid]
        assert row.pgid == child.pid and row.ppid == os.getpid()
        assert row.birth == ps.measure_birth(child.pid) and row.epoch > 0
        assert marker in (row.markers or set()), "a non-platform child's marker is visible"
        assert marker not in (rows[os.getpid()].markers or set())
    finally:
        _end(child)


@pytest.mark.skipif(not _pl.IS_MACOS, reason="native macOS process observation")
def test_on_macos_a_platform_binary_keeps_its_identity_with_either_marker_visibility():
    marker = ps.mint_marker(ps.TASK_SCOPE_PREFIX)
    child = _sleeper({marker: "1"}, argv=["/bin/sleep", "120"])
    try:
        rows = ps.census([marker])
        assert rows is not None and child.pid in rows
        row = rows[child.pid]
        assert row.pgid == child.pid and row.birth == ps.measure_birth(child.pid)
        assert row.markers in (set(), {marker})  # visibility depends on this host's protection policy
    finally:
        _end(child)


def test_end_scope_ends_a_platform_binary_through_its_group_and_a_node_child_through_the_marker(tmp_path):
    node = _pl.resolve_bundled_node()
    if not node:
        pytest.skip("no bundled node for the marker-visible child")
    marker = ps.mint_marker(ps.TASK_SCOPE_PREFIX)
    # The incident shape of a task's own command: a shell in its own group starts a
    # background /bin/sleep and exits; the sleep stays in the recorded group.
    from ouroboros.tools.shell_process import contained_popen, retire_tracked
    shell = contained_popen(subprocess.Popen,
        ["/bin/sh", "-c", "/bin/sleep 120 >/dev/null 2>&1 & /bin/sleep 1"],
        env={**os.environ, marker: "1"}, start_new_session=True)
    group = _group(shell)  # recorded while the leader lives, as the spawn seams do
    shell.wait(timeout=5)  # the shell is gone; its background child keeps the group
    rows = ps.census([marker])
    orphan = [row.pid for row in rows.values() if row.pgid == group["pgid"] and row.pid != shell.pid]
    assert len(orphan) == 1, "the background sleep stays in the exited shell's group"
    orphan_pid = orphan[0]
    # A node child that left the group (setsid) but carries the marker.
    runaway = _sleeper({marker: "1"}, argv=[node, "-e", "setTimeout(() => {}, 120000)"])
    bystander = _sleeper({ps.mint_marker(ps.TASK_SCOPE_PREFIX): "1"})
    try:
        outcome = ps.end_scope(marker=marker, groups=[group], exclude={os.getpid(), 1}, grace_sec=0.5)
        assert outcome["coverage"] == ps.COVERAGE_POSIX and not outcome["census_failed"]
        assert set(outcome["ended"]) == {orphan_pid, runaway.pid}
        assert outcome["survivors"] == [] and outcome["groups_reused"] == []
        assert _gone(orphan_pid) and _gone(runaway.pid)
        assert bystander.poll() is None, "another scope's child is untouched"
    finally:
        _end(runaway, bystander)
        _pl.request_process_tree_kill(shell)  # the waitable leader still owns this group
        _end(shell)
        assert _gone(orphan_pid)
        assert retire_tracked(shell)


def test_a_reused_or_emptied_group_is_never_signalled():
    bystander = _sleeper()
    try:
        reused = {"pgid": os.getpgid(bystander.pid), "leader_pid": bystander.pid,
                  "leader_birth": "Mon Jan  1 00:00:00 2001"}  # not the recorded leader: the id was reused
        gone = {"pgid": 2 ** 22 - 7, "leader_pid": 2 ** 22 - 7, "leader_birth": "Mon Jan  1 00:00:00 2001"}
        outcome = ps.end_scope(groups=[reused, gone], exclude={os.getpid(), 1})
        assert outcome["groups_reused"] == [reused["pgid"]] and outcome["groups_gone"] == [gone["pgid"]]
        assert outcome["ended"] == [] and bystander.poll() is None
        # The same group with its true leader birth IS this scope's and ends member by member.
        true = _group(bystander)
        outcome = ps.end_scope(groups=[true], exclude={os.getpid(), 1}, grace_sec=0.2)
        assert outcome["ended"] == [bystander.pid] and _gone(bystander.pid)
    finally:
        _end(bystander)


@pytest.mark.parametrize("proof", ["", "recorded", "held", "marker"])
def test_a_group_whose_leader_is_gone_is_signalled_only_when_a_member_is_known(monkeypatch, proof):
    """#6007: a recorded group that emptied and whose number came back as another program's group, whose leader also
    exited, looks younger than the recorded leader. Its number alone sends no signal and stays owed; a recorded
    identity (never a ``held`` one) or the scope's marker on one member still reaches the whole group."""
    old, new = "Mon Jan  1 00:00:00 2001", "Mon Jan  1 00:00:00 2024"
    group, marker = {"pgid": 765400, "leader_birth": old}, ps.mint_marker(ps.TASK_SCOPE_PREFIX)
    rows = {pid: ps._Row(pid, 1, 765400, new, ps.birth_epoch(new), linux_birth=synthetic_birth(pid)) for pid in (765401, 765402)}
    if proof == "marker":
        rows[765401].markers = {marker}
    known = [{"pid": 765401, "birth": new, **({"held": True} if proof == "held" else {})}]
    monkeypatch.setattr(ps, "census", lambda markers=(): dict(rows))
    monkeypatch.setattr(ps, "read_identities", lambda pids: {
        pid: ps._Identity(ps.IDENTITY_ALIVE, new, 765400, 1, rows[pid].linux_birth) if pid in rows else ps._Identity(ps.IDENTITY_ABSENT)
        for pid in pids})
    signals = []
    monkeypatch.setattr(os, "pidfd_open", lambda pid: os.open(os.devnull, os.O_RDONLY), raising=False)
    monkeypatch.setattr(ps, "shows_marker", lambda pid, names: names == rows[pid].markers)
    monkeypatch.setattr(_pl, "deliver_signal", lambda pid, *, graceful: signals.append(pid) or _pl.SIGNAL_SENT)
    monkeypatch.setattr(ps, "_KILL_CONFIRM_SEC", 0.0)
    outcome = ps.end_scope(groups=[group], marker=marker, captured=known if proof in ("recorded", "held") else (),
                           grace_sec=0, rescans=0, term_first=False)
    owed = {"pid": 765400, "birth": "", "reason": ps.UNVERIFIED_GROUP}
    if proof in ("recorded", "marker"):
        assert sorted(signals) == [765401, 765402] and owed not in outcome["unverified"]
    else:
        assert 765402 not in signals and owed in outcome["unverified"] and outcome["settled"] is False
        assert proof or signals == []


def test_a_member_whose_identity_changed_is_not_signalled(monkeypatch):
    child = _sleeper()
    try:
        group = _group(child)
        real = ps.read_identities

        def reborn(pids):
            found = real(pids)
            if child.pid in found:  # the pid names another process now (its birth differs)
                found[child.pid] = ps._Identity(ps.IDENTITY_ALIVE, "Mon Jan  1 00:00:00 2001", child.pid)
            return found

        monkeypatch.setattr(ps, "read_identities", reborn)
        outcome = ps.end_scope(groups=[group], exclude={os.getpid(), 1}, grace_sec=0.2)
        assert outcome["ended"] == [] and child.poll() is None, "a re-measured birth that differs refuses the signal"
        assert outcome["already_gone"] == [child.pid], "confirmed reused: not ours any more"
    finally:
        _end(child)


def test_an_unreadable_table_is_unknown_never_an_empty_scope(monkeypatch):
    child = _sleeper()
    try:
        monkeypatch.setattr(ps, "census", lambda markers=(): None)
        outcome = ps.end_scope(groups=[_group(child)], exclude={os.getpid(), 1})
        assert outcome["census_failed"] is True and outcome["ended"] == [] and child.poll() is None
    finally:
        _end(child)


# --------------------------------------------------------------------------- a number once held (Linux, synthetic)

_NUMBER, _ANOTHER, _SECOND = 765432, 765431, "Sat Oct 10 20:10:23 2026"
_MARK = ps.mint_marker(ps.TASK_SCOPE_PREFIX)
_UNSHOWN = {"pid": _NUMBER, "birth": _SECOND, "reason": "marker_unconfirmed"}


def _born_then(pid, *, parent=1, group=0, markers=(), token=""):
    return ps._Row(pid, parent, group or pid, _SECOND, ps.birth_epoch(_SECOND), markers=set(markers), linux_birth=token)


class _Linux:
    """Linux over synthetic numbers, every one born within one second. A signal lands only through a descriptor.
    ``later[pid]``: what the number shows from each next hold or table on (``None``: unreadable, ``"gone"``: nobody has
    it), its birth staying the same. ``trace`` spells what was asked about it while held: h(eld), e(nvironment),
    i(dentity), a(sked)."""

    def __init__(self, monkeypatch, *rows):
        self.rows, self.later, self.asked, self.tables = {row.pid: row for row in rows}, {}, [], 0
        self.trace, self.held = dict.fromkeys(self.rows, ""), (None, 0)
        self.survive = set()
        for owner, name, value in (
                (_pl, "IS_LINUX", True), (_pl, "IS_WINDOWS", False), (ps, "census", self.census),
                (ps, "read_identities", self.identities), (pc, "_proc_markers", self.environment),
                (ps, "_KILL_CONFIRM_SEC", 0.0), (ps, "_RESCAN_SETTLE_SEC", 0.0),
                (os, "pidfd_open", self.hold), (signal, "pidfd_send_signal", self.ask),
                (os, "kill", lambda pid, sig: pytest.fail("a number was asked") if sig else None),
                (os, "killpg", lambda *_: pytest.fail("a group was asked"))):
            monkeypatch.setattr(owner, name, value, raising=False)

    def step(self, pid):
        if self.later.get(pid):
            state = self.later[pid].pop(0)
            if isinstance(state, ps._Row):
                self.rows[pid] = state
            elif state == "gone":
                del self.rows[pid]
            else:
                self.rows[pid].markers = state

    def note(self, pid, letter):
        assert self.held[1] == pid and os.fstat(self.held[0]), "asked only while it is held"
        self.trace[pid] += letter

    def census(self, _names=(), **_options):
        self.tables += 1
        for pid in list(self.rows) if self.tables > 1 else ():
            self.step(pid)
        return {pid: copy.copy(row) for pid, row in self.rows.items()}

    def hold(self, pid):
        self.step(pid)
        self.held = os.open(os.devnull, os.O_RDONLY), pid
        self.note(pid, "h")
        return self.held[0]

    def environment(self, pid, _assignments, wanted):
        self.note(pid, "e")
        return None if self.rows[pid].markers is None else set(wanted) & self.rows[pid].markers

    def identities(self, pids, **_bound):
        pids = tuple(pids)
        for pid in pids:
            if self.trace.get(pid, "").endswith(("h", "e")):  # the look inside the hold; any other awaits an exit
                self.note(pid, "i")
        return {pid: ps._Identity(ps.IDENTITY_ALIVE, row.birth, row.pgid, row.ppid, row.linux_birth)
                if (row := self.rows.get(pid)) else ps._Identity(ps.IDENTITY_ABSENT) for pid in pids}

    def ask(self, descriptor, sig):
        assert descriptor == self.held[0]
        self.note(self.held[1], "a")
        self.asked.append(self.held[1])
        if sig == signal.SIGKILL and self.held[1] not in self.survive:  # it ignores TERM
            del self.rows[self.held[1]]


@pytest.mark.parametrize("term_first, later, trace, said", [
    (False, [], "heia", "ended"), (True, [], "heiaheia", "ended"),
    (False, [set()], "hei", "reported"), (False, [{"OURO_TASK_SCOPE_" + "0" * 32}], "hei", "reported"),
    (False, [None], "hei", "reported"), (True, [{_MARK}, set()], "heiahei", "reported"),
    (False, [set(), {_MARK}], "heiheia", "ended"), (False, [set(), "gone"], "hei", "gone")],
    ids=["its marker", "its marker, TERM first", "no marker", "another marker", "unreadable", "none after our TERM",
         "between two programs", "ending"])
def test_on_linux_whom_only_its_marker_named_is_signalled_only_while_it_shows_it(
        monkeypatch, term_first, later, trace, said):
    """Its number may pass on between the table and the hold, to a program born within the same second: the birth stays
    equal, the marker does not. Every retry must show the original marker again, and the outcome
    names it, unless a later scan sees the marker again or the process is gone. Each member costs one read of its own,
    never a table."""
    kernel = _Linux(monkeypatch, _born_then(_NUMBER, markers=[_MARK]))
    kernel.later[_NUMBER] = list(later)
    outcome = ps.end_scope(marker=_MARK, term_first=term_first, grace_sec=0.0, rescans=1)
    assert kernel.trace == {_NUMBER: trace} and kernel.tables == 2
    assert outcome["unverified"] == [_UNSHOWN] * (said == "reported") and outcome["settled"] is (said != "reported")
    assert outcome["ended"] == [_NUMBER] * (said == "ended") and outcome["already_gone"] == [_NUMBER] * (said == "gone")
    assert outcome["survivors"] == []
    assert ps._known_members(outcome) == [marked_member(_NUMBER, _SECOND, _MARK)] * (said == "reported")


@pytest.mark.parametrize("evidence, named", [
    ("saved identity", True), ("live recorded leader", True), ("parent chain", True),
    ("parent chain, unmarked middle", True),
    ("parent chain, daemon roots unknown", False), ("group whose leader is gone", False)])
def test_on_linux_what_else_names_a_process_needs_no_marker_again(monkeypatch, evidence, named):
    """An independent identity suffices. Other links must still reach a recorded root under the hold."""
    chain, group = evidence.startswith("parent"), {"live recorded leader": _ANOTHER, "group whose leader is gone": 765400}
    roots = [_born_then(_ANOTHER)] if chain or group.get(evidence) == _ANOTHER else []
    if evidence.endswith("unmarked middle"):
        roots.append(_born_then(765430, parent=_ANOTHER, token=synthetic_birth(1001)))
    member = _born_then(_NUMBER, parent=roots[-1].pid if chain else 1, group=group.get(evidence, 0), markers=[_MARK])
    kernel = _Linux(monkeypatch, member, *roots)
    kernel.later[_NUMBER] = [set()]
    saved = {"saved identity": _NUMBER}.get(evidence, _ANOTHER if chain else 0)
    outcome = ps.end_scope(
        marker=_MARK, term_first=False, rescans=1, descendants=chain, hold_descended=evidence.endswith("unknown"),
        captured=[{"pid": saved, "birth": _SECOND}] if saved else (),
        groups=[{"pgid": group[evidence], "leader_birth": _SECOND}] if evidence in group else ())
    expected = "hia" if evidence == "saved identity" else "heia" if named else "hei"
    assert kernel.trace[_NUMBER] == expected and (_NUMBER in kernel.rows) is (not named)
    assert outcome["settled"] is named and [item["reason"] for item in outcome["unverified"]] == (
        [] if named else ["marker_unconfirmed"] + ["group_leader_gone"] * (evidence in group))


@pytest.mark.parametrize("link", ["leader", "parent", "grandparent", "grandparent without ticks"])
@pytest.mark.parametrize("change", ["first hold", "after TERM", "after delivery"])
def test_a_census_link_cannot_vouch_for_the_next_bearer_of_a_marked_number(monkeypatch, link, change):
    root = _born_then(_ANOTHER)
    coarse = link == "grandparent without ticks"
    middle = ([_born_then(765430, parent=root.pid, token="" if coarse else synthetic_birth(1001))]
              if link.startswith("grandparent") else [])
    parent = middle[0].pid if middle else root.pid
    member = _born_then(_NUMBER, parent=parent if link != "leader" else 1,
                        group=root.pid if link == "leader" else 0, markers=[_MARK])
    kernel = _Linux(monkeypatch, member, root, *middle)
    first = change != "first hold"
    kernel.later[_NUMBER] = ([None] if first else []) + [_born_then(_NUMBER, parent=parent if middle else 1)]
    if middle:  # even a matching immediate parent can have lost its own link
        def hold(pid):
            if pid == _NUMBER and len(kernel.later[pid]) == 1:
                kernel.rows[parent] = _born_then(parent, token="" if coarse else synthetic_birth(1002))
            return kernel.hold(pid)
        monkeypatch.setattr(os, "pidfd_open", hold)
    options = (dict(groups=[{"pgid": root.pid, "leader_birth": root.birth}]) if link == "leader" else
               dict(descendants=True, captured=[{"pid": root.pid, "birth": root.birth}]))
    if change == "after delivery":
        kernel.survive.add(_NUMBER)
    result = ps.end_scope(marker=_MARK, term_first=change == "after TERM", grace_sec=0, rescans=0, **options)
    expected = ([_NUMBER] if first else []) + [root.pid]
    if middle and first and not (coarse and change == "after delivery"):
        expected.append(parent)  # only the original middle gets TERM or the first KILL
    if change == "after TERM":
        expected.append(root.pid)
    assert not result["settled"] and sorted(kernel.asked) == sorted(expected)
    lost = [{"pid": parent, "birth": _SECOND, "reason": ps.UNVERIFIED_IDENTITY}] if coarse else []
    if change == "after delivery":
        assert result["survivors"] == [{"pid": _NUMBER, "birth": _SECOND}]
    assert result["unverified"] == ([] if change == "after delivery" else [_UNSHOWN]) + lost
    known = ps._known_members(result)
    owed = [{"pid": parent, "birth": _SECOND, "linux_birth": ""}] if coarse else []
    assert known == [marked_member(_NUMBER, _SECOND, _MARK)] + owed
    retry = ps.end_scope(captured=known, term_first=False)
    assert sorted(retry["unverified"], key=lambda m: -m["pid"]) == [_UNSHOWN] + lost
    assert sorted(ps._known_members(retry), key=lambda m: -m["pid"]) == known
    assert sorted(kernel.asked) == sorted(expected)


@pytest.mark.parametrize("source", ["leader", "capture", "omitted", "saved only"])
@pytest.mark.parametrize("change", ["before TERM", "before KILL", "retry"])
def test_plain_identity_keeps_the_first_ticks_through_delivery_and_rescan(monkeypatch, source, change):
    first = _born_then(_NUMBER, token=synthetic_birth(1001))
    other = _born_then(_NUMBER, token=synthetic_birth(1002))
    kernel = _Linux(monkeypatch, first)
    plain = {"pid": _NUMBER, "birth": _SECOND}
    options = (dict(groups=[{"pgid": _NUMBER, "leader_birth": _SECOND}]) if source == "leader"
               else dict(captured=[plain], marker="" if source == "saved only" else _MARK))
    if source == "omitted":
        monkeypatch.setattr(ps, "census", lambda *args, **kwargs: {})
    if change == "retry":
        kernel.survive.add(_NUMBER)
    else:
        kernel.later[_NUMBER] = ([first] if change == "before KILL" else []) + [other]
    result = ps.end_scope(**options, term_first=True, grace_sec=0, rescans=1)
    if change == "retry":
        saved = ps._known_members(result)
        assert saved == [{**plain, "linux_birth": first.linux_birth}]
        kernel.rows[_NUMBER] = other
        kernel.survive.clear()
        result = ps.end_scope(captured=saved, term_first=False, rescans=0)
    assert result["settled"] and kernel.rows[_NUMBER] is other
    assert kernel.asked == [_NUMBER] * {"before TERM": 0, "before KILL": 1, "retry": 2}[change]
    if source == "saved only":
        assert not kernel.tables


def test_missing_ticks_at_delivery_keep_the_original_birth_for_retry(monkeypatch):
    first = _born_then(_NUMBER, token=synthetic_birth(1001))
    kernel = _Linux(monkeypatch, first)
    kernel.later[_NUMBER] = [_born_then(_NUMBER)]
    plain = {"pid": _NUMBER, "birth": _SECOND}
    result = ps.end_scope(captured=[plain], term_first=False, rescans=0)
    assert not result["settled"] and not kernel.asked and not kernel.tables
    assert result["unverified"] == [{**plain, "reason": ps.UNVERIFIED_IDENTITY}]
    assert ps._known_members(result) == [{**plain, "linux_birth": first.linux_birth}]


def test_recorded_launch_and_task_group_refute_a_replacement_before_discovery(monkeypatch, tmp_path):
    from ouroboros.process_custody import _launch_target

    original = _born_then(_NUMBER, token=synthetic_birth(1001))
    kernel = _Linux(monkeypatch, original)
    monkeypatch.setattr(pc, "read_identities", kernel.identities)
    group = ps.record_task_group(tmp_path, "recorded", _NUMBER)
    assert group["linux_birth"] == original.linux_birth
    kernel.rows[_NUMBER] = _born_then(_NUMBER, token=synthetic_birth(1002))
    assert ps.end_scope(groups=[group], term_first=False)["groups_reused"] == [_NUMBER]
    target = _launch_target({"pid": _NUMBER, "pgid": _NUMBER, "scope_birth": _SECOND,
                             "fingerprint": {"start_time_boot": original.linux_birth}})
    assert ps.observe_owned_processes([target])[target["key"]] == "settled"
    assert ps.end_owned_processes([target], graceful=False)[target["key"]]["exit_confirmed"]
    assert not kernel.asked


def test_an_unreadable_member_is_owed_only_by_its_own_launch_in_a_shared_census(monkeypatch):
    """Issue #5823: one census judges every launch of a selection together. A launch whose recorded member cannot be
    read stays unknown, but the fold must owe that identity to the launch it was recorded for -- never to every
    launch of the same census. A leftover that names no target cannot be attributed and still owes them all."""
    leader_settled, member_settled = 765501, 765502
    leader_unread, member_unread = 765503, 765504
    monkeypatch.setattr(_pl, "IS_LINUX", True)
    monkeypatch.setattr(_pl, "IS_WINDOWS", False)
    monkeypatch.setattr(_pl, "current_process_group_id", lambda: 0)  # the caller's group never names a synthetic launch
    monkeypatch.setattr(ps, "census", lambda *args, **kwargs: {})  # read and empty: no member is live
    monkeypatch.setattr(ps, "read_identities", lambda pids, **_kw: {
        int(pid): ps._Identity(ps.IDENTITY_UNREADABLE if int(pid) == member_unread else ps.IDENTITY_ABSENT)
        for pid in pids})
    launches = [{"key": key, "pid": leader, "birth": _SECOND, "leads": False,
                 "known": [{"pid": member, "birth": _SECOND}]}
                for key, leader, member in (("settled", leader_settled, member_settled),
                                            ("unreadable", leader_unread, member_unread))]
    assert ps.observe_owned_processes(launches) == {"settled": "settled", "unreadable": "unknown"}


def test_another_launch_does_not_inherit_the_replacements_retry(monkeypatch):
    new = _born_then(_NUMBER, token=synthetic_birth(1002), markers=[_MARK])
    kernel = _Linux(monkeypatch, new)
    kernel.survive.add(_NUMBER)
    old = {"pid": _NUMBER, "birth": _SECOND, "linux_birth": synthetic_birth(1001)}
    answers = ps.end_owned_processes([{"key": "old", **old}, {"key": "new", "pid": 0, "markers": [_MARK]}],
                                     graceful=False)
    assert kernel.asked == [_NUMBER]
    assert answers["old"]["exit_confirmed"] and not answers["old"]["known_members"]
    assert not answers["new"]["exit_confirmed"]
    assert answers["new"]["known_members"] == [{**marked_member(_NUMBER, _SECOND, _MARK), "linux_birth": new.linux_birth}]


def test_launch_settlement_checks_the_other_birth_in_the_same_second(monkeypatch, tmp_path):
    from ouroboros import process_custody as custody

    old, new = [{"pid": _NUMBER, "birth": _SECOND, "linux_birth": synthetic_birth(t)} for t in (1001, 1002)]
    kernel = _Linux(monkeypatch, _born_then(_NUMBER, token=new["linux_birth"]))
    row = {"known_members": [old]}

    def note(_drive, _entry, known, *, judged, **_options):
        row["known_members"] = custody.owed_after(row["known_members"], judged, known, stale=False)
        return row

    monkeypatch.setattr(custody, "note_owed", note)
    outcome = {"exit_confirmed": False, "known_members": [new]}
    custody.settle_launch((tmp_path, {}), outcome, [], lambda: 0)
    assert outcome["known_members"] == [new] and not kernel.asked and not kernel.tables


@pytest.mark.parametrize("change", ["before KILL", "rescan"])
def test_new_marked_birth_has_its_own_stop_and_its_own_debt(monkeypatch, change):
    first, other = [_born_then(_NUMBER, token=synthetic_birth(ticks), markers=[_MARK]) for ticks in (1001, 1002)]
    kernel = _Linux(monkeypatch, first)
    kernel.survive.add(_NUMBER)
    kernel.later[_NUMBER] = [first] * (1 if change == "before KILL" else 2) + [other]
    result = ps.end_scope(marker=_MARK, term_first=True, grace_sec=0, rescans=1)
    assert kernel.asked == [_NUMBER] * (3 if change == "before KILL" else 4)
    assert not result["settled"]
    assert ps._known_members(result) == [{**marked_member(_NUMBER, _SECOND, _MARK), "linux_birth": other.linux_birth}]


def test_panic_retires_the_old_birth_and_keeps_the_new_installation_member(monkeypatch, tmp_path):
    marker = ps.installation_marker(tmp_path)
    old = {**marked_member(_NUMBER, _SECOND, _MARK), "linux_birth": synthetic_birth(1001)}
    pending = ps.panic_sweep_pending_path(tmp_path)
    pending.write_text(json.dumps({"known_members": [old]}))
    new = _born_then(_NUMBER, token=synthetic_birth(1002), markers=[marker])
    kernel = _Linux(monkeypatch, new)
    kernel.survive.add(_NUMBER)
    result = ps.panic_scope_census(tmp_path)
    assert result["captured_gone"] == [_NUMBER] and kernel.asked == [_NUMBER]
    assert not result["settled"] and not result["pending_retired"]
    assert json.loads(pending.read_text())["known_members"] == [
        {**marked_member(_NUMBER, _SECOND, marker), "linux_birth": new.linux_birth}]
    journal = (tmp_path / "logs" / "supervisor.jsonl").read_text()
    assert marker not in journal and new.linux_birth not in journal
    kernel.survive.clear()
    tables = kernel.tables
    assert ps.complete_pending_panic_sweep(tmp_path)["pending_retired"]
    assert kernel.tables == tables and kernel.asked == [_NUMBER, _NUMBER]


def test_empty_marker_requirement_holds_just_that_saved_member(monkeypatch, tmp_path):
    pending = ps.panic_sweep_pending_path(tmp_path)
    pending.parent.mkdir(parents=True, exist_ok=True)
    held = {"pid": _NUMBER, "birth": _SECOND, "markers": [], "linux_birth": synthetic_birth(1001)}
    pending.write_text(json.dumps({"known_members": [held, {"pid": _ANOTHER, "birth": _SECOND}]}))
    kernel = _Linux(monkeypatch, _born_then(_NUMBER, token=held["linux_birth"], markers=[_MARK]), _born_then(_ANOTHER))
    assert ps.complete_pending_panic_sweep(tmp_path)["unverified"] == [_UNSHOWN]
    assert json.loads(pending.read_text())["known_members"] == [held]
    del kernel.rows[_NUMBER]
    assert ps.complete_pending_panic_sweep(tmp_path)["pending_retired"]
    assert kernel.asked == [_ANOTHER] and not kernel.tables


@pytest.mark.parametrize("link", ["group", "parent"])
@pytest.mark.parametrize("change", ["before TERM", "before KILL", "retry", "orphan"])
@pytest.mark.parametrize("token", ["", synthetic_birth(1001)])
def test_unmarked_member_requires_its_census_birth_or_a_current_link(monkeypatch, link, change, token):
    root = _born_then(_ANOTHER)
    member = _born_then(_NUMBER, token=token, group=root.pid if link == "group" else 0,
                        parent=root.pid if link == "parent" else 1)
    kernel = _Linux(monkeypatch, member, root)
    options = (dict(groups=[{"pgid": root.pid, "leader_birth": root.birth}]) if link == "group" else
               dict(descendants=True, captured=[{"pid": root.pid, "birth": root.birth}]))
    other = _born_then(_NUMBER, token=synthetic_birth(1002) if token else "")
    if change in ("before TERM", "before KILL"):
        kernel.later[_NUMBER] = ([member] if change == "before KILL" else []) + [other]
    else:
        kernel.survive.add(_NUMBER)
    result = ps.end_scope(**options, term_first=True, grace_sec=0, rescans=0)
    expected = [root.pid] * 2 + [_NUMBER] * (change != "before TERM")
    if token and change in ("retry", "orphan"):  # root exited first, so only exact birth can still prove it
        expected.append(_NUMBER)
    assert sorted(kernel.asked) == sorted(expected) and root.pid not in kernel.rows
    known = ps._known_members(result)
    if token and change.startswith("before"):
        assert result["settled"] and not known
        return
    assert not result["settled"] and known == [{"pid": _NUMBER, "birth": _SECOND, "linux_birth": token}]
    kernel.survive.clear()
    kernel.rows[_NUMBER] = _born_then(_NUMBER, token=token) if change == "orphan" else other
    saved = ps._saved_members({"known_members": pc._merge_known_members(known)})
    retry = ps.end_scope(captured=saved, term_first=False, rescans=0)
    if token and change == "orphan":
        expected.append(_NUMBER)
    assert sorted(kernel.asked) == sorted(expected) and retry["settled"] is bool(token)
    assert (_NUMBER in kernel.rows) is not bool(token and change == "orphan")
    assert ps._known_members(retry) == ([] if token else known)


@pytest.mark.parametrize("first_marked", [True, False])
def test_merging_kept_identities_cannot_drop_a_marker_requirement(monkeypatch, first_marked):
    kernel = _Linux(monkeypatch, _born_then(_NUMBER))
    marked = marked_member(_NUMBER, _SECOND, _MARK)
    plain = {"pid": _NUMBER, "birth": _SECOND}
    left, right = (marked, plain) if first_marked else (plain, marked)
    known = pc._merge_known_members([left], [right])
    assert known == [marked]
    assert ps.end_scope(captured=known, term_first=False)["unverified"] == [_UNSHOWN]
    assert not kernel.asked


def test_saved_unmarked_member_cannot_authorize_a_replacement_subtree(monkeypatch):
    root = _born_then(_ANOTHER)
    member = _born_then(_NUMBER, parent=root.pid, token=synthetic_birth(1001))
    kernel = _Linux(monkeypatch, root, member)
    written = []

    def publish(view):
        written.extend(pc._kept_members(view))
        return set()

    original = {"pid": root.pid, "birth": _SECOND}
    outcome = ps.end_scope(captured=[original], descendants=True, hold_descended=True,
                           before_signal=publish, term_first=False, rescans=0)
    known = ps._known_members(outcome)
    assert written == [original, {"pid": _NUMBER, "birth": _SECOND, "linux_birth": member.linux_birth}]
    assert known == [{**written[1], "held": True}] and kernel.asked == [root.pid]
    kernel.rows[_NUMBER] = _born_then(_NUMBER, token=synthetic_birth(1002))
    kernel.rows[765430] = _born_then(765430, parent=_NUMBER, token=synthetic_birth(1003))
    kernel.trace[765430] = ""
    retry = ps.end_scope(captured=known, descendants=True, term_first=False)
    assert retry["settled"] and retry["captured_gone"] == [_NUMBER]
    assert kernel.asked == [root.pid] and set(kernel.rows) == {_NUMBER, 765430}


@pytest.mark.parametrize("term_first, middle", [(False, False), (True, False), (False, True)])
def test_a_marker_only_parent_does_not_excuse_a_childs_missing_marker_on_linux(monkeypatch, term_first, middle):
    """Both are marked in the table. The child's number changes hands within the same second,
    either before the first request or between TERM and KILL. Its replacement survives a retry too."""
    chain = [_born_then(_ANOTHER, markers=[_MARK])]
    if middle:
        chain.append(_born_then(765430, parent=_ANOTHER, token=synthetic_birth(1001)))
    kernel = _Linux(monkeypatch, *chain, _born_then(_NUMBER, parent=chain[-1].pid, markers=[_MARK]))
    kernel.later[_NUMBER] = ([{_MARK}] if term_first else []) + [set()]
    result = ps.end_scope(marker=_MARK, descendants=True, term_first=term_first, grace_sec=0.0)
    assert set(result["ended"]) == {row.pid for row in chain} and result["unverified"] == [_UNSHOWN]
    assert kernel.asked.count(_NUMBER) == int(term_first)
    known = ps._known_members(result)
    assert known == [marked_member(_NUMBER, _SECOND, _MARK)]
    retry = ps.end_scope(captured=known, term_first=False)
    assert retry["unverified"] == [_UNSHOWN] and not retry["settled"] and ps._known_members(retry) == known
    assert kernel.asked.count(_NUMBER) == int(term_first)
    kernel.rows[_NUMBER].markers = {_MARK}
    assert ps.end_scope(captured=known, term_first=False)["ended"] == [_NUMBER]


def _engine_capture(root):
    index = ps.engine_run_scopes_path(root)
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps({"schema_version": 1, "entries": [{
        "marker": ps.mint_marker(ps.RUN_SCOPE_PREFIX),
        "captured": [{"pid": _NUMBER, "pgid": _NUMBER, "birth": _SECOND}]}]}))
    return index


@pytest.mark.parametrize("source", ["engine", "task group", "task capture"])
@pytest.mark.parametrize("retry", ["launcher", "new mark", "startup"])
def test_panic_does_not_rebind_a_refuted_birth_while_retrying_a_survivor(tmp_path, monkeypatch, source, retry):
    marker = ps.installation_marker(tmp_path)
    if source == "engine":
        _engine_capture(tmp_path)  # names the same process as a capture and a group leader
    else:
        record = ({"groups": [{"pgid": _NUMBER, "leader_birth": _SECOND}]} if source == "task group"
                  else {"known_members": [{"pid": _NUMBER, "birth": _SECOND}]})
        monkeypatch.setattr(ps, "task_scope_records", lambda _: [record])
    first = _born_then(_NUMBER, token=synthetic_birth(1001))
    other = _born_then(_NUMBER, token=synthetic_birth(1002))
    survivor = _born_then(_ANOTHER, token=synthetic_birth(1003), markers=[marker])
    kernel = _Linux(monkeypatch, first, survivor)
    kernel.later[_NUMBER] = [other]
    kernel.survive.add(_ANOTHER)
    result = ps.panic_scope_census(tmp_path)
    assert result["already_gone"] == [_NUMBER] and kernel.asked == [_ANOTHER] and kernel.tables == 2
    pending = json.loads(ps.panic_sweep_pending_path(tmp_path).read_text())
    assert pending["known_members"] == [{**marked_member(_ANOTHER, _SECOND, marker), "linux_birth": survivor.linux_birth}]
    assert pending["linux_bindings"] == [{"pid": _NUMBER, "birth": _SECOND, "linux_birth": first.linux_birth}]
    assert first.linux_birth not in (tmp_path / "logs" / "supervisor.jsonl").read_text()
    kernel.survive.clear()
    if retry == "new mark":
        other.markers.add(marker)
    if retry == "startup":
        kernel.rows[_NUMBER] = first  # an exact restriction alone cannot authorize even its own process
    completed = ps.complete_pending_panic_sweep(tmp_path, installation=retry != "startup")
    assert completed["pending_retired"] and completed["settled"]
    assert sorted(kernel.asked[1:]) == sorted([_ANOTHER] + ([_NUMBER] if retry == "new mark" else []))
    assert (_NUMBER in kernel.rows) == (retry != "new mark")
    if retry == "startup":
        assert kernel.tables == 2


def test_interrupted_panic_leaves_the_weak_engine_identity_unconfirmed(tmp_path, monkeypatch):
    marker = ps.installation_marker(tmp_path)
    _engine_capture(tmp_path)
    first = _born_then(_NUMBER, token=synthetic_birth(1001))
    other = _born_then(_NUMBER, token=synthetic_birth(1002))
    survivor = _born_then(_ANOTHER, token=synthetic_birth(1003), markers=[marker])
    kernel = _Linux(monkeypatch, first, survivor)
    kernel.later[_NUMBER] = [other]
    kernel.survive.add(_ANOTHER)
    with monkeypatch.context() as attempt:
        attempt.setattr(ps, "_settle_pending_record", lambda *args, **kwargs: None)
        ps.panic_scope_census(tmp_path)
    pending = ps.panic_sweep_pending_path(tmp_path)
    assert json.loads(pending.read_text())["linux_bindings"] is None
    kernel.survive.clear()
    result = ps.complete_pending_panic_sweep(tmp_path, installation=True)
    assert kernel.asked == [_ANOTHER, _ANOTHER] and result["ended"] == [_ANOTHER]
    assert result["unverified"] == [{"pid": _NUMBER, "birth": _SECOND, "reason": ps.UNVERIFIED_IDENTITY}]
    assert not result["pending_retired"] and not result["settled"]
    tables = kernel.tables
    assert not ps.complete_pending_panic_sweep(tmp_path)["settled"]
    assert kernel.tables == tables and kernel.asked == [_ANOTHER, _ANOTHER] and kernel.rows[_NUMBER] is other
    other.markers.add(marker)
    assert ps.panic_scope_census(tmp_path)["pending_retired"]
    assert kernel.asked == [_ANOTHER, _ANOTHER, _NUMBER]


def test_launcher_can_first_measure_an_engine_capture_after_the_index_recovers(tmp_path, monkeypatch):
    ps.installation_marker(tmp_path)
    index = _engine_capture(tmp_path)
    original = index.read_text()
    index.write_text("{")
    kernel = _Linux(monkeypatch, _born_then(_NUMBER, token=synthetic_birth(1001)))
    assert ps.panic_scope_census(tmp_path)["engine_index"]["status"] == "unreadable"
    assert not kernel.asked
    index.write_text(original)
    assert ps.complete_pending_panic_sweep(tmp_path, installation=True)["pending_retired"]
    assert kernel.asked == [_NUMBER]


def test_launcher_cannot_reopen_an_engine_capture_found_absent(tmp_path, monkeypatch):
    marker = ps.installation_marker(tmp_path)
    _engine_capture(tmp_path)
    survivor = _born_then(_ANOTHER, token=synthetic_birth(1003), markers=[marker])
    kernel = _Linux(monkeypatch, survivor)
    kernel.survive.add(_ANOTHER)
    assert ps.panic_scope_census(tmp_path)["captured_gone"] == [_NUMBER]
    kernel.rows[_NUMBER] = _born_then(_NUMBER, token=synthetic_birth(1002))
    kernel.trace[_NUMBER] = ""
    kernel.survive.clear()
    result = ps.complete_pending_panic_sweep(tmp_path, installation=True)
    assert kernel.asked == [_ANOTHER, _ANOTHER] and _NUMBER in kernel.rows
    assert result["unverified"] == [{"pid": _NUMBER, "birth": _SECOND, "reason": ps.UNVERIFIED_IDENTITY}]


@pytest.mark.parametrize("prior", ["interrupted", "unmeasured", "refuted", "damaged"])
def test_saved_only_start_respects_limits_on_a_legacy_target(tmp_path, monkeypatch, prior):
    ps.installation_marker(tmp_path)
    pending = ps.panic_sweep_pending_path(tmp_path)
    member = {"pid": _NUMBER, "birth": _SECOND}
    bindings = {"interrupted": None, "unmeasured": [], "refuted": [{**member, "linux_birth": synthetic_birth(1001)}],
                "damaged": [{**member, "linux_birth": "bad"}]}[prior]
    pending.write_text(json.dumps({"linux_bindings": bindings, "known_members": [member]}))
    original = pending.read_bytes()
    kernel = _Linux(monkeypatch, _born_then(_NUMBER, token=synthetic_birth(1002)))
    result = ps.complete_pending_panic_sweep(tmp_path)
    assert not kernel.tables
    if prior == "unmeasured":
        assert result["pending_retired"] and kernel.asked == [_NUMBER]
    elif prior == "refuted":
        assert not kernel.asked and result["captured_gone"] == [_NUMBER] and result["pending_retired"]
    else:
        assert not kernel.asked and not result["settled"]
        if prior == "interrupted":
            assert result["unverified"][0]["reason"] == ps.UNVERIFIED_IDENTITY
            # Only a new Panic can discover the marker. The interrupted record
            # cannot authorize a signal, nor veto the new independent evidence.
            kernel.rows[_NUMBER].markers.add(ps.installation_marker(tmp_path))
            assert ps.panic_scope_census(tmp_path)["pending_retired"]
            assert kernel.asked == [_NUMBER]
        else:
            assert result["pending_record"] == "unreadable" and pending.read_bytes() == original


@pytest.mark.parametrize("installation", [True, False], ids=["the launcher's pass", "the next start"])
def test_panic_leaves_and_names_the_program_that_took_a_members_number(tmp_path, monkeypatch, installation):
    """Every other member is ended at once, in the same two table reads. The record and the journal say which number was
    left, and no later pass may signal it: neither the launcher's own census nor the next start by a saved identity."""
    marker = ps.installation_marker(tmp_path)
    kernel = _Linux(monkeypatch, _born_then(_NUMBER, markers=[marker]), _born_then(_ANOTHER, markers=[marker]))
    kernel.later[_NUMBER] = [set()]
    outcome = ps.panic_scope_census(tmp_path, exclude={os.getpid(), 1})
    assert (kernel.asked, kernel.tables, outcome["ended"]) == ([_ANOTHER], 2, [_ANOTHER])
    assert outcome["unverified"] == [_UNSHOWN] and outcome["settled"] is outcome["pending_retired"] is False
    pending = json.loads(ps.panic_sweep_pending_path(tmp_path).read_text(encoding="utf-8"))
    journal = (tmp_path / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()
    assert pending["known_members"] == [marked_member(_NUMBER, _SECOND, marker)]
    assert pending["last_outcome"]["unverified"] == [_UNSHOWN] and marker not in journal[0]
    assert [json.loads(line)["unverified"] for line in journal] == [[_UNSHOWN]]
    completed = ps.complete_pending_panic_sweep(tmp_path, exclude={os.getpid(), 1}, installation=installation)
    assert kernel.asked == [_ANOTHER] and _NUMBER in kernel.rows
    assert completed["settled"] is completed["pending_retired"] is False
    assert completed["unverified"] == [_UNSHOWN]


@pytest.mark.parametrize("first", ["unreadable", "sent"])
@pytest.mark.parametrize("installation", [True, False], ids=["launcher", "startup"])
def test_a_panic_retry_rechecks_the_original_marker_even_after_a_successful_signal(
        tmp_path, monkeypatch, installation, first):
    marker = ps.installation_marker(tmp_path)
    kernel = _Linux(monkeypatch, _born_then(_NUMBER, markers=[marker]))
    with monkeypatch.context() as attempt:
        if first == "sent":  # accepted KILL still has no observed exit
            attempt.setattr(signal, "pidfd_send_signal", lambda fd, sig: kernel.asked.append(kernel.held[1]))
        else:
            attempt.setattr(ps, "read_identities", lambda pids: {
                pid: ps._Identity(ps.IDENTITY_UNREADABLE) for pid in kernel.identities(pids)})
        outcome = ps.panic_scope_census(tmp_path, exclude={os.getpid(), 1})
    assert not outcome["settled"] and kernel.asked == [_NUMBER] * (first == "sent")
    previous = list(kernel.asked)
    kernel.rows[_NUMBER].markers = set()  # replacement born in the same second
    pending = ps.panic_sweep_pending_path(tmp_path)
    retry = ps.complete_pending_panic_sweep(tmp_path, installation=installation)
    assert retry["unverified"] == [_UNSHOWN] and kernel.asked == previous
    assert json.loads(pending.read_text())["known_members"] == [marked_member(_NUMBER, _SECOND, marker)]
    kernel.rows[_NUMBER].markers = {marker}
    assert ps.complete_pending_panic_sweep(tmp_path)["pending_retired"]
    assert kernel.asked == [*previous, _NUMBER]


@pytest.mark.parametrize("failure, blocked", [
    ("open", ""), ("open", "unknown roots"), ("open", "lost hold"),
    ("send", ""), ("send", "spared"), ("send", "unpublished"), ("send", "no hold"),
    ("container", ""), ("container", "no hold"), ("target", "denied")])
def test_unavailable_pidfd_signalling_can_only_use_a_retained_and_fully_published_group(monkeypatch, failure, blocked):
    leader = _born_then(_NUMBER)
    member = _born_then(_ANOTHER, parent=_NUMBER, group=_NUMBER)
    kernel = _Linux(monkeypatch, leader, member)
    requested = []

    def opened(pid):
        if failure == "open":
            raise OSError(errno.ENOSYS, "no pidfds")
        if pid == os.getpid():
            return os.open(os.devnull, os.O_RDONLY)
        return kernel.hold(pid)

    def send(fd, sig):
        if fd != kernel.held[0]:
            assert sig == 0
            if failure == "target":
                return
        raise OSError(errno.ENOSYS if failure == "send" else errno.EPERM, failure)

    def ask(proc, *, term, kill):
        requested.append((proc.pid, term, kill))
        return blocked != "lost hold"  # a request alone cannot prove an exit

    monkeypatch.setattr(os, "pidfd_open", opened)
    monkeypatch.setattr(signal, "pidfd_send_signal", send)
    monkeypatch.setattr(_pl, "retained_child_group", ask)
    outcome = ps.end_scope(groups=[{"pgid": _NUMBER, "leader_birth": _SECOND}],
                           retained=[] if blocked == "no hold" else [leader], term_first=False, rescans=0,
                           before_signal=lambda view: {_ANOTHER} if blocked == "unpublished" else set(),
                           exclude={_ANOTHER} if blocked == "spared" else (), hold_descended=blocked == "unknown roots")
    assert requested == [(_NUMBER, False, True)] * (blocked in {"", "lost hold"})
    assert not kernel.asked and outcome["settled"] is (blocked == "denied") and not outcome["ended"]
    if blocked:
        expected = ps.UNVERIFIED_DENIED if blocked == "denied" else ps.UNVERIFIED_FAILED
        assert {"pid": _NUMBER, "birth": _SECOND, "reason": expected} in outcome["unverified"]
    assert {entry["pid"] for entry in outcome["survivors"]} == (set() if blocked else {_NUMBER, _ANOTHER})


def test_windows_reports_unsupported_coverage(monkeypatch):
    monkeypatch.setattr(_pl, "IS_WINDOWS", True)
    outcome = ps.end_scope(marker=ps.mint_marker(ps.TASK_SCOPE_PREFIX))
    assert outcome["coverage"] == ps.COVERAGE_UNSUPPORTED and outcome["ended"] == [] and not outcome["census_failed"]
    assert ps.census([]) is None


# --------------------------------------------------------------------------- task scope records

def test_task_scope_marker_is_minted_once_and_rotated_only_after_a_cleanup_started(tmp_path):
    first = ps.task_scope_marker(tmp_path, "t1")
    assert first.startswith(ps.TASK_SCOPE_PREFIX) and ps.task_scope_marker(tmp_path, "t1") == first
    assert ps.task_scope_env(tmp_path, "t1") == {first: "1"}
    assert ps.task_scope_env(tmp_path, "") == {} and ps.task_scope_env(None, "t1") == {}
    record = ps.task_scope_record(tmp_path, "t1")
    assert record["task_id"] == "t1" and record["groups"] == [] and record["minted_epoch"] > 0
    path = ps.task_scope_path(tmp_path, "t1")
    path.write_text(json.dumps({**record, "groups": [{"pgid": 7, "leader_pid": 7, "leader_birth": "x"}],
                                "cleanup": {"state": "running", "started_epoch": time.time()}}), encoding="utf-8")
    rotated = ps.task_scope_marker(tmp_path, "t1")
    assert rotated != first, "a successor's children never share an ending attempt's id"
    assert ps.task_scope_record(tmp_path, "t1")["groups"] == [{"pgid": 7, "leader_pid": 7, "leader_birth": "x"}], \
        "the groups the old record still owed are carried"
    path.write_text(json.dumps({**ps.task_scope_record(tmp_path, "t1"), "known_members": [{"pid": 9, "birth": "y"}],
                                "cleanup": {"state": "pending", "reason": "unverified"}}), encoding="utf-8")
    assert ps.task_scope_marker(tmp_path, "t1") not in (first, rotated)
    assert ps.task_scope_record(tmp_path, "t1")["known_members"] == [{"pid": 9, "birth": "y"}], "known members are carried too"
    assert ps.task_scope_records(tmp_path) == [ps.task_scope_record(tmp_path, "t1")]


def test_record_task_group_keeps_live_groups_and_prunes_emptied_ones(tmp_path):
    live, short = _sleeper(), _sleeper()
    try:
        entry = ps.record_task_group(tmp_path, "t2", short.pid)
        assert entry["pgid"] == short.pid and entry["leader_birth"] == ps.measure_birth(short.pid)
        _end(short)  # the group empties
        ps.record_task_group(tmp_path, "t2", live.pid)
        groups = ps.task_scope_record(tmp_path, "t2")["groups"]
        assert [group["pgid"] for group in groups] == [live.pid], "an emptied group is pruned on the next append"
        assert ps.record_task_group(tmp_path, "", live.pid) is None
    finally:
        _end(live, short)


# --------------------------------------------------------------------------- fix round 1

def test_a_leader_that_already_exited_still_gets_its_group_recorded_and_its_child_ended(tmp_path):
    """Directive 1 / Fable finding 1: the seam records AFTER Popen, and a shell such as
    ``sh -c "nohup X & echo $!"`` exits in milliseconds; a zombie refuses ``getpgid`` on
    macOS. The group is recorded from the zombie-visible table (or structurally, pgid ==
    pid, for a leader already reaped). The corpse proves the group, so the task end reaches the ``&`` child; a reaped
    leader's number proves nothing by itself (#6007), so there the child is reached by its own recorded birth."""
    launches = []
    for _ in range(2):
        shell = subprocess.Popen(["/bin/sh", "-c", "/bin/sleep 120 >/dev/null 2>&1 & echo $!"], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, start_new_session=True)
        child = int(shell.stdout.read().strip().splitlines()[-1])
        launches.append((shell, child, ps.measure_birth(child)))
    zombie_shell, zombie_child, _ = launches[0]
    reaped_shell, reaped_child, _ = launches[1]
    try:
        time.sleep(0.3)  # the shells exited; the first stays a zombie (unwaited), the second is reaped below
        reaped_shell.wait(timeout=5)
        zombie = ps.record_task_group(tmp_path, "t-zombie", zombie_shell.pid)
        assert zombie is not None and zombie["pgid"] == zombie_shell.pid and zombie["leader_birth"], \
            "a zombie leader's group and birth are still read from the table"
        reaped = ps.record_task_group(tmp_path, "t-reaped", reaped_shell.pid)
        assert reaped is not None and reaped["pgid"] == reaped_shell.pid and reaped["leader_birth"] == "", \
            "a reaped leader's group is structural (it led the group that bears its pid)"
        for group, child in ((zombie, zombie_child), (reaped, reaped_child)):
            outcome = ps.end_scope(groups=[group], exclude={os.getpid(), 1}, grace_sec=0.5)
            if group is reaped:
                assert outcome["ended"] == [] and outcome["settled"] is False, outcome
                assert outcome["unverified"] == [{"pid": reaped_shell.pid, "birth": "", "reason": ps.UNVERIFIED_GROUP}]
                outcome = ps.end_scope(groups=[group], captured=[{"pid": child, "birth": launches[1][2]}],
                                       exclude={os.getpid(), 1}, grace_sec=0.5)
            assert outcome["ended"] == [child] and outcome["settled"] is True, outcome
            assert _gone(child)
    finally:
        _end(zombie_shell, reaped_shell)
        for _shell, child, birth in launches:
            assert birth, "cleanup needs the measured child identity, never a saved PID alone"
            cleanup = ps.end_scope(captured=[{"pid": child, "birth": birth}], grace_sec=0.5)
            assert cleanup["settled"], cleanup
            assert _gone(child)


def test_a_denied_or_failed_signal_is_unverified_never_gone_and_only_denied_is_final(monkeypatch):
    for result, reason, final in ((_pl.SIGNAL_DENIED, ps.UNVERIFIED_DENIED, True), (_pl.SIGNAL_FAILED, ps.UNVERIFIED_FAILED, False)):
        child = _sleeper()
        try:
            group = _group(child)
            monkeypatch.setattr(_pl, "deliver_signal", lambda pid, *, graceful: result)
            outcome = ps.end_scope(groups=[group], exclude={os.getpid(), 1}, grace_sec=0.2)
            assert outcome["ended"] == [] and outcome["already_gone"] == [] and outcome["survivors"] == []
            assert outcome["unverified"] == [{"pid": child.pid, "birth": group["leader_birth"], "reason": reason}]
            assert outcome["settled"] is final, "EPERM is final and disclosed; a failed signal is retried"
            assert child.poll() is None
        finally:
            monkeypatch.undo()
            _end(child)


def test_an_unreadable_identity_is_unverified_and_never_signalled(monkeypatch):
    child = _sleeper()
    try:
        group = _group(child)
        real = ps.read_identities
        monkeypatch.setattr(ps, "read_identities", lambda pids: {
            **real(pids), **({child.pid: ps._Identity(ps.IDENTITY_UNREADABLE)} if child.pid in set(pids) else {})})
        signalled = []
        monkeypatch.setattr(_pl, "deliver_signal", lambda pid, *, graceful: signalled.append(pid) or _pl.SIGNAL_SENT)
        outcome = ps.end_scope(groups=[group], exclude={os.getpid(), 1}, grace_sec=0.2)
        assert signalled == [], "no identity, no signal"
        assert outcome["unverified"] == [{"pid": child.pid, "birth": group["leader_birth"], "reason": ps.UNVERIFIED_IDENTITY}]
        assert outcome["ended"] == [] and outcome["settled"] is False and child.poll() is None
    finally:
        _end(child)


def test_an_identity_that_turns_unreadable_after_the_signal_is_unverified_not_ended(monkeypatch):
    child = _sleeper()
    try:
        group = _group(child)
        real = ps.read_identities
        calls = []

        def flaky(pids):
            calls.append(set(pids))
            found = real(pids)
            if len(calls) > 1 and child.pid in found:  # the reader stalls once the signal is out
                found[child.pid] = ps._Identity(ps.IDENTITY_UNREADABLE)
            return found

        monkeypatch.setattr(ps, "read_identities", flaky)
        monkeypatch.setattr(_pl, "deliver_signal", lambda pid, *, graceful: _pl.SIGNAL_SENT)  # accepted, nothing dies
        outcome = ps.end_scope(groups=[group], exclude={os.getpid(), 1}, grace_sec=0.2)
        assert outcome["ended"] == [] and outcome["survivors"] == []
        assert [item["reason"] for item in outcome["unverified"]] == [ps.UNVERIFIED_IDENTITY]
        assert outcome["settled"] is False and child.poll() is None
    finally:
        _end(child)


def test_a_captured_pid_missing_from_a_partial_census_is_asked_by_identity_never_called_gone(monkeypatch):
    """Astra delta 3: Linux omits the row of a ``/proc/<pid>/stat`` it could not read; the
    known pid is then read by the typed reader — unreadable stays unverified, confirmed
    absence or another birth discharges it, the same birth alive is signalled."""
    birth = "Sat Oct 10 20:10:23 2026"
    monkeypatch.setattr(ps, "census", lambda markers=(): {4000: ps._Row(4000, 1, 4000, birth, 1.0)})  # no row for 4242
    signalled = []
    monkeypatch.setattr(_pl, "deliver_signal", lambda pid, *, graceful: signalled.append(pid) or _pl.SIGNAL_SENT)
    monkeypatch.setattr(ps, "_await_exit", lambda targets, deadline: ({}, {}))
    answers = {}
    monkeypatch.setattr(ps, "read_identities", lambda pids: {
        int(pid): answers.get(int(pid), ps._Identity(pc.IDENTITY_ABSENT)) for pid in pids})
    captured = [{"pid": 4242, "birth": birth}]
    answers[4242] = ps._Identity(ps.IDENTITY_UNREADABLE)
    outcome = ps.end_scope(captured=captured, exclude={os.getpid(), 1}, grace_sec=0.0)
    assert outcome["unverified"] == [{"pid": 4242, "birth": birth, "reason": ps.UNVERIFIED_IDENTITY}]
    assert outcome["captured_gone"] == [] and outcome["settled"] is False and signalled == []
    answers[4242] = ps._Identity(ps.IDENTITY_ALIVE, "Mon Jan  1 00:00:00 2001", 4242)  # another process now
    outcome = ps.end_scope(captured=captured, exclude={os.getpid(), 1}, grace_sec=0.0)
    assert outcome["captured_gone"] == [4242] and outcome["settled"] is True and signalled == []
    answers[4242] = ps._Identity(ps.IDENTITY_ALIVE, birth, 4242)  # ours, alive, merely absent from the table
    outcome = ps.end_scope(captured=captured, exclude={os.getpid(), 1}, grace_sec=0.0)
    assert signalled == [4242] and outcome["ended"] == [4242] and outcome["settled"] is True
    del answers[4242]  # positive absence
    outcome = ps.end_scope(captured=captured, exclude={os.getpid(), 1}, grace_sec=0.0)
    assert outcome["captured_gone"] == [4242] and outcome["unverified"] == [] and outcome["settled"] is True


def test_a_failed_census_carries_every_unresolved_known_identity_as_unverified(monkeypatch):
    """Astra delta2 1: when the table cannot be read, the recorded identities this pass did
    not resolve are owed, never dropped: they ride the outcome, and so the record."""
    birth = "Sat Oct 10 20:10:23 2026"
    monkeypatch.setattr(ps, "census", lambda markers=(): None)
    outcome = ps.end_scope(marker=ps.mint_marker(ps.TASK_SCOPE_PREFIX),
                           captured=[{"pid": 4242, "birth": birth}, {"pid": 4243, "birth": birth}], exclude={os.getpid(), 1})
    assert outcome["census_failed"] is True and outcome["settled"] is False and outcome["ended"] == []
    assert outcome["unverified"] == [{"pid": 4242, "birth": birth, "reason": ps.UNVERIFIED_CENSUS},
                                     {"pid": 4243, "birth": birth, "reason": ps.UNVERIFIED_CENSUS}]
    assert ps._known_members(outcome) == [{"pid": 4242, "birth": birth}, {"pid": 4243, "birth": birth}]


@pytest.mark.parametrize("later", ["ended", "gone"])
def test_an_unverified_entry_is_dropped_once_a_later_scan_ends_or_confirms_the_pid(monkeypatch, later):
    """Fable delta2 NIT 2: a captured pid unreadable on scan 1 and ended (or confirmed gone)
    on the rescan that another member's kill pass earns owes nothing; a stale unverified
    entry would cost one more sweep."""
    birth, other = "Sat Oct 10 20:10:23 2026", "Mon Jan  1 00:00:00 2001"
    marker = ps.mint_marker(ps.TASK_SCOPE_PREFIX)
    scans = []

    def census(markers=()):  # scan 1: a marker member, no row for the captured pid; later: its row (or a replacement's)
        scans.append(1)
        if len(scans) == 1:
            return {4300: ps._Row(4300, 1, 4300, birth, 1.0, markers={marker})}
        return {4242: ps._Row(4242, 1, 4242, birth if later == "ended" else other, 1.0)}

    monkeypatch.setattr(ps, "census", census)
    answers = iter([ps.IDENTITY_UNREADABLE])  # the first read (the missing captured pid) is unreadable; then alive

    def identities(pids):
        state = next(answers, ps.IDENTITY_ALIVE)
        return {int(pid): (ps._Identity(state) if state == ps.IDENTITY_UNREADABLE else ps._Identity(state, birth, int(pid)))
                for pid in pids}

    monkeypatch.setattr(ps, "read_identities", identities)
    monkeypatch.setattr(ps, "shows_marker", lambda pid, names: names == {marker})
    signalled = []
    monkeypatch.setattr(_pl, "deliver_signal", lambda pid, *, graceful: signalled.append(pid) or _pl.SIGNAL_SENT)
    monkeypatch.setattr(ps, "_await_exit", lambda targets, deadline: ({}, {}))
    outcome = ps.end_scope(marker=marker, captured=[{"pid": 4242, "birth": birth}], exclude={os.getpid(), 1}, grace_sec=0.0)
    assert outcome["unverified"] == [], "resolved on the rescan: nothing left to disclose"
    assert (outcome["ended"], outcome["captured_gone"]) == (([4242, 4300], []) if later == "ended" else ([4300], [4242]))
    assert outcome["settled"] is True and signalled == ([4300, 4242] if later == "ended" else [4300])


@pytest.mark.parametrize("failure", ["unreadable", "signal_failed"])
def test_resolving_a_stale_birth_never_discharges_another_birth_on_the_same_pid(monkeypatch, failure):
    """Astra delta3 1: a recorded identity (P, A) whose child exited is confirmed gone while a
    NEW scope member reused P with birth B and could not be ended (identity unreadable, or
    its signal failed). Resolution is per identity: A's resolution never erases B's
    unverified evidence, so the pass stays unsettled and B rides into the next one."""
    old, new = "Sun Oct 11 12:00:00 2026", "Mon Oct 12 12:00:00 2026"
    number, marker = 9_991_242, ps.mint_marker(ps.INSTALL_SCOPE_PREFIX)
    monkeypatch.setattr(ps, "census", lambda markers=(): {number: ps._Row(number, 1, number, new, ps.birth_epoch(new), markers={marker})})
    if failure == "unreadable":
        monkeypatch.setattr(ps, "read_identities", lambda pids: {int(pid): ps._Identity(ps.IDENTITY_UNREADABLE) for pid in pids})
        result, reason = _pl.SIGNAL_SENT, ps.UNVERIFIED_IDENTITY
    else:
        monkeypatch.setattr(ps, "read_identities", lambda pids: {int(pid): ps._Identity(ps.IDENTITY_ALIVE, new, int(pid)) for pid in pids})
        result, reason = _pl.SIGNAL_FAILED, ps.UNVERIFIED_FAILED
    monkeypatch.setattr(ps, "shows_marker", lambda pid, names: names == {marker})
    signalled = []
    monkeypatch.setattr(_pl, "deliver_signal", lambda pid, *, graceful: signalled.append(pid) or result)
    monkeypatch.setattr(ps, "_await_exit", lambda targets, deadline: ({}, {}))
    monkeypatch.setattr(ps, "_RESCAN_SETTLE_SEC", 0)
    outcome = ps.end_scope(marker=marker, captured=[{"pid": number, "birth": old}], exclude={os.getpid(), 1},
                           grace_sec=0.0, term_first=False, rescans=1)
    assert outcome["captured_gone"] == [number] and outcome["ended"] == [], "A is gone; nothing was ended"
    assert outcome["unverified"] == [{"pid": number, "birth": new, "reason": reason}], "B keeps its own evidence"
    assert outcome["settled"] is False and ps._known_members(outcome) == [marked_member(number, new, marker)]
    assert signalled == ([] if failure == "unreadable" else [number])


def test_each_birth_recorded_for_one_pid_is_judged_on_its_own(monkeypatch):
    """Two custodians may both owe pid P under different births (a pending record's known
    member and a task record's). A table without P asks the reader once and judges each
    birth: unreadable keeps both; alive with B confirms A gone and ends B."""
    old, new = "Sun Oct 11 12:00:00 2026", "Mon Oct 12 12:00:00 2026"
    captured = [{"pid": 4242, "birth": old}, {"pid": 4242, "birth": new}]
    monkeypatch.setattr(ps, "census", lambda markers=(): {})
    signalled = []
    monkeypatch.setattr(_pl, "deliver_signal", lambda pid, *, graceful: signalled.append(pid) or _pl.SIGNAL_SENT)
    monkeypatch.setattr(ps, "_await_exit", lambda targets, deadline: ({}, {}))
    monkeypatch.setattr(ps, "read_identities", lambda pids: {int(pid): ps._Identity(ps.IDENTITY_UNREADABLE) for pid in pids})
    outcome = ps.end_scope(captured=captured, exclude={os.getpid(), 1}, grace_sec=0.0)
    assert outcome["unverified"] == [{"pid": 4242, "birth": old, "reason": ps.UNVERIFIED_IDENTITY},
                                     {"pid": 4242, "birth": new, "reason": ps.UNVERIFIED_IDENTITY}]
    assert outcome["settled"] is False and signalled == []
    monkeypatch.setattr(ps, "read_identities", lambda pids: {int(pid): ps._Identity(ps.IDENTITY_ALIVE, new, int(pid)) for pid in pids})
    outcome = ps.end_scope(captured=captured, exclude={os.getpid(), 1}, grace_sec=0.0)
    assert (outcome["captured_gone"], outcome["ended"], outcome["unverified"]) == ([4242], [4242], [])
    assert outcome["settled"] is True and signalled == [4242]


def test_an_entrys_iso_opened_at_converts_to_the_lstart_floor_and_junk_to_no_floor():
    """The engine writes ``opened_at`` as ISO 8601 (JS ``toISOString``: milliseconds, ``Z``);
    the floor is that instant in the lstart spelling the census compares, whole seconds, a
    naive time read as UTC; anything else is no floor."""
    epoch = ps.birth_epoch("Mon Oct 12 12:00:07 2026")
    import datetime as dt

    utc = dt.datetime.fromtimestamp(epoch, dt.timezone.utc)
    assert ps._iso_floor(utc.isoformat(timespec="milliseconds").replace("+00:00", "Z")) == "Mon Oct 12 12:00:07 2026"
    assert ps._iso_floor(utc.isoformat()) == "Mon Oct 12 12:00:07 2026"
    assert ps._iso_floor(utc.replace(tzinfo=None).isoformat()) == "Mon Oct 12 12:00:07 2026"
    assert ps._iso_floor(utc.astimezone(dt.timezone(dt.timedelta(hours=2))).isoformat()) == "Mon Oct 12 12:00:07 2026"
    assert ps._iso_floor("") == ps._iso_floor(None) == ps._iso_floor("not a time") == ps._iso_floor(12) == ""


def test_a_proc_stat_read_failure_other_than_absence_is_unreadable(monkeypatch):
    def controlled(path, *args, **kwargs):
        if str(path) == "/proc/4242/stat":
            raise PermissionError(13, "denied")
        if str(path) == "/proc/4243/stat":
            raise FileNotFoundError(2, "gone")
        raise AssertionError(path)

    monkeypatch.setattr(pc, "open", controlled, raising=False)  # the census module's own reads only
    assert pc._proc_identity(4242).state == pc.IDENTITY_UNREADABLE, "denied is not absent"
    assert pc._proc_identity(4243).state == pc.IDENTITY_ABSENT


def test_rotation_carries_the_previous_markers_so_an_old_setsid_child_is_still_named(tmp_path):
    first = ps.task_scope_marker(tmp_path, "t-rot")
    old = _sleeper({first: "1"})  # a marker-visible child of the first attempt
    try:
        path = ps.task_scope_path(tmp_path, "t-rot")
        record = ps.task_scope_record(tmp_path, "t-rot")
        path.write_text(json.dumps({**record, "cleanup": {"state": "pending", "reason": "census_failed"}}), encoding="utf-8")
        second = ps.task_scope_marker(tmp_path, "t-rot")
        rotated = ps.task_scope_record(tmp_path, "t-rot")
        assert second != first and rotated["previous_markers"] == [first]
        assert ps._record_markers(rotated) == [second, first]
        outcome = ps.end_scope(markers=ps._record_markers(rotated), exclude={os.getpid(), 1}, grace_sec=0.2)
        assert outcome["ended"] == [old.pid] and _gone(old.pid)
    finally:
        _end(old)


def test_the_census_reader_carries_no_scope_marker_and_pins_the_c_locale(monkeypatch):
    install, task = ps.mint_marker(ps.INSTALL_SCOPE_PREFIX), ps.mint_marker(ps.TASK_SCOPE_PREFIX)
    monkeypatch.setenv(install, "1")
    monkeypatch.setenv(task, "1")
    env = pc._ps_env()
    assert not ps.scope_entries(env), "the ps child never lists itself as a member"
    assert env["LC_ALL"] == "C" and env["LANG"] == "C"


def test_proc_stat_rows_need_no_ps_and_spell_births_like_lstart():
    data = (b"1234 (a comm) with) parens) S 1 1234 1234 0 -1 4194560 100 0 0 0 5 3 0 0 20 0 1 0 98765 1000000 50 "
            b"18446744073709551615 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0")
    state, ppid, pgid, epoch = pc.parse_proc_stat(data, boot_epoch=1_700_000_000, hz=100)
    assert pc._stat_birth(data, 1_700_000_000, 100) == (state, ppid, pgid, epoch, 98765)
    assert (state, ppid, pgid, epoch) == ("S", 1, 1234, 1_700_000_987.0), "btime + starttime // CLK_TCK, as procps prints it"
    text = pc.lstart_text(epoch)
    assert pc._LSTART_RE.match(text) and pc.birth_epoch(text) == epoch
    assert pc._state_letter("Z") == pc.IDENTITY_ZOMBIE and pc._state_letter("Ss") == pc.IDENTITY_ALIVE


def test_the_lstart_spelling_is_english_under_a_non_english_lc_time():
    """grok 3: the engine writes the C-locale spelling; a server whose LC_TIME is German
    must still spell (and compare) a ``/proc`` birth the same way."""
    import locale

    saved = locale.setlocale(locale.LC_TIME)
    epoch = 1_700_000_987.0
    try:
        try:
            locale.setlocale(locale.LC_TIME, "de_DE.UTF-8")
        except locale.Error:
            pytest.skip("no non-English LC_TIME locale on this host")
        if time.strftime("%a", time.localtime(epoch)) in pc._WEEKDAYS:
            pytest.skip("this host's de_DE spelling is indistinguishable from English")
        text = pc.lstart_text(epoch)
        weekday, month = text.split()[:2]
        assert weekday in pc._WEEKDAYS and month in pc._MONTH_NAMES, text
        assert pc._LSTART_RE.match(text) and pc.birth_epoch(text) == epoch
    finally:
        locale.setlocale(locale.LC_TIME, saved)
