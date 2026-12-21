"""The desktop_agents entries in other programs' settings across a moved Python, someone's edits, Stop and uninstall.

Synthetic settings files in a temporary home: no real program, socket or global config is touched. The plain add,
merge, race and quoting cases are in ``test_desktop_agents_skill.py``."""
from __future__ import annotations

import contextlib
import importlib
import json
import os
import pathlib
import shutil
import sqlite3
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import extension_loader, skill_uninstall_state
from ouroboros.contracts.skill_payload_policy import SKILL_OUTSIDE_SETTINGS
from ouroboros.gateway.router import collect_routes
from ouroboros.marketplace.install import uninstall_skill
from ouroboros.skill_builtin import install_builtin_skill
from ouroboros.skill_loader import find_skill, skill_state_dir
from ouroboros.skill_source_install import SkillInstallError, uninstall_installed
from ouroboros.skill_uninstall_state import (
    UNINSTALL_TOMBSTONE_FILENAME, delete_local_skill, outside_connections_held, still_connected,
    sweep_uninstalled_skill_state,
)
from tests._client_contract import assert_bound
from tests._skill_removal_fixtures import hub_install

SKILL = pathlib.Path(__file__).resolve().parents[1] / "skills" / "desktop_agents"
BOTH = ("cursor_hooks", "antigravity_sidecar")
PLACES = ["~/.cursor/hooks.json", "~/.gemini/config/sidecars/ouroboros-bridge/sidecar.json"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """One person's home for the skill (its operator home) and for the host."""
    person = tmp_path / "home"
    (person / ".cursor").mkdir(parents=True)
    for name in ("HOME", "USERPROFILE", "CLAUDEXOR_OPERATOR_HOME"):
        monkeypatch.setenv(name, str(person))
    return person


@pytest.fixture
def cn(home, monkeypatch):
    monkeypatch.syspath_prepend(str(SKILL.parent))
    connect = importlib.import_module("desktop_agents.lib.connect")
    monkeypatch.setattr(connect, "hook_interpreter", connect._resolve_interpreter)  # its launch has its own test
    monkeypatch.setattr(connect.sys, "executable", "/mount/first/python3")
    return connect


@pytest.fixture
def shipped(tmp_path, monkeypatch):
    """The bundled skill as the product lands it: its data root and its state directory there."""
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    data = tmp_path / "data"
    (data / "skills").mkdir(parents=True)
    landed = install_builtin_skill(SKILL.name, drive_root=data, seed_dir=SKILL.parent)
    assert landed["ok"], landed
    return data, skill_state_dir(data, SKILL.name)


def _enable_both(cn, state):
    for target in BOTH:
        done = cn.run_action(target, "enable", state)
        assert done["status"] == "ok" and done["changed"] is True and done["enabled"] is True


def _stop(cn):
    return json.loads(cn.cursor_hooks_file().read_text("utf-8"))["hooks"]["stop"]


def _files(*roots):
    return {path: path.read_bytes() for root in roots for path in sorted(root.rglob("*")) if path.is_file()}


def _reset_waits_for(data):
    with outside_connections_held(data) as places:
        assert {skill for skill, _place in places} <= {SKILL.name}
        return [place for _skill, place in places]


def test_a_moved_python_moves_our_entries_in_place_and_says_nothing(cn, home, tmp_path, monkeypatch):
    state, hooks = tmp_path / "state", cn.cursor_hooks_file()
    hooks.write_text(json.dumps({"hooks": {"stop": [{"command": "theirs"}]}}))
    _enable_both(cn, state)
    cn.set_auto_connect(state, False)  # it speaks of new connections; these stand
    hooks.write_text(json.dumps({"hooks": {"stop": [*_stop(cn), _stop(cn)[-1]]}}))  # ours twice, however that came
    monkeypatch.setattr(cn.sys, "executable", "/mount/second/python3")
    for now in (cn.cursor_status(state), cn._sidecar_files(state)):
        assert now["enabled"] is False and now["stale"] is True
    done = cn.repair(state)
    assert set(done) == set(BOTH)
    for target, result in done.items():
        assert result["status"] == "ok" and result["enabled"] is True and cn.change_notice(target, result) == ""
    assert _stop(cn) == [{"command": "theirs"}, {"command": cn._hook_command(state, "/mount/second/python3")}]
    assert json.loads(cn.sidecar_file().read_text("utf-8")) == cn._sidecar_spec(state, "/mount/second/python3")
    assert [path.name for path in cn.sidecar_file().parent.iterdir()] == ["sidecar.json"]  # no copy of our own file
    before = _files(home, state)
    assert cn.repair(state) == {} and _files(home, state) == before
    monkeypatch.setattr(cn.sys, "executable", "/mount/third/python3")  # moved again, turned off before a start
    for target in BOTH:
        off = cn.run_action(target, "disable", state)
        assert off["status"] == "ok" and off["changed"] is True
    assert _stop(cn) == [{"command": "theirs"}] and not cn.sidecar_file().parent.exists()
    assert not (state / cn.RECORD).exists()


def test_what_someone_changed_is_never_moved_joined_or_removed(cn, home, tmp_path, monkeypatch):
    state, hooks, sidecar = tmp_path / "state", cn.cursor_hooks_file(), cn.sidecar_file()
    _enable_both(cn, state)
    hooks.write_text(json.dumps({"hooks": {"stop": [{**_stop(cn)[0], "timeout": 30}]}}))
    sidecar.write_text(json.dumps({**json.loads(sidecar.read_text("utf-8")), "env": {"PERSON": "1"}}))
    monkeypatch.setattr(cn.sys, "executable", "/mount/second/python3")
    before, theirs = _files(home), (hooks.read_bytes(), sidecar.read_bytes())
    assert cn.repair(state) == {}
    for target, file in zip(BOTH, (hooks, sidecar)):
        now = cn.run_action(target, "status", state)
        assert now["enabled"] is False and "stale" not in now and str(file) in now["note"]
        for automatic in (True, False):
            refused = cn.run_action(target, "enable", state, automatic=automatic)
            assert refused["status"] == "failed" and refused["changed"] is False
            assert str(file) in refused["error"] and "someone changed it" in refused["error"]
    assert _files(home) == before
    for target in BOTH:
        assert "left in place" in cn.run_action(target, "disable", state)["note"]
    assert (hooks.read_bytes(), sidecar.read_bytes()) == theirs
    assert json.loads(cn.gemini_config().read_text("utf-8"))["sidecars"] == {"ouroboros-bridge": {"enabled": False}}
    # One someone changed that already runs today's command is the connection: ours beside it goes, none joins it.
    mine, changed = "today", {"command": "today", "timeout": 3}
    assert cn._refreshed([{"command": "earlier"}, changed], {"earlier", mine}, mine) == ([changed], True)


def test_our_old_entry_beside_one_someone_changed_stays_too(cn, home, tmp_path, monkeypatch):
    state, hooks = tmp_path / "state", cn.cursor_hooks_file()
    cn.run_action("cursor_hooks", "enable", state)
    hooks.write_text(json.dumps({"hooks": {"stop": [{**_stop(cn)[0], "timeout": 30}, _stop(cn)[0]]}}))
    monkeypatch.setattr(cn.sys, "executable", "/mount/second/python3")
    before = _files(home)
    assert cn.repair(state) == {}  # moved to today's Python, it would run a second hook beside theirs
    now = cn.run_action("cursor_hooks", "status", state)
    assert now["enabled"] is False and "stale" not in now and str(hooks) in now["note"]
    for automatic in (True, False):
        assert "someone changed it" in cn.run_action("cursor_hooks", "enable", state, automatic=automatic)["error"]
    assert _files(home) == before
    hooks.write_text(json.dumps({"hooks": {"stop": _stop(cn)[1:]}}))  # they took theirs out: ours moves
    assert cn.repair(state)["cursor_hooks"]["updated"] is True
    assert _stop(cn) == [{"command": cn._hook_command(state, "/mount/second/python3")}]


def test_only_a_person_puts_back_what_someone_took_out(cn, home, tmp_path):
    state = tmp_path / "state"
    _enable_both(cn, state)

    def refused_by_itself(*targets):
        before = _files(home)
        assert cn.repair(state) == {}
        for target in targets:
            refused = cn.run_action(target, "enable", state, automatic=True)
            assert refused["status"] == "failed" and "not put back by itself" in refused["error"]
        assert _files(home) == before
    cn.cursor_hooks_file().write_text('{"hooks": {"stop": []}}')
    cn.gemini_config().write_text('{"sidecars": {"ouroboros-bridge": {"enabled": false}}}')
    refused_by_itself(*BOTH)
    _enable_both(cn, state)
    cn.sidecar_file().unlink()
    refused_by_itself("antigravity_sidecar")


def test_the_persons_off_wins_over_a_moved_python_and_newer_copies(cn, home, tmp_path, monkeypatch):
    state = tmp_path / "state"
    _enable_both(cn, state)
    copy = cn.entry_dir(state) / "cursor_hook.py"
    copy.write_text("an earlier version")
    for target in BOTH:  # the choice was saved, then something stopped the entry from coming out
        cn.set_declined(state, target, True)
        now = cn.run_action(target, "status", state)
        assert now["enabled"] is False and now["declined"] is True
    monkeypatch.setattr(cn.sys, "executable", "/mount/second/python3")
    before = _files(home, state)
    assert cn.repair(state) == {}
    for target in BOTH:
        assert "person's choice" in cn.run_action(target, "enable", state, automatic=True)["error"]
    assert _files(home, state) == before
    cn.set_declined(state, "cursor_hooks", False)
    done = cn.repair(state)
    assert set(done) == {"copies", "cursor_hooks"} and done["copies"] == {"status": "ok", "changed": True}
    assert done["cursor_hooks"]["updated"] is True
    assert copy.read_bytes() == (SKILL / "hooks" / "cursor_hook.py").read_bytes()


def test_auto_connect_turned_off_during_the_python_check_adds_nothing(cn, home, tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setattr(cn, "hook_interpreter",
                        lambda: cn.set_auto_connect(state, False) and cn._resolve_interpreter())
    for target in BOTH:
        refused = cn.run_action(target, "enable", state, automatic=True)
        assert refused["status"] == "failed" and "automatic connecting is off" in refused["error"]
    assert _files(home) == {} and not (state / cn.RECORD).exists()
    _enable_both(cn, state)  # a person asked


def test_choices_that_cannot_be_read_are_kept_and_connect_nothing(cn, home, tmp_path, monkeypatch):
    """Unread is not the default: while the person's settings.json fails to read, no new choice replaces their saved
    disable and nothing connects by itself; only an absent file means every default."""
    state = tmp_path / "state"
    state.mkdir()
    saved, read = state / "settings.json", pathlib.Path.read_text
    saved.write_text(json.dumps({"declined": ["cursor_hooks"]}), encoding="utf-8")
    before, choices = _files(home), saved.read_bytes()
    service = importlib.import_module("desktop_agents.lib.service").Service(state)

    def failing(path, *args, **kwargs):  # a passing read failure of this one file
        if path == saved:
            raise PermissionError(13, "busy")
        return read(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "read_text", failing)
        with pytest.raises(cn.ConnectError, match="cannot be read"):
            cn.set_auto_connect(state, True)
        with pytest.raises(cn.ConnectError, match="cannot be read"):
            cn.set_declined(state, "cursor_hooks", False)
        for target in BOTH:
            refused = cn.run_action(target, "enable", state, automatic=True)
            assert refused["status"] == "failed" and not refused["changed"] and "cannot be read" in refused["error"]
            assert "cannot be read" in cn.run_action(target, "status", state)["error"]
        assert cn.repair(state) == {} and service._hook_road({}, set()) == "off"
        notices = []
        assert service._auto_connect("cursor_hooks", {}, notices) is False and "cannot be read" in notices[0]["text"]
        assert service.connect("auto_connect", "status")["status"] == "failed"
        assert service.connect("auto_connect", "enable")["status"] == "failed"
    assert _files(home) == before and saved.read_bytes() == choices
    saved.write_text("[]", encoding="utf-8")
    with pytest.raises(cn.ConnectError, match="not a JSON object"):
        cn.set_auto_connect(state, True)
    saved.unlink()  # none at all: every default, and a choice is saved
    assert cn.settings(state) == {} and cn.set_auto_connect(state, False) == {"auto_connect": False}


def test_a_start_writes_only_for_an_entry_that_runs_now(cn, home, tmp_path, monkeypatch):
    state, lock = tmp_path / "state", cn.connection_lock
    state.mkdir()
    assert cn.repair(state) == {} and not list(state.iterdir())  # never connected: not even the lock
    _enable_both(cn, state)
    copy = cn.entry_dir(state) / "fence.py"
    copy.write_text("an earlier version")
    stopped = cn.repair(state, may_act=lambda: False)["copies"]
    assert stopped["status"] == "failed" and stopped["changed"] is False
    made, create = [], cn._create_private
    with monkeypatch.context() as patch:  # a Stop while the new copy is being prepared
        patch.setattr(cn, "_create_private", lambda *args: made.append(create(*args)))
        stopped = cn.repair(state, may_act=lambda: not made)
    assert set(stopped) == {"copies"} and stopped["copies"]["status"] == "failed" and len(made) == 1
    assert copy.read_text() == "an earlier version" and not list(copy.parent.glob("*.tmp"))

    @contextlib.contextmanager
    def taken_out_meanwhile(state_dir):  # between the first look and the lock
        with lock(state_dir):
            cn.cursor_hooks_file().write_text('{"hooks": {"stop": []}}')
            cn.gemini_config().write_text('{"sidecars": {"ouroboros-bridge": {"enabled": false}}}')
            yield
    with monkeypatch.context() as patch:
        patch.setattr(cn, "connection_lock", taken_out_meanwhile)
        assert cn.repair(state) == {}
    assert cn.repair(state) == {} and copy.read_text() == "an earlier version"


def test_stop_is_asked_right_before_every_change(cn, home, tmp_path):
    state, hooks, sidecar = tmp_path / "state", cn.cursor_hooks_file(), cn.sidecar_file()
    hooks.write_text('{"hooks": {"stop": []}}')
    before = _files(home)
    for target in BOTH:
        assert cn.run_action(target, "enable", state, may_act=lambda: False)["error"].startswith("stopped first")
    assert _files(home) == before
    # During the first copy of the person's file: the copy stays, the file and the record do not change.
    backup = hooks.with_name("hooks.json.ouroboros-backup")
    stopped = cn.run_action("cursor_hooks", "enable", state, may_act=lambda: not backup.exists())
    assert stopped["status"] == "failed" and stopped["changed"] is False
    assert _files(home) == {**before, backup: before[hooks]} and not (state / cn.RECORD).exists()
    # Between the sidecar's two files: its words say which one changed, and nothing is switched on.
    partial = cn.run_action("antigravity_sidecar", "enable", state, may_act=lambda: not sidecar.exists())
    assert partial["status"] == "failed" and partial["changed"] is True and "not switched on" in partial["error"]
    assert not cn.gemini_config().exists()
    _enable_both(cn, state)
    before = _files(home, state)
    for target in BOTH:
        assert cn.run_action(target, "disable", state, may_act=lambda: False)["changed"] is False
        with pytest.raises(cn.ConnectError):
            cn.set_declined(state, target, True, may_act=lambda: False)
    with pytest.raises(cn.ConnectError):
        cn.set_auto_connect(state, False, may_act=lambda: False)
    assert _files(home, state) == before

    def while_written():  # a Stop while the new choice is written: the earlier one stays, and no copy of it
        return not list(state.glob("settings.json.*.tmp"))
    with pytest.raises(cn.ConnectError):
        cn.set_declined(state, "cursor_hooks", True, may_act=while_written)
    with pytest.raises(cn.ConnectError):
        cn.set_auto_connect(state, False, may_act=while_written)
    assert _files(home, state) == before


@pytest.mark.parametrize("target", BOTH)
@pytest.mark.parametrize("step, placed", [
    ("python", []), ("connect.lock", []), ("cursor_hook.py.", []),
    ("fence.py.", ["antigravity_sidecar.py", "cursor_hook.py"]),
    (".ouroboros-tmp", ["antigravity_sidecar.py", "cursor_hook.py", "fence.py"])])
def test_a_stop_during_a_slow_step_puts_nothing_more_in_place(cn, home, tmp_path, monkeypatch, target, step, placed):
    """The Python check, the wait for the lock, a script's copy, the new file beside the person's own."""
    state, lock, create, stopped = tmp_path / "state", cn.connection_lock, cn._create_private, []
    cn.cursor_hooks_file().write_text('{"hooks": {"stop": []}}')
    before = _files(home)

    def reached(name):
        if step in name:
            stopped.append(name)

    def checked():
        reached("python")
        return cn._resolve_interpreter()

    @contextlib.contextmanager
    def waited(state_dir):
        with lock(state_dir):
            reached("connect.lock")
            yield

    def created(path, data, mode):
        create(path, data, mode)
        reached(path.name)
    monkeypatch.setattr(cn, "hook_interpreter", checked)
    monkeypatch.setattr(cn, "connection_lock", waited)
    monkeypatch.setattr(cn, "_create_private", created)
    done = cn.run_action(target, "enable", state, may_act=lambda: not stopped)
    assert done["status"] == "failed" and done["changed"] is False and done["error"].startswith("stopped first")
    assert len(stopped) == 1 and _files(home) == before  # no copy of the person's file, nothing left beside it
    assert not (state / cn.RECORD).exists() and sorted(p.name for p in cn.entry_dir(state).glob("*")) == placed


@pytest.mark.parametrize("existed", [True, False])
def test_a_save_made_while_stop_is_asked_is_never_overwritten(cn, home, tmp_path, existed):
    """Asking ``may_act`` can wait: the file is read again after its answer, so the person's save stays."""
    state, hooks, theirs, saved = tmp_path / "state", cn.cursor_hooks_file(), b'{"theirs": 1}', []
    if existed:
        hooks.write_text('{"hooks": {"stop": []}}')

    def answered():  # our new file is ready beside theirs: the next step would put it in place
        if not saved and list(hooks.parent.glob("*.ouroboros-tmp")):
            saved.append(hooks.write_bytes(theirs))
        return True
    done = cn.run_action("cursor_hooks", "enable", state, may_act=answered)
    assert saved and done["status"] == "failed" and done["changed"] is False and "changed while" in done["error"]
    assert _files(home) == {hooks: theirs} and not (state / cn.RECORD).exists()  # no copy, no new file, no row


def test_a_file_made_in_the_last_instant_is_never_replaced(cn, home, tmp_path, monkeypatch):
    state, hooks, publish = tmp_path / "state", cn.cursor_hooks_file(), cn.publish_exclusive

    def made_meanwhile(temporary, target):
        target.write_bytes(b'{"theirs": 1}')
        return publish(temporary, target)
    monkeypatch.setattr(cn, "publish_exclusive", made_meanwhile)
    done = cn.run_action("cursor_hooks", "enable", state)
    assert done["status"] == "failed" and done["changed"] is False and "changed while" in done["error"]
    assert _files(home) == {hooks: b'{"theirs": 1}'} and not (state / cn.RECORD).exists()
    hooks.unlink()
    monkeypatch.setattr(cn, "publish_exclusive", lambda *_args: "neither a hard link nor an exclusive rename")
    done = cn.run_action("cursor_hooks", "enable", state)  # a volume that cannot create a file only if it is new
    assert done["status"] == "failed" and "without risking a file made meanwhile" in done["error"]
    assert _files(home) == {} and not (state / cn.RECORD).exists()


def test_a_sidecar_edited_while_it_is_being_removed_stays(cn, home, tmp_path):
    state, sidecar = tmp_path / "state", cn.sidecar_file()
    cn.run_action("antigravity_sidecar", "enable", state)
    theirs = json.dumps({**json.loads(sidecar.read_text("utf-8")), "env": {"PERSON": "1"}})

    def answered():  # its switch is out of config.json: the next step removes the file
        if "ouroboros-bridge" not in json.loads(cn.gemini_config().read_text("utf-8")).get("sidecars", {}):
            sidecar.write_text(theirs)
        return True
    done = cn.run_action("antigravity_sidecar", "disable", state, may_act=answered)
    assert done["status"] == "failed" and done["changed"] is True and "still there" in done["error"]
    assert sidecar.read_text("utf-8") == theirs


def test_a_disable_inside_the_callers_lock_asks_no_sidecar_and_starts_no_python(cn, tmp_path, monkeypatch):
    state = tmp_path / "state"
    _enable_both(cn, state)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("not under the lock")
    monkeypatch.setattr(cn.antigravity, "bridge_state", forbidden)
    monkeypatch.setattr(cn, "hook_interpreter", forbidden)
    with cn.connection_lock(state):  # the caller's save, removal and withdrawal are one step
        for target in BOTH:
            cn.set_declined(state, target, True, locked=True)
            off = cn.run_action(target, "disable", state, locked=True)
            assert off["status"] == "ok" and off["changed"] is True and off["declined"] is True
            assert "socket_ready" not in off
    assert _stop(cn) == [] and not cn.sidecar_file().exists()


def test_the_record_speaks_only_for_its_own_folder(cn, home, tmp_path, monkeypatch):
    state, copied = tmp_path / "state", tmp_path / "copied"
    _enable_both(cn, state)
    shutil.copytree(state, copied)  # a restored or duplicated data folder: the entries are the first one's
    monkeypatch.setattr(cn.sys, "executable", "/mount/second/python3")
    before = _files(home)
    assert cn.repair(copied) == {}
    for target in BOTH:
        assert cn.run_action(target, "disable", copied)["changed"] is False
    (state / cn.RECORD).write_text("not json")  # an earlier command nobody can prove any more stays, and is named
    assert cn.repair(state) == {}
    for target in BOTH:
        assert cn.run_action(target, "enable", state)["status"] == "failed"
    assert _files(home) == before


@pytest.mark.parametrize("target", BOTH)
def test_the_notice_says_in_plain_words_what_changed_and_was_kept_and_the_result_where(cn, tmp_path, target):
    state, file = tmp_path / "state", cn.cursor_hooks_file() if target == BOTH[0] else cn.gemini_config()
    backup, program = file.with_name(f"{file.name}.ouroboros-backup"), "Cursor" if target == BOTH[0] else "Antigravity"

    def enabled():
        done = cn.run_action(target, "enable", state)
        return cn.change_notice(target, done), (done.get("changes") or [{}])[-1]
    none, row = enabled()
    assert "There was no such settings file before." in none and not backup.exists() and "copy" not in row
    file.write_bytes(b'{"theirs": 1}')
    new, row = enabled()
    assert "A copy of that settings file as it was is saved beside it." in new and row["copy"] == str(backup)
    file.write_bytes(b'{"theirs": 2}')
    earlier, row = enabled()
    assert "The copy saved before Ouroboros first changed it is still beside it." in earlier
    assert row["copy"] == str(backup) and backup.read_bytes() == b'{"theirs": 1}'
    assert enabled()[0] == ""  # nothing changed, nothing to say
    for text in (none, new, earlier):  # no path, file name or call: those are the result's
        assert len(text) <= 400 and f"ask Ouroboros to disconnect {program};" in text and "Off leaves it" in text
        assert not any(mark in text for mark in ("/", "~", ".json", "backup", "desktop_agent_connect", "="))


@pytest.mark.parametrize("target", BOTH)
def test_a_change_whose_notice_was_never_written_down_is_told_once_at_start_while_its_file_holds_it(
        cn, home, tmp_path, target):
    """A process that ends after another program's file changed, before its notice was written down, leaves that
    notice's key and room marked on the change's own registration row. The next start writes it down once, with that
    key and room, in the words the change would have used, and only while the file still holds the change. Nothing is
    changed or sent again."""
    state, file = tmp_path / "state", cn.cursor_hooks_file() if target == BOTH[0] else cn.gemini_config()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b'{"theirs": 1}')
    room, told = {"project_id": "p1", "incarnation": "i1"}, []
    owed = {"key": f"desktop-agents-settings.{target}.dag-1", "return_to": room, "origin_task_id": "abcd1234"}

    def owe(mark, text):
        told.append((mark["key"], mark["return_to"], mark["origin_task_id"], text))

    def marks():
        return {row["owed"]["key"] for rows in cn._registrations(state).values() for row in rows if "owed" in row}

    done = cn.run_action(target, "enable", state, automatic=True, owed=owed)  # and the process ends right here
    words = cn.change_notice(target, done)
    assert words and done["changes"][-1]["backup"] == "new" and marks() == {owed["key"]}
    files = _files(home)
    cn.owed_notices(state, owe)
    assert told == [(owed["key"], room, "abcd1234", words)]
    assert marks() == set() and _files(home) == files and cn._registrations(state)[target]
    cn.owed_notices(state, owe)
    assert len(told) == 1

    assert cn.run_action(target, "disable", state)["status"] == "ok"
    before = _files(home)
    assert cn.run_action(target, "enable", state, owed={**owed, "key": "later"})["changed"] and marks() == {"later"}
    for path in set(_files(home)) - set(before):  # someone takes the change out again before the next start
        path.unlink()
    for path, raw in before.items():
        path.write_bytes(raw)
    cn.owed_notices(state, owe)
    assert len(told) == 1 and marks() == set()  # no change left to tell of: nothing is told, and the mark leaves


def test_an_owed_cursor_notice_survives_the_person_adding_keys_beside_its_command(cn, home, tmp_path):
    """A crash after the hook was added, then the person adds ``timeout`` to that same entry: Cursor still runs the
    command, so the change is told once at the next start, and the person's edit stays as they wrote it."""
    state, file = tmp_path / "state", cn.cursor_hooks_file()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b'{"theirs": 1}')
    owed, told = {"key": "k-edit", "return_to": {"project_id": "p1"}, "origin_task_id": "t1"}, []
    done = cn.run_action("cursor_hooks", "enable", state, automatic=True, owed=owed)  # the process ends here
    words, data = cn.change_notice("cursor_hooks", done), json.loads(file.read_text(encoding="utf-8"))
    mine = data["hooks"]["stop"][-1]["command"]
    data["hooks"]["stop"][-1] = {"command": mine, "timeout": 30}
    file.write_text(json.dumps(data), encoding="utf-8")
    edited = file.read_bytes()
    assert cn.cursor_status(state)["enabled"] is True  # the hook still counts as present
    assert cn.owed_notices(state, lambda mark, text: told.append((mark["key"], text))) is True
    assert words and told == [("k-edit", words)] and file.read_bytes() == edited


def test_an_automatic_enable_of_files_that_already_hold_it_marks_and_tells_nothing(cn, home, tmp_path, monkeypatch):
    """Files that already hold the connection change nothing, so no notice is ever marked: a process that ends
    anywhere in such an enable leaves nothing to tell at the next start."""
    state = tmp_path / "state"
    _enable_both(cn, state)
    before, saved, told, save = _files(home), [], [], cn._save_registrations
    monkeypatch.setattr(cn, "_save_registrations",
                        lambda state_dir, name, rows: saved.append(rows) or save(state_dir, name, rows))
    for target in BOTH:
        owed = {"key": f"k-{target}", "return_to": {"project_id": "p1"}, "origin_task_id": "t1"}
        done = cn.run_action(target, "enable", state, automatic=True, owed=owed)
        assert done["status"] == "ok" and done["changed"] is False and cn.change_notice(target, done) == ""
    assert saved and not any("owed" in row for rows in saved for row in rows) and _files(home) == before
    assert cn.owed_notices(state, lambda mark, text: told.append(text)) is True and told == []


@pytest.mark.parametrize("target", BOTH)
def test_a_start_tells_a_change_only_by_its_file_and_keeps_one_it_cannot_read_owed(cn, home, tmp_path, target,
                                                                                   monkeypatch):
    """A notice is marked only at its change, right before the file is replaced, with the file's bytes before and
    after. A process that ended there tells nothing at the next start, or for an Antigravity sidecar written before
    its switch, that part. A file of the change that cannot be read (a folder where it was) keeps the notice owed,
    with no word of success or of a part, until it can be read."""
    state, file = tmp_path / "state", cn.cursor_hooks_file() if target == BOTH[0] else cn.gemini_config()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b'{"theirs": 1}')
    owed, at_mark, told, save = {"key": "k1", "return_to": {"project_id": "p1"}, "origin_task_id": "t1"}, [], [], \
        cn._save_registrations

    def saving(state_dir, name, rows):  # the home and record as each new mark is written down
        save(state_dir, name, rows)
        if sum("owed" in row for row in rows) > len(at_mark):
            at_mark.append((_files(home), (state / cn.RECORD).read_bytes()))

    def back_to(files, record):  # as a process that ended there left them
        for path in set(_files(home)) - set(files):
            path.unlink()
        for path, raw in files.items():
            path.write_bytes(raw)
        (state / cn.RECORD).write_bytes(record)

    def start():
        told.clear()
        return cn.owed_notices(state, lambda mark, text: told.append((mark["key"], text)))

    monkeypatch.setattr(cn, "_save_registrations", saving)
    done = cn.run_action(target, "enable", state, automatic=True, owed=owed)
    monkeypatch.setattr(cn, "_save_registrations", save)
    after, record, words = _files(home), (state / cn.RECORD).read_bytes(), cn.change_notice(target, done)
    parts = [[]] if target == BOTH[0] else [[], [("k1", cn.partly_notice(target))]]  # sidecar, then its switch
    assert words and len(at_mark) == len(parts)
    for (files, marked), expected in zip(at_mark, parts):
        back_to(files, marked)
        assert start() is True and told == expected
    back_to(after, record)
    file.unlink()
    file.mkdir()
    assert start() is False and told == [] and cn._mark(cn._registrations(state)[target][-1]) == "k1"
    file.rmdir()
    file.write_bytes(after[file])
    assert start() is True and told == [("k1", words)]
    assert start() is True and told == []


def test_a_persons_uninstall_waits_until_the_connection_is_out(cn, home, shipped, monkeypatch):
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", "[]")
    (data, state), uninstall = shipped, f"/api/skills/{SKILL.name}/uninstall"
    app = Starlette(routes=collect_routes(data_dir=data))
    app.state.drive_root = data
    with TestClient(app) as client:
        for target, place in zip(BOTH, PLACES):
            cn.run_action(target, "enable", state)
            before = _files(home)
            refused = client.post(uninstall)
            assert refused.status_code == 409 and assert_bound("POST /api/skills/{skill}/uninstall", refused)
            assert refused.json()["code"] == "still_connected" and place in refused.json()["error"]
            assert find_skill(data, SKILL.name) is not None and not (state / UNINSTALL_TOMBSTONE_FILENAME).exists()
            assert _files(home) == before  # the host only reads another program's settings
            cn.run_action(target, "disable", state)
        cn.run_action("cursor_hooks", "enable", state)
        cn.cursor_hooks_file().write_text(json.dumps({"hooks": {"stop": [{**_stop(cn)[0], "timeout": 30}]}}))
        assert "left in place" in cn.run_action("cursor_hooks", "disable", state)["note"]
        assert client.post(uninstall).json()["code"] == "still_connected"  # theirs to delete
        cn.cursor_hooks_file().write_text("{}")
        assert client.post(uninstall).json()["ok"] is True
    assert find_skill(data, SKILL.name) is None


def _removed_only_once_the_connection_is_out(cn, state, remove, monkeypatch):
    """A removal of this name refuses before anything changes while an entry stands; a setup that was still running at
    that look and ends during the unload is seen at the last look, and the skill stays and is loaded again; once the
    entry is out it is removed. ``remove()`` answers ``(code, words, payload still there)``."""
    monkeypatch.setattr(skill_uninstall_state, "_CONNECTION_WAIT_SEC", 0.2)
    monkeypatch.setattr(cn, "LOCK_WAIT_SEC", 0.2)
    loaded = []
    cn.run_action("cursor_hooks", "enable", state)
    code, words, kept = remove()
    assert (code, kept) == ("still_connected", True) and PLACES[0] in words and (state / cn.RECORD).exists()
    assert cn.run_action("cursor_hooks", "disable", state)["changed"] is True
    def connected_during_the_unload(_name):
        cn.run_action("cursor_hooks", "enable", state)
    def load_again(name, *_args, **_kwargs):  # a failure here is only logged: ``loaded`` stays empty then
        with cn.connection_lock(state):  # free by now: loading the skill may take it
            loaded.append(name)
    monkeypatch.setattr(extension_loader, "reconcile_extension", load_again)
    with monkeypatch.context() as patch:
        patch.setattr(extension_loader, "unload_extension", connected_during_the_unload)
        code, words, kept = remove()
    assert (code, kept, loaded) == ("still_connected", True, [SKILL.name]) and PLACES[0] in words
    assert cn.run_action("cursor_hooks", "disable", state)["changed"] is True
    assert remove() == ("", "", False)


def test_a_persons_delete_of_a_skill_of_this_name_made_here_waits_until_the_connection_is_out(
        cn, home, tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", "[]")
    data = tmp_path / "data"
    payload = data / "skills" / "external" / SKILL.name
    (payload / "scripts").mkdir(parents=True)
    (payload / "SKILL.md").write_text(
        f"---\nname: {SKILL.name}\ndescription: A copy made here\nversion: \"1.0.0\"\ntype: script\nruntime: python3\n"
        "scripts:\n  - name: check.py\n    description: Fixture\n---\n# A copy\n", encoding="utf-8")
    (payload / "scripts" / "check.py").write_text("print('fixture')\n", encoding="utf-8")
    state = skill_state_dir(data, SKILL.name)

    def delete():
        done = delete_local_skill(data, find_skill(data, SKILL.name), payload_root=f"skills/external/{SKILL.name}")
        assert done.get("ok") or done["status_code"] == 409, done
        assert not done.get("ok") or (done["deleted_state"] and not state.exists())
        return done.get("code", ""), done.get("error", ""), payload.is_dir()
    _removed_only_once_the_connection_is_out(cn, state, delete, monkeypatch)


def test_a_clawhub_uninstall_of_a_skill_of_this_name_waits_until_the_connection_is_out(
        cn, home, tmp_path, monkeypatch):
    data = tmp_path / "data"
    payload = data / "skills" / "clawhub" / SKILL.name
    payload.mkdir(parents=True)
    (payload / ".clawhub.json").write_text("{}", encoding="utf-8")
    state = skill_state_dir(data, SKILL.name)

    def uninstall():
        done = uninstall_skill(data, sanitized_name=SKILL.name)
        assert done.ok == (state / UNINSTALL_TOMBSTONE_FILENAME).exists(), done  # marked only once removed
        return done.code, done.error, payload.is_dir()
    _removed_only_once_the_connection_is_out(cn, state, uninstall, monkeypatch)


def test_a_setup_still_running_and_a_persons_uninstall_never_cross(cn, home, shipped, monkeypatch):
    """One that ends during the unload is seen, and the skill stays and is loaded again; one that does not end holds
    the removal off; one still checking its Python finds no skill afterwards and writes nothing."""
    monkeypatch.setattr(skill_uninstall_state, "_CONNECTION_WAIT_SEC", 0.2)
    monkeypatch.setattr(cn, "LOCK_WAIT_SEC", 0.2)
    (data, state), loaded = shipped, []

    def installed():
        return find_skill(data, SKILL.name) is not None

    def load_again(name, *_args, **_kwargs):
        with cn.connection_lock(state):  # free by now: loading the skill may take it
            loaded.append(name)
    monkeypatch.setattr(extension_loader, "reconcile_extension", load_again)
    with monkeypatch.context() as patch:
        patch.setattr(extension_loader, "unload_extension",
                      lambda _name: cn.run_action("cursor_hooks", "enable", state, may_act=installed))
        with pytest.raises(SkillInstallError, match="hooks.json") as refused:
            uninstall_installed(data, SKILL.name, explicit=True)
    assert refused.value.code == "still_connected" and refused.value.status == 409 and loaded == [SKILL.name]
    assert installed() and not (state / UNINSTALL_TOMBSTONE_FILENAME).exists()
    assert cn.run_action("cursor_hooks", "disable", state)["changed"] is True
    with cn.connection_lock(state), pytest.raises(SkillInstallError, match="connect.lock"):
        uninstall_installed(data, SKILL.name, explicit=True)
    assert installed()
    before = _files(home)
    monkeypatch.setattr(cn, "hook_interpreter",
                        lambda: uninstall_installed(data, SKILL.name, explicit=True) and cn._resolve_interpreter())
    late = cn.run_action("cursor_hooks", "enable", state, may_act=installed)
    assert not installed() and late["status"] == "failed" and late["error"].startswith("stopped first")
    assert _files(home) == before and not (state / cn.RECORD).exists()


@pytest.mark.parametrize("explicit", [True, False])
def test_the_first_setup_ever_cannot_begin_between_the_last_look_and_the_removal(cn, home, shipped, monkeypatch,
                                                                                 explicit):
    (data, state), remove, tried = shipped, shutil.rmtree, []
    payload, before = pathlib.Path(find_skill(data, SKILL.name).skill_dir), _files(home)
    monkeypatch.setattr(cn, "LOCK_WAIT_SEC", 0.2)
    assert not (state / "connect.lock").exists()  # it never connected

    def removing(path, *args, **kwargs):
        if pathlib.Path(path) == payload:  # its files still stand, so a setup may still begin
            tried.append(cn.run_action("cursor_hooks", "enable", state, may_act=payload.exists))
        remove(path, *args, **kwargs)
    monkeypatch.setattr(shutil, "rmtree", removing)
    assert uninstall_installed(data, SKILL.name, explicit=explicit)["ok"] and not payload.exists()
    assert [done["status"] for done in tried] == ["failed"] and "still running" in tried[0]["error"]
    assert _files(home) == before and not (state / cn.RECORD).exists()


def test_the_host_opens_only_its_own_list_whatever_other_metadata_says(cn, home, tmp_path, shipped, monkeypatch):
    (data, state), opened, read = shipped, [], skill_uninstall_state._plain_bytes
    record, outside = state / cn.RECORD, tmp_path / "outside.json"
    listed = {target: {home / file for file in files} for target, files in SKILL_OUTSIDE_SETTINGS[SKILL.name].items()}
    assert listed == {BOTH[0]: {cn.cursor_hooks_file()}, BOTH[1]: {cn.sidecar_file(), cn.gemini_config()}}
    assert cn.sidecar_file().parent.name == cn.antigravity.SIDECAR_ID and still_connected(data, SKILL.name) == []
    _enable_both(cn, state)
    written = json.loads(record.read_text("utf-8"))
    assert {target: {pathlib.Path(row["file"]) for row in rows} for target, rows in written["registrations"].items()} \
        == listed
    outside.write_text(json.dumps({"runs": str(cn.entry_dir(state))}))  # what a followed path would show
    copy = pathlib.Path(find_skill(data, SKILL.name).skill_dir)
    (copy / ".seed-origin").unlink()  # edited by hand: it still stands among the built-ins, and is none
    manifest, names = copy / "SKILL.md", f"---\noutside_settings: [{json.dumps(str(outside))}]\n"
    manifest.write_text(manifest.read_text("utf-8").replace("---\n", names, 1), "utf-8")
    edited = find_skill(data, SKILL.name)
    assert (edited.location, edited.source, edited.manifest.raw_extra["outside_settings"]) == (
        "native", "external", [str(outside)])
    (state / UNINSTALL_TOMBSTONE_FILENAME).write_text(json.dumps({"outside_settings": [str(outside)]}))
    monkeypatch.setattr(skill_uninstall_state, "_plain_bytes", lambda file, top: opened.append(file) or read(file, top))
    entry = written["registrations"][BOTH[0]][0]["value"]  # it runs our script, yet none of these is a listed file
    strangers = [*({"file": str(file), "value": entry} for file in (
        outside, ".cursor/hooks.json", home / "other.json", tmp_path / "other" / PLACES[1][2:])),
        {"file": str(tmp_path / "other/.cursor/hooks.json"), "value": {}}]  # nor this one's value an entry of ours
    records = ["not json", *(json.dumps({**written, **changed}) for changed in (
        {}, {"state": str(tmp_path)}, {"state": None}, {"registrations": {}}, {"registrations": "not rows"},
        {"registrations": {BOTH[0]: strangers, "another": strangers}}))]

    def looked(text):
        opened.clear()
        record.write_text(text)
        return _reset_waits_for(data), set(opened)
    every = {record, *listed[BOTH[0]], *listed[BOTH[1]]}
    for text in records:  # none hides an entry that stands, or opens another file
        assert looked(text) == (PLACES, every)
    with pytest.raises(SkillInstallError, match="hooks.json") as refused:
        uninstall_installed(data, SKILL.name, explicit=True)
    assert refused.value.code == "still_connected"
    for file in every - {record}:
        file.write_text("{}")
    for text in records:  # nor holds anything once the entries are out
        assert looked(text) == ([], every)


def test_a_cursor_hook_with_an_args_list_still_runs_its_command_so_its_scripts_stay(cn, home, shipped):
    """Cursor runs a hook's ``command`` through its shell and ignores ``args``: an entry someone gave ``"args": []``
    still runs our script, so the skill leaves it in place and the host's uninstall waits for it. Antigravity's
    ``command`` with ``args`` stays a program and its decoded arguments."""
    from ouroboros.contracts.skill_payload_policy import names_folder, reads_argv

    (data, state), hooks = shipped, cn.cursor_hooks_file()
    cn.run_action("cursor_hooks", "enable", state)
    data_now = json.loads(hooks.read_text("utf-8"))
    data_now["hooks"]["stop"] = [{**entry, "args": []} for entry in data_now["hooks"]["stop"]]
    hooks.write_text(json.dumps(data_now), "utf-8")
    assert not reads_argv(hooks) and reads_argv(cn.sidecar_file()) and reads_argv(cn.gemini_config())
    assert still_connected(data, SKILL.name) == [PLACES[0]]
    done = cn.run_action("cursor_hooks", "disable", state)
    assert "which someone changed" in done["note"] and _stop(cn) == data_now["hooks"]["stop"]
    with pytest.raises(SkillInstallError, match="hooks.json") as refused:
        uninstall_installed(data, SKILL.name, explicit=True)
    assert refused.value.code == "still_connected" and cn.entry_dir(state).is_dir()
    literal = {"command": "/h/a\\ b/state/entry/s.py", "args": []}  # a program path, its backslash a letter
    assert names_folder(literal, "/h/a\\ b/state") and not names_folder(literal, "/h/a b/state")


@pytest.mark.parametrize("folder", [False, True])
def test_settings_the_host_cannot_check_keep_the_skill_and_its_scripts(cn, home, shipped, folder):
    (data, state), hooks = shipped, cn.cursor_hooks_file()
    cn.run_action("cursor_hooks", "enable", state)
    hooks.write_bytes(b" \n")  # blank: it names nothing
    assert still_connected(data, SKILL.name) == []
    hooks.write_text("not json")
    if folder:
        hooks.unlink()
        hooks.mkdir()
    with pytest.raises(SkillInstallError, match="could not be checked") as refused:
        uninstall_installed(data, SKILL.name, explicit=True)
    assert refused.value.code == "still_connected" and find_skill(data, SKILL.name) is not None
    assert uninstall_installed(data, SKILL.name)["ok"]
    assert sweep_uninstalled_skill_state(data)["held"] == [SKILL.name] and cn.entry_dir(state).is_dir()
    hooks.rename(hooks.with_name("aside"))
    assert sweep_uninstalled_skill_state(data)["swept"] == [SKILL.name] and not cn.entry_dir(state).exists()


def test_a_file_nobody_can_check_counts_only_where_our_record_may_speak_of_it(cn, home, shipped):
    """Else a person's own file, which the skill never wrote, would hold off every uninstall and Reset."""
    (data, state), hooks = shipped, cn.cursor_hooks_file()
    cn.run_action("antigravity_sidecar", "enable", state)
    hooks.write_text("// their own")
    record, unchecked = state / cn.RECORD, f"{PLACES[0]} (could not be checked: not JSON)"
    ours, theirs = record.read_text("utf-8"), json.dumps({"rooms": ["a namesake skill's own file"]})
    for text, places in ((ours, PLACES[1:]), (theirs, PLACES[1:]), ("not json", [unchecked, *PLACES[1:]])):
        record.write_text(text)
        assert still_connected(data, SKILL.name) == places
    cn.sidecar_file().unlink()
    record.write_text(theirs)
    assert _reset_waits_for(data) == []
    assert uninstall_installed(data, SKILL.name, explicit=True)["ok"]
    assert sweep_uninstalled_skill_state(data)["swept"] == [SKILL.name]


def test_an_entry_whose_record_was_lost_still_keeps_the_skill(cn, home, shipped):
    (data, state), hooks = shipped, cn.cursor_hooks_file()
    _enable_both(cn, state)
    shutil.rmtree(state)  # removed by hand: no other program's settings changed
    whole = hooks.read_bytes()
    hooks.write_bytes(whole + b"// a note")  # not JSON any more, and the entry is still there to see
    assert still_connected(data, SKILL.name) == PLACES
    hooks.write_bytes(whole)
    assert still_connected(data, SKILL.name) == PLACES
    assert cn.repair(state) == {"copies": {"status": "ok", "changed": True}}  # a start brings back only the scripts
    assert not (state / cn.RECORD).exists()
    with pytest.raises(SkillInstallError, match="hooks.json.*sidecar.json"):
        uninstall_installed(data, SKILL.name, explicit=True)
    for target in BOTH:
        assert cn.run_action(target, "disable", state)["changed"] is True
    assert uninstall_installed(data, SKILL.name, explicit=True)["ok"]


@pytest.mark.skipif(os.name == "nt", reason="creating a link there needs a privilege")
def test_the_host_follows_no_link_to_settings_and_knows_its_own_moved_folder(cn, home, tmp_path, shipped):
    (data, state), hooks, moved = shipped, cn.cursor_hooks_file(), tmp_path / "moved"
    cn.run_action("cursor_hooks", "enable", state)
    for linked in (hooks, hooks.parent):
        elsewhere = tmp_path / f"elsewhere-{linked.name}"
        linked.rename(elsewhere)
        linked.symlink_to(elsewhere)
        assert still_connected(data, SKILL.name) == ["~/.cursor/hooks.json (could not be checked: behind a link)"]
        linked.unlink()
        elsewhere.rename(linked)
    data.rename(moved)
    assert still_connected(moved, SKILL.name) == []  # the entry's script is already gone from where it looks
    data.symlink_to(moved)  # a link left at the old place: the entry runs through it
    assert still_connected(moved, SKILL.name) == ["~/.cursor/hooks.json"]


@pytest.mark.skipif(os.name == "nt", reason="creating a link there needs a privilege")
def test_nothing_is_locked_or_cleared_through_a_linked_state_folder_and_its_entry_counts(cn, home, tmp_path, shipped):
    """Moved aside with a link left in its place: a Reset takes the link the entry runs through, nothing behind it."""
    from tests._shared import _finish_reset

    (data, state), aside = shipped, tmp_path / "aside"
    cn.run_action("cursor_hooks", "enable", state)
    (state / cn.LOCK).unlink()
    (state / cn.RECORD).unlink()  # the entry is seen without it
    state.rename(aside)
    state.symlink_to(aside)
    before = _files(aside)
    assert _reset_waits_for(data) == PLACES[:1] and _files(aside) == before  # no lock was made there
    cn.cursor_hooks_file().write_text("{}")
    assert _reset_waits_for(data) == []
    assert uninstall_installed(data, SKILL.name)["ok"]
    assert sweep_uninstalled_skill_state(data)["held"] == [SKILL.name] and not (aside / cn.LOCK).exists()
    before = _files(aside)
    assert aside / cn.COPIES / "cursor_hook.py" in before
    _finish_reset(data)
    assert not os.path.lexists(state) and _files(aside) == before


@pytest.mark.skipif(os.name == "nt", reason="creating a link there needs a privilege")
def test_nothing_is_listed_locked_or_cleared_through_a_linked_folder_of_all_skills(cn, home, tmp_path, shipped):
    (data, state), shared = shipped, tmp_path / "shared"
    state.parent.rename(shared)
    state.parent.symlink_to(shared)
    (shared / "demo").mkdir()
    for name in (UNINSTALL_TOMBSTONE_FILENAME, "theirs.json"):  # marked, as a sweep that listed it would clear it
        (shared / "demo" / name).write_text("{}")
    theirs = _files(shared / "demo")
    assert _reset_waits_for(data) == []  # no program has an entry: the link alone is enough to keep out
    assert uninstall_installed(data, SKILL.name, explicit=True)["ok"]
    assert not any(sweep_uninstalled_skill_state(data).values())
    assert _files(shared / "demo") == theirs and not (shared / SKILL.name / cn.LOCK).exists()


@pytest.mark.parametrize("linked", [False, pytest.param(True, marks=pytest.mark.skipif(
    os.name == "nt", reason="creating a link there needs a privilege"))])
def test_a_lock_that_is_none_is_never_followed_and_holds_nothing(cn, home, tmp_path, shipped, linked):
    (data, state), lock, elsewhere = shipped, shipped[1] / cn.LOCK, tmp_path / "elsewhere"
    cn.run_action("cursor_hooks", "enable", state)
    lock.unlink()
    if linked:
        lock.symlink_to(elsewhere)
    else:
        lock.write_text("no database")
    assert _reset_waits_for(data) == PLACES[:1]  # the entry, not the lock
    before = _files(home)
    refused = cn.run_action("cursor_hooks", "disable", state)  # the skill changes nothing by such a lock either
    assert refused["status"] == "failed" and refused["changed"] is False and _files(home) == before
    cn.cursor_hooks_file().write_text("{}")
    assert _reset_waits_for(data) == []
    assert uninstall_installed(data, SKILL.name, explicit=True)["ok"]
    assert sweep_uninstalled_skill_state(data)["swept"] == [SKILL.name] and not elsewhere.exists()


@pytest.mark.parametrize("kind", ["link", "folder link", "pipe", "junction"])
def test_a_link_a_junction_or_a_pipe_in_place_of_settings_is_never_opened(cn, home, tmp_path, shipped, kind):
    """Neither the skill's readers (status, disable, its record's pruning) nor the host's follow one or wait on it."""
    if (kind == "junction") != (os.name == "nt"):
        pytest.skip("a junction is Windows' own; a link there needs a privilege, and a pipe is POSIX")
    (data, state), hooks = shipped, cn.cursor_hooks_file()
    cn.run_action("cursor_hooks", "enable", state)
    aside = tmp_path / "aside"
    aside.mkdir()
    (aside / "hooks.json").write_text("{}")  # what a followed link would show: no entry of ours
    hooks.unlink()
    if kind == "link":
        hooks.symlink_to(aside / "hooks.json")
    elif kind == "pipe":
        os.mkfifo(hooks)
    else:
        hooks.parent.rmdir()
        if kind == "junction":
            import _winapi
            _winapi.CreateJunction(str(aside), str(hooks.parent))
        else:
            hooks.parent.symlink_to(aside, target_is_directory=True)
    now = cn.run_action("cursor_hooks", "status", state)
    assert now["enabled"] is False and "error" in now
    off = cn.run_action("cursor_hooks", "disable", state)
    assert off["status"] == "failed" and off["changed"] is False
    cn._forget(state, "cursor_hooks")  # it may still name our copies: its row stays
    assert cn._recorded(state, "cursor_hooks", hooks)
    why = "not a plain file" if kind == "pipe" else "behind a link"
    assert still_connected(data, SKILL.name) == [f"~/.cursor/hooks.json (could not be checked: {why})"]
    assert (aside / "hooks.json").read_text() == "{}"


def test_the_host_looks_under_the_home_the_skill_writes_to(cn, home, tmp_path, shipped, monkeypatch):
    (data, state), operator, opened = shipped, tmp_path / "operator", []
    (operator / ".cursor").mkdir(parents=True)
    monkeypatch.setenv("CLAUDEXOR_OPERATOR_HOME", str(operator))  # HOME is the engine's own
    assert cn.run_action("cursor_hooks", "enable", state)["changed"] is True
    assert still_connected(data, SKILL.name) == ["~/.cursor/hooks.json"] and _files(home) == {}
    hooks, read = cn.cursor_hooks_file(), skill_uninstall_state._plain_bytes
    waits = [f"{hooks} (written under another home: start Ouroboros with {operator} as its home first)"]
    monkeypatch.setattr(skill_uninstall_state, "_plain_bytes", lambda file, top: opened.append(file) or read(file, top))
    monkeypatch.delenv("CLAUDEXOR_OPERATOR_HOME")  # started for another home: our entry there counts, unopened
    assert still_connected(data, SKILL.name) == _reset_waits_for(data) == waits and opened and hooks not in opened
    with pytest.raises(SkillInstallError, match="under another home") as refused:
        uninstall_installed(data, SKILL.name, explicit=True)
    assert refused.value.code == "still_connected"
    assert cn.run_action("cursor_hooks", "disable", state)["changed"] is False
    assert cn._registrations(state)["cursor_hooks"]  # nor does the skill open it: its row stays
    monkeypatch.setenv("CLAUDEXOR_OPERATOR_HOME", str(operator))  # under its own home again
    assert still_connected(data, SKILL.name) == ["~/.cursor/hooks.json"]
    assert cn.run_action("cursor_hooks", "disable", state)["changed"] is True
    assert still_connected(data, SKILL.name) == [] and not (state / cn.RECORD).exists()
    monkeypatch.delenv("CLAUDEXOR_OPERATOR_HOME")  # disconnected there: nothing waits under the other one either
    assert uninstall_installed(data, SKILL.name, explicit=True)["ok"]


def test_another_skills_removal_reads_nobodys_settings_and_takes_no_lock(cn, home, tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    data = tmp_path / "data"
    hub_install(monkeypatch, data)
    state = skill_state_dir(data, "demo")
    cn.cursor_hooks_file().mkdir()  # unreadable for whoever looks
    (state / cn.RECORD).write_text("a file of its own")
    assert uninstall_installed(data, "demo", explicit=True)["ok"]
    assert not (state / "connect.lock").exists()
    assert sweep_uninstalled_skill_state(data) == {"swept": ["demo"], "restored": [], "held": [], "errors": []}
    assert not (state / "connect.lock").exists()


def test_a_retired_built_in_keeps_its_scripts_while_another_program_runs_them(cn, home, shipped, monkeypatch):
    data, state = shipped
    _enable_both(cn, state)
    before = _files(home)
    assert uninstall_installed(data, SKILL.name)["ok"]  # the product's own removal asks nobody, touches no settings
    report = sweep_uninstalled_skill_state(data)
    assert report["held"] == [SKILL.name] and not report["swept"] and not report["errors"]
    assert _files(home) == before and (cn.entry_dir(state) / "cursor_hook.py").is_file()
    cn.cursor_hooks_file().write_text("{}")
    assert sweep_uninstalled_skill_state(data)["held"] == [SKILL.name]  # the sidecar still runs one
    cn.sidecar_file().unlink()
    monkeypatch.setattr(skill_uninstall_state, "_CONNECTION_WAIT_SEC", 0.2)
    with cn.connection_lock(state):  # a setup that began before the removal still runs
        assert sweep_uninstalled_skill_state(data)["held"] == [SKILL.name]
    assert sweep_uninstalled_skill_state(data)["swept"] == [SKILL.name] and not cn.entry_dir(state).exists()
    assert (state / "connect.lock").is_file()  # one lock for whoever still waits on it
    monkeypatch.setattr(skill_uninstall_state, "still_connected", lambda *_args: pytest.fail("settings opened again"))
    assert not any(sweep_uninstalled_skill_state(data).values())  # its mark stays, and asks nothing at later starts


def test_reset_waits_until_no_other_program_runs_a_script_it_would_remove(cn, home, shipped, monkeypatch):
    """Refused before the request is recorded, while the person can still disconnect; a setup that ends after the
    request stops the start that would clear, before its first effect; it finishes once the entries are out."""
    from ouroboros.gateway import control
    from supervisor import state_initialization as reset
    from tests._shared import _finish_reset, call_reset, reset_request

    data, state = shipped
    cn.run_action("cursor_hooks", "enable", state)
    before = _files(home, state)
    monkeypatch.setattr(control, "_acquire_repo_mutation_lock", lambda: (None, None))
    refused = call_reset(reset_request(data, {"confirm": "reset_all_data:v1"}, restarts=[]))
    assert refused.status_code == 409 and json.loads(refused.body)["reason"] == "still_connected"
    assert "hooks.json (the desktop_agents skill). Ask Ouroboros" in json.loads(refused.body)["error"]
    assert reset.reset_status(data)["status"] == "none" and _files(home, state) == before
    cn.run_action("cursor_hooks", "disable", state)
    reset_id = reset.request_runtime_reset(data, launch_protection=lambda: "local")
    assert reset.hand_off_runtime_reset(data, []) == "reset_requested"
    cn.run_action("antigravity_sidecar", "enable", state)  # a setup still running at the request
    before = _files(home, state)
    reset.accept_runtime_reset(data, boot_protection=lambda: "local")
    stopped = reset.reset_status(data)
    assert stopped["status"] == "interrupted" and stopped["reset_id"] == reset_id and "deleted" not in stopped
    assert "sidecar.json (the desktop_agents skill). Delete its entry there" in stopped["error"]
    assert _files(home, state) == before
    with pytest.raises(reset.ResetStillConnected, match=r"\. Delete its entry there"):  # a held profile runs no skill
        reset.request_runtime_reset(data, launch_protection=lambda: "local")
    cn.run_action("antigravity_sidecar", "disable", state)
    assert _finish_reset(data) == reset_id and not state.exists()


def test_reset_after_the_skill_is_gone_waits_only_while_its_entry_stands(cn, home, shipped):
    from supervisor import state_initialization as reset
    from tests._shared import _finish_reset

    (data, state), hooks = shipped, cn.cursor_hooks_file()
    cn.run_action("cursor_hooks", "enable", state)
    hooks.write_text(json.dumps({"hooks": {"stop": [{**_stop(cn)[0], "timeout": 30}]}}))  # someone's edit
    assert uninstall_installed(data, SKILL.name)["ok"] and sweep_uninstalled_skill_state(data)["held"] == [SKILL.name]
    with pytest.raises(reset.ResetStillConnected, match=r"hooks\.json \(the desktop_agents skill\).*delete its entry"):
        reset.request_runtime_reset(data, launch_protection=lambda: "local")
    assert reset.reset_status(data)["status"] == "none" and (cn.entry_dir(state) / "cursor_hook.py").is_file()
    hooks.write_text("{}")  # by hand, as the refusal says; the record still names that file
    assert (state / cn.RECORD).is_file()
    _finish_reset(data)
    assert not state.exists()


# Keep the real path and shell on the same OS. Fixed pairs below cover both syntaxes on every host.
_SURNAMES = pytest.mark.parametrize("surname", ["O'Brien", "O\u2019Brien"], ids=("straight", "curly"))
_TAIL = " ‘q’ $HOME & Проект"


@_SURNAMES
def test_the_host_finds_a_connection_however_its_path_is_quoted(cn, home, tmp_path, surname):
    data = tmp_path / (surname + _TAIL)
    _enable_both(cn, skill_state_dir(data, SKILL.name))
    assert still_connected(data, SKILL.name) == PLACES
    for file in (cn.cursor_hooks_file(), cn.sidecar_file()):  # rewritten by a program that escapes every letter
        file.write_text(json.dumps(json.loads(file.read_text("utf-8"))))
    assert still_connected(data, SKILL.name) == PLACES
    assert still_connected(data, "demo") == [] and still_connected(tmp_path / "other", SKILL.name) == []
    other = "O\u2019Brien" if surname == "O'Brien" else "O'Brien"  # the other apostrophe, or none, is another folder
    for name in (other, "OBrien"):
        assert still_connected(tmp_path / (name + _TAIL), SKILL.name) == [], name


@_SURNAMES
def test_the_powershell_writer_and_reader_agree_even_off_windows(cn, tmp_path, monkeypatch, surname):
    """A PowerShell call announces its syntax with the leading &, irrespective of the host's path shape."""
    monkeypatch.setattr(cn.c, "windows", lambda: True)
    state = tmp_path / (surname + _TAIL)
    command = cn._hook_command(state, "python.exe")
    assert command.startswith("& ") and cn._runs_copy({"command": command}, state)
    for other in ("O'Brien", "O’Brien", "OBrien"):
        if other != surname:
            assert not cn._runs_copy({"command": command}, tmp_path / (other + _TAIL)), other


@_SURNAMES
def test_folders_that_differ_only_by_punctuation_are_two_installations(cn, home, tmp_path, surname):
    data_a, data_b = tmp_path / f"{surname} profile-a", tmp_path / f"{surname} profile.a"
    state_a, state_b = skill_state_dir(data_a, SKILL.name), skill_state_dir(data_b, SKILL.name)
    _enable_both(cn, state_a)
    assert cn._runs_copy(_stop(cn), state_a) and not cn._runs_copy(_stop(cn), state_b)
    assert still_connected(data_a, SKILL.name) == PLACES and still_connected(data_b, SKILL.name) == []
    added = cn.run_action("cursor_hooks", "enable", state_b, automatic=True)  # a's entry is not one of b's, changed
    assert added["status"] == "ok" and added["enabled"] is True and len(_stop(cn)) == 2
    assert still_connected(data_b, SKILL.name) == ["~/.cursor/hooks.json"]
    assert cn.run_action("cursor_hooks", "disable", state_b)["changed"] is True
    assert _stop(cn) == [{"command": cn._hook_command(state_a, cn._resolve_interpreter())}]
    assert still_connected(data_a, SKILL.name) == PLACES and still_connected(data_b, SKILL.name) == []


def test_the_hook_road_a_listing_shows_is_the_one_a_send_would_take(cn, home, tmp_path, monkeypatch):
    state = tmp_path / "state"
    road = importlib.import_module("desktop_agents.lib.service").Service(state)._hook_road

    def agrees(expected):
        before = _files(home, state)
        choices = cn.settings(state)
        assert road(choices, set(choices.get("declined") or [])) == expected
        assert _files(home, state) == before  # no connection is inferred or made by the listing
    agrees("on_first_send")  # an explicitly deferred send can add it; this listing never does
    assert cn.run_action("cursor_hooks", "enable", state)["enabled"] is True
    agrees("enabled")
    cn.set_auto_connect(state, False)
    agrees("enabled")  # the existing registration does not depend on the automatic setting
    monkeypatch.setattr(cn.sys, "executable", "/mount/second/python3")
    agrees("off")  # the old registration is stale; explicit setup (or startup repair) is separate
    assert cn.repair(state)["cursor_hooks"]["updated"] is True
    agrees("enabled")
    cn.cursor_hooks_file().write_text('{"hooks": {"stop": []}}')  # someone took ours out
    agrees("off")
    cn.run_action("cursor_hooks", "enable", state)  # the person puts it back
    cn.cursor_hooks_file().write_text(json.dumps({"hooks": {"stop": [{**_stop(cn)[0], "timeout": 9}]}}))
    monkeypatch.setattr(cn.sys, "executable", "/mount/third/python3")
    agrees("off")  # changed by someone, on an earlier Python: theirs
    cn.cursor_hooks_file().write_text("{}")
    cn.run_action("cursor_hooks", "disable", state)
    cn.set_declined(state, "cursor_hooks", False)
    cn.set_auto_connect(state, False)
    agrees("off")


@pytest.mark.parametrize("barrier", ["send", "missing_epoch", "changed_epoch", "stop", "panic", "off", "declined",
                                      "auto_off", "already_reserved", "epoch_during_setup", "lost_during_setup"])
def test_cursor_first_use_reserves_before_settings_and_notifies_only_a_real_change(cn, tmp_path, monkeypatch,
                                                                                barrier):
    from desktop_agents.lib import cursor, service
    from ouroboros import packaged_cli

    state, hooks, saved = tmp_path / "state", cn.cursor_hooks_file(), b'{"hooks":{"stop":[{"command":"theirs"}]}}'
    hooks.write_bytes(saved)
    ctx = SimpleNamespace(task_id="origin", current_chat_id=1)
    changes, notices, stopped = [], [], []
    sid, epoch = "synthetic-chat", "synthetic-epoch"
    svc = service.Service(state, notify=lambda *args: notices.append(args) or (200, {"ok": True}),
                          stop_state=lambda: {"status": "stop" if "stop" in stopped else "continue"},
                          panic=lambda: "panic" in stopped, admitted=lambda: "off" not in stopped)
    svc._write_authority({"epoch": epoch})
    monkeypatch.setattr(packaged_cli, "installed_command", lambda: ["ouroboros"])
    monkeypatch.setattr(svc, "_live_epoch", lambda: "" if barrier == "missing_epoch" else epoch)
    monkeypatch.setattr(cursor, "target", lambda *args: (None, "", cursor._ABSENT))
    monkeypatch.setattr(cursor, "local_session", lambda actual: "" if actual == sid else "session_not_found")
    monkeypatch.setattr(cursor, "_meta", lambda sid: {})
    monkeypatch.setattr(cursor, "watermark", lambda row: {})

    reserve, enable = svc.outbox.begin, cn.run_action

    def after_reserve(**fields):
        record = reserve(**fields)
        if barrier in ("stop", "panic", "off"):
            stopped.append(barrier)
        elif barrier == "changed_epoch":
            svc._write_authority({"epoch": "replacement"})
        elif barrier == "declined":
            cn.set_declined(state, "cursor_hooks", True)
        elif barrier == "auto_off":
            cn.set_auto_connect(state, False)
        return record

    during_setup = barrier in ("epoch_during_setup", "lost_during_setup")

    def configure(program, action, state_dir, **kw):
        assert barrier == "send" or during_setup
        pending, = svc.outbox.pending()
        assert (pending["session_id"], pending["delivery"], pending["authority_epoch"]) == (sid, "next_turn", epoch)
        assert svc.outbox.cursor_slot(sid) is None and kw["automatic"] and kw["may_act"]() and kw["owed"]
        if during_setup:
            # Interpreter discovery runs after admission but before the settings lock.
            def restart():
                if barrier == "epoch_during_setup":
                    svc._write_authority({"epoch": "replacement"})
                else:
                    assert svc.outbox.transition(pending["corr_id"], state=service.EXPIRED)
                changes.append(pending["corr_id"])
                return cn._resolve_interpreter()
            monkeypatch.setattr(cn, "hook_interpreter", restart)
        else:
            changes.append(pending["corr_id"])
        return enable(program, action, state_dir, **kw)

    if barrier == "already_reserved":
        reserve(program="cursor", session_id=sid, expires_at="2999-01-01T00:00:00+00:00")
    monkeypatch.setattr(svc.outbox, "begin", after_reserve)
    monkeypatch.setattr(cn, "run_action", configure)
    backup = hooks.with_name("hooks.json.ouroboros-backup")
    now = svc.send(ctx, "cursor", sid, "Must reach this turn", wait_sec=0)
    assert now["status"] == "adapter_not_connected" and changes == notices == [] and not backup.exists()

    later = svc.send(ctx, "cursor", sid, "This may wait", wait_sec=0, delivery="next_turn")
    if barrier != "send":
        assert later["status"] in ("failed", "adapter_not_connected") and not notices
        assert changes == ([later["correlation_id"]] if during_setup else [])
        assert not backup.exists() and hooks.read_bytes() == saved and svc.outbox.cursor_slot(sid) is None
        return
    assert later["status"] == "queued_next_turn" and changes == [later["correlation_id"]]
    assert len(notices) == 1 and "A copy" in notices[0][2] and backup.read_bytes() == saved
    assert later["settings_changed"][0]["changes"][-1]["copy"] == str(backup)
    assert _stop(cn)[0] == {"command": "theirs"} and cn.cursor_status(state)["enabled"]
    slot = svc.outbox.cursor_slot(sid)
    assert slot["corr_id"] == later["correlation_id"] and slot["epoch"] == epoch and "This may wait" in slot["text"]


@pytest.mark.parametrize("socket", ["idle", "busy", "unsupported", "denied"])
@pytest.mark.parametrize("enabled", [False, True])
def test_cursor_deferral_uses_an_existing_hook_without_connecting_on_a_responding_socket(cn, home, tmp_path,
                                                                                       monkeypatch, socket, enabled):
    from desktop_agents.lib import cursor, service
    from ouroboros import packaged_cli

    c, state = cursor.c, tmp_path / "state"
    sid, epoch = "synthetic-chat", "synthetic-epoch"
    svc = service.Service(state)
    svc._write_authority({"epoch": epoch})
    if enabled:
        assert cn.run_action("cursor_hooks", "enable", state)["enabled"] is True
        cn.set_auto_connect(state, False)  # an existing connection does not require permission to install
    calls = {
        "idle": ({"sessionId": sid, "status": cursor.IDLE}, "", ""),
        "busy": (None, c.SESSION_BUSY, "a turn runs"),
        "unsupported": (None, "", cursor._DRIFTED),
        "denied": (None, c.ACCESS_REFUSED, "access refused: a daemon denied this sender"),
    }
    monkeypatch.setattr(packaged_cli, "installed_command", lambda: ["ouroboros"])
    monkeypatch.setattr(cursor, "target", lambda actual: calls[socket])
    monkeypatch.setattr(cursor, "local_session", lambda actual: "" if actual == sid else c.SESSION_NOT_FOUND)
    monkeypatch.setattr(cursor, "_meta", lambda sid: {})
    monkeypatch.setattr(cursor, "watermark", lambda row: {})
    monkeypatch.setattr(cursor, "send", lambda *args, **kw: pytest.fail("explicit deferral must not send now"))
    monkeypatch.setattr(cn, "run_action", lambda *args, **kw: pytest.fail("no automatic settings change"))
    monkeypatch.setattr(svc, "_live_epoch", lambda: epoch)
    before = _files(home)
    result = svc.send(SimpleNamespace(task_id="origin", current_chat_id=1), "cursor", sid, "This may wait", wait_sec=0,
                      delivery="next_turn")
    queued = enabled and socket != "denied"
    expected = c.ACCESS_REFUSED if socket == "denied" else c.PROTOCOL_UNSUPPORTED if socket == "unsupported" else \
        c.ADAPTER_NOT_CONNECTED
    assert result["status"] == (c.QUEUED_NEXT_TURN if queued else expected)
    assert _files(home) == before and "settings_changed" not in result
    if queued:
        assert svc.outbox.cursor_slot(sid)["corr_id"] == result["correlation_id"]
    else:
        assert not svc.outbox.db.exists() and svc.outbox.cursor_slot(sid) is None


def test_antigravity_sends_only_through_its_own_registered_and_switched_on_sidecar(cn, home, tmp_path, monkeypatch):
    ag, state = cn.antigravity, tmp_path / "state"
    monkeypatch.setattr(ag, "bridge_state", lambda *_: "ready")  # a sidecar answers all along
    monkeypatch.setattr(ag, "_bridge", lambda _: (1, "test-secret", 2))
    ag.app_dir().mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(ag.app_dir() / "conversation_summaries.db")) as conn, conn:
        conn.execute("CREATE TABLE conversation_summaries (conversation_id TEXT, title TEXT, preview TEXT, step_count"
                     " INTEGER, last_modified_time INTEGER, workspace_uris TEXT, status TEXT, killed INTEGER,"
                     " not_fully_idle INTEGER, nesting_depth INTEGER, battle_id TEXT)")
        conn.execute("INSERT INTO conversation_summaries VALUES ('agy-1', 'Chat', '', 3, 7, '', "
                     "'CASCADE_RUN_STATUS_IDLE', 0, 0, 0, '')")

    def sendable(expected):
        assert cn.sidecar_registered(state) is expected
        assert ag.discover(state)["sessions"][0]["send_capable"] is expected
        assert (ag.target("agy-1", state)[1] == "") is expected
    sendable(False)  # answering is not being registered
    _enable_both(cn, state)
    sendable(True)
    config = json.loads(cn.gemini_config().read_text("utf-8"))
    cn.gemini_config().write_text(json.dumps({"sidecars": {ag.SIDECAR_ID: {"enabled": False}}}))  # Antigravity's off
    sendable(False)
    cn.gemini_config().write_text(json.dumps(config))
    sendable(True)
    mine = cn.sidecar_file().read_bytes()
    cn.sidecar_file().write_text(json.dumps({"command": "/other/python", "args": ["-I", "/other/sidecar.py"]}))
    sendable(False)  # another installation's registration under the same name
    cn.sidecar_file().write_bytes(mine)
    cn.gemini_config().write_text(json.dumps({"sidecars": {ag.SIDECAR_ID: {"enabled": "yes"}}}))
    sendable(False)  # Antigravity's switch is JSON true, nothing that merely reads as on
    cn.gemini_config().write_text(json.dumps(config))
    sendable(True)
    cn.sidecar_file().write_bytes(mine)
    cn.set_declined(state, "antigravity_sidecar", True)
    sendable(False)


def _sidecar_letter(service, epoch):
    corr = service.outbox.begin(program="antigravity", session_id="agy-1", session_title="Chat", workspace_path="",
                                return_to={"chat_id": 1}, origin_task_id="abcd1234", room="Main",
                                pre_send_watermark={}, hop=1, expires_at="2999-01-01T00:00:00+00:00",
                                idempotency_key="", call_ref="")["corr_id"]
    return corr, {"op": "grant", "epoch": epoch, "corr_id": corr, "kind": "sidecar", "session_id": "agy-1",
                  "protocol": 2}


def test_a_letter_prepared_for_a_closed_epoch_is_never_admitted(cn, home, tmp_path):
    state = tmp_path / "state"
    service = importlib.import_module("desktop_agents.lib.service").Service(state)
    _enable_both(cn, state)
    service.epoch, service.secret = "e-now", "s" * 64
    service._write_authority({"epoch": "e-now", "port": 1, "secret": service.secret})
    stale, _ = _sidecar_letter(service, "e-before")
    refused = service._admit("antigravity_sidecar", stale, authority_epoch="e-before")  # the watcher restarted
    assert refused["status"] == "adapter_not_connected" and "nothing was sent" in refused["detail"]
    assert service.outbox.get(stale)["state"] == "pending_send" and "authority_epoch" not in service.outbox.get(stale)
    corr, grant = _sidecar_letter(service, "e-now")
    assert service._admit("antigravity_sidecar", corr, authority_epoch="e-now") is None
    assert service.outbox.get(corr)["authority_epoch"] == "e-now"
    cn.gemini_config().write_text(json.dumps({"sidecars": {"ouroboros-bridge": {"enabled": False}}}))
    assert service._grant(grant, service.secret)["ok"] is False  # switched off in Antigravity: no ping asked
    assert not service.outbox.get(corr).get("granted_at")
    cn.run_action("antigravity_sidecar", "enable", state)  # the person switches it on again
    assert service._grant(grant, service.secret)["ok"] is True and service.outbox.get(corr)["granted_at"]
    other = importlib.import_module("desktop_agents.lib.service").Service(state)  # a tool call's own Service
    corr, _ = _sidecar_letter(other, "e-now")
    assert other.epoch == "" and other._admit("antigravity_sidecar", corr, authority_epoch="e-now") is None


def test_a_cursor_letter_of_a_closed_epoch_never_takes_the_chat_slot(cn, home, tmp_path):
    state = tmp_path / "state"
    service = importlib.import_module("desktop_agents.lib.service").Service(state)
    _enable_both(cn, state)
    service.epoch, service.secret = "e-now", "s" * 64
    service._write_authority({"epoch": "e-now", "port": 1, "secret": service.secret})
    asked = []

    def letter():
        return service.outbox.begin(program="cursor", session_id="cur-1", session_title="Chat", workspace_path="",
                                    return_to={"chat_id": 1}, origin_task_id="abcd1234", room="Main",
                                    pre_send_watermark={}, hop=1, expires_at="2999-01-01T00:00:00+00:00",
                                    idempotency_key="", call_ref="")["corr_id"]

    def queue(corr, epoch):
        def put():
            asked.append(corr)
            done = service.outbox.enqueue_cursor("cur-1", {"corr_id": corr, "epoch": epoch, "text": "hi",
                                                           "expires_at": 4102444800.0})
            return None if done else {"status": "failed", "detail": "busy"}
        return put
    for epoch in ("e-before", ""):  # prepared before the watcher restarted, or with no epoch at all
        corr = letter()
        refused = service._admit("cursor_hooks", corr, queue(corr, epoch), authority_epoch=epoch, via_hook=True)
        assert refused["status"] == "adapter_not_connected" and "nothing was sent" in refused["detail"]
        assert asked == [] and not service.outbox.cursor_pending("cur-1")
        assert "authority_epoch" not in service.outbox.get(corr) and not service.outbox.get(corr).get("via_hook")
    corr = letter()
    assert service._admit("cursor_hooks", corr, queue(corr, "e-now"), authority_epoch="e-now", via_hook=True) is None
    assert asked == [corr] and service.outbox.cursor_pending("cur-1")
    assert service.outbox.get(corr)["authority_epoch"] == "e-now" and service.outbox.get(corr)["via_hook"] is True


_POSIX_FOLDER, _WINDOWS_FOLDER = "/h/O'Brien/profile-a/state", "C:\\h\\O'Brien\\profile-a\\state"


@pytest.mark.parametrize("folder, text, named", [
    (_POSIX_FOLDER, "python3 -I '/h/O'\"'\"'Brien/profile-a/state/entry/hook.py' /h", True),  # shlex.join
    (_WINDOWS_FOLDER, "& 'C:\\h\\O''Brien\\profile-a\\state\\entry\\hook.py'", True),  # PowerShell, the other separator
    (_WINDOWS_FOLDER, "& 'c:/H/o''brien/Profile-A/state/entry/hook.py'", True),  # Windows: case and separator are one name
    (_POSIX_FOLDER, {"command": "/h/O'Brien/profile-a/state/entry/hook.py"}, True),  # a decoded JSON value
    (_POSIX_FOLDER, ["-I", "/h/O'Brien/profile-a/state/entry/sidecar.py"], True),  # the sidecar's argument list
    (_POSIX_FOLDER, "python3 /h/O\\'Brien/profile-a/state/entry/hook.py", True),  # a POSIX shell escape
    (_POSIX_FOLDER, "bash -c 'python3 \"/h/O'\"'\"'Brien/profile-a/state/entry/hook.py\"'", True),  # one wrapper deep
    (_POSIX_FOLDER, "python3 /h/OBrien/profile-a/state/entry/hook.py", False),  # a quote is part of the name
    (_POSIX_FOLDER, "python3 /h/O\\'Brien/profile.a/state/entry/hook.py", False),  # so is any other punctuation
    (_POSIX_FOLDER, "python3 '/h/O'\"'\"'Brien/profile a/state/entry/hook.py'", False),
    (_POSIX_FOLDER, "python3 /x/h/O\\'Brien/profile-a/state/entry/hook.py", False),  # ends with ours, starts elsewhere
    (_POSIX_FOLDER, "python3 /h/O\\'Brien/profile-a/state", False),  # the folder itself runs nothing
])
def test_one_reading_of_a_folder_in_settings_for_the_skill_and_the_host(folder, text, named):
    from ouroboros.contracts.skill_payload_policy import names_folder

    assert names_folder(text, folder) is named
    assert names_folder(text, "") is False and names_folder("/footmp/x/a", "/tmp/x") is False


@pytest.mark.parametrize("folder, command", [
    ("/h/O'Brien profile-a", "python3 -I '/h/O'\"'\"'Brien profile-a ‘q’ $HOME & Проект/entry/hook.py'"),
    ("/h/O’Brien profile-a", "python3 -I '/h/O’Brien profile-a ‘q’ $HOME & Проект/entry/hook.py'"),
    (r"C:\h\O'Brien profile-a", r"& 'python.exe' '-I' 'C:\h\O''Brien profile-a ‘‘q’’ $HOME & Проект\entry\hook.py'"),
    (r"C:\h\O’Brien profile-a", r"& 'python.exe' '-I' 'C:\h\O’’Brien profile-a ‘‘q’’ $HOME & Проект\entry\hook.py'"),
], ids=("posix-straight", "posix-curly", "windows-straight", "windows-curly"))
def test_each_syntax_reads_its_own_folder_and_no_neighbour(folder, command):
    """Read fixed commands, not a test implementation of the writer. A literal ampersand occurs in both forms."""
    from ouroboros.contracts.skill_payload_policy import names_folder

    hook = {"hooks": {"stop": [{"command": command}]}}
    other = folder.translate(str.maketrans("'’", "’'"))
    assert names_folder(hook, folder + _TAIL)
    for neighbour in (other, folder.replace("'", "").replace("’", ""), folder.replace("-", ".")):
        assert not names_folder(hook, neighbour + _TAIL), neighbour
    assert not names_folder(hook, folder)
    assert not names_folder(hook, folder + _TAIL.replace("$HOME", "h"))


def test_a_posix_backslash_is_a_letter_and_a_broken_file_is_still_read():
    from ouroboros.contracts.skill_payload_policy import json_strings, names_folder

    folder = "/h/a\\b/state"
    assert names_folder(["/h/a\\b/state/entry/hook.py"], folder)  # a literal backslash in a POSIX name
    assert not names_folder(["/h/ab/state/entry/hook.py"], folder) and not names_folder(["/h/a/b/state/x"], folder)
    broken = '{"hooks": {"stop": [{"command": "python3 \'/h/a\\\\b/state/entry/hook.py\'"}]}, '  # cut short
    assert names_folder(json_strings(broken), folder) and not names_folder(json_strings(broken[:40]), folder)


def test_a_decoded_argument_is_read_whole_and_a_windows_command_as_windows_splits_it():
    from ouroboros.contracts.skill_payload_policy import names_folder

    # Antigravity's argument list holds decoded words: another installation's literal backslash or quote stays its own.
    for folder in ("/h/a\\b/state", "/h/profile'1'/state"):
        entry = {"command": "/usr/bin/python3", "args": ["-I", f"{folder}/entry/antigravity_sidecar.py", folder]}
        assert names_folder(entry, folder)
        assert not names_folder(entry, folder.replace("\\", "").replace("'", ""))
    assert names_folder({"command": "bash", "args": ["-c", "python3 '/h/x y/state/entry/s.py' /h"]}, "/h/x y/state")
    # A Cursor command someone rewrote by hand on Windows still runs our script: bare, double-quoted or PowerShell's.
    win = "C:\\h\\O'Brien\\profile-a\\state"
    for command in ("C:\\Py\\python.exe -I C:\\h\\O'Brien\\profile-a\\state\\entry\\cursor_hook.py C:\\h",
                    "& \"C:\\Py\\python.exe\" -I \"C:\\h\\O'Brien\\profile-a\\state\\entry\\cursor_hook.py\"",
                    "\"C:\\Program Files\\Py\\python.exe\" -I \"C:\\h\\O'Brien\\profile-a\\state\\entry\\x.py\"",
                    "C:\\Py\\python.exe -I 'C:\\h\\O''Brien\\profile-a\\state\\entry\\x.py'"):
        assert names_folder({"hooks": {"stop": [{"command": command}]}}, win), command
    assert not names_folder({"command": "C:\\Py\\python.exe -I C:\\h\\OBrien\\profile-a\\state\\entry\\x.py"}, win)
    assert not names_folder("& 'C:/h/O''Brien/entry/x.py'", "C:/h/OBrien")
    assert not names_folder(r"py -I C:\h\O'Brien's\entry\x.py", r"C:\h\OBriens")


def test_a_backslash_before_a_space_stays_a_letter_in_an_argument_and_in_a_cursor_command():
    import shlex

    from ouroboros.contracts.skill_payload_policy import names_folder

    # A POSIX name may hold a backslash and a space: a decoded argument keeps both, and so does the word a shell reads
    # from this skill's own quoting of a Cursor command. Neither names the folder spelt without the backslash.
    folder, other = "/h/a\\ b/state", "/h/a b/state"
    sidecar = {"command": "/usr/bin/python3", "args": ["-I", f"{folder}/entry/antigravity_sidecar.py", folder]}
    hook = {"hooks": {"stop": [{"command": shlex.join(["python3", "-I", f"{folder}/entry/cursor_hook.py", "/h"])}]}}
    for entry in (sidecar, hook, [f"{folder}/entry/hook.py"]):
        assert names_folder(entry, folder) and not names_folder(entry, other), entry
    assert names_folder(["/bin/bash", "-lc", f"python3 '{other}/entry/s.py'"], other)  # a shell's script: its words
