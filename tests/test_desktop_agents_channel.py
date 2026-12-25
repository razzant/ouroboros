"""The outgoing Desktop agents channel (``skills/desktop_agents``) at the points where a letter can go wrong: a call
that is stopped, an installation in Panic, a skill turned off while a call runs, a connection the person disabled, an
answer that must not be lost, shown unmasked or cut silently, and a room that is not the one that asked. No other
program is run and nothing leaves the test's folder: each adapter and the connection owner's seams
(``lib/connect.py``) are doubles, the outbox is the skill's real one in a temporary folder, and the host's readers
are small functions."""
from __future__ import annotations

import asyncio
import http.client
import importlib
import json
import os
import shutil
import sqlite3
import threading
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import deployment_extensions, skill_builtin, skill_loader
from ouroboros.extension_surface_names import extension_surface_name
from ouroboros.secret_masking import MaskingFailed
from ouroboros.skill_builtin import SHIPPED_IGNORE

REPO = Path(__file__).resolve().parents[1]
SKILL = "desktop_agents"
SKILL_DIR = REPO / "skills" / SKILL
LIB = ("common", "store", "claude_code", "codex", "cursor", "antigravity", "connect", "authority", "service")
SID = "0a1b2c3d-0000-4000-8000-000000000000"
OTHER = "0a1b2c3d-0000-4000-8000-000000000001"
EPOCH, SECRET = "epoch-example-0001", "secret-example-0001"
PAST = "2020-01-01T00:00:00+00:00"
READ = extension_surface_name(SKILL, "desktop_agent_read")  # the callable names the host registers
CONNECT = extension_surface_name(SKILL, "desktop_agent_connect")
ASK = "Please check the example build."
ANSWER = "The example build is green."
MAIN = {"return_to": {"chat_id": 1}, "task_id": "abcd1234", "room": "Main"}
TASK_ONLY = {"return_to": {"local": "task:abcd1234"}, "task_id": "abcd1234", "room": "task abcd1234"}
HALTS = [("stop", "stop", "the task was stopped"), ("stop", OSError("unreadable"), "the task was stopped"),
         ("panic", True, "the task was stopped"), ("panic", OSError("unreadable"), "the task was stopped"),
         ("admitted", False, "this skill was turned off or removed"),
         ("admitted", None, "this skill was turned off or removed"),
         ("admitted", "yes", "this skill was turned off or removed"),
         ("admitted", OSError("unreadable"), "this skill was turned off or removed")]


# -- the skill, its doubles and its records -----------------------------------------------------------------

@pytest.fixture
def skill(monkeypatch, tmp_path):
    """The bundled skill's own modules under the package name its folder gives them, an empty home and a state
    folder of this test's own."""
    home = tmp_path / "home"
    home.mkdir()
    for name in ("HOME", "USERPROFILE", "CLAUDEXOR_OPERATOR_HOME"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.syspath_prepend(str(SKILL_DIR.parent))
    lib = {name: importlib.import_module(f"{SKILL}.lib.{name}") for name in LIB}
    return SimpleNamespace(home=home, state=tmp_path / "state", plugin=importlib.import_module(f"{SKILL}.plugin"),
                           **lib)


def _flags(**named) -> tuple:
    return tuple(sorted(name for name, on in named.items() if on))


class _Seam:
    """Doubles of the connection owner's seams: one lock that is not re-entrant, the person's saved choices and
    every change to another program's settings, each recorded in the order it happened. ``on_lock`` is what another
    process finished just before the lock was given; ``outcome`` names a result (or an error to raise) for one
    ``(target, action)``; ``owed`` holds each change's notice mark as it was handed over."""

    def __init__(self, connect):
        self.connect = connect
        self.calls: list = []
        self.depth = 0
        self.choices: dict = {"auto_connect": True, "declined": []}
        self.hook_enabled = True
        self.keep_choice = True
        self.busy = False
        self.on_lock = None
        self.on_repair = None
        self.outcome: dict = {}
        self.owed: list = []

    @contextmanager
    def connection_lock(self, state_dir):
        if self.busy:
            raise self.connect.ConnectError("another connection change is running")
        assert self.depth == 0, "the connection lock is not re-entrant"
        self.depth += 1
        self.calls.append(("lock",))
        try:
            arrives, self.on_lock = self.on_lock, None
            if arrives:
                arrives()
            yield
        finally:
            self.depth -= 1
            self.calls.append(("unlock",))

    def settings(self, state_dir):
        return {"auto_connect": self.choices["auto_connect"], "declined": list(self.choices["declined"])}

    def cursor_status(self, state_dir):
        return {"enabled": self.hook_enabled}

    def change_notice(self, target, result):
        return str(result.get("told") or "")

    def set_declined(self, state_dir, target, declined, *, may_act=None, locked=False):
        assert locked is (self.depth == 1), "a choice is saved under the lock its caller holds, never a second one"
        self.calls.append(("choice", target, declined, _flags(asks=may_act is not None, locked=locked)))
        self._outcome((target, "choice"))
        rest = [name for name in self.choices["declined"] if name != target]
        self.choices["declined"] = rest + [target] if declined else rest
        return self.settings(state_dir)

    def set_auto_connect(self, state_dir, enabled, *, may_act=None):
        assert self.depth == 0
        self.calls.append(("auto", "", enabled, _flags(asks=may_act is not None)))
        if self.keep_choice:
            self.choices["auto_connect"] = bool(enabled)
        return {"auto_connect": self.choices["auto_connect"]}

    def run_action(self, target, action, state_dir, *, may_act=None, locked=False, automatic=False, owed=None):
        assert locked is (self.depth == 1), "a change runs under the lock its caller holds, never a second one"
        assert action not in ("status", "verify") or self.depth == 0, "a look may ask a socket: never under the lock"
        self.owed.append(owed)
        self.calls.append(("run", target, action, _flags(asks=may_act is not None, locked=locked,
                                                         automatic=automatic)))
        return dict(self._outcome((target, action)) or {"status": "ok", "target": target, "action": action})

    def repair(self, state_dir, *, may_act):
        self.calls.append(("repair",))
        return self.on_repair(may_act) if self.on_repair else None

    def _outcome(self, key):
        outcome = self.outcome.get(key)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome() if callable(outcome) else outcome


@pytest.fixture
def seam(skill, monkeypatch):
    seam = _Seam(skill.connect)
    # The sidecar's native registration is part of a grant, even when the lock and transport are doubles.
    cn = skill.connect
    sidecar = cn.sidecar_file()
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps(cn._sidecar_spec(skill.state, cn._resolve_interpreter())), encoding="utf-8")
    cn.gemini_config().write_text(json.dumps({"sidecars": {skill.antigravity.SIDECAR_ID: {"enabled": True}}}),
                                 encoding="utf-8")
    for name in ("connection_lock", "settings", "cursor_status", "change_notice", "set_declined", "set_auto_connect",
                 "run_action", "repair"):
        monkeypatch.setattr(skill.connect, name, getattr(seam, name), raising=False)
    if not hasattr(skill.connect, "tool_name"):  # the connection owner's: the callable name the host registered
        monkeypatch.setattr(skill.connect, "tool_name", lambda short: extension_surface_name(SKILL, short),
                            raising=False)
    return seam


@pytest.fixture
def masker(skill, monkeypatch):
    """``common.redact`` as the masking owner's seam: the whole text with ``limit=None``, else cut to ``limit``; one
    example secret is masked, and ``fails`` makes it raise as an unavailable masker does."""
    state = SimpleNamespace(fails=False, limits=[])

    def redact(text, limit=skill.common.MAX_TURN_CHARS):
        state.limits.append(limit)
        if state.fails:
            raise MaskingFailed("the masker is unavailable")
        masked = str(text or "").replace("hunter2-example", "[masked]")
        return masked if limit is None else masked[:limit]

    monkeypatch.setattr(skill.common, "redact", redact)
    return state


class _Controls:
    """What a tool call reads before it acts: its own Stop, the installation's Panic and the skill's admission.
    A value may be an error to raise or a function to ask."""

    def __init__(self):
        self.stop, self.panic, self.admitted = "continue", False, True
        self.asked = {"stop": 0, "panic": 0, "admitted": 0}

    def _read(self, name):
        self.asked[name] += 1
        value = getattr(self, name)
        if isinstance(value, Exception):
            raise value
        return value() if callable(value) else value

    def stop_state(self):
        return {"status": self._read("stop")}

    def panic_now(self):
        return self._read("panic")

    def admitted_now(self):
        return self._read("admitted")


def _service(skill, controls=None, **readers):
    """A service over the real outbox whose watcher answers with one open epoch."""
    controls = controls or _Controls()
    service = skill.service.Service(skill.state, stop_state=controls.stop_state, panic=controls.panic_now,
                                    admitted=controls.admitted_now, **readers)
    service.epoch, service.secret, service.port = EPOCH, SECRET, 1
    service._publish()  # a ping alone does not prove this epoch is still published at admission
    service._live_epoch = lambda: service.epoch
    service.controls = controls
    return service


def _ctx(task_id="abcd1234", chat_id=1, project_id="", project_name="", call_ref=""):
    return SimpleNamespace(task_id=task_id, current_chat_id=chat_id, project_id=project_id, call_ref=call_ref,
                           task_metadata={"project_name": project_name} if project_name else {})


def _later() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(timespec="seconds")


def _letter(service, skill, program="codex", session_id=SID, **fields) -> str:
    """A letter's durable ``pending_send`` record as a send begins it (Main asked; an hour to answer)."""
    record = {"program": program, "session_id": session_id, "session_title": "Example chat", "workspace_path": "",
              "return_to": {"chat_id": 1}, "origin_task_id": "abcd1234", "room": "Main", "pre_send_watermark": {},
              "hop": 1, "expires_at": _later(), "idempotency_key": "", "call_ref": "", **fields}
    return service.outbox.begin(**record)["corr_id"]


def _hook_letter(service, skill, session_id=SID, **fields) -> str:
    return _letter(service, skill, "cursor", session_id, via_hook=True, authority_epoch=EPOCH, **fields)


def _waiting(service, skill, corr_id, **changes) -> dict:
    """The record once its transport took the letter and the watcher carries its answer."""
    c, store = skill.common, skill.store
    hook = bool(service.outbox.get(corr_id).get("via_hook"))
    return service.outbox.transition(corr_id, states={store.PENDING_SEND}, state=store.WAITING, carrier="watcher",
                                     status=c.QUEUED_NEXT_TURN if hook else c.DELIVERED_WAITING, lease=0, **changes)


def _queue(service, session_id, corr_id) -> Path:
    path = service.outbox.enqueue_cursor(session_id, {"corr_id": corr_id, "epoch": EPOCH, "text": "the signed letter",
                                                      "expires_at": time.time() + 3600})
    assert path is not None
    return path


def _claim(service, session_id, *, loop=None) -> None:
    """What the hook does when it takes the chat's letter: it renames the slot, then writes the claim's facts."""
    slot, taken = service.outbox._slot(session_id), service.outbox._slot(session_id, ".taken")
    if slot.exists():
        os.replace(slot, taken)
    if loop is not None:
        taken.write_text(json.dumps({**json.loads(taken.read_text("utf-8")), "claim_loop": loop}), encoding="utf-8")


def _observe(service, session_id, loop, status="completed") -> None:
    """The first stop the hook saw after its claim (no words of any turn)."""
    service.outbox._slot(session_id, ".obs").write_text(
        json.dumps({"generation": "generation-example", "loop": loop, "status": status}), encoding="utf-8")


def _answered_hook_letter(service, skill, monkeypatch, *, loop=4, **fields) -> str:
    """A hook letter the chat took at loop 3 and whose follow-up stop the hook saw at ``loop``; the chat's own store
    holds ``ANSWER`` for the turn whose input is the letter."""
    letter = _hook_letter(service, skill, **fields)
    _waiting(service, skill, letter)
    _queue(service, SID, letter)
    _claim(service, SID, loop=3)
    _observe(service, SID, loop)
    monkeypatch.setattr(skill.cursor, "letter_answer", lambda session_id, mark: ("replied", ANSWER))
    return letter


def _hook_target(session_id=SID) -> dict:
    return {"sessionId": session_id, "hook": True, "authority_epoch": EPOCH, "title": "Example chat",
            "workspace": {"workspacePaths": ["/example/project"]}}


def _no_lookups(skill, monkeypatch) -> None:
    """Every adapter's lookup and send fails the test: nothing may be looked up, connected or sent."""
    def never(*args, **kwargs):
        raise AssertionError("an adapter was asked")

    for module, names in ((skill.claude_code, ("target", "send")), (skill.codex, ("target", "send")),
                          (skill.cursor, ("target", "send", "local_session")),
                          (skill.antigravity, ("target", "send"))):
        for name in names:
            monkeypatch.setattr(module, name, never)


def _codex_chat(skill, monkeypatch, *, progress=None, send=None) -> list:
    """One open Codex chat that takes a letter at once; the wait's second passes without sleeping."""
    c, sent = skill.common, []
    row = {"cwd": "/example/project", "name": "Example chat", "watermark": {"offset": 7, "thread": SID}}
    monkeypatch.setattr(skill.codex, "target", lambda session_id: (row, "", ""))

    def submit(row, text, *, delivery):
        assert delivery == "next_turn"
        return send(row, text) if send else (sent.append(text) or (c.DELIVERED_WAITING, "accepted by the chat"))

    monkeypatch.setattr(skill.codex, "send", submit)
    if progress:
        monkeypatch.setattr(skill.codex, "progress", progress)
    monkeypatch.setattr(skill.service.time, "sleep", lambda seconds: None)
    return sent


def _ask(service, kind, corr_id, session_id, *, epoch=EPOCH, secret=SECRET, protocol=2) -> dict:
    """One grant request as a hook (``cursor``) or the sidecar (``sidecar``, with its protocol) proves and sends it."""
    return service._grant({"op": "grant", "kind": kind, "corr_id": corr_id, "session_id": session_id,
                           "epoch": epoch, **({"protocol": protocol} if kind != "cursor" else {})}, secret)


def _only_marker(monkeypatch, marker=""):
    """This process's scope markers as only ``marker`` (none at all when empty), the test runner's own removed."""
    for name in [key for key in os.environ if "_SCOPE_" in key.upper()]:
        monkeypatch.delenv(name)
    if marker:
        monkeypatch.setenv(marker, "1")


def _raises(error):
    def raising(*args, **kwargs):
        raise error

    return raising


# -- before anything is looked up, connected or changed -----------------------------------------------------

@pytest.mark.parametrize("wait", ["soon", "12s", "٣", 1.5, True, [5]])
def test_a_wait_that_names_no_whole_number_is_refused_before_anything_is_looked_up(skill, seam, monkeypatch, wait):
    service = _service(skill)
    _no_lookups(skill, monkeypatch)
    out = service.send(_ctx(), "codex", SID, ASK, wait)
    assert out == {"status": skill.common.FAILED,
                   "detail": "wait_sec must be a whole number of seconds from 0 to 90; nothing was changed or sent"}
    returning = _ctx(call_ref="0123456789abcdef" * 2)  # with the host's reference, every result says no answer came
    assert service.send(returning, "codex", SID, ASK, wait) == {**out, "late_answer": None}
    assert service.outbox.pending() == [] and seam.calls == []
    assert service.controls.asked == {"stop": 0, "panic": 0, "admitted": 0}


def test_a_verification_ref_verify_never_returned_is_refused_before_any_lookup(skill, seam, monkeypatch):
    service = _service(skill)
    _no_lookups(skill, monkeypatch)
    out = service.send(_ctx(call_ref="0123456789abcdef" * 2), "antigravity", "agy-1", ASK, 0, verification_ref="x")
    assert out["status"] == skill.common.FAILED and "not one that verify returned" in out["detail"]
    assert out["late_answer"] is None and service.outbox.pending() == [] and seam.calls == []
    assert service.controls.asked == {"stop": 0, "panic": 0, "admitted": 0}


def test_a_whole_number_is_an_int_an_integral_float_or_plain_digits_kept_within_its_bounds(skill):
    whole = skill.service._whole_number
    given = (None, "", 30, "30", " 7 ", 12.0, 500, -3)
    assert [whole(value, 25, 0, 90) for value in given] == [25, 25, 30, 30, 7, 12, 90, 0]
    assert whole(10 ** 6, 0, 0, None) == 10 ** 6
    assert whole(False, 25, 0, 90) is None and whole("1e3", 25, 0, 90) is None


@pytest.mark.parametrize("control, value, said", HALTS)
def test_a_call_that_may_not_act_is_refused_before_anything_is_looked_up_or_changed(skill, seam, monkeypatch,
                                                                                    control, value, said):
    controls = _Controls()
    setattr(controls, control, value)
    service = _service(skill, controls)
    _no_lookups(skill, monkeypatch)
    failed = skill.common.FAILED
    assert service.send(_ctx(), "codex", SID, ASK, 0) == {"status": failed,
                                                         "detail": f"{said}; nothing was changed or sent"}
    assert service.send(_ctx(call_ref="0123456789abcdef" * 2), "codex", SID, ASK, 0) == {
        "status": failed, "detail": f"{said}; nothing was changed or sent", "late_answer": None}
    for program, action in (("cursor_hooks", "enable"), ("antigravity_sidecar", "disable"),
                            ("auto_connect", "disable")):
        assert service.connect(program, action) == {"status": failed, "error": f"{said}; nothing was changed"}
    assert service.outbox.pending() == [] and seam.calls == []


@pytest.mark.parametrize("control, value, said", [HALTS[0], HALTS[2], HALTS[4]])
def test_a_stop_or_an_off_that_arrives_during_the_lookup_ends_the_letter_unsent(skill, seam, masker, monkeypatch,
                                                                                control, value, said):
    controls = _Controls()
    service = _service(skill, controls)
    c, store = skill.common, skill.store

    def target(session_id):
        setattr(controls, control, value)  # it arrives while the chat is being looked up
        return {"cwd": "/example/project", "name": "Example chat", "watermark": {"thread": session_id}}, "", ""

    sent = _codex_chat(skill, monkeypatch)
    monkeypatch.setattr(skill.codex, "target", target)
    out = service.send(_ctx(), "codex", SID, ASK, 0, delivery="next_turn")
    corr_id = out["correlation_id"]
    assert out == {"status": c.FAILED, "detail": f"{said} before sending; nothing was sent",
                   "correlation_id": corr_id}
    record = service.outbox.get(corr_id)
    assert (record["state"], record["status"], record["last_error"]) == (store.FAILED, c.FAILED,
                                                                         "stopped before sending")
    assert sent == [] and not service.outbox.flag.exists()


def test_claudes_send_is_given_the_calls_own_check_which_follows_stop_panic_and_off(skill, seam, masker,
                                                                                    monkeypatch):
    controls = _Controls()
    service = _service(skill, controls)
    c, seen = skill.common, {}
    monkeypatch.setattr(skill.claude_code, "target", lambda session_id: ({"cwd": "/example/project",
                                                                          "name": "Example chat"}, "", ""))
    monkeypatch.setattr(skill.claude_code, "watermark", lambda row: {})

    def send(target, text, *, cwd, opener=None, may_act=None):
        seen["cwd"], seen["free"] = cwd, may_act()
        for name, value, calm in (("stop", "stop", "continue"), ("panic", True, False), ("admitted", False, True)):
            setattr(controls, name, value)  # it arrives during the transport's own preparation
            seen[name] = may_act()
            setattr(controls, name, calm)
        return c.FAILED, "the send was stopped before the command was written"

    monkeypatch.setattr(skill.claude_code, "send", send)
    out = service.send(_ctx(), "claude_code", SID, ASK, 0)
    assert seen == {"cwd": str(skill.state), "free": True, "stop": False, "panic": False, "admitted": False}
    assert (out["status"], out["detail"]) == (c.FAILED, "the send was stopped before the command was written")
    assert service.outbox.get(out["correlation_id"])["state"] == skill.store.FAILED


def test_a_send_whose_letter_ended_meanwhile_reports_that_end_and_no_delivery(skill, seam, masker, monkeypatch):
    service = _service(skill)
    c, store = skill.common, skill.store

    def send(row, text):
        letter = service.outbox.pending()[0]["corr_id"]  # withdrawn while the transport ran (a disable, Panic)
        service.outbox.transition(letter, state=store.EXPIRED, status=c.FAILED, last_error="withdrawn: Panic")
        return c.DELIVERED_WAITING, "accepted by the chat"

    _codex_chat(skill, monkeypatch, send=send)
    out = service.send(_ctx(), "codex", SID, ASK, 0, delivery="next_turn")
    assert out == {"status": c.FAILED, "detail": "withdrawn: Panic", "correlation_id": out["correlation_id"]}
    assert service.outbox.get(out["correlation_id"])["state"] == store.EXPIRED


def test_a_waiting_send_asks_stop_each_second_and_the_skills_admission_only_at_its_effects(skill, seam, masker,
                                                                                           monkeypatch):
    controls = _Controls()
    service = _service(skill, controls)
    looks = []

    def progress(mark, corr_id, *_):
        looks.append(corr_id)
        return ("replied", ANSWER, mark) if len(looks) == 3 else ("running", None, mark)

    sent = _codex_chat(skill, monkeypatch, progress=progress)
    out = service.send(_ctx(), "codex", SID, ASK, 30, delivery="next_turn")
    assert out["status"] == skill.common.DELIVERED_REPLIED and len(looks) == 3 and len(sent) == 1
    assert controls.asked["admitted"] == 2  # before the lookup and immediately before the transport
    assert controls.asked["stop"] == 2 + 3  # those two, then once for each second of the wait


def test_a_stop_while_the_send_waits_ends_the_wait_and_leaves_the_letter_to_the_watcher(skill, seam, masker,
                                                                                        monkeypatch):
    controls = _Controls()
    service = _service(skill, controls)
    c, looks = skill.common, []

    def progress(mark, corr_id, *_):
        looks.append(corr_id)
        controls.stop = "stop"  # it arrives while the chat still works
        return "running", None, mark

    sent = _codex_chat(skill, monkeypatch, progress=progress)
    out = service.send(_ctx(), "codex", SID, ASK, 30, delivery="next_turn")
    record = service.outbox.get(out["correlation_id"])
    assert len(looks) == 1 and len(sent) == 1 and out["status"] == c.DELIVERED_WAITING
    assert (record["state"], record["carrier"]) == (skill.store.WAITING, "watcher")


def test_a_disabled_sidecar_refuses_a_send_before_its_listener_is_asked(skill, seam, monkeypatch):
    service = _service(skill)
    seam.choices["declined"] = ["antigravity_sidecar"]
    _no_lookups(skill, monkeypatch)
    out = service.send(_ctx(), "antigravity", "conv-1", ASK, 0)
    assert out == {"status": skill.common.ADAPTER_NOT_CONNECTED,
                   "detail": "the Antigravity sidecar was disabled; enable with "
                             f"{CONNECT}(program='antigravity_sidecar', action='enable')"}
    assert service.outbox.pending() == [] and seam.calls == []


def test_only_the_hook_and_the_sidecar_need_the_watchers_epoch(skill, seam, masker, monkeypatch):
    service = _service(skill)
    service._live_epoch = lambda: ""  # the watcher does not grant now
    c = skill.common
    monkeypatch.setattr(skill.antigravity, "target", lambda *_: ({"workspace_uris": []}, "", ""))
    monkeypatch.setattr(skill.antigravity, "send", _raises(AssertionError("handed to the sidecar")))
    out = service.send(_ctx(), "antigravity", "conv-1", ASK, 0)
    assert out == {"status": c.ADAPTER_NOT_CONNECTED,
                   "detail": "the skill's watcher in the running Ouroboros does not grant sends now (stopped, Panic "
                             "or off); nothing sent"}
    sent = _codex_chat(skill, monkeypatch)
    assert service.send(_ctx(), "codex", SID, ASK, 0, delivery="next_turn")["status"] == c.DELIVERED_WAITING and len(sent) == 1


# -- a connection: admitted, disabled, enabled, granted ------------------------------------------------------

@pytest.mark.parametrize("program", ["cursor", "antigravity"])
@pytest.mark.parametrize("meets", ["disabled", "stopped", "off", "busy"])
def test_a_letter_that_meets_a_disable_a_stop_or_an_off_at_the_lock_is_neither_queued_nor_handed_over(
        skill, seam, monkeypatch, program, meets):
    controls = _Controls()
    service = _service(skill, controls)
    c = skill.common
    hook = program == "cursor"
    connection, session_id = ("cursor_hooks", SID) if hook else ("antigravity_sidecar", "conv-1")
    letter = _letter(service, skill, program, session_id)
    handed = []
    monkeypatch.setattr(skill.antigravity, "send", lambda *args, **kwargs: handed.append(args) or (c.FAILED, ""))
    seam.on_lock = {"disabled": lambda: seam.choices["declined"].append(connection),
                    "stopped": lambda: setattr(controls, "stop", "stop"),
                    "off": lambda: setattr(controls, "admitted", False)}.get(meets)
    seam.busy = meets == "busy"
    target = _hook_target() if hook else {"authority_epoch": EPOCH}
    out = service._transport(program, target, "the signed letter", letter, MAIN, "the socket is absent", [])
    assert out == {
        "disabled": {"status": c.ADAPTER_NOT_CONNECTED,
                     "detail": f"{connection} was disabled before the letter left; nothing was sent"},
        "stopped": {"status": c.FAILED, "detail": "the task was stopped before sending; nothing was sent"},
        "off": {"status": c.FAILED,
                "detail": "this skill was turned off or removed before sending; nothing was sent"},
        "busy": {"status": c.FAILED, "detail": "connection changes are busy (another connection change is "
                                               "running); nothing was sent"}}[meets]
    record = service.outbox.get(letter)
    assert record["state"] == skill.store.PENDING_SEND and "authority_epoch" not in record
    assert handed == [] and service.outbox.cursor_slot(session_id) is None


def test_a_hook_letter_is_marked_and_queued_under_the_lock_for_the_epoch_that_admitted_it(skill, seam, monkeypatch):
    service = _service(skill)
    c, store = skill.common, skill.store
    letter = _letter(service, skill, "cursor", SID)
    real, depth = service.outbox.enqueue_cursor, []
    monkeypatch.setattr(service.outbox, "enqueue_cursor",
                        lambda session_id, record: depth.append(seam.depth) or real(session_id, record))
    out = service._transport("cursor", _hook_target(), "the signed letter", letter, MAIN, "the socket is absent", [])
    assert out == {"status": c.QUEUED_NEXT_TURN, "via_hook": True,
                   "detail": "queued for the chat's next turn through the Cursor hook (the socket is absent)"}
    assert depth == [1] and seam.calls == [("lock",), ("unlock",)]
    slot, record = service.outbox.cursor_slot(SID), service.outbox.get(letter)
    assert (slot["corr_id"], slot["epoch"], slot["text"]) == (letter, EPOCH, "the signed letter")
    assert (record["state"], record["authority_epoch"], record["via_hook"]) == (store.PENDING_SEND, EPOCH, True)
    second = _letter(service, skill, "cursor", SID)  # the chat holds one letter at a time
    out = service._transport("cursor", _hook_target(), "another letter", second, MAIN, "the socket is absent", [])
    assert out == {"status": c.FAILED, "detail": "an earlier Ouroboros message to this chat still waits for its "
                                                 "next turn; nothing queued"}
    assert service.outbox.cursor_slot(SID)["corr_id"] == letter


def test_a_sidecar_letter_is_marked_under_the_lock_and_handed_over_outside_it(skill, seam, monkeypatch):
    service = _service(skill)
    c = skill.common
    letter = _letter(service, skill, "antigravity", "conv-1")
    handed = []

    def send(target, text, *, room, state_dir, corr_id, epoch):
        marked = service.outbox.get(corr_id).get("authority_epoch")
        handed.append((seam.depth, marked, text, room, str(state_dir), epoch))
        return c.DELIVERED_WAITING, "handed to the sidecar"

    monkeypatch.setattr(skill.antigravity, "send", send)
    out = service._transport("antigravity", {"authority_epoch": EPOCH}, "the signed letter", letter, MAIN, "", [])
    assert out == {"status": c.DELIVERED_WAITING, "detail": "handed to the sidecar"}
    assert handed == [(0, EPOCH, "the signed letter", "Main", str(skill.state), EPOCH)]
    assert seam.calls == [("lock",), ("unlock",)]


def test_a_cursor_chat_without_its_socket_gets_the_letter_at_its_next_turn_through_the_hook(skill, seam, masker,
                                                                                            monkeypatch):
    service = _service(skill)
    c, store = skill.common, skill.store
    monkeypatch.setattr(skill.cursor, "target", lambda session_id, *_: (None, "", "Cursor's agent socket is absent"))
    monkeypatch.setattr(skill.cursor, "local_session", lambda session_id: "")
    monkeypatch.setattr(skill.cursor, "_meta", lambda session_id: {"title": "Example chat",
                                                                   "workspacePaths": ["/example/project"]})
    monkeypatch.setattr(skill.cursor, "watermark", lambda row: {})
    monkeypatch.setattr(skill.cursor, "send", _raises(AssertionError("the socket was tried")))
    out = service.send(_ctx(), "cursor", SID, ASK, 0)
    corr_id = out["correlation_id"]
    slot, record = service.outbox.cursor_slot(SID), service.outbox.get(corr_id)
    assert out == {"status": c.QUEUED_NEXT_TURN, "correlation_id": corr_id,
                   "detail": "queued for the chat's next turn through the Cursor hook (Cursor's agent socket is "
                             "absent)",
                   "note": f"A later answer is kept for this room; {READ}(correlation_id='{corr_id}') shows it.",
                   "watched_until": record["expires_at"]}
    assert datetime.fromisoformat(out["watched_until"]) > datetime.now(timezone.utc)
    assert (slot["corr_id"], slot["epoch"]) == (corr_id, EPOCH) and ASK in slot["text"]
    assert (record["state"], record["via_hook"], record["authority_epoch"], record["carrier"]) == (
        store.WAITING, True, EPOCH, "watcher")
    assert seam.calls == [("lock",), ("unlock",)]


def test_a_socket_that_cannot_take_the_letter_reports_why_the_hook_road_is_closed_too(skill, seam, monkeypatch):
    """Cursor's socket turns out incompatible only at the send; the next-turn hook is then the one other road. When
    that road is closed as well, the result says why and what opens it, not the socket's refusal alone."""
    service = _service(skill)
    c = skill.common
    socket = "SendMessage refused: 404 unimplemented"
    monkeypatch.setattr(skill.cursor, "send", lambda target, text, **_: (c.PROTOCOL_UNSUPPORTED, socket, True, {}))
    monkeypatch.setattr(skill.cursor, "local_session", lambda session_id: "")
    monkeypatch.setattr(skill.cursor, "_meta", lambda session_id: {"title": "Example chat", "workspacePaths": []})

    def sent() -> dict:
        letter = _letter(service, skill, "cursor", SID)
        return service._transport("cursor", {"sessionId": SID, "status": "IDLE"}, "the signed letter", letter, MAIN,
                                  "", [])

    seam.hook_enabled, seam.choices["auto_connect"] = False, False  # no hook, and none is connected by itself
    assert sent() == {"status": c.PROTOCOL_UNSUPPORTED,
                      "detail": f"{socket}; next-turn delivery needs {CONNECT}(program='cursor_hooks', "
                                "action='enable')"}
    seam.hook_enabled, service.epoch = True, ""  # the watcher grants nothing now
    assert sent() == {"status": c.ADAPTER_NOT_CONNECTED,
                      "detail": f"{socket}; the skill's watcher in the running Ouroboros does not grant hook letters "
                                "now, so no hook may act"}
    service.epoch = EPOCH
    earlier = _hook_letter(service, skill)
    _queue(service, SID, earlier)  # the chat still holds a letter for its next turn
    assert sent() == {"status": c.FAILED,
                      "detail": "an earlier Ouroboros message to this chat still waits for its next turn"}
    monkeypatch.setattr(skill.cursor, "local_session", lambda session_id: c.SESSION_NOT_FOUND)
    assert sent() == {"status": c.SESSION_NOT_FOUND,
                      "detail": f"{socket}; Cursor's own records hold no open chat with this exact id"}
    assert service.outbox.cursor_slot(SID)["corr_id"] == earlier and seam.calls == []  # nothing queued or changed

    monkeypatch.setattr(skill.cursor, "local_session", lambda session_id: "")
    service.outbox.drop_cursor(SID, earlier)  # the road is open: the letter waits for the chat's next turn
    assert sent() == {"status": c.QUEUED_NEXT_TURN, "via_hook": True,
                      "detail": f"queued for the chat's next turn through the Cursor hook ({socket})"}


def test_a_first_use_hook_enable_waits_for_the_chats_reservation_and_never_touches_a_held_chat(skill, seam, masker,
                                                                                                monkeypatch):
    """The hook's first-use enable is an effect, so it happens only once the letter's chat is reserved: a chat an
    earlier letter still holds (either road) is refused with that letter's facts before another program's file is
    changed or a room told; an unheld offline chat still gets its letter queued after the enable."""
    c, store, cu = skill.common, skill.store, skill.cursor
    service = _service(skill)
    monkeypatch.setattr(cu, "target", lambda session_id, *_: (None, "", "Cursor's agent socket is absent"))
    monkeypatch.setattr(cu, "local_session", lambda session_id: "")
    monkeypatch.setattr(cu, "_meta", lambda session_id: {"title": "Example chat", "workspacePaths": []})
    monkeypatch.setattr(cu, "watermark", lambda row: {})
    monkeypatch.setattr(cu, "send", _raises(AssertionError("the socket was tried")))
    seam.hook_enabled = False  # the hook road needs its first-use enable

    earlier = _letter(service, skill, "cursor", SID)  # a socket letter still unconfirmed: the chat is held
    _waiting(service, skill, earlier)
    held = service.send(_ctx(), "cursor", SID, ASK, 0)
    assert held["status"] == c.FAILED and cu.OPEN_LETTER in held["detail"] and earlier in held["detail"]
    assert seam.calls == [] and "settings_changed" not in held  # no enable, no notice: the chat was never reserved
    assert service.outbox.get(earlier)["state"] == store.WAITING

    told, reserved = "Ouroboros added its own Cursor hook.", []

    def enable():
        reserved.append(len(service.outbox.pending()))  # the letter's record exists: the chat was reserved first
        seam.hook_enabled = True
        return {"status": "ok", "target": "cursor_hooks", "action": "enable", "told": told}

    seam.outcome[("cursor_hooks", "enable")] = enable
    out = service.send(_ctx(), "cursor", OTHER, ASK, 0)
    assert out["status"] == c.QUEUED_NEXT_TURN and reserved == [1]
    assert out["detail"] == "queued for the chat's next turn through the Cursor hook (Cursor's agent socket is absent)"
    assert seam.calls == [("run", "cursor_hooks", "enable", ("asks", "automatic")), ("lock",), ("unlock",)]
    assert out["settings_changed"][0]["text"] == told
    letter = out["correlation_id"]
    assert service.outbox.cursor_slot(OTHER)["corr_id"] == letter
    assert service.outbox.get(letter)["via_hook"] is True


def test_a_first_needed_connection_is_made_by_the_owners_choice_alone_and_told_once(skill, seam):
    controls, notes = _Controls(), []
    service = _service(skill, controls,
                       notify=lambda project_id, key, text, incarnation: notes.append((project_id, key, text))
                       or (200, {"ok": True}))
    asked = {"return_to": {"project_id": "p1", "incarnation": "i1"}, "task_id": "abcd1234", "room": "Example project"}
    told = "Ouroboros added its own entry to Cursor's hooks file and kept a copy of the earlier file."
    seam.outcome[("cursor_hooks", "enable")] = {"status": "ok", "told": told}
    notices: list = []
    assert service._auto_connect("cursor_hooks", asked, notices) is True
    assert seam.calls == [("run", "cursor_hooks", "enable", ("asks", "automatic"))]
    assert [(note[0], note[2]) for note in notes] == [("p1", told)]
    assert notes[0][1].startswith("desktop-agents-settings.cursor_hooks.")
    # the key and the room as it was then go with the change itself, so a process that ends first still owes them
    assert seam.owed == [{"key": notes[0][1], "return_to": asked["return_to"], "origin_task_id": "abcd1234"}]
    assert notices == [{"text": told, "notice": "noted in this room"}]

    seam.outcome[("cursor_hooks", "enable")] = {"status": "ok"}  # nothing of another program's really changed
    notices = []
    assert service._auto_connect("cursor_hooks", asked, notices) is True and notices == [] and len(notes) == 1
    assert service._auto_connect("cursor_hooks", TASK_ONLY, notices) is True and len(notes) == 1

    seam.outcome[("cursor_hooks", "enable")] = {"status": "failed", "error": "the hooks file changed meanwhile"}
    assert service._auto_connect("cursor_hooks", asked, notices) is False
    assert notices == [{"text": "Could not connect cursor_hooks automatically: the hooks file changed meanwhile"}]
    assert len(notes) == 1  # nothing changed, so no room is told

    seam.calls.clear()
    refusals = (lambda: seam.choices.update(auto_connect=False),  # the person's choice
                lambda: seam.choices.update(auto_connect=True, declined=["cursor_hooks"]),  # their disable
                lambda: (seam.choices.update(declined=[]), setattr(controls, "stop", "stop")),  # the call's Stop
                lambda: (setattr(controls, "stop", "continue"), setattr(controls, "admitted", False)))  # turned off
    for refuse in refusals:
        refuse()
        assert service._auto_connect("cursor_hooks", asked, []) is False
    assert seam.calls == [] and len(notes) == 1


@pytest.mark.parametrize("origin", [TASK_ONLY, {"return_to": {"local": 5550001}, "task_id": "abcd1234",
                                                "room": "chat 5550001"}])
def test_a_connection_made_for_work_without_a_room_is_told_once_in_main_and_names_nothing_of_that_work(skill, seam,
                                                                                                      origin):
    """The owner allowed the first-needed connection together with being told. Work whose room takes no passive
    notice (a scheduled or API run, a Presence conversation) changed the same global settings, so the change is told
    once in Main as the installation's own notice: the setting and how to take it out, nothing of the work."""
    notes, answer = [], {"now": (200, {"ok": True})}

    def notify(project_id, key, text, incarnation):
        notes.append((project_id, key, text))
        return answer["now"]

    service = _service(skill, notify=notify)
    told = "Ouroboros added its own entry to Cursor's hooks file and kept a copy of the earlier file."
    seam.outcome[("cursor_hooks", "enable")] = {"status": "ok", "told": told}
    notices: list = []
    assert service._auto_connect("cursor_hooks", origin, notices) is True
    assert notices == [{"text": told, "notice": "noted in Main (this room takes no passive notice)"}]
    (project_id, key, text), = notes
    assert (project_id, text) == (None, told)  # the connection owner's words alone: no work, room or conversation
    assert key.startswith("desktop-agents-settings.cursor_hooks.dag-")
    assert seam.owed == [{"key": key, "return_to": {}, "origin_task_id": ""}]

    seam.outcome[("cursor_hooks", "enable")] = {"status": "ok"}  # connected already: nothing changed, nothing told
    assert service._auto_connect("cursor_hooks", origin, notices) is True and len(notes) == 1 and len(notices) == 1

    seam.outcome[("cursor_hooks", "enable")] = {"status": "ok", "told": told}
    answer["now"], notices = (403, {"error": "no notify grant"}), []
    assert service._auto_connect("cursor_hooks", origin, notices) is True
    assert notices == [{"text": told, "notice": "Main notice failed: 403 no notify grant"}]  # the result says so
    notices = []
    assert _service(skill)._auto_connect("cursor_hooks", origin, notices) is True  # a service with no notice door
    assert notices == [{"text": told, "notice": "shown here only (no host notice is available)"}]
    assert seam.owed[-1] is None  # nothing to owe later either


@pytest.mark.parametrize("destination", ["same", "reopened"])
def test_an_unconfirmed_settings_notice_survives_restart_at_its_original_address(skill, seam, destination):
    sent, room = [], {"project_id": "p1", "incarnation": "i1"}
    asked = {"return_to": dict(room), "task_id": "abcd1234", "room": "Project"}

    def notify(project_id, key, text, incarnation):
        sent.append((project_id, key, text, incarnation))
        return (503, {"retry_after_s": 1}) if len(sent) == 1 else (200, {"ok": True})

    service = _service(skill, notify=notify, room=lambda task_id: dict(room))
    seam.outcome[("cursor_hooks", "enable")] = {"status": "ok", "told": "Ouroboros added its own Cursor hook."}
    notices = []
    assert service._auto_connect("cursor_hooks", asked, notices)
    assert "tried again" in notices[0]["notice"] and service.outbox.flag.exists()
    first, = sent
    assert first[0] == "p1" and first[3] == "i1" and first[1].startswith("desktop-agents-settings.cursor_hooks.")
    assert service.outbox.due_notices(now=time.time() + 2)[0]["key"] == first[1]
    service.outbox.end_notice(first[1], wait=-1)  # advance the due time without sleeping
    if destination == "reopened":
        room["incarnation"] = "i2"
    fresh = _service(skill, notify=notify, room=lambda task_id: dict(room))
    assert fresh.watch_once() == 0 and fresh.watch_once() == 0
    assert sent == [first] * (2 if destination == "same" else 1)
    assert not fresh.outbox.flag.exists() and fresh.outbox.due_notices(now=time.time() + 60) == []
    assert seam.calls == [("run", "cursor_hooks", "enable", ("asks", "automatic"))]  # no repeated edit or send


@pytest.mark.parametrize("target, program", [("cursor_hooks", "Cursor"), ("antigravity_sidecar", "Antigravity")])
def test_a_connection_that_changed_a_file_and_then_stopped_is_told_once_without_its_paths_or_its_reason(
        skill, seam, target, program):
    """A first-needed connection can stop after it already changed a file of another program. The owner is told
    that once, passively and plainly: the setting, that the connection is not on, and how the change goes. Why it
    stopped, in the connection's own words and paths, is the result's alone."""
    notes = []
    service = _service(skill,
                       notify=lambda project_id, key, text, incarnation: notes.append((project_id, key, text))
                       or (200, {"ok": True}))
    asked = {"return_to": {"project_id": "p1", "incarnation": "i1"}, "task_id": "abcd1234", "room": "Example project"}
    error = "wrote /example/home/.example/settings.json, but its registration stayed as it was (OSError: read-only)"
    changes = [{"file": "/example/home/.example/settings.json", "backup": "new",
                "copy": "/example/home/.example/settings.json.ouroboros-backup"}]
    for stopped, facts in (({"changed": True}, {"error": error}),  # the connection owner's two ways to say it
                           ({"changes": changes}, {"error": error, "changes": changes})):
        seam.outcome[(target, "enable")] = {"status": "failed", "error": error, **stopped}
        notices: list = []
        assert service._auto_connect(target, asked, notices) is False
        item, = notices
        project, key, text = notes[-1]
        assert item == {"text": text, "notice": "noted in this room", **facts}
        assert project == "p1" and key.startswith(f"desktop-agents-settings.{target}.")
        assert f"{program}'s settings" in text and "not on" in text and f"disconnect {program}" in text
        assert len(text) <= 400 and "\n" not in text
        assert not any(part in text for part in ("/example", ".json", "OSError", "read-only", "desktop_agent_connect"))
    assert len(notes) == 2
    notices = []
    assert service._auto_connect(target, TASK_ONLY, notices) is False  # work without a room: Main is told
    assert notices[0]["notice"] == "noted in Main (this room takes no passive notice)"
    assert (notes[-1][0], notes[-1][2]) == (None, notices[0]["text"])

    seam.outcome[(target, "enable")] = {"status": "ok", "told": "Ouroboros added its own entry.", "changes": changes}
    notices = []
    assert service._auto_connect(target, asked, notices) is True  # a whole change also names the files it changed
    assert notices == [{"text": "Ouroboros added its own entry.", "notice": "noted in this room", "changes": changes}]


def test_a_connection_change_is_read_whole_before_anything_is_written_and_a_look_only_looks(skill, seam):
    controls = _Controls()
    service = _service(skill, controls)
    failed = skill.common.FAILED
    for program, action in (("cursor", "enable"), ("cursor_hooks", "remove"), ("auto_connect", "toggle"), ("", ""),
                            (None, "status")):
        assert service.connect(program, action) == {
            "status": failed, "error": f"unknown program/action {program!r}/{action!r}; nothing was changed"}
    assert seam.calls == [] and controls.asked == {"stop": 0, "panic": 0, "admitted": 0}

    controls.stop, seam.choices["auto_connect"] = "stop", False  # a stopped call still looks
    assert service.connect("auto_connect", "status") == {"status": "ok", "auto_connect": False}
    assert service.connect("cursor_hooks", "status")["status"] == "ok"
    assert service.connect("antigravity_sidecar", "verify")["status"] == "ok"
    assert seam.calls == [("run", "cursor_hooks", "status", ()), ("run", "antigravity_sidecar", "verify", ())]
    assert controls.asked == {"stop": 0, "panic": 0, "admitted": 0}


def test_a_choice_that_was_not_saved_is_a_failure(skill, seam):
    service = _service(skill)
    seam.keep_choice = False
    assert service.connect("auto_connect", "disable") == {
        "status": skill.common.FAILED, "error": "the choice was not saved; nothing was changed"}
    seam.keep_choice = True
    assert service.connect("auto_connect", "disable") == {"status": "ok", "auto_connect": False}
    assert service.connect("auto_connect", "enable") == {"status": "ok", "auto_connect": True}
    assert seam.calls == [("auto", "", False, ("asks",)), ("auto", "", False, ("asks",)),
                          ("auto", "", True, ("asks",))]


def test_a_disable_saves_the_choice_removes_the_entries_and_withdraws_what_waits_under_one_lock(skill, seam):
    service = _service(skill)
    c, store = skill.common, skill.store
    queued = _hook_letter(service, skill)
    _queue(service, SID, queued)
    taken = _hook_letter(service, skill, OTHER)  # a hook already took this one: it is the chat's
    _waiting(service, skill, taken)
    _queue(service, OTHER, taken)
    _claim(service, OTHER, loop=3)
    sidecar = _letter(service, skill, "antigravity", "conv-1", authority_epoch=EPOCH)  # another connection's
    seam.outcome[("cursor_hooks", "disable")] = {"status": "ok", "removed": ["hooks.json"]}
    seam.outcome[("cursor_hooks", "status")] = {"status": "ok", "enabled": False}
    out = service.connect("cursor_hooks", "disable")
    assert seam.calls == [("lock",), ("choice", "cursor_hooks", True, ("asks", "locked")),
                          ("run", "cursor_hooks", "disable", ("asks", "locked")), ("unlock",),
                          ("run", "cursor_hooks", "status", ())]
    assert out == {"status": "ok", "enabled": False, "removed": ["hooks.json"], "withdrawn": 1}
    gone = service.outbox.get(queued)
    assert (gone["state"], gone["status"], gone["last_error"]) == (store.EXPIRED, c.FAILED,
                                                                   "withdrawn: the Cursor hook was disabled")
    assert service.outbox.cursor_slot(SID) is None
    assert service.outbox.get(taken)["state"] == store.WAITING
    assert service.outbox.cursor_slot(OTHER, claimed=True)["corr_id"] == taken
    assert service.outbox.get(sidecar)["state"] == store.PENDING_SEND
    assert seam.choices["declined"] == ["cursor_hooks"]


def test_a_sidecar_disable_withdraws_only_its_letters_not_yet_granted(skill, seam):
    service = _service(skill)
    store = skill.store
    waiting = _letter(service, skill, "antigravity", "conv-1", authority_epoch=EPOCH)
    granted = _letter(service, skill, "antigravity", "conv-2", authority_epoch=EPOCH,
                      granted_at="2026-01-01T00:00:00+00:00")
    hook = _hook_letter(service, skill)
    _queue(service, SID, hook)
    out = service.connect("antigravity_sidecar", "disable")
    assert out["withdrawn"] == 1
    assert service.outbox.get(waiting)["last_error"] == "withdrawn: the connection it waited for was disabled"
    assert service.outbox.get(granted)["state"] == store.PENDING_SEND  # the sidecar sends on its grant
    assert service.outbox.get(hook)["state"] == store.PENDING_SEND
    assert service.outbox.cursor_slot(SID)["corr_id"] == hook


def test_a_disable_whose_choice_cannot_be_saved_changes_nothing_and_one_whose_removal_fails_still_withdraws(
        skill, seam):
    service = _service(skill)
    c, store = skill.common, skill.store
    letter = _hook_letter(service, skill)
    _queue(service, SID, letter)
    seam.outcome[("cursor_hooks", "choice")] = skill.connect.ConnectError("the settings file could not be written")
    assert service.connect("cursor_hooks", "disable") == {
        "status": c.FAILED, "target": "cursor_hooks", "action": "disable",
        "error": "the settings file could not be written"}
    assert seam.calls == [("lock",), ("choice", "cursor_hooks", True, ("asks", "locked")), ("unlock",)]
    assert service.outbox.get(letter)["state"] == store.PENDING_SEND
    assert service.outbox.cursor_slot(SID)["corr_id"] == letter

    seam.calls.clear()
    seam.busy = True  # another process changes a connection now
    assert service.connect("cursor_hooks", "disable") == {
        "status": c.FAILED, "target": "cursor_hooks", "action": "disable",
        "error": "another connection change is running"}
    assert seam.calls == [] and service.outbox.get(letter)["state"] == store.PENDING_SEND

    seam.busy, seam.outcome = False, {("cursor_hooks", "disable"): OSError("the hooks file is read-only")}
    assert service.connect("cursor_hooks", "disable") == {
        "status": c.FAILED, "target": "cursor_hooks", "action": "disable", "error": "the hooks file is read-only"}
    assert seam.calls == [("lock",), ("choice", "cursor_hooks", True, ("asks", "locked")),
                          ("run", "cursor_hooks", "disable", ("asks", "locked")), ("unlock",)]
    assert service.outbox.get(letter)["state"] == store.EXPIRED  # the choice is saved: nothing is handed over
    assert service.outbox.cursor_slot(SID) is None


def test_an_enable_clears_the_persons_disable_and_withdraws_what_that_connection_still_held(skill, seam):
    service = _service(skill)
    seam.choices["declined"] = ["antigravity_sidecar"]
    left = _letter(service, skill, "antigravity", "conv-1", authority_epoch=EPOCH)
    assert service.connect("antigravity_sidecar", "enable")["status"] == "ok"
    assert seam.calls == [("lock",), ("choice", "antigravity_sidecar", False, ("asks", "locked")), ("unlock",),
                          ("run", "antigravity_sidecar", "enable", ("asks",))]
    assert seam.choices["declined"] == []
    assert service.outbox.get(left)["last_error"] == "withdrawn: the connection it waited for was disabled"
    seam.calls.clear()
    service.connect("antigravity_sidecar", "enable")  # no disable to clear: no choice is written
    assert seam.calls == [("lock",), ("unlock",), ("run", "antigravity_sidecar", "enable", ("asks",))]


def test_a_sidecar_letter_is_granted_once_and_a_hook_letter_while_no_hook_took_it(skill, seam, monkeypatch):
    """The sidecar's grant names this installation's scope marker for the one ``agentapi`` launch it permits
    (``NAME=1``, nothing secret); a hook's grant names none."""
    marker = "OURO_INSTALL_SCOPE_" + "0123456789abcdef" * 2
    _only_marker(monkeypatch, marker)
    service = _service(skill)
    sidecar = _letter(service, skill, "antigravity", "conv-1", authority_epoch=EPOCH)
    hook = _hook_letter(service, skill)
    _queue(service, SID, hook)
    assert _ask(service, "sidecar", sidecar, "conv-1") == {"ok": True, "scope": {marker: "1"}}
    assert service.outbox.get(sidecar)["granted_at"]
    assert _ask(service, "sidecar", sidecar, "conv-1") == {"ok": False,
                                                           "detail": "no such waiting letter for this chat"}
    assert _ask(service, "cursor", hook, SID) == {"ok": True}
    stamp = service.outbox.get(hook)["granted_at"]
    assert _ask(service, "cursor", hook, SID) == {"ok": True}  # the hook's atomic claim hands it over once
    assert service.outbox.get(hook)["granted_at"] == stamp
    assert seam.calls == [("lock",), ("unlock",)] * 4


def test_a_grant_is_refused_for_anything_but_this_epochs_own_waiting_letter(skill, seam):
    controls = _Controls()
    service = _service(skill, controls)
    store = skill.store
    letter = _letter(service, skill, "antigravity", "conv-1", authority_epoch=EPOCH)
    no = {"ok": False, "detail": "no such waiting letter for this chat"}
    assert service._grant({"op": "grant"}, "another secret") == {"ok": False, "detail": "not this epoch's watcher"}
    assert service._grant("grant", SECRET) == {"ok": False, "detail": "not this epoch's watcher"}
    assert service._grant({"op": "ping"}, SECRET) == {"ok": True, "epoch": EPOCH}
    assert service._grant({"op": "send"}, SECRET) == {"ok": False, "detail": "unknown op"}
    assert _ask(service, "sidecar", letter, "conv-1", epoch="epoch-earlier") == {
        "ok": False, "detail": "a letter from an earlier authority epoch; withdrawn"}
    for kind, corr_id, session_id in (("claude", letter, "conv-1"), ("cursor", letter, "conv-1"),
                                      ("sidecar", letter, "conv-2"), ("sidecar", "dag-000000000000", "conv-1")):
        assert _ask(service, kind, corr_id, session_id) == no
    for protocol in (1, None):  # a sidecar still running from before an update is granted nothing
        assert _ask(service, "sidecar", letter, "conv-1", protocol=protocol) == {
            "ok": False, "detail": f"{skill.antigravity.OUTDATED}; nothing was granted"}
    late = _letter(service, skill, "antigravity", "conv-3", authority_epoch=EPOCH, expires_at=PAST)
    earlier = _letter(service, skill, "antigravity", "conv-4", authority_epoch="epoch-earlier")
    assert _ask(service, "sidecar", late, "conv-3") == no and _ask(service, "sidecar", earlier, "conv-4") == no
    seam.busy = True
    assert _ask(service, "sidecar", letter, "conv-1") == {
        "ok": False, "detail": "connection changes are busy; nothing was granted"}
    seam.busy = False
    assert "granted_at" not in service.outbox.get(letter)

    controls.panic = True
    refused = {"ok": False, "detail": "Ouroboros may not act now (Panic, off or stopping)"}
    assert service._grant({"op": "ping"}, SECRET) == {"ok": False, "epoch": ""}
    assert _ask(service, "sidecar", letter, "conv-1") == refused
    controls.panic, service.epoch = False, ""  # no epoch is open
    assert _ask(service, "sidecar", letter, "conv-1") == refused
    service.epoch = EPOCH
    service.outbox.transition(letter, state=store.FAILED)  # its send already recorded another end
    assert _ask(service, "sidecar", letter, "conv-1") == {"ok": False, "detail": "the letter is no longer waiting"}


def test_a_look_at_a_chat_is_granted_only_to_the_epoch_and_secret_the_lock_still_holds(skill, seam, monkeypatch):
    _only_marker(monkeypatch)  # none here: a grant invents none
    controls = _Controls()
    service = _service(skill, controls)
    look = {"op": "grant", "kind": "verify", "session_id": "conv-1", "epoch": EPOCH, "protocol": 2}
    assert service._grant(look, SECRET) == {"ok": True}
    no = {"ok": False, "detail": "Ouroboros may not look now"}

    def reopen():  # the watcher was reopened while the look waited for the lock: a new epoch and a new secret
        service.epoch, service.secret = "epoch-example-0002", "secret-example-0002"
    for drift in (reopen, lambda: setattr(service, "epoch", "epoch-example-0003")):
        service.epoch, service.secret = EPOCH, SECRET
        seam.on_lock = drift
        assert service._grant(look, SECRET) == no
    # the earlier look asked again of the newer epoch is refused before the lock
    earlier = {"ok": False, "detail": "a letter from an earlier authority epoch; withdrawn"}
    assert service._grant(look, SECRET) == earlier
    service.epoch, service.secret = EPOCH, SECRET
    for held, calm in (("panic", False), ("admitted", True)):  # Panic, or Off saved, while the look waited
        seam.on_lock = lambda held=held, calm=calm: setattr(controls, held, not calm)
        assert service._grant(look, SECRET) == no
        setattr(controls, held, calm)
    assert service._grant(look, SECRET) == {"ok": True}
    assert seam.calls == [("lock",), ("unlock",)] * 6


@pytest.mark.parametrize("kind", ["sidecar", "cursor"])
@pytest.mark.parametrize("meets", ["disabled", "held", "gone", "off", "panic"])
def test_a_grant_reads_the_disable_the_letters_work_the_skills_off_and_panic_again_once_it_holds_the_lock(
        skill, seam, kind, meets):
    controls, source = _Controls(), {"state": ""}
    service = _service(skill, controls, origin=lambda record: source["state"])
    store, hook = skill.store, kind == "cursor"
    connection, session_id = ("cursor_hooks", SID) if hook else ("antigravity_sidecar", "conv-1")
    letter = _hook_letter(service, skill) if hook else _letter(service, skill, "antigravity", session_id,
                                                               authority_epoch=EPOCH)
    if hook:
        _queue(service, SID, letter)
    seam.on_lock = {  # what changed while the grant waited for the lock
        "disabled": lambda: seam.choices["declined"].append(connection),
        "off": lambda: setattr(controls, "admitted", False),  # Off is saved; the watcher is not cancelled yet
        "panic": lambda: setattr(controls, "panic", True)}.get(meets, lambda: source.update(state=meets))
    may_not = "Ouroboros may not act now (Panic, off or stopping)"
    assert _ask(service, kind, letter, session_id) == {"ok": False, "detail": {
        "disabled": "this connection was disabled; its letters are withdrawn",
        "held": "the work that wrote this letter is held; " + ("the letter waits" if hook else "nothing was sent"),
        "gone": "the work that wrote this letter no longer takes its answer; withdrawn",
        "off": may_not, "panic": may_not}[meets]}
    # The skill's admission is read only where a grant would otherwise be written, and Panic after it, last; the
    # watcher has no task, so no Stop is read.
    assert controls.asked == {"stop": 0, "admitted": int(meets in ("off", "panic")),
                              "panic": 2 if meets == "panic" else 1}
    record = service.outbox.get(letter)
    assert "granted_at" not in record
    if hook and meets == "gone":  # an unclaimed hook letter is taken back and its record ends
        assert (record["state"], record["last_error"]) == (
            store.EXPIRED, "withdrawn: the work that wrote it stopped or ended before the chat took it")
        assert service.outbox.cursor_slot(SID) is None
    else:
        assert record["state"] == store.PENDING_SEND
        assert not hook or service.outbox.cursor_slot(SID)["corr_id"] == letter


def test_a_letter_a_hook_already_took_stays_the_chats_when_its_work_is_gone(skill, seam):
    service = _service(skill, origin=lambda record: "gone")
    letter = _hook_letter(service, skill)
    _waiting(service, skill, letter)
    _queue(service, SID, letter)
    _claim(service, SID, loop=3)
    assert _ask(service, "cursor", letter, SID) == {
        "ok": False, "detail": "the work that wrote this letter no longer takes its answer; withdrawn"}
    assert service.outbox.get(letter)["state"] == skill.store.WAITING
    assert service.outbox.cursor_slot(SID, claimed=True)["corr_id"] == letter


def test_a_waiting_letter_that_is_over_never_refuses_a_new_one_and_a_live_one_keeps_the_chat(skill, seam):
    source: dict = {}

    def origin(record):
        state = source.get(record["corr_id"], "")
        if isinstance(state, Exception):
            raise state
        return state

    service = _service(skill, origin=origin)
    c, store = skill.common, skill.store

    def waiting_letter() -> str:
        letter = _hook_letter(service, skill)
        _queue(service, SID, letter)
        return letter

    ended = waiting_letter()  # its record ended and its slot stayed
    service.outbox.transition(ended, state=store.FAILED)
    assert service._chat_holds_letter(SID) is False and service.outbox.cursor_slot(SID) is None

    _queue(service, SID, "dag-000000000000")  # a slot no record knows
    assert service._chat_holds_letter(SID) is False and service.outbox.cursor_slot(SID) is None

    gone = waiting_letter()  # the work that wrote it is proven gone
    source[gone] = "gone"
    assert service._chat_holds_letter(SID) is False and service.outbox.cursor_slot(SID) is None
    record = service.outbox.get(gone)
    assert (record["state"], record["status"], record["last_error"]) == (
        store.EXPIRED, c.FAILED, "withdrawn: the work that wrote it stopped or ended before the chat took it")

    held = waiting_letter()  # Pause, another hold or a work that cannot be read: the letter waits
    for state in ("held", OSError("unreadable")):
        source[held] = state
        assert service._chat_holds_letter(SID) is True and service.outbox.cursor_slot(SID)["corr_id"] == held
        assert service.outbox.get(held)["state"] == store.PENDING_SEND

    source[held] = ""
    _claim(service, SID, loop=3)  # a hook took it: the chat's turn runs
    assert service._chat_holds_letter(SID) is True
    service.outbox.transition(held, state=store.REPLIED)  # ended durably; its claim was left behind
    assert service._chat_holds_letter(SID) is False and service.outbox.cursor_slot(SID, claimed=True) is None


def test_a_legacy_cursor_letter_without_keys_or_with_nulls_still_holds_its_chat(skill, seam):
    """The shapes an earlier version could leave — a waiting letter without its ``status``, with it null, without
    its receipt, with the receipt's ids null, or with the receipt alone and no watermark naming the turn — and an
    ``unknown`` letter with no readable ``expires_at`` all hold the chat for an ordinary letter and for one sent
    now: a missing or null fact is never read as the proven ``QUEUE`` receipt of the very turn a letter sent now
    names. Only facts present and equal release the chat."""
    c, store = skill.common, skill.store
    box = store.Outbox(skill.state)
    shapes = [({"state": store.WAITING}, {}),
              ({"state": store.WAITING}, {"status": None}),
              ({"state": store.WAITING}, {"delivered_as": None, "pre_send_watermark": {"sent_turn_id": None}}),
              ({"state": store.WAITING}, {"delivered_as": c.QUEUE_DELIVERY, "pre_send_watermark": None}),
              ({"state": store.UNKNOWN}, {})]
    for index, (shape, changes) in enumerate(shapes):
        sid = f"cursor-legacy-{index}"  # each shape its own chat: the shapes are what hold, not each other
        held = box.begin(check_queue=True, program="cursor", session_id=sid,
                         **({"expires_at": _later()} if shape["state"] != store.UNKNOWN else {}))["corr_id"]
        assert box.transition(held, states={store.PENDING_SEND}, **shape, **changes)
        for now_for in ("", "t-run"):
            refused = box.begin(check_queue=True, program="cursor", session_id=sid, expires_at=_later(),
                                **({"send_now_for": now_for} if now_for else {}))
            assert refused["corr_id"] == held, (shape, changes)  # held under the one lock: nothing was written
    released = box.begin(check_queue=True, program="cursor", session_id="cursor-legacy-released",
                         expires_at=_later())["corr_id"]
    assert box.transition(released, states={store.PENDING_SEND}, state=store.WAITING, status=c.QUEUED_NEXT_TURN,
                           delivered_as=c.QUEUE_DELIVERY, pre_send_watermark={"sent_turn_id": "t-run"})
    began = box.begin(check_queue=True, program="cursor", session_id="cursor-legacy-released", expires_at=_later(),
                      send_now_for="t-run")
    assert began["corr_id"] != released  # the one proven exception: an ordinary letter whose receipt named that turn


@pytest.mark.parametrize("origin, claimed, allowed", [
    ("gone", False, True), ("gone", True, False), ("held", False, False), (OSError("unreadable"), False, False),
])
def test_a_cursor_socket_send_withdraws_only_an_unclaimed_letter_from_a_gone_origin(
        skill, seam, masker, monkeypatch, origin, claimed, allowed):
    c, store, sent = skill.common, skill.store, []
    service = _service(skill, origin=_raises(origin) if isinstance(origin, Exception) else lambda record: origin)
    old = _hook_letter(service, skill)
    _waiting(service, skill, old)
    _queue(service, SID, old)
    if claimed:
        _claim(service, SID, loop=3)
    monkeypatch.setattr(skill.cursor, "target", lambda sid, now_for: ({"sessionId": sid}, "", ""))
    monkeypatch.setattr(skill.cursor, "watermark", lambda row: {})
    monkeypatch.setattr(skill.cursor, "send", lambda row, text, **kw: sent.append(text) or (
        c.DELIVERED_WAITING, "accepted", False, {}))
    result = service.send(_ctx(), "cursor", SID, ASK, wait_sec=0)
    slot = service.outbox.cursor_slot(SID, claimed=claimed)
    if allowed:
        assert len(sent) == 1 and result["correlation_id"] != old and slot is None
        assert service.outbox.get(old)["state"] == store.EXPIRED
    else:
        assert result["status"] == c.FAILED and "correlation_id" not in result and sent == []
        assert service.outbox.get(old)["state"] == store.WAITING and slot["corr_id"] == old


def test_two_sends_racing_for_one_cursor_chat_are_decided_under_the_outboxs_one_write_lock(skill, seam):
    """Both senders begin under the database's write lock, the same one transaction that looks for a holder:
    exactly one letter is written, and the other is shown the very record that holds the chat."""
    store = skill.store
    box = store.Outbox(skill.state)
    box.get("not-yet-sent")  # create the WAL database first; this race concerns admission, not initialization
    begun, barrier = [], threading.Barrier(2, timeout=10)

    def begin():
        barrier.wait()
        begun.append(box.begin(check_queue=True, program="cursor", session_id=SID, expires_at=_later()))

    threads = [threading.Thread(target=begin) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(begun) == 2 and len({record["corr_id"] for record in begun}) == 1  # one began, one was shown the holder
    assert len(box.pending()) == 1  # one letter, written whole in one transaction


def test_a_read_shows_the_looks_state_and_keeps_the_transport_receipt_as_history(skill, seam, monkeypatch):
    """A letter queued yesterday whose chat now shows nothing of it: the read's look — ``unconfirmed``, with its
    reason, or ``taken`` once the chat was seen taking it — is the letter's current state, and the transport's own
    record (yesterday's queue placement and its detail) stays whole as ``receipt``, history never presented as
    where the letter is now. A taken letter whose turn's end nobody showed is not an answer and nothing is
    forwarded; the watch window's end says the observation ended, never that the letter was lost. The look only
    looks: without one (``check_reply=False``) the record stands as it is."""
    c, store = skill.common, skill.store
    service = _service(skill)
    letter = _letter(service, skill, "cursor", SID)
    queued = service.outbox.transition(
        letter, states={store.PENDING_SEND}, state=store.WAITING, carrier="watcher", status=c.QUEUED_NEXT_TURN,
        transport_status=c.QUEUED_NEXT_TURN, transport_detail="turn t-1 waits in the chat's queue",
        delivered_as=c.QUEUE_DELIVERY, model_default=True,
        pre_send_watermark={"sent_turn_id": "t-1", "letter_sha256": "d"},
        expires_at=_later())
    why = "the chat's store shows nothing newer than before the send"
    monkeypatch.setattr(skill.cursor, "read", lambda session_id, last_n: {"state": "idle", "turns": []})
    monkeypatch.setattr(skill.cursor, "progress",
                        lambda session_id, mark, corr_id: ("unconfirmed", None, {**mark, "why": why}))
    seen = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    assert (seen["observed"], seen["observed_why"]) == ("unconfirmed", why)
    assert seen["status"] == c.SENT_UNCONFIRMED and seen["model_default"] is True
    assert seen["receipt"] == {"status": c.QUEUED_NEXT_TURN, "detail": "turn t-1 waits in the chat's queue"}
    assert "last_error" not in seen and service.outbox.get(letter) == queued  # a look writes nothing
    plain = service.read(correlation_id=letter, ctx=_ctx(), check_reply=False)["correlation"]
    assert plain["status"] == c.QUEUED_NEXT_TURN and "receipt" not in plain and "observed" not in plain
    assert plain["model_default"] is True
    monkeypatch.setattr(skill.cursor, "progress", _raises(OSError("unreadable")))
    seen = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    assert (seen["observed"], seen["observed_why"], seen["status"]) == (
        "unread", "check failed: OSError", c.SENT_UNCONFIRMED)
    assert seen["receipt"]["status"] == c.QUEUED_NEXT_TURN and service.outbox.get(letter) == queued
    monkeypatch.setattr(skill.cursor, "progress",
                        lambda session_id, mark, corr_id: (
                            "taken", None, {**mark, "took": True, "seen": "t-1", "why": "an indexed turn cannot be "
                            "read yet"}))
    seen = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    assert (seen["observed"], seen["observed_why"], seen["letter_taken"]) == (
        "taken", "an indexed turn cannot be read yet", True)
    assert seen["status"] == c.DELIVERED_WAITING  # taken, its end unknown: not an answer, nothing forwarded
    assert "observed_reply" not in seen and "reply_text" not in seen
    service.outbox.transition(letter, states={store.WAITING}, expires_at=PAST)
    ended = service._check(service.outbox.get(letter), carrier="watcher")
    assert (ended["state"], ended["at_expiry"], ended["status"]) == (store.EXPIRED, "taken", c.DELIVERED_WAITING)
    assert "an indexed turn cannot be read yet" in ended["last_error"] and not ended.get("reply_text")


def test_a_legacy_socket_timeout_is_not_proof_of_failure(skill, monkeypatch):
    """The old watcher marked all timeouts failed, including accepted sends. Keep the receipt separate."""
    cu, c, store = skill.cursor, skill.common, skill.store
    service = _service(skill)
    monkeypatch.setattr(cu, "read", lambda sid, last_n: {"turns": []})
    monkeypatch.setattr(cu, "progress", _raises(AssertionError("no observation restarts for an ended letter")))
    monkeypatch.setattr(skill.codex, "read", lambda sid, last_n: {"turns": []})

    def ended(**fields) -> dict:
        program = fields.pop("program", "cursor")
        shape = {"state": store.EXPIRED, "carrier": "watcher", "expires_at": PAST, "at_expiry": "unclaimed",
                 "status": c.FAILED, "transport_status": c.SENT_UNCONFIRMED,
                 "transport_detail": "SendMessage outcome unknown (timeout); not resent"}
        letter = _letter(service, skill, program, SID)
        return service.outbox.transition(letter, states={store.PENDING_SEND}, **{**shape, **fields})

    old = ended()["corr_id"]
    before = service.outbox.get(old)
    seen = service.read(correlation_id=old, ctx=_ctx())["correlation"]
    assert (seen["status"], seen["at_expiry"], seen["watched_until"]) == (c.SENT_UNCONFIRMED, "unclaimed", PAST)
    assert seen["receipt"] == {"status": c.SENT_UNCONFIRMED,
                               "detail": "SendMessage outcome unknown (timeout); not resent"}
    assert seen["historical_status"] == c.FAILED and "observed" not in seen
    assert service.outbox.get(old) == before  # the history is kept: nothing is written or replayed
    assert service.read(correlation_id=old, ctx=_ctx())["correlation"] == seen
    elsewhere = service.read(correlation_id=old, ctx=_ctx("other0000", chat_id=5550001))["correlation"]
    assert elsewhere == {"corr_id": old, "state": store.EXPIRED, "status": c.SENT_UNCONFIRMED,
                         "created_at": before["created_at"], "answer_kept_for": "the room that sent it (Main)"}
    took = ended(pre_send_watermark={"took": True, "seen": "t-own"})  # a take the old end ignored
    assert service.read(correlation_id=took["corr_id"], ctx=_ctx())["correlation"]["status"] == c.DELIVERED_WAITING
    for unknown in (ended(transport_status=c.QUEUED_NEXT_TURN), ended(at_expiry="started"), ended(at_expiry="unread")):
        value = service.read(correlation_id=unknown["corr_id"], ctx=_ctx())["correlation"]
        assert value["status"] == c.SENT_UNCONFIRMED and value["receipt"]["status"] == unknown["transport_status"]
    for other in (ended(via_hook=True), ended(transport_status=c.FAILED), ended(state=store.FAILED), ended(program="codex")):
        kept = service.read(correlation_id=other["corr_id"], ctx=_ctx())["correlation"]
        assert kept["status"] == c.FAILED and "historical_status" not in kept


def test_cursor_take_does_not_erase_hold_or_queue_and_ambiguous_keeps_its_reason(skill, seam, masker, monkeypatch):
    cu, c, store = skill.cursor, skill.common, skill.store
    posted, sent, latest = [], [], {"state": "held"}
    service = _service(skill, late_result=lambda report: posted.append(report) or (200, {"ok": True}))
    monkeypatch.setattr(cu, "target", lambda sid, now_for: ({"sessionId": sid}, "", ""))
    monkeypatch.setattr(cu, "watermark", lambda row: {})
    monkeypatch.setattr(cu, "read", lambda sid, last_n: {"turns": []})
    monkeypatch.setattr(cu, "send", lambda row, text, **kw: sent.append(text) or (
        c.QUEUED_NEXT_TURN, "original queue receipt", False,
        {"turn_id": "t-own", "message_id": "m-own", "receipt": {"model_default": True}}))
    monkeypatch.setattr(cu, "progress", lambda sid, mark, corr_id: (
        latest["state"], latest.get("reply"), {**mark, "took": True, **latest.get("mark", {})}))
    monkeypatch.setattr(skill.service.time, "sleep", lambda seconds: None)

    result = service.send(_ctx(call_ref="ref-queue"), "cursor", SID, ASK, wait_sec=1)
    assert (result["status"], result["letter_taken"], result["model_default"]) == (c.QUEUED_HELD, True, True)
    assert "original queue receipt" not in result["detail"]
    letter = result["correlation_id"]
    for state, status in (("held", c.QUEUED_HELD), ("queued_held", c.QUEUED_HELD), ("queued", c.QUEUED_NEXT_TURN),
                          ("running", c.DELIVERED_WAITING)):
        latest["state"] = state
        found = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
        assert (found["status"], found["observed"], found["letter_taken"]) == (status, state, True)
        assert found["receipt"] == {"status": c.QUEUED_NEXT_TURN, "detail": "original queue receipt"}
        assert service._check(service.outbox.get(letter), carrier="watcher")["status"] == status
    reason = "a separate completed turn displaced this letter's interrupted turn"
    latest.update(state="ambiguous", reply=ANSWER, mark={"why": reason})
    found = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    assert (found["status"], found["observed_why"]) == (c.REPLY_AMBIGUOUS, reason) and ANSWER not in json.dumps(found)
    done = service._check(service.outbox.get(letter), carrier="watcher")
    assert (done["state"], done["status"]) == (store.FAILED, c.REPLY_AMBIGUOUS)
    assert posted == [] and len(sent) == 1 and reason in done["last_error"] and not done.get("reply_text")
    next_result = service.send(_ctx(call_ref="ref-next"), "cursor", SID, "A different letter", wait_sec=1)
    assert next_result["correlation_id"] != letter and next_result["status"] == c.REPLY_AMBIGUOUS
    assert reason in next_result["detail"] and "original queue receipt" not in next_result["detail"]
    assert next_result["late_answer"] is None and posted == [] and len(sent) == 2


@pytest.mark.parametrize("state, status_key", [("queued", "QUEUED_NEXT_TURN"), ("unconfirmed", "SENT_UNCONFIRMED")])
def test_cursor_watch_expiry_does_not_turn_queue_or_uncertainty_into_a_failed_send(
        skill, seam, monkeypatch, state, status_key):
    cu, c, store = skill.cursor, skill.common, skill.store
    service = _service(skill)
    letter = _letter(service, skill, "cursor", SID)
    reason = "no exact turn identified"
    record = _waiting(service, skill, letter, expires_at=PAST, transport_status=c.QUEUED_NEXT_TURN)
    monkeypatch.setattr(cu, "progress", lambda sid, mark, corr_id: (state, None, {**mark, "why": reason}))
    ended = service._check(record, carrier="watcher")
    assert (ended["state"], ended["status"]) == (store.EXPIRED, getattr(c, status_key))
    assert reason in ended["last_error"] and "nothing was resent" in ended["last_error"]


@pytest.mark.parametrize("now_for, refused", [("t-run", False), ("", False), ("t-run", True)])
def test_cursor_service_sends_once_through_the_adapter_and_keeps_its_receipt(skill, seam, monkeypatch, now_for, refused):
    """Drive Service.send through Cursor's target and wire adapter. Empty is ordinary; only an exact turn id
    asks for NOW. The inline answer keeps the transport's receipt and does not make a second send."""
    cu, c, store = skill.cursor, skill.common, skill.store
    current, calls = ({"status": cu.BUSY, "runningTurnId": now_for} if now_for else {"status": cu.IDLE}), []
    delivery = cu.INTERRUPTED_DELIVERY if now_for else cu.QUEUE_DELIVERY
    monkeypatch.setattr(cu, "session_row", lambda sid: ({"sessionId": sid, **current}, ""))
    monkeypatch.setattr(cu, "_meta", lambda sid: {})
    monkeypatch.setattr(cu, "_look", lambda *args, **kwargs: {"held": {}, "turn": None, "root": b"", "error": ""})

    def send_wire(method, payload, **kwargs):
        calls.append((method, payload))
        if refused:
            return 404, {}  # the ordinary socket path can use the hook on a bare 404; Send Now must not
        current.update(status=cu.BUSY, runningTurnId="t-new")
        return 200, {"turnId": "t-new", "deliveredAs": delivery}

    monkeypatch.setattr(cu, "_call", send_wire)
    monkeypatch.setattr(cu, "progress", lambda sid, mark, corr_id: ("replied", ANSWER, {**mark, "took": True}))
    monkeypatch.setattr(cu, "read", lambda sid, last_n: {"turns": []})
    monkeypatch.setattr(skill.service.time, "sleep", lambda seconds: None)
    service = _service(skill, late_result=lambda report: (200, {"ok": True}))
    monkeypatch.setattr(service, "_cursor_hook_target", _raises(AssertionError("no second road")))
    result = service.send(_ctx(call_ref="ref-example-9"), "cursor", SID, ASK, wait_sec=1, cursor_send_now_for=now_for)
    [(method, payload)] = calls
    assert payload["sessionId"] == SID
    if now_for:
        assert (method, payload["delivery"]) == ("SendAction", cu.NOW_DELIVERY)
        assert payload["action"]["userMessageAction"]["userMessage"]["text"].endswith(ASK)
    else:
        assert method == "SendMessage" and payload["text"].endswith(ASK) and "interrupted" not in result
    if refused:
        assert result["status"] == c.PROTOCOL_UNSUPPORTED and result["late_answer"] is None
        assert service.outbox.get(result["correlation_id"])["state"] == store.FAILED
        return
    if now_for:
        assert "last seen as t-run" in result["interrupted"]
    assert result["status"] == c.DELIVERED_REPLIED and result["late_answer"]["text"] == ANSWER
    assert result["delivered_as"] == delivery and result["letter_taken"] is True and result["model_default"] is True
    letter = result["correlation_id"]
    record = service.outbox.get(letter)
    assert (record["state"], record["proof"], record.get("send_now_for", "")) == (
        store.POSTING, c.CURSOR_REPLY_PROOF, now_for)
    assert service.read(correlation_id=letter, ctx=_ctx())["correlation"]["model_default"] is True


@pytest.mark.parametrize("lookup", ["exact", "old-interface", "access-refused"])
def test_cursor_send_looks_up_only_the_chosen_chat_and_does_not_guess_a_take(skill, monkeypatch, lookup):
    """Exercise real selection, admission and send over a synthetic transport, including an older listing API."""
    cu, c = skill.cursor, skill.common
    monkeypatch.setattr(cu, "gate", lambda: "")  # handshake and socket ownership have separate tests
    mine = {"sessionId": SID, "status": cu.IDLE, "requestedModel": {"modelId": "chosen"}}
    other = {"sessionId": OTHER, "status": cu.IDLE, "requestedModel": {"modelId": "other"}}
    asked = []

    def call(method, body, **kwargs):
        asked.append((method, body))
        if method == "ListSessions":
            if body == {"allWorkspaces": True}:
                assert lookup == "old-interface"
                return 200, {"sessions": [other, mine]}
            assert body == {"allWorkspaces": True, "sessionId": SID, "limit": 1, "includeArchived": True}
            if lookup == "access-refused":
                return 401, {"code": "unauthenticated"}
            if lookup == "old-interface":
                return 404, {"code": "unimplemented"}
            return 200, {"sessions": [mine]}
        assert method == "SendMessage" and body["sessionId"] == SID
        assert body["requestedModel"] == mine["requestedModel"] and body["text"] == ASK
        return 200, {"turnId": "t-acc", "deliveredAs": "AGENT_HOST_SEND_DELIVERY_UNSPECIFIED"}

    monkeypatch.setattr(cu, "_call", call)
    status, detail, incompatible, ids = cu.send({"sessionId": SID}, ASK)
    names = [name for name, _ in asked]
    assert not incompatible
    if lookup == "access-refused":
        assert (status, ids, names) == (c.ACCESS_REFUSED, {}, ["ListSessions"])
        return
    assert names == ["ListSessions"] * (2 if lookup == "old-interface" else 1) + ["SendMessage"]
    assert status == c.SENT_UNCONFIRMED and "t-acc" in detail and "unproven" in detail
    assert (ids["turn_id"], ids["message_id"]) == ("t-acc", asked[-1][1]["messageId"])
    assert ids["receipt"] == {"delivered_as": "AGENT_HOST_SEND_DELIVERY_UNSPECIFIED"}


def test_cursor_listing_requests_archives_and_respects_refusals(skill, monkeypatch):
    cu = skill.cursor
    monkeypatch.setattr(cu, "gate", lambda: "")
    live = {"sessionId": SID, "status": cu.IDLE}
    closed = {"sessionId": OTHER, "status": cu.IDLE, "marks": {"isArchived": True}}
    plain, archives = {"allWorkspaces": True}, {"allWorkspaces": True, "includeArchived": True}
    asked, answer = [], {"archives": "ok"}

    def call(method, body, **kwargs):
        asked.append(body)
        assert method == "ListSessions"
        if body == plain:
            return 200, {"sessions": [live]}
        assert body == archives
        if answer["archives"] == "ok":
            return 200, {"sessions": [live, closed]}
        if answer["archives"] == "lacks":
            return 404, {"code": "unimplemented"}
        return 401, {"code": "unauthenticated"}

    monkeypatch.setattr(cu, "_call", call)
    answer["archives"] = "refused"
    rows, reason = cu.list_sessions(include_archives=True)
    assert rows == [] and asked == [archives] and reason.startswith("access refused")  # never retried
    answer["archives"] = "ok"
    asked.clear()
    found = cu.discover(include_closed=True)
    assert found["bridge_status"] == "socket_ready" and asked == [archives]
    states = {s["session_id"]: s for s in found["sessions"]}
    assert states[SID]["state"] == "idle" and states[SID]["send_capable"] is True
    assert states[OTHER]["state"] == "closed" and states[OTHER]["send_capable"] is False
    assert [s["session_id"] for s in cu.discover()["sessions"]] == [SID] and asked == [archives, plain]
    answer["archives"] = "lacks"
    assert [s["session_id"] for s in cu.discover(include_closed=True)["sessions"]] == [SID]
    assert asked == [archives, plain, archives, plain]


def test_cursor_offers_send_now_only_for_the_one_live_turn_running_alone(skill, monkeypatch):
    cu, c = skill.cursor, skill.common
    row = {"sessionId": SID, "status": cu.BUSY, "runningTurnId": "t-run"}
    monkeypatch.setattr(cu, "session_row", lambda sid: (row, ""))
    monkeypatch.setattr(cu, "_call", lambda *a, **kw: pytest.fail("refused before sending"))
    assert cu.read(SID, 1)["running_turn_id"] == "t-run"
    assert "cursor_send_now_for='t-run'" in cu.admission(row)[1]
    assert cu.admission(row, now_for="t-run") == ("", "")
    for status, queue in ((cu.IDLE, []), (cu.BUSY, ["t-q", "t-q2"])):
        row.update(status=status, queuedTurnIds=queue)
        shown = cu.read(SID, 1)
        assert "running_turn_id" not in shown and shown.get("queued_turns", 0) == len(queue)
        refused, detail = cu.admission(row)
        assert refused == c.SESSION_BUSY and "cursor_send_now_for" not in detail
        assert cu.send({"sessionId": SID}, ASK)[:2] == (refused, detail)
    folder = cu._session_dir(SID)
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"sessionId": SID, "isArchived": True}), encoding="utf-8")
    for turn in ("t-run", "t-q"):
        status, _, took = cu._placed(SID, turn, "")
        assert (status, took) == (c.SENT_UNCONFIRMED, False)
    closed = cu.read(SID, 1)
    assert closed["state"] == "closed" and "running_turn_id" not in closed and "queued_turns" not in closed
    assert cu.admission(row)[0] == c.SESSION_CLOSED


def test_cursor_send_now_refusal_does_not_say_an_idle_chat_runs_its_residual_id(skill, monkeypatch):
    """An idle row's residual running id is no work the chat does (``read``'s rule): a Send Now refusal says the
    chat is idle, while a busy row still names the turn that actually runs."""
    cu, c = skill.cursor, skill.common
    row = {"sessionId": SID, "status": cu.IDLE, "runningTurnId": "t-run"}
    monkeypatch.setattr(cu, "session_row", lambda sid: (row, ""))
    monkeypatch.setattr(cu, "_call", lambda *a, **kw: pytest.fail("stale turn must not be interrupted"))
    refused, detail = cu.admission(row, now_for="t-run")
    assert refused == c.FAILED and "it runs t-run" not in detail
    assert "idle" in detail and "t-run" in detail
    assert cu.send({"sessionId": SID}, ASK, now_for="t-run")[:2] == (refused, detail)
    row.update(status=cu.BUSY, runningTurnId="t-other")
    refused, busy = cu.admission(row, now_for="t-run")
    assert refused == c.FAILED and "it runs t-other" in busy


def test_cursor_progress_does_not_retire_a_displaced_letter_on_an_archived_row(skill, monkeypatch):
    """A daemon row of a chat its own metadata archives is stale: its IDLE is archival, not evidence the chat is
    free, so a displaced letter stays taken and watched; a live idle row still retires it."""
    cu = skill.cursor
    mine = {"turn_id": "t-own", "run": None}
    look = {"letter": (mine, "", None, ""), "displaced": "t-later", "held": {}, "turn": None, "error": ""}
    monkeypatch.setattr(cu, "session_row", lambda sid: ({"sessionId": SID, "status": cu.IDLE}, ""))
    monkeypatch.setattr(cu, "_look", lambda sid, mark, **kw: look)
    mark = {"turn_id": "t-pre", "sent_turn_id": "t-own", "sent_message_id": "m-own", "text": ASK, "took": True}
    assert cu.progress(SID, mark, "dag-1")[:2] == ("ambiguous", None)
    folder = cu._session_dir(SID)
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"sessionId": SID, "isArchived": True}), encoding="utf-8")
    state, reply, out = cu.progress(SID, mark, "dag-1")
    assert (state, reply, out["took"]) == ("taken", None, True)
    assert "archived" in out["why"]
    look["held"] = {"t-own": {"m-own"}}
    assert cu.progress(SID, mark, "dag-1")[:2] == ("queued_held", None)


def test_cursor_observing_displacement_does_not_release_a_letter(skill, monkeypatch):
    cu, c, store = skill.cursor, skill.common, skill.store
    service = _service(skill)
    mine = {"turn_id": "t-own", "run": None}
    look = {"letter": (mine, "", None, ""), "displaced": "t-later", "held": {}, "turn": None, "error": ""}
    monkeypatch.setattr(cu, "session_row", lambda sid: ({"sessionId": SID, "status": cu.IDLE}, ""))
    monkeypatch.setattr(cu, "_look", lambda sid, mark, **kw: look)
    monkeypatch.setattr(cu, "read", lambda sid, last_n: {"turns": []})
    mark = {"turn_id": "t-pre", "sent_turn_id": "t-own", "sent_message_id": "m-own", "letter_sha256": "digest"}
    state, reply, out = cu.progress(SID, mark, "dag-1")
    assert (state, reply) == ("ambiguous", None) and out["took"] is True
    assert "watch" in out["why"] and "hold" in out["why"]
    letter = _letter(service, skill, "cursor", SID, pre_send_watermark=dict(mark))
    _waiting(service, skill, letter)
    seen = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    assert (seen["observed"], seen["observed_why"]) == ("ambiguous", out["why"])
    assert service.outbox.get(letter)["state"] == store.WAITING  # the look wrote nothing
    held = service.outbox.begin(check_queue=True, program="cursor", session_id=SID, expires_at=_later())
    assert held["corr_id"] == letter  # admission has not opened: the chat still holds letters
    done = service._check(service.outbox.get(letter), carrier="watcher")
    assert (done["state"], done["status"]) == (store.FAILED, c.REPLY_AMBIGUOUS) and out["why"] in done["last_error"]
    fresh = service.outbox.begin(check_queue=True, program="cursor", session_id=SID, expires_at=_later())
    assert fresh["corr_id"] != letter  # only the watcher's settle opened the chat to new letters


def test_a_letter_without_a_reference_goes_only_while_the_project_or_main_that_sent_it_is_still_that_room(skill,
                                                                                                         seam):
    """The host's reference ties a letter to its room. A send that got none (no captured route, a store that failed
    for a moment) recorded a real Project or Main all the same, so the host's current placement of its work is
    compared with that record before the letter is handed over: one lookup, and none for work without a room."""
    places, asked, source = {}, [], {"state": ""}

    def room(task_id):
        asked.append(task_id)
        place = places[task_id]
        if isinstance(place, Exception):
            raise place
        return place

    service = _service(skill, origin=lambda record: source["state"], room=room)
    store, project = skill.store, {"project_id": "p1", "incarnation": "i1"}
    record = {"corr_id": "dag-0123456789ab", "origin_task_id": "abcd1234", "return_to": project, "call_ref": ""}
    main = {**record, "return_to": {"chat_id": 1}}
    places["abcd1234"] = {"project_id": "p1", "incarnation": "i1", "chat_id": 77}
    assert service._source_state(record) == "" and service._source_state(main) == "gone"
    places["abcd1234"] = {"chat_id": 1}
    assert service._source_state(main) == "" and service._source_state(record) == "gone"
    for moved in ({"project_id": "p1", "incarnation": "i2"}, {"project_id": "p2", "incarnation": "i1"}, {}, None):
        places["abcd1234"] = moved  # closed and opened again, another Project, hidden, unknown
        assert service._source_state(record) == "gone" and service._source_state(main) == "gone"
    places["abcd1234"] = OSError("the placement cannot be read")
    assert service._source_state(record) == "held"  # neither handed over nor dropped
    del places["abcd1234"]
    assert service._source_state(record) == "held" and asked == ["abcd1234"] * 14

    asked.clear()  # what never asks for a placement
    referenced = {**record, "call_ref": "ref-example-1"}  # the host reads that letter's room with its reference
    places["abcd1234"] = {}  # the host knows this work truly has no Project or Main room
    roomless = [{**record, "return_to": where} for where in ({"local": "task:abcd1234"}, {"local": 5550001}, {}, None)]
    for other in (referenced, *roomless):
        assert service._source_state(other) == ""
    for state in ("held", "gone"):  # the host's reading of the work itself comes first
        source["state"] = state
        assert service._source_state(record) == state and service._source_state(referenced) == state
    assert _service(skill, origin=lambda record: "")._source_state(record) == ""  # no placement reader
    assert _service(skill, room=room)._source_state(record) == "" and asked == ["abcd1234"] * 2

    source["state"], places["abcd1234"] = "", dict(project)
    letter = _hook_letter(service, skill, return_to=project, room="Example project")
    _queue(service, SID, letter)
    assert service._chat_holds_letter(SID) is True and _ask(service, "cursor", letter, SID) == {"ok": True}
    places["abcd1234"] = {"project_id": "p1", "incarnation": "i2"}  # that Project closed before the chat's next turn
    assert _ask(service, "cursor", letter, SID) == {
        "ok": False, "detail": "the work that wrote this letter no longer takes its answer; withdrawn"}
    ended = service.outbox.get(letter)
    assert (ended["state"], ended["last_error"]) == (
        store.EXPIRED, "withdrawn: the work that wrote it stopped or ended before the chat took it")
    assert service.outbox.cursor_slot(SID) is None and service._chat_holds_letter(SID) is False


# -- a hook letter's claim ----------------------------------------------------------------------------------

def test_a_withdrawal_removes_only_an_unclaimed_slot_and_never_a_claim(skill, seam):
    outbox = _service(skill).outbox
    slot = {"epoch": EPOCH, "text": "the signed letter", "expires_at": time.time() + 3600}
    outbox.enqueue_cursor(SID, {"corr_id": "dag-aaaaaaaaaaaa", **slot})
    assert outbox.withdraw_cursor(SID, "dag-bbbbbbbbbbbb") is True  # not held by any hook; another's slot stays
    assert outbox.cursor_slot(SID)["corr_id"] == "dag-aaaaaaaaaaaa"
    assert outbox.withdraw_cursor(SID, "dag-aaaaaaaaaaaa") is True and outbox.cursor_slot(SID) is None

    outbox.enqueue_cursor(SID, {"corr_id": "dag-cccccccccccc", **slot})
    os.replace(outbox._slot(SID), outbox._slot(SID, ".taken"))  # the hook's rename; its facts are not written yet
    assert outbox.withdraw_cursor(SID, "dag-cccccccccccc") is False
    assert outbox.cursor_slot(SID, claimed=True)["corr_id"] == "dag-cccccccccccc"
    assert outbox.enqueue_cursor(SID, {"corr_id": "dag-dddddddddddd", **slot}) is None  # the claim holds the chat


def test_a_hook_letters_answer_is_only_the_follow_up_its_claim_started(skill, seam, monkeypatch):
    service = _service(skill)
    letter = _hook_letter(service, skill)
    _waiting(service, skill, letter)
    _queue(service, SID, letter)
    record = service.outbox.get(letter)
    assert service._hook_progress(record) == ("queued", None)
    _claim(service, SID)  # renamed; the claim's facts are not written yet
    _observe(service, SID, 99, "aborted")  # an older observation beside it says nothing about this claim
    assert service._hook_progress(record) == ("running", None)
    _claim(service, SID, loop=3)
    service.outbox._slot(SID, ".obs").unlink()
    assert service._hook_progress(record) == ("running", None)  # no stop after the claim yet

    store_says = {"state": "replied"}
    monkeypatch.setattr(skill.cursor, "letter_answer",
                        lambda session_id, mark: (store_says["state"], ANSWER if store_says["state"] == "replied"
                                                  else None))
    _observe(service, SID, 4)
    assert service._hook_progress(record) == ("replied", ANSWER)
    store_says["state"] = "running"  # the stop came before the chat's store recorded the turn's end
    assert service._hook_progress(record) == ("running", None)
    store_says["state"] = "interrupted"
    assert service._hook_progress(record) == ("ambiguous", None)
    store_says["state"] = "replied"
    _observe(service, SID, 5)  # another generation's stop
    assert service._hook_progress(record) == ("ambiguous", None)
    _observe(service, SID, 4, "aborted")
    assert service._hook_progress(record) == ("ambiguous", None)


def test_a_letter_whose_slot_a_hook_renames_between_two_looks_is_running_not_lost(skill, seam, monkeypatch):
    service = _service(skill)
    letter = _hook_letter(service, skill)
    _waiting(service, skill, letter)
    _queue(service, SID, letter)
    real, looks = service.outbox.cursor_slot, []

    def slot(session_id, *, claimed=False):
        if not looks:
            _claim(service, session_id)  # the hook's rename lands between the look at the claim and at the slot
        looks.append(claimed)
        return real(session_id, claimed=claimed)

    monkeypatch.setattr(service.outbox, "cursor_slot", slot)
    assert service._hook_progress(service.outbox.get(letter)) == ("running", None)
    after = service._check(service.outbox.get(letter), carrier="watcher")
    assert (after["state"], after["status"]) == (skill.store.WAITING, skill.common.DELIVERED_WAITING)


def test_a_slot_a_hook_puts_back_between_two_looks_is_still_queued(skill, seam, monkeypatch):
    service = _service(skill)
    letter = _hook_letter(service, skill)
    _waiting(service, skill, letter)
    path = _queue(service, SID, letter)
    held = path.read_text("utf-8")
    path.unlink()  # a hook holds the slot for a moment (it took it for another letter)
    real, looks = service.outbox.cursor_slot, []

    def slot(session_id, *, claimed=False):
        found = real(session_id, claimed=claimed)
        if not looks:
            path.write_text(held, encoding="utf-8")  # ... and puts it back between the two looks
        looks.append(claimed)
        return found

    monkeypatch.setattr(service.outbox, "cursor_slot", slot)
    assert service._hook_progress(service.outbox.get(letter)) == ("queued", None) and looks == [False, False]


def test_a_letter_neither_place_names_on_a_second_look_is_lost_and_ends_undelivered(skill, seam):
    service = _service(skill)
    c, store = skill.common, skill.store
    letter = _hook_letter(service, skill)
    _waiting(service, skill, letter)
    assert service.outbox.cursor_letter(SID, letter) == ("lost", None, {})
    after = service._check(service.outbox.get(letter), carrier="watcher")
    assert (after["state"], after["status"], after["last_error"]) == (
        store.EXPIRED, c.FAILED,
        "the letter left the queue undelivered (expired or withdrawn before the chat's next turn)")


def test_a_send_just_after_a_letters_window_leaves_its_claim_for_the_last_look(skill, seam, masker, monkeypatch):
    """A second send to the chat once the first letter's window passed: the chat stays held, and the claim and its
    observation stay, until the watcher's last look ended that letter with the answer the chat gave."""
    service = _service(skill)
    letter = _answered_hook_letter(service, skill, monkeypatch, expires_at=PAST)
    taken = service.outbox._slot(SID, ".taken")
    taken.write_text(json.dumps({**json.loads(taken.read_text("utf-8")), "expires_at": time.time() - 1}),
                     encoding="utf-8")
    assert service._chat_holds_letter(SID) is True  # the next send waits for that look
    assert service.outbox.cursor_claim(SID, letter)[0] is not None and service.outbox._slot(SID, ".obs").exists()
    after = service._check(service.outbox.get(letter), carrier="watcher")
    assert (after["state"], after["reply_text"]) == (skill.store.REPLIED, ANSWER)
    assert service._chat_holds_letter(SID) is False and service.outbox.cursor_claim(SID, letter) == (None, {})


@pytest.mark.parametrize("ending", ["replied", "ambiguous", "expired", "replied_at_expiry"])
def test_a_hooks_claim_is_forgotten_only_once_the_record_durably_holds_how_the_letter_ended(skill, seam, masker,
                                                                                            monkeypatch, ending):
    service = _service(skill)
    store = skill.store
    last_look = ending in ("expired", "replied_at_expiry")
    letter = _answered_hook_letter(service, skill, monkeypatch, loop=9 if ending == "ambiguous" else 4,
                                   **({"expires_at": PAST} if last_look else {}))
    if ending == "expired":  # the stop reached the hook before the chat's store finished recording the turn
        monkeypatch.setattr(skill.cursor, "letter_answer", lambda session_id, mark: ("running", None))
    real = service.outbox.transition
    monkeypatch.setattr(service.outbox, "transition", _raises(sqlite3.OperationalError("database is locked")))
    with pytest.raises(sqlite3.OperationalError):
        service._check(service.outbox.get(letter), carrier="watcher")
    assert service.outbox.get(letter)["state"] == store.WAITING  # the write failed: the proven turn is still found
    assert service.outbox.cursor_claim(SID, letter)[0] is not None

    monkeypatch.setattr(service.outbox, "transition", real)
    after = service._check(service.outbox.get(letter), carrier="watcher")
    assert after["state"] == {"expired": store.EXPIRED, "ambiguous": store.FAILED}.get(ending, store.REPLIED)
    assert service.outbox.cursor_claim(SID, letter) == (None, {})
    assert not service.outbox._slot(SID, ".obs").exists()
    if ending in ("replied", "replied_at_expiry"):
        assert (after["reply_text"], after["delivered_by"]) == (ANSWER, "kept_for_read")
    elif ending == "expired":
        assert after["at_expiry"] == "started" and not after.get("reply_text")


def test_an_answer_another_carrier_holds_leaves_the_claim_for_that_carrier(skill, seam, masker, monkeypatch):
    service = _service(skill)
    store = skill.store
    letter = _answered_hook_letter(service, skill, monkeypatch)
    service.outbox.transition(letter, carrier="inline", lease=time.time() + 60)  # its sender still waits inline
    seen = service._check({**service.outbox.get(letter), "carrier": "watcher"}, carrier="watcher")
    assert seen["state"] == store.WAITING and "reply_text" not in seen
    assert service.outbox.cursor_claim(SID, letter)[0] is not None
    done = service._check(service.outbox.get(letter), carrier="inline")
    assert (done["state"], done["delivered_by"], done["reply_text"]) == (store.REPLIED, "inline", ANSWER)
    assert service.outbox.cursor_claim(SID, letter) == (None, {})


# -- answers: in the call, later, long, unmaskable ----------------------------------------------------------

def test_an_answer_that_arrives_while_the_send_waits_returns_in_that_calls_result(skill, seam, masker, monkeypatch):
    service = _service(skill)  # no host door here: nothing could confirm the result, so the answer ends with its send
    c, store = skill.common, skill.store
    sent = _codex_chat(skill, monkeypatch,
                       progress=lambda mark, corr_id, *_: ("replied", f"{ANSWER} hunter2-example", mark))
    out = service.send(_ctx(call_ref="ref-example-1"), "codex", SID, ASK, 5, delivery="next_turn")
    corr_id = out["correlation_id"]
    assert out == {"status": c.DELIVERED_REPLIED, "detail": "accepted by the chat", "correlation_id": corr_id,
                   "late_answer": {"report_id": corr_id, "text": f"{ANSWER} [masked]",  # the answer's words, once
                                   "label": f"Codex chat {c.short_id(SID)}, answering Ouroboros letter {corr_id}"}}
    assert len(sent) == 1 and ASK in sent[0]
    record = service.outbox.get(corr_id)
    assert (record["state"], record["delivered_by"], record["call_ref"]) == (store.REPLIED, "inline",
                                                                             "ref-example-1")
    assert "hunter2-example" not in json.dumps(record) and not service.outbox.flag.exists()
    plain = service.send(_ctx(), "codex", SID, ASK, 5, delivery="next_turn")  # no reference: the answer itself, and no receipt
    assert plain["reply_text"] == f"{ANSWER} [masked]" and "late_answer" not in plain


def test_an_answer_inside_the_wait_stays_owed_until_the_host_confirms_the_result_that_holds_it(skill, seam, masker,
                                                                                              monkeypatch):
    """The send's commit is not the delivery: the worker can die before the host saves that result. So the report
    is owed like a later one, with its sender until the lease ends, then with the watcher, which asks the host with
    the same report and hands nothing over a second time."""
    answers, posted, notes = [], [], []

    def late_result(report):
        posted.append(report)
        return answers.pop(0)

    service = _service(skill, late_result=late_result,
                       notify=lambda project_id, key, text, incarnation: notes.append((project_id, key, text))
                       or (200, {"ok": True}))
    c, store = skill.common, skill.store
    _codex_chat(skill, monkeypatch, progress=lambda mark, corr_id, *_: ("replied", ANSWER, mark))
    monkeypatch.setattr(skill.codex, "read", lambda session_id, last_n: {"turns": []})

    def answered(ref):
        out = service.send(_ctx(call_ref=ref), "codex", SID, ASK, 5, delivery="next_turn")
        record = service.outbox.get(out["correlation_id"])
        report = {"report_id": record["corr_id"], "text": ANSWER,
                  "label": f"Codex chat {c.short_id(SID)}, answering Ouroboros letter {record['corr_id']}"}
        assert out["late_answer"] == report == record["late_report"] and "reply_text" not in out
        assert (record["state"], record["carrier"], record["reply_text"]) == (store.POSTING, "inline", ANSWER)
        assert time.time() < record["lease"] <= time.time() + skill.service._ACK_GRACE_SEC
        assert "delivered_by" not in record and posted == [] and service.outbox.flag.exists()  # owed, not delivered
        assert service.watch_once() == 1 and posted == []  # its sender's lease: the watcher asks nothing yet
        service.outbox.transition(record["corr_id"], lease=time.time() - 1)  # the result's grace is over
        return record["corr_id"], {"call_ref": ref, **report}

    letter, report = answered("ref-example-1")
    answers[:] = [(429, {"code": "retry", "retry_after_s": 30}), (200, {"ok": True, "delivery": "tool_result"})]
    assert service.watch_once() == 1  # the result is not saved yet: the same report, later
    waits = service.outbox.get(letter)
    assert (waits["state"], waits["carrier"], waits["last_error"]) == (store.POSTING, "watcher",
                                                                       "return waits: 429 retry")
    service._next_check.clear()
    assert service.watch_once() == 0
    done = service.outbox.get(letter)
    assert (done["state"], done["delivered_by"], done["late_delivery"], done["last_error"]) == (
        store.REPLIED, "inline", "tool_result", "")
    assert done["reply_delivered_at"] == done["replied_at"] and "pointer" not in done
    assert posted == [report] * 2 and notes == [] and not service.outbox.flag.exists()

    posted.clear()
    lost, report = answered("ref-example-2")  # this result was never saved: the work ended without it
    answers[:] = [(409, {"code": "not_available"})]
    assert service.watch_once() == 0
    kept = service.outbox.get(lost)
    assert (kept["state"], kept["delivered_by"], kept["late_delivery"], kept["pointer"]) == (
        store.REPLIED, "kept_for_read", "not returned: 409 not_available", "noted")
    assert posted == [report] and [(note[0], note[1]) for note in notes] == [(None, f"peer-reply:{lost}")]
    assert service.read(correlation_id=lost, ctx=_ctx())["correlation"]["reply_text"] == ANSWER
    assert service.watch_once() == 0 and posted == [report] and len(notes) == 1  # asked once, told once


def test_the_hosts_receipt_is_the_answers_one_report_and_null_only_when_no_answer_came(skill, seam, masker,
                                                                                       monkeypatch):
    service = _service(skill)
    c, limit = skill.common, skill.service.LATE_TEXT_MAX
    long = "".join(str(n % 10) for n in range(limit + 500))
    _codex_chat(skill, monkeypatch, progress=lambda mark, corr_id, *_: ("replied", long, mark))
    out = service.send(_ctx(call_ref="ref-example-1"), "codex", SID, ASK, 5, delivery="next_turn")
    corr_id, late = out["correlation_id"], out["late_answer"]
    head, mark, _ = late["text"].partition("\n[cut: ")
    # A long answer is never a null receipt (null says no answer came): it is the same bounded report a later answer
    # is returned as, and the result carries those words once, so the host can save it whole and confirm it.
    assert set(late) == {"report_id", "label", "text"} and late == service._report(service.outbox.get(corr_id), long)
    assert len(late["text"]) == limit and mark and long.startswith(head) and "reply_text" not in out
    assert out["reply_part"] == {"from": 0, "to": len(head), "of": len(long),
                                 "next": f"{READ}(correlation_id='{corr_id}', reply_offset={len(head)})"}
    assert len(skill.plugin._answer(out)) < limit + 1000
    rest = service.read(correlation_id=corr_id, ctx=_ctx(), reply_offset=len(head))["correlation"]
    assert head + rest["reply_text"] == long  # the whole answer stays kept and is read on from the cut
    assert "late_answer" not in service.send(_ctx(), "codex", SID, ASK, 5, delivery="next_turn")

    waits = service.send(_ctx(call_ref="ref-example-2"), "codex", SID, ASK, 0, delivery="next_turn")  # returned without an answer
    corr_id = waits["correlation_id"]
    assert waits["status"] == c.DELIVERED_WAITING and waits["late_answer"] is None
    assert waits["note"] == ("A later answer comes back to this work through the host, if it still reads (else to a "
                             f"local reply turn in this room); {READ}(correlation_id='{corr_id}') shows it.")
    kept = service.send(_ctx(), "codex", SID, ASK, 0, delivery="next_turn")
    assert "late_answer" not in kept and kept["note"] == (
        f"A later answer is kept for this room; {READ}(correlation_id='{kept['correlation_id']}') shows it.")
    assert service.outbox.get(corr_id)["carrier"] == "watcher"


def test_a_later_answer_goes_back_as_one_pinned_report_and_only_that_report_is_retried(skill, seam, masker,
                                                                                       monkeypatch):
    answers = [(429, {"code": "busy", "retry_after_s": 2}), OSError("connection refused"), (503, {}),
               (200, {"ok": True, "delivery": "wake"})]
    posted = []

    def late_result(report):
        posted.append(report)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    service = _service(skill, late_result=late_result)
    c, store = skill.common, skill.store
    letter = _letter(service, skill, "codex", SID, call_ref="ref-example-1")
    _waiting(service, skill, letter)
    monkeypatch.setattr(skill.codex, "progress", lambda mark, corr_id, *_: ("replied", ANSWER, mark))
    waits = []
    for _ in range(3):
        owed = service._check(service.outbox.get(letter), carrier="watcher")
        waits.append((owed["state"], owed["last_error"]))
    assert waits == [(store.POSTING, "return waits: 429 busy"), (store.POSTING, "return waits: no host retry"),
                     (store.POSTING, "return waits: 503")]
    assert service.outbox.flag.exists()  # still owed: the watcher stays awake
    done = service._check(service.outbox.get(letter), carrier="watcher")
    assert (done["state"], done["delivered_by"], done["late_delivery"], done["last_error"]) == (
        store.REPLIED, "late_result", "wake", "")  # delivered: the record no longer says it waits
    report = {"call_ref": "ref-example-1", "report_id": letter, "text": ANSWER,
              "label": f"Codex chat {c.short_id(SID)}, answering Ouroboros letter {letter}"}
    assert posted == [report] * 4 and not service.outbox.flag.exists()


def test_an_answer_the_host_refuses_is_kept_for_the_room_that_asked_with_one_pointer(skill, seam, masker,
                                                                                     monkeypatch):
    notes = []
    service = _service(skill, late_result=lambda report: (409, {"code": "source_stopped"}),
                       notify=lambda project_id, key, text, incarnation: notes.append((project_id, key, text))
                       or (200, {"ok": True}))
    c, store = skill.common, skill.store
    letter = _letter(service, skill, "codex", SID, call_ref="ref-example-1")
    _waiting(service, skill, letter)
    monkeypatch.setattr(skill.codex, "progress", lambda mark, corr_id, *_: ("replied", ANSWER, mark))
    monkeypatch.setattr(skill.codex, "read", lambda session_id, last_n: {"turns": []})
    done = service._check(service.outbox.get(letter), carrier="watcher")
    assert (done["state"], done["delivered_by"], done["late_delivery"], done["pointer"]) == (
        store.REPLIED, "kept_for_read", "not returned: 409 source_stopped", "noted")
    assert notes == [(None, f"peer-reply:{letter}",
                      f"Codex chat {c.short_id(SID)} answered Ouroboros letter {letter}. The answer is kept: ask "
                      "Ouroboros in this room to show it.")]
    assert service.read(correlation_id=letter, ctx=_ctx(), last_n=1)["correlation"]["reply_text"] == ANSWER


def test_during_panic_nothing_is_handed_to_the_host_and_the_report_stays_owed(skill, seam):
    controls, posted = _Controls(), []
    service = _service(skill, controls, late_result=lambda report: posted.append(report) or (200, {"ok": True}))
    store = skill.store
    letter = _letter(service, skill, "codex", SID, call_ref="ref-example-1")
    _waiting(service, skill, letter)
    report = service._report(service.outbox.get(letter), ANSWER)
    service.outbox.transition(letter, state=store.POSTING, reply_text=ANSWER, late_report=report,
                              proof="turn")  # as this version records a proved answer
    controls.panic = True
    assert service._check(service.outbox.get(letter), carrier="watcher")["state"] == store.POSTING and posted == []
    controls.panic = False
    assert service._check(service.outbox.get(letter), carrier="watcher")["state"] == store.REPLIED
    assert posted == [{"call_ref": "ref-example-1", **report}]


def test_a_look_whose_run_ended_hands_nothing_over_and_only_the_look_that_moved_a_record_returns_or_notes_it(
        skill, seam, masker, monkeypatch):
    """Reading the chat, masking its answer and the host's own answer can each outlast the watcher run that asked
    (Off, a reload, Off and On again). What such a look found is left to the run that serves by then; and of two
    looks at one answer only the one whose write moved the record hands its report over or leaves the room its
    line."""
    controls, posted, notes, answers, during = _Controls(), [], [], [], {}

    def meanwhile(step):
        if step in during:
            during.pop(step)()

    def late_result(report):
        posted.append(report)
        meanwhile("post")
        return answers.pop(0)

    def progress(mark, corr_id, *_):
        meanwhile("read")
        return "replied", ANSWER, mark

    service = _service(skill, controls, late_result=late_result,
                       notify=lambda project_id, key, text, incarnation: notes.append(key) or (200, {"ok": True}))
    c, store, masked = skill.common, skill.store, skill.common.redact
    monkeypatch.setattr(skill.codex, "progress", progress)
    monkeypatch.setattr(c, "redact", lambda text, limit=c.MAX_TURN_CHARS: meanwhile("mask") or masked(text, limit))
    live = threading.Event()
    live.set()
    returning = _waiting(service, skill, _letter(service, skill, "codex", SID, call_ref="ref-example-1"))
    kept = _waiting(service, skill, _letter(service, skill, "codex", OTHER))
    for step in ("read", "mask"):  # the run ends while the look reads the chat, or while it masks the answer
        for record in (returning, kept):
            during[step] = live.clear
            assert service._check(record, carrier="watcher", live=live) is record
            assert service.outbox.get(record["corr_id"]) == record and not live.is_set()  # nothing written
            live.set()
    assert posted == [] and notes == [] and during == {}

    answers[:] = [(429, {"code": "retry", "retry_after_s": 30})]
    owed = service._check(returning, carrier="watcher", live=live)
    assert owed["state"] == store.POSTING and len(posted) == 1
    live.clear()  # the report is owed and its run is over: a thread of that run starts no POST
    assert service._check(owed, carrier="watcher", live=live) is owed and len(posted) == 1
    live.set()
    answers[:] = [(403, {"code": "forbidden"})]
    during["post"] = live.clear  # the run ends while the host answers: that refusal is Off's, not the recipient's
    assert service._check(owed, carrier="watcher", live=live) is owed and len(posted) == 2
    live.set()
    answers[:] = [(403, {"code": "forbidden"})]
    controls.admitted = False  # Off is saved; the watcher is not cancelled yet
    assert service._check(owed, carrier="watcher", live=live) is owed and len(posted) == 3
    controls.admitted = True
    still = service.outbox.get(owed["corr_id"])
    assert still["state"] == store.POSTING and "pointer" not in still and notes == []  # owed to the next run
    answers[:] = [(200, {"ok": True, "delivery": "wake"})]
    done = service._check(still, carrier="watcher", live=live)
    assert (done["state"], done["delivered_by"]) == (store.REPLIED, "late_result") and len(posted) == 4

    # Two looks at one answer (the run before a reload and the one after it): the second write finds the record
    # moved, so that look posts nothing and notes nothing.
    twice = _waiting(service, skill, _letter(service, skill, "codex", SID, call_ref="ref-example-2"))
    during["read"] = lambda: service.outbox.transition(
        twice["corr_id"], states={store.WAITING}, state=store.POSTING, status=c.DELIVERED_REPLIED,
        reply_text=ANSWER, late_report=service._report(twice, ANSWER), proof="turn")
    seen = service._check(twice, carrier="watcher", live=live)
    assert seen["state"] == store.POSTING and len(posted) == 4  # the other look's report to hand over
    during["read"] = lambda: service.outbox.transition(
        kept["corr_id"], states={store.WAITING}, state=store.REPLIED, status=c.DELIVERED_REPLIED, reply_text=ANSWER,
        delivered_by="kept_for_read", pointer="noted")
    seen = service._check(kept, carrier="watcher", live=live)
    assert (seen["state"], seen["pointer"]) == (store.REPLIED, "noted") and notes == []  # told by the look that won
    answers[:] = [(409, {"code": "not_available"})]
    during["post"] = lambda: service.outbox.transition(twice["corr_id"], states={store.POSTING}, state=store.REPLIED,
                                                       delivered_by="late_result")  # the other look's POST landed
    seen = service._check(service.outbox.get(twice["corr_id"]), carrier="watcher", live=live)
    assert (seen["state"], seen["delivered_by"]) == (store.REPLIED, "late_result") and "pointer" not in seen
    assert len(posted) == 5 and notes == [] and during == {}


def test_a_report_longer_than_the_hosts_limit_is_cut_to_it_and_names_the_read_that_shows_the_rest(skill, seam):
    service = _service(skill)
    limit, corr_id = skill.service.LATE_TEXT_MAX, "dag-0123456789ab"
    record = {"corr_id": corr_id, "program": "cursor", "session_id": SID}
    assert service._report(record, "a" * limit)["text"] == "a" * limit
    text = "".join(str(n % 10) for n in range(limit * 3))
    cut = service._report(record, text)
    head, mark, tail = cut["text"].partition("\n[cut: ")
    assert len(cut["text"]) == limit and mark and text.startswith(head)
    assert tail == (f"{len(text) - len(head)} more characters of {len(text)}. A reply turn can only finish, so an "
                    "ordinary task in the room that sent this letter reads the whole answer in parts with "
                    f"{READ}(correlation_id='{corr_id}')]")
    assert (cut["report_id"], cut["label"]) == (
        corr_id, f"Cursor chat {skill.common.short_id(SID)}, answering Ouroboros letter {corr_id}")


def test_a_long_answer_is_kept_whole_and_read_in_parts_that_name_the_next_call(skill, seam, masker, monkeypatch):
    service = _service(skill)
    page = skill.service.REPLY_PAGE_CHARS
    body = "".join(f"line {n:05d} of the example answer\n" for n in range(2 * page // 33 + 50))
    whole = body + "token [masked]"
    letter = _letter(service, skill, "codex", SID)
    _waiting(service, skill, letter)
    monkeypatch.setattr(skill.codex, "progress", lambda mark, corr_id, *_: ("replied", body + "token hunter2-example",
                                                                        mark))
    after = service._check(service.outbox.get(letter), carrier="watcher")
    assert after["reply_text"] == whole and masker.limits == [None] and len(whole) > 2 * page

    reads = []
    monkeypatch.setattr(skill.codex, "read", lambda session_id, last_n: reads.append(last_n) or {"turns": ["recent"]})
    first = service.read(correlation_id=letter, ctx=_ctx())
    assert first["correlation"]["reply_part"] == {
        "from": 0, "to": page, "of": len(whole),
        "next": f"{READ}(correlation_id='{letter}', reply_offset={page})"}
    assert first["correlation"]["reply_text"] == whole[:page] and first["turns"] == ["recent"] and reads == [6]
    got, offset = first["correlation"]["reply_text"], page
    while offset < len(whole):
        more = service.read(correlation_id=letter, ctx=_ctx(), reply_offset=str(offset))
        assert "turns" not in more  # a later part is read from our record alone
        part = more["correlation"]["reply_part"]
        assert part["from"] == offset and ("next" in part) is (part["to"] < len(whole))
        got, offset = got + more["correlation"]["reply_text"], part["to"]
    assert got == whole and reads == [6]
    past = service.read(correlation_id=letter, ctx=_ctx(), reply_offset=len(whole) + 5)["correlation"]
    assert (past["reply_text"], past["reply_part"]) == ("", {"from": len(whole) + 5, "to": len(whole) + 5,
                                                             "of": len(whole)})

    monkeypatch.setattr(skill.codex, "read", _raises(OSError("the transcript is locked")))
    again = service.read(correlation_id=letter, ctx=_ctx())  # the chat's own turns cannot be read: ours still can
    assert again["turns_unavailable"] == "the transcript is locked"
    assert again["correlation"]["reply_part"]["next"] == f"{READ}(correlation_id='{letter}', reply_offset={page})"
    with pytest.raises(OSError):
        service.read("codex", SID)  # without a kept answer the failure is the read's own
    for offset in ("next", 1.5, True, [3]):
        assert service.read(correlation_id=letter, ctx=_ctx(), reply_offset=offset) == {
            "status": skill.common.FAILED, "error": "reply_offset must be a whole number of characters, 0 or more"}


def test_an_answer_whose_secrets_cannot_be_masked_stays_owed_and_is_never_kept_or_shown_unmasked(skill, seam, masker,
                                                                                                 monkeypatch):
    service = _service(skill)
    store = skill.store
    letter = _letter(service, skill, "codex", SID, pre_send_watermark={"offset": 10})
    _waiting(service, skill, letter)
    looks = []

    def progress(mark, corr_id, *_):
        """A transcript reader as Codex's and Claude Code's are: the mark it returns is already past the answer it
        found, so a look that starts from that mark finds nothing more."""
        looks.append(mark["offset"])
        if mark["offset"] > 10:
            return "running", None, mark
        return "replied", "the token is hunter2-example", {**mark, "offset": 20, "took": True}

    monkeypatch.setattr(skill.codex, "progress", progress)
    monkeypatch.setattr(skill.codex, "read", lambda session_id, last_n: {"turns": []})
    masker.fails = True
    kept = service._check(service.outbox.get(letter), carrier="watcher")
    assert (kept["state"], kept["last_error"]) == (store.WAITING, skill.service._UNMASKED)
    assert kept["pre_send_watermark"] == {"offset": 10, "took": True}  # keep take evidence, not the reply's offset
    assert "reply_text" not in kept and service.outbox.flag.exists()
    again = service._check(service.outbox.get(letter), carrier="watcher")
    assert again["updated_at"] == kept["updated_at"]  # looked at again, nothing rewritten
    seen = service.read(correlation_id=letter, ctx=_ctx())
    assert seen["correlation"]["observed"] == "replied"
    assert seen["correlation"]["letter_taken"] is True
    assert seen["correlation"]["observed_reply_withheld"] == "its secrets could not be masked"
    assert "hunter2-example" not in json.dumps(seen) + json.dumps(service.outbox.get(letter))

    masker.fails = False  # the masker is back: the same look finds the answer again and keeps it masked
    done = service._check(service.outbox.get(letter), carrier="watcher")
    assert (done["state"], done["reply_text"], done["last_error"]) == (store.REPLIED, "the token is [masked]", "")
    assert done["pre_send_watermark"] == {"offset": 20, "took": True} and looks == [10, 10, 10, 10]


def test_a_masking_failure_on_a_cursor_socket_letter_drops_the_last_looks_reason(skill, seam, masker, monkeypatch):
    """A socket look that cannot mask an answer keeps the letter owed and its take, but not the reason of the look
    before it: that look said the chat's newer turns did not show the letter, and this one found an answer it could
    not mask. The record, a read without a fresh look, and the watch window's end all say only what the last look
    established."""
    c, store, cu = skill.common, skill.store, skill.cursor
    service = _service(skill)
    letter = _letter(service, skill, "cursor", SID, pre_send_watermark={
        "sent_turn_id": "t-own", "why": "the chat's newer turns do not show this letter"})
    _waiting(service, skill, letter)
    monkeypatch.setattr(cu, "progress",
                        lambda sid, mark, corr_id: ("replied", f"{ANSWER} token hunter2-example",
                                                    {**mark, "took": True, "seen": "t-own"}))
    monkeypatch.setattr(cu, "read", lambda sid, last_n: {"turns": []})
    masker.fails = True
    kept = service._check(service.outbox.get(letter), carrier="watcher")
    assert (kept["state"], kept["status"], kept["last_error"]) == (store.WAITING, c.DELIVERED_WAITING,
                                                                   skill.service._UNMASKED)
    assert kept["pre_send_watermark"] == {"sent_turn_id": "t-own", "took": True}  # the take kept, the old reason not
    plain = service.read(correlation_id=letter, ctx=_ctx(), check_reply=False)["correlation"]
    assert plain["status"] == c.DELIVERED_WAITING and "observed_why" not in plain
    service.outbox.transition(letter, states={store.WAITING}, expires_at=PAST)
    ended = service._check(service.outbox.get(letter), carrier="watcher")
    assert (ended["state"], ended["at_expiry"], ended["status"]) == (store.EXPIRED, "answer_unmasked",
                                                                     c.DELIVERED_WAITING)
    assert ended["last_error"] == skill.service._ENDED["answer_unmasked"]  # the older look's reason is not appended


def test_an_antigravity_read_that_cannot_mask_keeps_its_position_until_a_safe_answer(skill, seam, masker, monkeypatch):
    service = _service(skill)
    store = skill.store
    mark = {"offset": 14, "seen": True}
    letter = _letter(service, skill, "antigravity", "conv-1", pre_send_watermark=mark)
    _waiting(service, skill, letter)
    reads = []

    def progress(position, corr_id, session_id):
        reads.append((position, corr_id, session_id))
        return "replied", skill.common.redact("token is hunter2-example"), {**position, "offset": 30}

    monkeypatch.setattr(skill.antigravity, "progress", progress)
    monkeypatch.setattr(skill.antigravity, "read", lambda sid, n: {"turns": []})
    masker.fails = True  # the adapter itself fails before it can return a result or the advanced position
    assert service.watch_once() == 1
    record = service.outbox.get(letter)
    assert record["state"] == store.WAITING and record["pre_send_watermark"] == mark
    seen = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    assert seen["observed"] == "unmasked" and "observed_reply_withheld" in seen
    assert "observed_reply" not in seen and "reply_text" not in record
    masker.fails = False
    service._next_check.clear()
    assert service.watch_once() == 0
    done = service.outbox.get(letter)
    assert done["pre_send_watermark"]["offset"] == 30 and done["reply_text"] == "token is [masked]"
    assert reads == [(mark, letter, "conv-1")] * 3


@pytest.mark.parametrize("observed, expiry", [("queued", "unclaimed"), ("running", "started")])
def test_the_watch_window_ends_on_the_last_observation(skill, seam, monkeypatch, observed, expiry):
    service = _service(skill)
    corr = _letter(service, skill, expires_at=PAST)
    _waiting(service, skill, corr)
    checked = []
    monkeypatch.setattr(skill.codex, "progress", lambda mark, cid, *_: checked.append(cid) or (observed, None, mark))
    service._next_check[corr] = (time.monotonic() + 300, 4)
    assert service.watch_once() == 0 and checked == [corr]
    done = service.outbox.get(corr)
    assert (done["state"], done["at_expiry"]) == (skill.store.EXPIRED, expiry)
    assert service.watch_once() == 0 and checked == [corr]


# -- rooms --------------------------------------------------------------------------------------------------

def test_a_closed_project_refuses_before_discovery_connection_or_send(skill, seam, monkeypatch):
    service = _service(skill, room=lambda task_id: {"unavailable": "project_closed"})
    _no_lookups(skill, monkeypatch)
    for program in skill.common.PROGRAMS:
        refused = service.send(_ctx(project_id="p1", call_ref="ref-example-1"), program, SID, ASK, wait_sec=0,
                               delivery="next_turn" if program == "codex" else "now")
        assert refused["status"] == skill.common.FAILED and refused["late_answer"] is None
        assert "project_closed" in refused["detail"] and "correlation_id" not in refused
    assert service.outbox.pending() == [] and not seam.calls


def test_without_the_hosts_reader_a_call_names_its_own_room_strictly(skill, seam):
    origin = _service(skill)._origin
    assert origin(_ctx(project_id="p1", project_name="Example project")) == {
        "return_to": {"project_id": "p1"}, "task_id": "abcd1234", "room": "Example project"}
    assert origin(_ctx(project_id="p1"))["room"] == "project p1"
    assert origin(_ctx()) == MAIN
    assert origin(_ctx(chat_id=5550001)) == {"return_to": {"local": 5550001}, "task_id": "abcd1234",
                                             "room": "chat 5550001"}
    for chat_id in (True, "1", None, 0, -5):  # a bool, a string or nothing names no room
        assert origin(_ctx(chat_id=chat_id)) == TASK_ONLY
    nowhere = {"return_to": {"local": ""}, "task_id": "", "room": "no room"}
    assert origin(_ctx(task_id="", chat_id=None)) == nowhere and origin(SimpleNamespace()) == nowhere


def test_the_hosts_placement_of_the_calling_work_decides_its_room_and_a_hidden_or_unreadable_one_is_never_main(
        skill, seam):
    places: dict = {}

    def room(task_id):
        place = places[task_id]
        if isinstance(place, Exception):
            raise place
        return place

    origin = _service(skill, room=room)._origin
    places["abcd1234"] = {"project_id": "p1", "incarnation": "i2", "chat_id": 77}
    assert origin(_ctx(project_id="p1", project_name="Example project", chat_id=77)) == {
        "return_to": {"project_id": "p1", "incarnation": "i2"}, "task_id": "abcd1234", "room": "Example project"}
    assert origin(_ctx(project_id="p0", project_name="Another project"))["room"] == "project p1"  # a stale call
    places["abcd1234"] = {"chat_id": 1}
    assert origin(_ctx(project_id="p1", project_name="Example project", chat_id=77)) == MAIN
    for place in ({}, None, {"chat_id": True}, {"chat_id": 2}, {"project_id": ""}):
        places["abcd1234"] = place
        assert origin(_ctx()) == TASK_ONLY  # the call says Main; the host does not
        assert origin(_ctx(project_id="p1", project_name="Example project")) == TASK_ONLY
        assert origin(_ctx(chat_id=5550001))["return_to"] == {"local": 5550001}  # another conversation's bucket
    for place in (OSError("unreadable"), {"unavailable": "project_closed"}):
        places["abcd1234"] = place
        assert origin(_ctx())["unavailable"] and origin(_ctx())["return_to"] == {}
    asked = []
    service = _service(skill, room=lambda task_id: asked.append(task_id) or {"chat_id": 1})
    assert service._origin(_ctx(task_id=""))["return_to"] == {"local": ""} and asked == []


def test_a_letter_is_read_only_in_the_room_that_sent_it(skill, seam, masker, monkeypatch):
    project = {"project_id": "p1", "incarnation": "i1"}
    places = {"abcd1234": project, "ef567890": dict(project), "main0000": {"chat_id": 1},
              "moved000": {"project_id": "p1", "incarnation": "i2"}, "hidden00": {}}
    service = _service(skill, room=lambda task_id: places[task_id])
    c, store = skill.common, skill.store
    letter = _letter(service, skill, "codex", SID, return_to=project, room="Example project")
    kept = service.outbox.transition(letter, state=store.REPLIED, status=c.DELIVERED_REPLIED, reply_text=ANSWER,
                                     delivered_by="kept_for_read", proof="turn")  # as this version records one
    reads = []
    monkeypatch.setattr(skill.codex, "read", lambda session_id, last_n: reads.append(last_n) or {"turns": ["recent"]})
    same = service.read(correlation_id=letter, ctx=_ctx("ef567890", chat_id=77, project_id="p1"))  # a later work
    assert same["correlation"]["reply_text"] == ANSWER and same["turns"] == ["recent"]
    elsewhere = {"status": "ok", "program": "codex", "session_id": SID, "correlation": {
        "corr_id": letter, "state": store.REPLIED, "status": c.DELIVERED_REPLIED, "created_at": kept["created_at"],
        "answer_kept_for": "the room that sent it (Example project)"}}
    for task_id in ("main0000", "moved000", "hidden00", "unknown0"):
        assert service.read(correlation_id=letter, ctx=_ctx(task_id, project_id="p1")) == elsewhere
    assert service.read(correlation_id=letter) == elsewhere and reads == [6]  # no chat turns by way of the letter
    # An answer an earlier version took without proving its turn, kept or still owed to the host, reads as what it
    # is before any watcher pass: no words of it in the room that sent it, the state only elsewhere, nothing written.
    delivered = {"delivered_by": "late_result", "late_delivery": "wake", "pointer": "noted",
                 "reply_delivered_at": "2026-01-01T00:00:00Z"}
    for state in (store.REPLIED, store.POSTING):
        old = _letter(service, skill, "codex", SID, return_to=project, room="Example project")
        stored = service.outbox.transition(old, state=state, status=c.DELIVERED_REPLIED, reply_text=ANSWER,
                                           late_report={"report_id": old, "label": "x", "text": ANSWER}, **delivered)
        here = service.read(correlation_id=old, ctx=_ctx("ef567890", chat_id=77, project_id="p1"))
        assert (here["correlation"]["state"], here["correlation"]["status"]) == (store.FAILED, c.REPLY_AMBIGUOUS)
        assert here["correlation"]["last_error"] and here["correlation"]["last_error"] != stored.get("last_error")
        assert ANSWER not in json.dumps(here) and here["correlation"].keys().isdisjoint(delivered)
        assert service.read(correlation_id=old, ctx=_ctx("main0000"))["correlation"] == {
            "corr_id": old, "state": store.FAILED, "status": c.REPLY_AMBIGUOUS, "created_at": stored["created_at"],
            "answer_kept_for": "the room that sent it (Example project)"}
        assert service.outbox.get(old) == stored

    own = _letter(service, skill, "codex", SID, return_to={"local": "task:hidden00"}, room="task hidden00",
                  reply_text=ANSWER)  # work without a room keeps its letters to itself
    assert service._same_room(_ctx("hidden00"), service.outbox.get(own)) is True
    assert service._same_room(_ctx("main0000"), service.outbox.get(own)) is False
    lost = _letter(service, skill, "codex", SID, return_to={"local": ""}, room="no room")
    assert service._same_room(_ctx(task_id="", chat_id=None), service.outbox.get(lost)) is False


def test_a_pointer_goes_only_to_the_unchanged_project_or_main_room_that_asked_and_carries_no_answer_words(skill,
                                                                                                         seam):
    controls, notes, answer = _Controls(), [], {"now": (200, {"ok": True})}
    places = {"abcd1234": {"project_id": "p1", "incarnation": "i1"}}

    def notify(project_id, key, text, incarnation):
        notes.append((project_id, key, text))
        return answer["now"]

    service = _service(skill, controls, notify=notify, room=lambda task_id: places[task_id])
    corr_id = "dag-0123456789ab"
    record = {"corr_id": corr_id, "program": "antigravity", "session_id": "conv-1", "origin_task_id": "abcd1234",
              "return_to": {"project_id": "p1", "incarnation": "i1"}, "reply_text": ANSWER}
    text = (f"Antigravity chat {skill.common.short_id('conv-1')} answered Ouroboros letter {corr_id}. The answer is "
            "kept: ask Ouroboros in this room to show it.")
    assert service._pointer(record) == "noted" and notes == [("p1", f"peer-reply:{corr_id}", text)]
    # The owner's line: which chat, which letter, what to do next. No answer words, and no call only a model can
    # make (that one is in the model's own results).
    assert ANSWER not in text and "desktop_agent_read" not in text and "(" not in text
    answer["now"] = (409, {"error": "the room is closed"})
    assert service._pointer(record) == "not noted: 409 the room is closed"

    notes.clear()
    for moved in ({"project_id": "p1", "incarnation": "i2"}, {"chat_id": 1}, {}):  # another audience now
        places["abcd1234"] = moved
        assert service._pointer(record) == "not noted: the room that sent the letter closed or changed"
    del places["abcd1234"]  # its placement cannot be read
    assert service._pointer(record).startswith("not noted yet:")
    places["abcd1234"] = {"project_id": "p1", "incarnation": "i1"}
    for where in ({"local": "task:abcd1234"}, {"local": 5550001}, {}, None):  # rooms that take no passive line
        assert service._pointer({**record, "return_to": where}) == "none"
    controls.panic = True
    assert service._pointer(record).startswith("not noted yet:")
    assert _service(skill)._pointer(record) == "none" and notes == []  # and a service with no notice door


@pytest.mark.parametrize("program, legacy_proof", [("codex", None), ("cursor", "turn")])
def test_a_deferred_pointer_requires_a_kept_proved_answer_after_restart(skill, seam, monkeypatch, program, legacy_proof):
    store, notes = skill.store, []
    monkeypatch.setattr(getattr(skill, program), "read", lambda sid, last_n: {"turns": []})
    answer = {"now": (503, {"retry_after_s": 1})}

    def notify(project_id, key, text, incarnation):
        notes.append(key)
        return answer["now"]

    service = _service(skill, notify=notify)
    main = {"chat_id": 1}
    old = _letter(service, skill, program, return_to=main, origin_task_id="main0000")
    good = _letter(service, skill, program, return_to=main, origin_task_id="main0000")
    other = _letter(service, skill, "antigravity", "example", return_to=main, origin_task_id="main0000")
    current = skill.common.CURSOR_REPLY_PROOF if program == "cursor" else "turn"
    for corr_id, proof in ((old, legacy_proof), (good, current), (other, None)):
        record = service.outbox.transition(corr_id, state=store.REPLIED, status=skill.common.DELIVERED_REPLIED,
                                           reply_text=ANSWER, proof=proof, delivered_by="kept_for_read")
        assert service._keep(record, "not returned: 409")["pointer"].startswith("not noted yet:")
    service.outbox.owe_notice("settings-example", -1, return_to={}, text="Settings changed.")
    notes.clear()
    answer["now"] = (200, {"ok": True})
    restarted = _service(skill, notify=notify)
    due = restarted.outbox.due_notices
    restarted.outbox.due_notices = lambda: due(now=time.time() + 60)
    restarted.watch_once()
    assert set(notes) == {f"peer-reply:{good}", f"peer-reply:{other}", "settings-example"}
    assert restarted.outbox.due_notices() == []
    kept = restarted.outbox.get(old)
    assert kept["reply_text"] == ANSWER and kept["pointer"].startswith("not noted yet:")
    projection = restarted.read(correlation_id=old, ctx=_ctx())["correlation"]
    assert projection["status"] == skill.common.REPLY_AMBIGUOUS
    assert projection.keys().isdisjoint({"reply_text", "pointer", "delivered_by", "late_delivery"})
    assert restarted.outbox.get(old) == kept  # removing a false notice does not rewrite its historical record


def test_an_old_cursor_answer_never_becomes_an_inline_or_late_reply(skill, seam, monkeypatch):
    store, c, posted = skill.store, skill.common, []
    project = {"project_id": "p1", "incarnation": "i1"}
    service = _service(skill, room=lambda task: project if task == "abcd1234" else {"chat_id": 1},
                       late_result=lambda report: posted.append(report) or (200, {"ok": True}))
    monkeypatch.setattr(skill.cursor, "read", lambda sid, last_n: {"turns": []})
    letter = _letter(service, skill, "cursor", SID, return_to=project, call_ref="ref-old")
    old = service.outbox.transition(letter, state=store.POSTING, carrier="watcher", proof="turn",
                                    status=c.DELIVERED_REPLIED, reply_text=ANSWER,
                                    late_report={"report_id": letter, "text": ANSWER, "label": "old reply"})
    for ctx in (_ctx(project_id="p1"), _ctx("other-room")):
        visible = service.read(correlation_id=letter, ctx=ctx)
        assert visible["correlation"]["status"] == c.REPLY_AMBIGUOUS and ANSWER not in json.dumps(visible)
    assert service._answered(old, "")["status"] == c.REPLY_AMBIGUOUS and service.outbox.get(letter) == old
    held = service._check(old, carrier="watcher")
    assert posted == [] and held["state"] == store.FAILED and held["unproved"]["reply_text"] == ANSWER


@pytest.mark.parametrize("halt", ["panic", "old_run"])
@pytest.mark.parametrize("when", ["before_due", "during_lookup", "during_last_host_check"])
def test_a_stopped_watcher_leaves_deferred_pointers_for_the_next_pass(skill, seam, monkeypatch, halt, when):
    controls, live, posted = _Controls(), threading.Event(), []
    live.set()
    service = _service(skill, controls, notify=lambda *args: posted.append(args) or (200, {"ok": True}))
    corr = _letter(service, skill, return_to={"chat_id": 1})
    key = f"peer-reply:{corr}"
    service.outbox.owe_notice(key, -1, return_to={"chat_id": 1}, text="Unproved.", corr_id=corr)
    due, get, reads = service.outbox.due_notices, service.outbox.get, []

    def stop():
        if halt == "panic":
            controls.panic = True
        else:
            live.clear()

    if when == "before_due":
        # End the watch after the underlying pass succeeds, before the notice pass.
        sync = service.outbox.sync_flag
        monkeypatch.setattr(service.outbox, "sync_flag", lambda: (sync(), stop()))
    elif when == "during_lookup":
        monkeypatch.setattr(service.outbox, "get", lambda ident: (get(ident), stop())[0])
    else:
        host_ok = service._host_ok

        def last_host_check():
            stop()  # a cancelled watcher must recheck after the host's read returns, not before it
            return host_ok()

        def get_then_stop(ident):
            record = get(ident)
            monkeypatch.setattr(service, "_host_ok", last_host_check)
            return record

        monkeypatch.setattr(service.outbox, "get", get_then_stop)
    monkeypatch.setattr(service.outbox, "due_notices", lambda: reads.append(1) or due())
    service.watch_once(live)
    assert len(reads) == (when != "before_due") and posted == []
    assert [row["key"] for row in due()] == [key]


# -- the watcher: what it reads while idle and what it repairs ----------------------------------------------

def test_the_watchers_reads_use_the_state_index(skill, seam):
    store = skill.store
    conn = _service(skill).outbox._connect()
    try:
        for sql, args in ((store.ACTIVE_SQL, tuple(store.ACTIVE)), (store.PENDING_SQL, (store.PENDING_SEND,))):
            plan = " ".join(str(row[-1]) for row in conn.execute("EXPLAIN QUERY PLAN " + sql, args))
            assert "corr_state" in plan, plan
        for sql, args in ((store.HOLDERS_SQL, ("codex", SID, skill.codex._LOOKS)),
                          (store.FIRST_HOLDER_SQL, ("codex", SID))):
            plan = " ".join(str(row[-1]) for row in conn.execute("EXPLAIN QUERY PLAN " + sql, args))
            assert "SEARCH corr USING INDEX corr_holders" in plan and "TEMP B-TREE" not in plan, plan
    finally:
        conn.close()


def test_queue_observation_never_replaces_the_active_readers_reply_cursor(skill, seam):
    service, c = _service(skill), skill.common
    box = service.outbox
    corr = _letter(service, skill, pre_send_watermark={"offset": 10, "path": "example"})
    _waiting(service, skill, corr, transport_status=c.QUEUED_NEXT_TURN)
    seed = box.queue_holders(SID, skill.codex._LOOKS)[0]
    # The watcher makes progress after the send's snapshot but before the queue evidence is saved.
    watcher = box.transition(corr, pre_send_watermark={"offset": 40, "path": "example", "turn": {"id": "exact"}})
    box.advance_queue(corr, seed["queue_observation"], {"offset": 25})
    box.advance_queue(corr, seed["queue_observation"], {"offset": 15})  # another send's stale update loses
    kept = box.get(corr)
    assert kept == {**watcher, "queue_observation": {"offset": 25}}
    refused = box.begin(check_queue=True, program="codex", session_id=SID)
    assert refused["corr_id"] == corr and "pre_send_watermark" not in refused
    box.advance_queue(corr, {"offset": 25}, {"took": True})
    assert box.queue_holders(SID, skill.codex._LOOKS) == []
    assert box.begin(check_queue=True, program="codex", session_id=SID)["corr_id"] != corr


def test_codex_holder_query_is_bounded_and_begin_still_checks_the_next_holder(skill, seam, monkeypatch):
    service, cx = _service(skill), skill.codex
    box = service.outbox
    # Old versions could queue multiple letters. One send must not materialize all of them to check takes.
    monkeypatch.setattr(cx, "_LOOKS", 2)
    letters = [_letter(service, skill) for _ in range(3)]
    for corr in letters:
        _waiting(service, skill, corr, transport_status=skill.common.QUEUED_NEXT_TURN)
    fetched, holders = [], box.queue_holders

    def record_fetch(*args):
        rows = holders(*args)
        fetched.extend(row["corr_id"] for row in rows)
        return rows

    monkeypatch.setattr(box, "queue_holders", record_fetch)
    monkeypatch.setattr(cx, "_look_for_take", lambda *args: ({"took": True}, 1))
    cx.reconcile_queue(box, SID)
    assert fetched == letters[:2]
    assert box.begin(check_queue=True, program="codex", session_id=SID)["corr_id"] == letters[2]


def test_one_pass_of_the_watcher_reads_what_waits_once(skill, seam, monkeypatch):
    service = _service(skill)
    for n in range(3):
        _waiting(service, skill, _letter(service, skill, "codex", f"{SID[:-1]}{n}"))
    monkeypatch.setattr(skill.codex, "progress", lambda mark, corr_id, *_: ("running", None, mark))
    real, reads = service.outbox.active, []
    monkeypatch.setattr(service.outbox, "active", lambda: reads.append(1) or real())
    assert service.watch_once() == 3 and len(reads) == 1
    assert seam.calls == []  # an open epoch: nothing of another program's is touched


def test_the_idle_loop_looks_with_one_stat_and_only_while_an_epoch_is_open(skill, seam):
    looks = []
    service = _service(skill, panic_quiet=lambda: looks.append(1) or True)
    assert service._quiet() is True and looks == [1]
    service.epoch = ""  # no epoch: the full reading decides, not the stat
    assert service._quiet() is False and looks == [1]
    service.epoch = EPOCH
    for answer in (False, None, "yes", 1):
        service.panic_quiet = lambda answer=answer: answer
        assert service._quiet() is False
    service.panic_quiet = _raises(OSError("unreadable"))
    assert service._quiet() is False
    service.panic_quiet = None
    assert service._quiet() is False
    assert service.controls.asked == {"stop": 0, "panic": 0, "admitted": 0}


def test_other_programs_settings_are_repaired_only_inside_a_live_run_of_the_watcher_of_a_skill_still_on(
        skill, seam):
    controls, logged = _Controls(), []
    service = _service(skill, controls, log=lambda level, message: logged.append((level, message)))
    service.epoch = service.secret = ""
    service._start()  # outside a run of the watcher: its latch is not set
    # The epoch opens under the connection lock; nothing of another program's is repaired.
    assert seam.calls == [("lock",), ("unlock",)] and service._repaired is False and service.epoch

    live = service._live
    live.set()
    kept: dict = {}

    def cut_short(may_act):
        kept["may_act"], kept["before"] = may_act, may_act()
        controls.admitted = False  # Off is saved while the repair is in its thread; the watcher still runs
        kept["off"] = may_act()
        controls.admitted = True
        live.clear()  # Off or unload cancels the watcher
        kept["after"] = may_act()

    seam.on_repair = cut_short
    service._repair()
    assert (kept["before"], kept["off"], kept["after"], service._repaired) == (True, False, False, False)
    service._live = threading.Event()  # a later run has its own latch and never revives the earlier one
    service._live.set()
    assert kept["may_act"]() is False

    seam.on_repair = lambda _may_act: {"copies": {"status": "failed", "changed": False, "error": "disk full"}}
    service._repair()  # a repair that reports a failed step is not done: the next epoch tries it again
    assert service._repaired is False and logged == [
        ("warning", "desktop agents: connection repair did not finish: copies: disk full")]
    logged.clear()
    seam.calls.clear()
    seam.on_repair = _raises(OSError("the hooks file is read-only"))
    service._repair()
    assert service._repaired is False and logged == [
        ("warning", "desktop agents: connection repair did not finish: OSError: the hooks file is read-only")]
    seam.on_repair = None
    for control, held, calm in (("admitted", False, True), ("panic", True, False)):
        setattr(controls, control, held)
        service._repair()  # turned off, or Panic: nothing of another program's is written
        assert seam.calls == [("repair",)] and service._repaired is False
        setattr(controls, control, calm)
    service._repair()
    service._repair()  # once per process
    assert seam.calls == [("repair",), ("repair",)] and service._repaired is True


RETIRED = "withdrawn: the skill was turned off or Ouroboros stopped"
RESTARTED = "withdrawn: Ouroboros or the skill restarted before the chat took it"


def test_a_watcher_that_ends_clears_its_latch_and_listener_in_the_loop_and_retires_in_a_thread(skill, seam,
                                                                                              monkeypatch):
    service = _service(skill)
    before, order, run = service._live, [], {"fails": RuntimeError("the first step failed")}

    def off_loop() -> bool:
        return threading.get_ident() != run["loop"]

    class Listener:
        def close(self):
            order.append(("listener closed", service._live.is_set(), off_loop()))

    async def serve():
        run["loop"], service.port = threading.get_ident(), 5550
        return Listener()

    def start(live):
        order.append(("start", live is service._live, live.is_set(), off_loop()))
        if run["fails"]:
            raise run["fails"]  # ends this run at once

    def retire(live, reason):
        order.append(("retire", live is service._live, live.is_set(), service.port, reason, off_loop()))
        raise OSError("the state folder is gone")  # the end's own failure is never how the run ended

    monkeypatch.setattr(service, "_serve_authority", serve)
    monkeypatch.setattr(service, "_start", start)
    monkeypatch.setattr(service, "_retire", retire)
    # In the loop only the latch, the listener and the port; the durable end runs in a thread, after them.
    ended = [("start", True, True, True), ("listener closed", False, False),
             ("retire", True, False, 0, RETIRED, True)]
    with pytest.raises(RuntimeError, match="the first step failed"):  # the host starts a failed watcher again
        asyncio.run(service.watch_forever())
    first = service._live
    assert order == ended and first is not before and service.port == 0

    async def cancelled_while_idle():
        idle = asyncio.Event()
        monkeypatch.setattr(service, "_quiet", lambda: idle.set() or True)  # nothing is owed: the idle look
        watcher = asyncio.ensure_future(service.watch_forever())
        await idle.wait()
        watcher.cancel()  # Off, unload or shutdown
        with pytest.raises(asyncio.CancelledError):  # the cancellation passes, whatever the end did
            await watcher

    order.clear()
    run["fails"] = None
    asyncio.run(cancelled_while_idle())
    assert order == ended and service.port == 0
    assert service._live is not first and not first.is_set() and not service._live.is_set()  # a latch per run


def _epoch_letter(service, skill, session_id=SID) -> str:
    """A hook letter waiting in its slot under the service's current epoch."""
    letter = _waiting(service, skill, _letter(service, skill, "cursor", session_id, via_hook=True,
                                              authority_epoch=service.epoch))["corr_id"]
    assert service.outbox.enqueue_cursor(session_id, {"corr_id": letter, "epoch": service.epoch,
                                                      "text": "the signed letter", "expires_at": time.time() + 3600})
    return letter


def _published(skill) -> dict:
    """The epoch and port ``authority.json`` names for the hooks right now."""
    live = json.loads((skill.state / skill.authority.AUTHORITY_FILE).read_text(encoding="utf-8"))
    return {name: live[name] for name in ("epoch", "port") if name in live}


def test_a_cancelled_run_takes_back_only_its_own_epoch_and_nothing_of_the_watcher_that_replaced_it(skill, seam):
    store = skill.store
    old, new = _service(skill), _service(skill)  # two registrations of the skill over one state folder
    ran, runs = threading.Event(), threading.Event()
    ran.set()
    old.port = 5551
    old._open_epoch(ran)
    left, secret = _epoch_letter(old, skill), old.secret
    assert _published(skill) == {"epoch": old.epoch, "port": 5551}

    ran.clear()  # Off: the old run is cancelled, its end still waits for a thread
    runs.set()
    new.port = 5552
    new._open_epoch(runs)  # On again: the replacement serves before the old run's end ran
    assert _published(skill) == {"epoch": new.epoch, "port": 5552} and new.epoch != old.epoch
    assert (old.outbox.get(left)["state"], old.outbox.get(left)["last_error"]) == (store.EXPIRED, RESTARTED)
    mine = _epoch_letter(new, skill)

    def untouched() -> bool:
        slot = new.outbox.cursor_slot(SID) or {}
        return (_published(skill), new.outbox.get(mine)["state"], slot.get("corr_id"), slot.get("epoch")) == (
            {"epoch": new.epoch, "port": 5552}, store.WAITING, mine, new.epoch)

    # What the old run's threads may still do, each asking that run's latch under the connection lock.
    old._start(ran)  # its startup, behind a slow repair
    old._open_epoch(ran)
    old._close_epoch("withdrawn: Panic", ran)
    assert old._authority_tick(ran) is False and old.watch_once(ran) == 1  # a pass counts and takes up nothing
    assert untouched() and old._repaired is False and ("repair",) not in seam.calls
    assert old._grant({"op": "ping"}, secret) == {"ok": False, "epoch": ""}  # its epoch ended with its run
    assert _ask(old, "cursor", mine, SID, epoch=old.epoch, secret=secret) == {
        "ok": False, "detail": "Ouroboros may not act now (Panic, off or stopping)"}

    old._retire(ran, RETIRED)  # its end: only its own epoch, which nothing names any more
    assert (old.epoch, old.secret) == ("", "") and untouched()
    assert old.outbox.get(left)["last_error"] == RESTARTED
    assert _ask(new, "cursor", mine, SID, epoch=new.epoch, secret=new.secret) == {"ok": True}

    runs.clear()
    new._retire(runs, RETIRED)  # the replacement's own end takes back what it opened
    ended = new.outbox.get(mine)
    assert _published(skill) == {} and (new.epoch, new.secret) == ("", "")
    assert (ended["state"], ended["last_error"]) == (store.EXPIRED, RETIRED) and new.outbox.cursor_slot(SID) is None


def test_an_end_that_finds_the_connection_lock_busy_grants_nothing_and_the_next_opening_withdraws_the_rest(
        skill, seam, monkeypatch):
    store, logged = skill.store, []
    service = _service(skill, panic_quiet=lambda: True, log=lambda level, message: logged.append((level, message)))
    ran, runs = threading.Event(), threading.Event()
    ran.set()
    service.port = 5553
    service._open_epoch(ran)
    left, kept = _epoch_letter(service, skill), service.epoch

    ran.clear()
    seam.busy = True  # a connection change holds the lock while the run ends
    service._retire(ran, RETIRED)
    assert logged == [("warning", "desktop agents: the watcher's end did not finish: ConnectError: another "
                                  "connection change is running")]
    assert service.epoch == kept and _published(skill) == {"epoch": kept, "port": 5553}  # left as they were,
    assert service._grant({"op": "ping"}, service.secret) == {"ok": False, "epoch": ""}  # and granting nothing
    assert service.outbox.get(left)["state"] == store.WAITING

    runs.set()
    service._start(runs)  # the next run starts while the lock is still busy: no epoch of its own yet
    assert service.epoch == kept and service._quiet() is False  # so its idle look asks in full
    seam.busy = False
    assert service._authority_tick(runs) is True and service.epoch not in ("", kept)
    assert _published(skill) == {"epoch": service.epoch, "port": 5553} and service._quiet() is True
    gone = service.outbox.get(left)
    assert (gone["state"], gone["last_error"]) == (store.EXPIRED, RESTARTED)
    assert service.outbox.cursor_slot(SID) is None

    # A pass whose run is cancelled while it reads one chat takes up no further record.
    for session_id in (SID, OTHER):
        _waiting(service, skill, _letter(service, skill, "codex", session_id))
    looked = []

    def progress(mark, corr_id, *_):
        looked.append(corr_id)
        runs.clear()
        return "running", None, mark

    monkeypatch.setattr(skill.codex, "progress", progress)
    assert service.watch_once(runs) == 2 and len(looked) == 1
    assert service.watch_once(runs) == 2 and len(looked) == 1  # and a later pass of that run none at all


# -- the plugin: the host's loopback door, Panic's input and the skill's own admission ----------------------

def _wire(monkeypatch, plugin, status=200, body=b'{"ok": true}', fails=None) -> list:
    """A stand-in for ``http.client.HTTPConnection``: it records the one request and answers it."""
    made = []

    class Connection:
        def __init__(self, host, port=None, timeout=None):
            self.host, self.port, self.timeout, self.sent, self.closed = host, port, timeout, None, False
            made.append(self)

        def request(self, method, url, body=None, headers=None):
            if fails:
                raise fails
            self.sent = (method, url, body, dict(headers or {}))

        def getresponse(self):
            return SimpleNamespace(status=status, read=lambda limit=None: body)

        def close(self):
            self.closed = True

    monkeypatch.setattr(plugin.http.client, "HTTPConnection", Connection)
    return made


def test_the_host_is_called_straight_at_a_loopback_address_with_no_proxy_and_no_redirect(skill, monkeypatch):
    plugin = skill.plugin
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://proxy.example.invalid:3128")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("urlopen", "build_opener", "getproxies"):
        monkeypatch.setattr(urllib.request, name, _raises(AssertionError("a proxy or an opener was asked")))
    made = _wire(monkeypatch, plugin, status=307, body=b'{"location": "http://elsewhere.example.invalid/"}')
    code, answer = plugin.post_loopback("http://localhost:8767/base/", "/late_result", "token-example",
                                        {"call_ref": "ref-example-1"})
    assert (code, answer) == (307, {"location": "http://elsewhere.example.invalid/"})  # returned, never followed
    assert len(made) == 1
    wire = made[0]
    method, url, body, headers = wire.sent
    assert (wire.host, wire.port, wire.timeout, wire.closed) == ("127.0.0.1", 8767, 10.0, True)
    assert (method, url, json.loads(body)) == ("POST", "/base/late_result", {"call_ref": "ref-example-1"})
    assert headers == {"Content-Type": "application/json", "x-skill-token": "token-example"}

    made.clear()
    for base, address, port in (("http://127.0.0.1:8767", "127.0.0.1", 8767), ("http://[::1]:8767", "::1", 8767),
                                ("http://localhost", "127.0.0.1", 80)):
        plugin.post_loopback(base, "/notify", "token-example", {})
        assert (made[-1].host, made[-1].port, made[-1].sent[1]) == (address, port, "/notify")
    made.clear()
    for base in ("https://127.0.0.1:8767", "http://example.invalid:8767", "http://127.0.0.1.example.invalid:8767",
                 "http://user:secret@127.0.0.1:8767", "http://0.0.0.0:8767", "http://127.0.0.2:8767",
                 "ftp://localhost", "localhost:8767", ""):
        with pytest.raises(ValueError, match="not a loopback http address; nothing was sent"):
            plugin.post_loopback(base, "/notify", "token-example", {})
    assert made == []

    for garbled in (b"<html>", b"[1]", b"\xff"):  # anything but a JSON object is no answer
        _wire(monkeypatch, plugin, body=garbled)
        assert plugin.post_loopback("http://127.0.0.1:8767", "/notify", "token-example", {}) == (200, {})
    made = _wire(monkeypatch, plugin, fails=http.client.BadStatusLine("garbled"))
    with pytest.raises(OSError, match="the Host Service call failed"):
        plugin.post_loopback("http://127.0.0.1:8767", "/notify", "token-example", {})
    assert made[0].closed


def test_panics_input_is_quiet_only_when_it_is_certainly_absent(skill, tmp_path):
    quiet = skill.plugin.panic_input_quiet
    root = tmp_path / "data"
    assert quiet(root) is True  # nothing at its name, nor any folder above it
    (root / "state").mkdir(parents=True)
    assert quiet(root) is True
    flag = root / "state" / "panic_stop.flag"
    flag.write_bytes(b"")
    assert quiet(root) is True  # emptied: Panic's input was taken
    for content in (b"panic", b" ", b"\n"):
        flag.write_bytes(content)
        assert quiet(root) is False  # anything in it needs the full reading
    flag.unlink()
    flag.mkdir()
    assert quiet(root) is False
    flag.rmdir()
    if os.name != "nt":
        flag.symlink_to(root / "elsewhere")
        assert quiet(root) is False  # a link is not an absent regular file
        flag.unlink()
    shutil.rmtree(root / "state")
    (root / "state").write_bytes(b"")  # the folder's name holds a file: absence is not proven
    assert quiet(root) is False


def _registered(skill, monkeypatch, root) -> dict:
    """``plugin.register`` against a host whose data folder is ``root``; what it built its Service with."""
    built: dict = {"tools": []}

    class Service:
        def __init__(self, state_dir, **readers):
            built["state_dir"], built["readers"] = state_dir, readers

    monkeypatch.setattr(skill.plugin, "Service", Service)
    monkeypatch.setenv("OUROBOROS_EXTENSION_PROCESS_CHILD", "1")  # a per-call child: no watcher is registered
    skill.plugin.register(SimpleNamespace(
        get_runtime_info=lambda: {"data_dir": str(root)} if root else {},
        get_state_dir=lambda: skill.state, get_stop_state=lambda: {"status": "continue"},
        log=lambda *args, **kwargs: None,
        register_tool=lambda name, handler, **declared: built["tools"].append(name)))
    return built


def test_the_plugin_asks_the_hosts_own_admission_of_the_installation_it_was_registered_from(skill, monkeypatch,
                                                                                            tmp_path):
    monkeypatch.setattr(skill_builtin, "bundled_skills_dir", lambda: REPO / "skills")
    root = tmp_path / "data"
    landed = root / "skills" / "native" / SKILL
    shutil.copytree(SKILL_DIR, landed, ignore=SHIPPED_IGNORE)
    (landed / ".seed-origin").write_text("source=builtin\n", encoding="utf-8")
    refusal = {"now": "disabled"}  # the registration does not depend on the switch at that moment
    monkeypatch.setattr(deployment_extensions, "admission_refusal", lambda loaded: refusal["now"])
    built = _registered(skill, monkeypatch, root)
    admitted = built["readers"]["admitted"]
    assert built["tools"] == ["desktop_agents_list", "desktop_agent_read", "desktop_agent_send",
                              "desktop_agent_connect"]
    assert admitted() is False
    refusal["now"] = ""
    assert admitted() is True
    for code in ("disabled", "not_reviewed", "not_trusted", "not_installed"):
        refusal["now"] = code  # turned off (or no longer reviewed or trusted) while a call runs
        assert admitted() is False
    refusal["now"] = ""
    manifest = landed / "SKILL.md"
    shipped = manifest.read_bytes()
    manifest.write_bytes(shipped + b"\n")  # other bytes under the same name are not this registration
    assert admitted() is False
    manifest.write_bytes(shipped)
    assert admitted() is True
    find_skill = skill_loader.find_skill
    monkeypatch.setattr(skill_loader, "find_skill", _raises(OSError("the data folder cannot be read")))
    assert admitted() is False
    monkeypatch.setattr(skill_loader, "find_skill", find_skill)
    assert admitted() is True
    shutil.rmtree(landed)  # removed
    assert admitted() is False


def test_a_registration_the_host_cannot_place_is_never_admitted(skill, monkeypatch, tmp_path):
    monkeypatch.setattr(deployment_extensions, "admission_refusal", lambda loaded: "")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _registered(skill, monkeypatch, empty)["readers"]["admitted"]() is False  # nothing installed there
    assert _registered(skill, monkeypatch, None)["readers"]["admitted"]() is False  # no data folder named


def test_a_result_that_delivered_nothing_leads_with_ok_false(skill):
    c, answer = skill.common, skill.plugin._answer
    for status in (c.FAILED, c.REPLY_AMBIGUOUS, c.ADAPTER_NOT_CONNECTED, c.TRANSPORT_UNVERIFIED, "unknown", ""):
        shown = json.loads(answer({"status": status, "detail": "nothing was sent"}))
        assert list(shown)[0] == "ok" and shown == {"ok": False, "status": status, "detail": "nothing was sent"}
    for status in ("ok", c.DELIVERED_REPLIED, c.DELIVERED_WAITING, c.QUEUED_NEXT_TURN, c.QUEUED_HELD):
        assert json.loads(answer({"status": status})) == {"status": status}
