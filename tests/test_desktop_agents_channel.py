"""The outgoing Desktop agents channel (``skills/desktop_agents``) at the points where a letter can go wrong: a call
that is stopped, an installation in Panic, a skill turned off while a call runs, a connection the person disabled, an
answer that must not be lost, shown unmasked or cut silently, and a room that is not the one that asked. No other
program is run and nothing leaves the test's folder. The outbox is real; transport and host readers are
doubles. Some Codex channel tests also drive the real index, rollout and CLI parsing with synthetic inputs."""
from __future__ import annotations

import asyncio
import http.client
import importlib
import io
import json
import os
import shlex
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from ouroboros import deployment_extensions, skill_builtin, skill_loader
from ouroboros.extension_surface_names import extension_surface_name
from ouroboros.secret_masking import MaskingFailed
from ouroboros.skill_builtin import SHIPPED_IGNORE

REPO = Path(__file__).resolve().parents[1]
SKILL = "desktop_agents"
SKILL_DIR = REPO / "skills" / SKILL
LIB = ("common", "store", "claude_code", "codex", "codex_inbox", "cursor", "antigravity",
       "connect", "authority", "reports", "service")
SID = "0a1b2c3d-0000-4000-8000-000000000000"
OTHER = "0a1b2c3d-0000-4000-8000-000000000001"
EPOCH, SECRET = "epoch-example-0001", "secret-example-0001"
PAST = "2020-01-01T00:00:00+00:00"
READ = extension_surface_name(SKILL, "desktop_agent_read")  # the callable names the host registers
CONNECT = extension_surface_name(SKILL, "desktop_agent_connect")
ASK = "Please check the example build."
ANSWER = "The example build is green."
MAIN = {"return_to": {"chat_id": 1}, "task_id": "abcd1234", "room": "Main"}
DELIVERY_TURN = "the-active-turn"
DELIVERY_ANSWER = "The separate turn's answer."
DELIVERY_EPOCH = "fixture-epoch"
CORRECTION = "Use the smaller test case before the next step."
TURN = "turn-a"
LETTER = "[Message from Ouroboros] Not owner input.\nRecheck the current step."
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


def _unexpected(*args, **kwargs):
    pytest.fail(f"an unexpected transport, lookup or configuration effect ran: {args}, {kwargs}")


@pytest.fixture
def codex_carrier(skill, monkeypatch):
    """Only the wire is doubled; the channel can use the synthetic receiver on every OS."""
    native_send = skill.codex.send
    monkeypatch.setattr(skill.codex, "send", _unexpected)
    monkeypatch.setattr(skill.codex_inbox, "_handoff", _unexpected)
    monkeypatch.setattr(skill.codex_inbox.inbox, "supported", lambda: True)
    return native_send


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


def _legacy_letter(service, skill, program, mark, **fields):
    """The original Main signature and reservation, with no workspace or installation path supplied."""
    c, ref = skill.common, skill.store.new_corr_id()
    signed = (f"{c.header('Main', ref, 1)}\n"
              "(Sent by Ouroboros, not typed directly by the user. Reply normally in this chat; to start a new "
              f"message to Ouroboros later, run: ouroboros chat send --from-agent '{c.DISPLAY[program]} ({SID[:8]})' "
              f"--origin-program {program} --origin-session '{SID}' --correlation-id {ref} --origin-hop 1 "
              f'-- "<message>")\n\n{ASK}')
    _letter(service, skill, program, corr_id=ref, idempotency_key=f"peer-reply:{ref}",
            pre_send_watermark={**mark, "letter_sha256": c.letter_digest(signed)}, **fields)
    return ref, signed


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
        claim = {**json.loads(taken.read_text("utf-8")), "claim_loop": loop, "claim_generation": "claim-example"}
        taken.write_text(json.dumps(claim), encoding="utf-8")


def _observe(service, session_id, loop, status="completed") -> None:
    """The first stop the hook saw after its claim (no words of any turn)."""
    service.outbox._slot(session_id, ".obs").write_text(
        json.dumps({"generation": "generation-example", "loop": loop, "status": status}), encoding="utf-8")


def _answered_hook_letter(service, skill, monkeypatch, *, loop=4, **fields) -> str:
    """A hook letter the chat took at loop 3 and whose follow-up stop the hook saw at ``loop``; the chat's own store
    holds ``ANSWER`` for the turn whose input is the letter."""
    letter = _hook_letter(service, skill, **fields)
    _waiting(service, skill, letter, granted_at=skill.store.now_iso())  # granted before the final look, even at expiry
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


def _refused(out: dict) -> dict:
    """A refused send's own words, beside what every such result adds: nothing left, and the sender's next step."""
    from desktop_agents.lib import reports

    assert out["letter_fate"] == "not_sent" and reports._NEXT["not_sent"] in out["guidance"], out
    return {key: value for key, value in out.items() if key not in ("letter_fate", "guidance")}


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
    assert out == {"status": skill.common.FAILED, "letter_fate": "not_sent",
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
    halted = {"status": failed, "detail": f"{said}; nothing was changed or sent", "letter_fate": "not_sent"}
    assert service.send(_ctx(), "codex", SID, ASK, 0) == halted
    assert service.send(_ctx(call_ref="0123456789abcdef" * 2), "codex", SID, ASK, 0) == {**halted, "late_answer": None}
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
    assert _refused(out) == {"status": c.FAILED, "detail": f"{said} before sending; nothing was sent",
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
    assert out == {"status": c.FAILED, "detail": "withdrawn: Panic", "correlation_id": out["correlation_id"],
                   "letter_fate": "watch_ended", "guidance": out["guidance"],
                   "turn_effect": "unknown", "reply_status": "unavailable"}  # its own turn is said to have ended too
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
    assert controls.asked["admitted"] == 3  # before lookup, before reconciling the queue and before transport
    assert controls.asked["stop"] == 3 + 3  # those three, then once for each second of the wait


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
    assert _refused(out) == {"status": skill.common.ADAPTER_NOT_CONNECTED,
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
    assert _refused(out)["status"] == c.ADAPTER_NOT_CONNECTED and out["detail"]
    assert not service.outbox.pending() and not out.get("correlation_id")
    sent = _codex_chat(skill, monkeypatch)
    direct = service.send(_ctx(), "codex", SID, ASK, 0, delivery="next_turn")
    assert direct["status"] == c.DELIVERED_WAITING and len(sent) == 1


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
    out = service._transport(program, target, "the signed letter", letter, MAIN, "explicit next-turn delivery",
                             delivery="next_turn" if hook else "now")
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
    out = service._transport("cursor", _hook_target(), "the signed letter", letter, MAIN, "explicit next-turn delivery",
                             delivery="next_turn")
    assert out == {"status": c.QUEUED_NEXT_TURN, "via_hook": True,
                   "detail": "queued for the chat's next turn through the Cursor hook (explicit next-turn delivery)"}
    assert depth == [1] and seam.calls == [("lock",), ("unlock",)]
    slot, record = service.outbox.cursor_slot(SID), service.outbox.get(letter)
    assert (slot["corr_id"], slot["epoch"], slot["text"]) == (letter, EPOCH, "the signed letter")
    assert (record["state"], record["authority_epoch"], record["via_hook"]) == (store.PENDING_SEND, EPOCH, True)
    second = _letter(service, skill, "cursor", SID)  # the chat holds one letter at a time
    out = service._transport("cursor", _hook_target(), "another letter", second, MAIN, "explicit next-turn delivery",
                             delivery="next_turn")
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
    out = service._transport("antigravity", {"authority_epoch": EPOCH}, "the signed letter", letter, MAIN, "")
    assert out == {"status": c.DELIVERED_WAITING, "detail": "handed to the sidecar"}
    assert handed == [(0, EPOCH, "the signed letter", "Main", str(skill.state), EPOCH)]
    assert seam.calls == [("lock",), ("unlock",)]


def test_a_cursor_chat_without_its_socket_gets_a_letter_only_when_the_sender_chooses_the_hook(
        skill, seam, masker, monkeypatch):
    service = _service(skill)
    c, store = skill.common, skill.store
    monkeypatch.setattr(skill.cursor, "target", lambda session_id, *_: (None, "", skill.cursor._ABSENT))
    monkeypatch.setattr(skill.cursor, "local_session", lambda session_id: "")
    monkeypatch.setattr(skill.cursor, "_meta", lambda session_id: {"title": "Example chat",
                                                                   "workspacePaths": ["/example/project"]})
    monkeypatch.setattr(skill.cursor, "watermark", lambda row: {})
    monkeypatch.setattr(skill.cursor, "send", _raises(AssertionError("the socket was tried")))
    now = service.send(_ctx(), "cursor", SID, ASK, 0)
    assert now["status"] == c.ADAPTER_NOT_CONNECTED and "nothing was queued or sent" in now["detail"]
    assert service.outbox.pending() == [] and not service.outbox.cursor_slot(SID) and seam.calls == []
    looked = []
    monkeypatch.setattr(skill.cursor, "target",  # the passive lookup may look, never interrupt or send
                        lambda session_id, *args: looked.append(args) or (None, c.SESSION_BUSY,
                                                                          "the chat runs a turn now"))
    out = service.send(_ctx(), "cursor", SID, ASK, 0, delivery="next_turn")
    corr_id = out["correlation_id"]
    assert looked == [()]  # one read-only look at the chat, with no turn to interrupt: busy does not bar deferral
    slot, record = service.outbox.cursor_slot(SID), service.outbox.get(corr_id)
    assert out == {"status": c.QUEUED_NEXT_TURN, "correlation_id": corr_id,
                   "detail": "queued for the chat's next turn through the Cursor hook (explicit next-turn delivery)",
                   "letter_fate": "queued", "turn_effect": "queued", "reply_status": "unknown",  # no take, no reply owed
                   "guidance": f"{skill.reports._NEXT['queued']} {skill.reports._ESCALATE}",
                   "note": f"If an answer comes, it is kept for this room; {READ}(correlation_id='{corr_id}') shows it.",
                   "watched_until": record["expires_at"]}
    assert datetime.fromisoformat(out["watched_until"]) > datetime.now(timezone.utc)
    assert (slot["corr_id"], slot["epoch"]) == (corr_id, EPOCH) and ASK in slot["text"]
    assert (record["state"], record["via_hook"], record["authority_epoch"], record["carrier"]) == (
        store.WAITING, True, EPOCH, "watcher")
    assert seam.calls == [("lock",), ("unlock",)]


def test_cursor_socket_failure_stays_on_now_and_explicit_next_turn_reports_its_own_refusal(skill, seam, monkeypatch):
    """An incompatible socket never falls back, even when the hook is available. An explicitly deferred letter
    instead names exactly what prevents using its registered hook."""
    service = _service(skill)
    c = skill.common
    socket = "SendMessage refused: 404 unimplemented"
    monkeypatch.setattr(skill.cursor, "target", lambda sid, *_: ({"sessionId": sid, "status": "IDLE"}, "", ""))
    monkeypatch.setattr(skill.cursor, "watermark", lambda row: {})
    monkeypatch.setattr(skill.cursor, "send", lambda target, text, **_: (c.PROTOCOL_UNSUPPORTED, socket, True, {}))
    monkeypatch.setattr(skill.cursor, "local_session", lambda session_id: "")
    monkeypatch.setattr(skill.cursor, "_meta", lambda session_id: {"title": "Example chat", "workspacePaths": []})

    now = service.send(_ctx(), "cursor", SID, ASK, 0)
    assert (now["status"], now["detail"]) == (c.PROTOCOL_UNSUPPORTED, socket)
    assert service.outbox.cursor_slot(SID) is None and seam.calls == []
    monkeypatch.setattr(skill.cursor, "send", _raises(AssertionError("no socket for explicit next_turn")))

    def deferred(refused=_refused) -> dict:
        return refused(service.send(_ctx(), "cursor", SID, ASK, 0, delivery="next_turn"))

    reason = "explicit next-turn delivery"
    seam.hook_enabled, seam.choices["auto_connect"] = False, False
    assert deferred() == {
        "status": c.ADAPTER_NOT_CONNECTED,
        "detail": f"the Cursor socket is available; next-turn delivery needs {CONNECT}"
                  "(program='cursor_hooks', action='enable')"}
    seam.hook_enabled, service.epoch = True, ""  # the watcher grants nothing now
    denied = deferred()
    assert denied["status"] == c.ADAPTER_NOT_CONNECTED and reason in denied["detail"]
    assert service.outbox.cursor_slot(SID) is None and not denied.get("correlation_id")
    service.epoch = EPOCH
    earlier = _hook_letter(service, skill)
    _queue(service, SID, earlier)  # the chat still holds a letter for its next turn
    assert deferred() == {
        "status": c.FAILED, "detail": "an earlier Ouroboros message to this chat still waits for its next turn"}
    monkeypatch.setattr(skill.cursor, "local_session", lambda session_id: c.SESSION_NOT_FOUND)
    assert deferred() == {
        "status": c.SESSION_NOT_FOUND, "detail": f"{reason}; Cursor's own records hold no open chat with this exact id"}
    assert service.outbox.cursor_slot(SID)["corr_id"] == earlier and seam.calls == []  # nothing queued or changed

    monkeypatch.setattr(skill.cursor, "local_session", lambda session_id: "")
    service.outbox.drop_cursor(SID, earlier)  # the road is open: the letter waits for the chat's next turn
    service.outbox.transition(earlier, state=skill.store.EXPIRED)
    queued = deferred(dict)
    assert (queued["status"], queued["detail"]) == (
        c.QUEUED_NEXT_TURN, f"queued for the chat's next turn through the Cursor hook ({reason})")
    assert service.outbox.cursor_slot(SID)["corr_id"] == queued["correlation_id"]


def test_now_never_enables_the_cursor_hook_and_the_first_explicit_next_turn_connects_it_once(
        skill, seam, masker, monkeypatch):
    """The default (``now``) never connects the hook, even with automatic connections on: a chat without its socket
    is a refusal, not a road change. An explicit next_turn to a chat an earlier letter still holds is refused
    before any connection change; the first authorized next_turn to a free chat connects the hook once by the
    owner's standing choice and only then queues, and the chat's own new letter holds it the same way."""
    c, store, cu = skill.common, skill.store, skill.cursor
    service = _service(skill)
    monkeypatch.setattr(cu, "target", lambda session_id, *_: (None, "", cu._ABSENT))
    monkeypatch.setattr(cu, "local_session", lambda session_id: "")
    monkeypatch.setattr(cu, "_meta", lambda session_id: {"title": "Example chat", "workspacePaths": []})
    monkeypatch.setattr(cu, "watermark", lambda row: {})
    monkeypatch.setattr(cu, "send", _raises(AssertionError("the socket was tried")))
    seam.hook_enabled = False

    earlier = _letter(service, skill, "cursor", SID)  # a socket letter still unconfirmed: the chat is held
    _waiting(service, skill, earlier)
    for sid in (SID, OTHER):  # the default: a chat without its socket is a refusal, never a road change
        refused = service.send(_ctx(), "cursor", sid, ASK, 0)
        assert refused["status"] == c.ADAPTER_NOT_CONNECTED and "nothing was queued or sent" in refused["detail"]
        assert "settings_changed" not in refused
    assert seam.calls == [] and service.outbox.cursor_slot(OTHER) is None
    assert service.outbox.pending() == []
    assert [record["corr_id"] for record in service.outbox.active()] == [earlier]

    held = service.send(_ctx(), "cursor", SID, ASK, 0, delivery="next_turn")  # the held chat, before any change
    assert held["status"] == c.FAILED and cu.OPEN_LETTER in held["detail"] and earlier in held["detail"]
    assert seam.calls == [] and "settings_changed" not in held
    assert service.outbox.get(earlier)["state"] == store.WAITING

    def enable():  # the owner's standing first-use choice: the entry added, the earlier file kept
        seam.hook_enabled = True
        return {"status": "ok", "target": "cursor_hooks", "action": "enable"}

    seam.outcome[("cursor_hooks", "enable")] = enable
    out = service.send(_ctx(), "cursor", OTHER, ASK, 0, delivery="next_turn")  # a free chat connects once
    assert out["status"] == c.QUEUED_NEXT_TURN and "settings_changed" not in out
    assert out["detail"] == "queued for the chat's next turn through the Cursor hook (explicit next-turn delivery)"
    assert seam.calls == [("lock",), ("unlock",), ("run", "cursor_hooks", "enable", ("asks", "automatic")),
                         ("lock",), ("unlock",)]
    letter = out["correlation_id"]
    assert service.outbox.cursor_slot(OTHER)["corr_id"] == letter
    assert service.outbox.get(letter)["via_hook"] is True
    seam.calls.clear()
    second = service.send(_ctx(), "cursor", OTHER, ASK, 0, delivery="next_turn")  # its own letter holds the chat
    assert second["status"] == c.FAILED and "still waits for its next turn" in second["detail"]
    assert seam.calls == [] and "settings_changed" not in second
    assert service.outbox.cursor_slot(OTHER)["corr_id"] == letter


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


def test_grant_waits_share_one_clock_and_never_authorize_late(skill, seam, monkeypatch):
    from ouroboros.store_access import bounded_wait

    clock = [0.0]
    monkeypatch.setattr(skill.authority, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    service = _service(skill)
    ref = _letter(service, skill, "antigravity", SID, authority_epoch=EPOCH)
    request = {"op": "grant", "kind": "sidecar", "corr_id": ref, "session_id": SID, "epoch": EPOCH, "protocol": 2}
    seen = []
    def source(row):
        seen.append(bounded_wait(10))
        clock[0] += 4
        return ""

    # Delay inside the grant executor, before it gets to the first check.
    service.origin = source
    queued = skill.authority._Window()
    clock[0] += 4
    assert not service._grant(request, SECRET, queued)["ok"] and seen == []
    # A real lock acquisition must not refill a deadline. Check the current store's remaining allowance too.
    monkeypatch.setattr("ouroboros.store_access.time", skill.authority.time)
    def lock_delay():
        clock[0] += 1
    seam.on_lock = lock_delay
    assert not service._grant(request, SECRET)["ok"] and 0 < seen[0] < 2
    assert not service.outbox.get(ref).get("granted_at")
    service.origin = lambda row: ""
    # An open SQLite transaction can still roll back when writing the wake marker used the remaining time.
    touch = Path.touch
    def slow_marker(path, *args, **kwargs):
        touch(path, *args, **kwargs)
        if path == service.outbox.flag:
            clock[0] += 4
    monkeypatch.setattr(Path, "touch", slow_marker)
    assert not service._grant(request, SECRET)["ok"]
    assert not service.outbox.get(ref).get("granted_at")


def test_codex_source_reads_share_the_offers_remaining_time(skill, monkeypatch):
    from ouroboros import store_access

    clock, waits = [10.0], []
    time_source = SimpleNamespace(monotonic=lambda: clock[0], time=time.time)
    monkeypatch.setattr(skill.codex_inbox, "time", time_source)
    monkeypatch.setattr(store_access, "time", time_source)

    def origin(record):
        waits.append(store_access.bounded_wait(10))
        clock[0] += 0.25
        return ""

    observer = SimpleNamespace(service=_service(skill, origin=origin), _live_epoch=lambda epoch: True)
    record = {"expires_at": _later()}
    for expected in ("granted", "deferred"):
        assert skill.codex_inbox.Inbox._permission(observer, record, EPOCH, 10.5) == expected
    assert waits == [0.5, 0.25]


def test_grant_rechecks_the_letter_after_outbox_contention(skill, seam, monkeypatch):
    controls = _Controls()
    service = _service(skill, controls)
    box, real = service.outbox, service.outbox.transition
    def waited(ref, **kwargs):
        arrive()
        return real(ref, **kwargs)
    monkeypatch.setattr(box, "transition", waited)
    for change in ("stopped", "off", "panic", "old", "replaced", "expired", "epoch"):
        ref = _letter(service, skill, "antigravity", SID, authority_epoch=EPOCH)
        controls.panic, controls.admitted, service.origin = False, True, lambda row: ""
        def arrive():
            if change == "stopped":
                service.origin = lambda row: "gone"
            elif change == "off":
                controls.admitted = False
            elif change == "panic":
                controls.panic = True
            else:
                real(ref, **{"old": {"state": skill.store.WAITING}, "replaced": {"session_id": OTHER},
                             "expired": {"expires_at": PAST}, "epoch": {"authority_epoch": "older"}}[change])
        assert not _ask(service, "sidecar", ref, SID)["ok"]
        assert not box.get(ref).get("granted_at")


def test_grant_waits_for_a_short_rollback_reader_before_checking_the_source(skill, seam, monkeypatch):
    service = _service(skill)
    ref = _letter(service, skill, "antigravity", SID, authority_epoch=EPOCH)
    reader = service.outbox._connect()
    assert reader.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    reader.execute("BEGIN")
    reader.execute("SELECT data FROM corr").fetchone()
    started, checked = threading.Event(), threading.Event()
    connect = service.outbox._connect

    def observe():
        conn = connect()
        conn.set_trace_callback(lambda sql: started.set() if sql.startswith("BEGIN") else None)
        return conn

    service.origin = lambda _: checked.set() or ""
    monkeypatch.setattr(service.outbox, "_connect", observe)
    with ThreadPoolExecutor(max_workers=1) as pool:
        grant = pool.submit(_ask, service, "sidecar", ref, SID)
        try:
            assert started.wait(1)
            assert not checked.wait(0.05)
        finally:
            reader.close()
        assert grant.result(timeout=2)["ok"] and checked.is_set()
    assert service.outbox.get(ref)["granted_at"]
    assert not _ask(service, "sidecar", ref, SID)["ok"]


def test_grant_lock_and_busy_outbox_have_bounded_waits(skill, monkeypatch):
    service = _service(skill)
    ref = _letter(service, skill, "antigravity", SID, authority_epoch=EPOCH)
    request = {"op": "grant", "kind": "sidecar", "corr_id": ref, "session_id": SID, "epoch": EPOCH, "protocol": 2}
    monkeypatch.setattr(skill.connect, "sidecar_registered", lambda _: True)
    blocked = service.outbox._connect()
    try:
        blocked.execute("BEGIN IMMEDIATE")
        for lock in (skill.connect.connection_lock(service.state_dir), service._grant_lock, nullcontext()):
            with lock:
                window = skill.authority._Window()
                window.deadline = time.monotonic() + 0.05
                assert not service._grant(request, SECRET, window)["ok"]
                assert window.outcome in ("busy", "expired")
                assert time.monotonic() - window.start < 1.5
    finally:
        blocked.close()
    assert not service.outbox.get(ref).get("granted_at")


def test_backoff_reuses_existing_schema_and_does_not_refresh_the_flag(skill, seam, monkeypatch):
    service = _service(skill)
    ref = _letter(service, skill)
    _waiting(service, skill, ref)
    service._next_check[ref] = (time.monotonic() + 60, 1)
    conn = service.outbox._connect()
    try:
        default = conn.execute("PRAGMA journal_mode").fetchone()
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    finally:
        conn.close()
    opens, sql = [], []
    original = sqlite3.connect
    def opened(*args, **kwargs):
        conn = original(*args, **kwargs)
        opens.append(1)
        conn.set_trace_callback(sql.append)
        return conn
    monkeypatch.setattr(sqlite3, "connect", opened)
    flag = service.outbox.flag_mtime()
    assert service.watch_once() == 1
    assert service.outbox.flag_mtime() == flag and len(opens) < 4
    assert not any(query.startswith(("CREATE", "BEGIN IMMEDIATE", "PRAGMA journal_mode=")) for query in sql)
    # The next file at the same path may not have any tables.
    service.outbox.db.rename(service.state_dir / "saved.sqlite")
    assert service.outbox.active() == []
    conn = service.outbox._connect()
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone() == default
    finally:
        conn.close()


def test_first_use_stops_between_antigravity_probes_and_keeps_the_notice(skill, seam, monkeypatch):
    controls, probes, notices = _Controls(), [], []
    service = _service(skill, controls)
    def target(*args):
        probes.append(1)
        if len(probes) == 2:
            controls.stop = "stop"
        return None, skill.common.ADAPTER_NOT_CONNECTED, ""
    def setup(target, origin, notes):
        notes.append("already changed")
        return True
    monkeypatch.setattr(skill.antigravity, "target", target)
    monkeypatch.setattr(service, "_auto_connect", setup)
    monkeypatch.setattr(skill.authority.time, "sleep", _unexpected)
    row, refusal, why = service._antigravity_target(SID, MAIN, notices)
    assert row is None and refusal == skill.common.FAILED and why == skill.common.STOPPED
    assert len(probes) == 2 and notices == ["already changed"]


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
    assert (seen["status"], seen["letter_fate"]) == (c.SENT_UNCONFIRMED, "unconfirmed") and seen["model_default"] is True
    assert seen["receipt"] == {"status": c.QUEUED_NEXT_TURN, "detail": "turn t-1 waits in the chat's queue"}
    assert "last_error" not in seen and service.outbox.get(letter) == queued  # a look writes nothing
    plain = service.read(correlation_id=letter, ctx=_ctx(), check_reply=False)["correlation"]
    assert (plain["status"], plain["letter_fate"]) == (c.QUEUED_NEXT_TURN, "queued")  # as last recorded: nobody looked
    assert "receipt" not in plain and "observed" not in plain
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
    looks = []

    def progress(sid, mark, ref):
        looks.append((sid, ref))
        return "replied", ANSWER, {**mark, "took": True}

    monkeypatch.setattr(cu, "progress", progress)
    monkeypatch.setattr(cu, "letter_answer", lambda *_: ("ambiguous", None))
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
    seen = service.read(correlation_id=old, ctx=_ctx(), check_reply=False)["correlation"]
    assert (seen["status"], seen["at_expiry"], seen["watched_until"]) == (c.SENT_UNCONFIRMED, "unclaimed", PAST)
    assert seen["receipt"] == {"status": c.SENT_UNCONFIRMED,
                               "detail": "SendMessage outcome unknown (timeout); not resent"}
    assert seen["historical_status"] == c.FAILED and "observed" not in seen
    elsewhere = service.read(correlation_id=old, ctx=_ctx("other0000", chat_id=5550001))["correlation"]
    assert elsewhere == {"corr_id": old, "state": store.EXPIRED, "status": c.SENT_UNCONFIRMED,
                         "created_at": before["created_at"], "answer_kept_for": "the room that sent it (Main)"}
    assert not looks and seen["letter_fate"] == "watch_ended"
    here = service.read(correlation_id=old, ctx=_ctx())["correlation"]
    assert looks == [(SID, old)]
    assert here == {**seen, "letter_fate": "taken", "letter_taken": True, "take_seen_after_watch": True}
    assert service.outbox.get(old) == before  # the history is kept: nothing is written or replayed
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
        {"turn_id": "t-own", "message_id": "m-own", "receipt": {"model_default": True}, "mark": {"took": True}}))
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


@pytest.mark.parametrize("paged", [False, True])
def test_cursor_expiry_relooks_only_if_no_prompt_budget_was_used(skill, seam, masker, monkeypatch, paged):
    cu, c, store = skill.cursor, skill.common, skill.store
    service = _service(skill)
    record = _waiting(service, skill, _letter(service, skill, "cursor", SID), expires_at=PAST)
    observations = []

    def progress(sid, mark, corr_id):
        observations.append(sid)
        if len(observations) == 1:
            return "running", None, {**mark, "took": True, **({cu.PROMPT_LOOKED: True} if paged else {})}
        return "replied", ANSWER, mark

    monkeypatch.setattr(cu, "progress", progress)
    ended = service._check(record, carrier="watcher")
    assert observations == [SID] * (1 if paged else 2)
    assert (ended["state"], ended.get("reply_text") or None) == (
        (store.EXPIRED, None) if paged else (store.REPLIED, ANSWER))
    assert cu.PROMPT_LOOKED not in ended["pre_send_watermark"] and c.letter_taken(ended)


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
            return 404, {}  # neither immediate socket path can use the hook on a bare 404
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
    assert ids["receipt"] == {"delivered_as": "AGENT_HOST_SEND_DELIVERY_UNSPECIFIED", "turn_effect": "unknown"}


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
    found = cu.discover(include_closed=True, hook="enabled")
    assert found["bridge_status"] == "socket_ready" and asked == [archives]
    states = {s["session_id"]: s for s in found["sessions"]}
    assert states[SID]["state"] == "idle" and states[SID]["send_capable"] is True
    assert states[OTHER]["state"] == "closed" and states[OTHER]["send_capable"] is False
    assert states[SID]["next_turn_capable"] is True and states[OTHER]["next_turn_capable"] is False
    for hook in ("off", "on_first_send"):
        assert [(s["session_id"], s["next_turn_capable"]) for s in cu.discover(hook=hook)["sessions"]] == [(SID, False)]
    assert asked == [archives, plain, plain]
    answer["archives"] = "lacks"
    assert [s["session_id"] for s in cu.discover(include_closed=True)["sessions"]] == [SID]
    assert asked == [archives, plain, plain, archives, plain]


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

    def origin(record, *, room_matches=None):
        if source["state"] or not room_matches:
            return source["state"]
        return "" if room_matches(room(record["origin_task_id"])) else "gone"

    service = _service(skill, origin=origin, room=room)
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


def test_a_hook_letters_answer_is_only_the_follow_up_its_claim_started(skill, seam, masker, monkeypatch):
    service = _service(skill)
    monkeypatch.setattr(skill.cursor, "read", lambda sid, last_n: {"turns": []})
    letter = _hook_letter(service, skill)
    _waiting(service, skill, letter)
    _queue(service, SID, letter)
    assert _ask(service, "cursor", letter, SID) == {"ok": True}
    record = service.outbox.get(letter)
    assert service._hook_progress(record) == ("queued", None)
    assert "letter_taken" not in service.read(correlation_id=letter, ctx=_ctx())["correlation"]  # a grant is permission
    _claim(service, SID)  # renamed; the claim's facts are not written yet
    _observe(service, SID, 99, "aborted")  # an older observation beside it says nothing about this claim
    assert service._hook_progress(record) == ("running", None)
    _claim(service, SID, loop=3)
    service.outbox._slot(SID, ".obs").unlink()
    assert service._hook_progress(record) == ("running", None)  # no stop after the claim yet
    assert "letter_taken" not in service.read(correlation_id=letter, ctx=_ctx())["correlation"]

    store_says = {"state": "replied"}
    monkeypatch.setattr(skill.cursor, "letter_answer",
                        lambda session_id, mark: (store_says["state"], ANSWER if store_says["state"] == "replied"
                                                  else None))
    _observe(service, SID, 4)
    assert service._hook_progress(record) == ("replied", ANSWER)
    observed = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    assert (observed["status"], observed["letter_taken"], observed["turn_effect"], observed["observed_reply"]) == (
        skill.common.DELIVERED_WAITING, True, "separate", ANSWER)
    assert service.outbox.get(letter) == record  # a passive read did not settle the reply or persist its take
    store_says["state"] = "running"  # the stop came before the chat's store recorded the turn's end
    assert service._hook_progress(record) == ("running", None)
    store_says["state"] = "interrupted"
    assert service._hook_progress(record) == ("ambiguous", None)
    store_says["state"] = "replied"
    _observe(service, SID, 5)  # another generation's stop
    assert service._hook_progress(record) == ("ambiguous", None)
    _observe(service, SID, 4, "aborted")
    assert service._hook_progress(record) == ("ambiguous", None)
    assert "letter_taken" not in service.read(correlation_id=letter, ctx=_ctx())["correlation"]

    _observe(service, SID, 4)
    assert service._check(record, carrier="watcher")["pre_send_watermark"]["took"] is True
    kept = service.read(correlation_id=letter, ctx=_ctx(), check_reply=False)["correlation"]
    assert (kept["letter_taken"], kept["turn_effect"], kept["reply_text"]) == (True, "separate", ANSWER)


@pytest.mark.parametrize("claim_case", ["no_grant", "old_epoch", "same_generation", "no_exact_input", "mixed"])
def test_cursor_hook_take_requires_a_granted_claim_and_exact_input_but_not_a_separate_answer(skill, seam, monkeypatch,
                                                                                            claim_case):
    c, store, looks = skill.common, skill.store, []
    svc = _service(skill)
    corr = _hook_letter(svc, skill, pre_send_watermark={"turn_id": "before", "letter_sha256": "synthetic"})
    _waiting(svc, skill, corr)
    _queue(svc, SID, corr)
    if claim_case != "no_grant":
        assert _ask(svc, "cursor", corr, SID)["ok"] is True
    _claim(svc, SID, loop=1)
    _observe(svc, SID, 2)
    path = svc.outbox._slot(SID, ".taken" if claim_case == "old_epoch" else ".obs")
    if claim_case in ("old_epoch", "same_generation"):
        changes = {"epoch": "old"} if claim_case == "old_epoch" else {"generation": "claim-example"}
        path.write_text(json.dumps({**json.loads(path.read_text("utf-8")), **changes}), encoding="utf-8")

    settled = False

    def look(sid, mark, *, hook):  # AP exercises the history scanner itself; this is its result at the adapter seam
        assert sid == SID and hook and mark["turn_id"] == "before"
        looks.append(mark.copy())
        mine = {"turn_id": "hook-turn"} if claim_case != "no_exact_input" else None
        return {"error": "", "turn": mine, "letter": (mine, "ambiguous" if settled else "", None, ""),
                **({"cursor_prompt_scan": None if settled else {"next": 120}} if mine else {})}

    monkeypatch.setattr(skill.cursor, "_look", look)
    monkeypatch.setattr(skill.cursor, "read", lambda sid, n: {"turns": []})
    pending = svc._check(svc.outbox.get(corr), carrier="watcher")
    assert not pending.get("reply_text")
    if claim_case != "mixed":
        assert not c.letter_taken(pending) and len(looks) == (1 if claim_case == "no_exact_input" else 0)
        assert pending["status"] == (c.REPLY_AMBIGUOUS if claim_case == "same_generation" else c.SENT_UNCONFIRMED)
        return
    assert (pending["state"], pending["status"], c.letter_taken(pending)) == (store.WAITING, c.DELIVERED_WAITING, True)
    assert pending["pre_send_watermark"]["cursor_prompt_scan"] == {"next": 120}
    settled = True
    done = svc._check(pending, carrier="watcher")
    assert looks[-1]["cursor_prompt_scan"] == {"next": 120} and "cursor_prompt_scan" not in done["pre_send_watermark"]
    view = svc.read(correlation_id=corr, ctx=_ctx(), check_reply=False)["correlation"]
    assert (done["state"], view["letter_taken"], view["reply_status"]) == (store.FAILED, True, "ambiguous")
    assert "reply_text" not in view and "observed_reply" not in view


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
    assert (after["state"], after["status"]) == (skill.store.WAITING, skill.common.SENT_UNCONFIRMED)
    assert not skill.common.letter_taken(after)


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


@pytest.mark.parametrize("ending", ["replied", "ambiguous", "expired", "expired_without_take", "replied_at_expiry"])
def test_a_hooks_claim_is_forgotten_only_once_the_record_durably_holds_how_the_letter_ended(skill, seam, masker,
                                                                                            monkeypatch, ending):
    service = _service(skill)
    c, store = skill.common, skill.store
    expiry = {"expired": "started", "expired_without_take": "unclaimed"}.get(ending)
    last_look = expiry is not None or ending == "replied_at_expiry"
    letter = _answered_hook_letter(service, skill, monkeypatch, loop=9 if ending == "ambiguous" else 4,
                                   **({"expires_at": PAST} if last_look else {}))
    if expiry is not None:
        def running(session_id, mark):
            # The same hook claim and stop are present either way; only a matched native input proves a take.
            if ending == "expired":
                mark["took"] = True
            return "running", None

        monkeypatch.setattr(skill.cursor, "letter_answer", running)
    real = service.outbox.transition
    monkeypatch.setattr(service.outbox, "transition", _raises(sqlite3.OperationalError("database is locked")))
    with pytest.raises(sqlite3.OperationalError):
        service._check(service.outbox.get(letter), carrier="watcher")
    assert service.outbox.get(letter)["state"] == store.WAITING  # the failed write must leave the evidence to retry
    assert service.outbox.cursor_claim(SID, letter)[0] is not None
    assert service.outbox._slot(SID, ".obs").exists()

    monkeypatch.setattr(service.outbox, "transition", real)
    after = service._check(service.outbox.get(letter), carrier="watcher")
    assert after["state"] == (store.EXPIRED if expiry else store.FAILED if ending == "ambiguous" else store.REPLIED)
    assert service.outbox.cursor_claim(SID, letter) == (None, {})
    assert not service.outbox._slot(SID, ".obs").exists()
    if ending in ("replied", "replied_at_expiry"):
        assert (after["reply_text"], after["delivered_by"]) == (ANSWER, "kept_for_read")
    elif expiry is not None:
        assert (after["at_expiry"], c.letter_taken(after)) == (expiry, ending == "expired")
        assert not after.get("reply_text")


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
    assert out == {"status": c.DELIVERED_REPLIED, "correlation_id": corr_id,
                   "letter_fate": "taken", "turn_effect": "unknown", "reply_status": "replied",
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
    c, limit = skill.common, skill.reports.LATE_TEXT_MAX
    long = "".join(str(n % 10) for n in range(limit + 500))
    _codex_chat(skill, monkeypatch, progress=lambda mark, corr_id, *_: ("replied", long, mark))
    out = service.send(_ctx(call_ref="ref-example-1"), "codex", SID, ASK, 5, delivery="next_turn")
    corr_id, late = out["correlation_id"], out["late_answer"]
    head, mark, _ = late["text"].partition("\n[cut: ")
    # A long answer is never a null receipt (null says no answer came): it is the same bounded report a later answer
    # is returned as, and the result carries those words once, so the host can save it whole and confirm it.
    assert set(late) == {"report_id", "label", "text"} and (late, len(head)) == skill.reports.late_report(
        service.outbox.get(corr_id), long)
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
    assert waits["note"] == ("If an answer comes, it comes back to this work through the host, if it still reads (else to "
                             f"a local reply turn in this room); {READ}(correlation_id='{corr_id}') shows it.")
    kept = service.send(_ctx(), "codex", SID, ASK, 0, delivery="next_turn")
    assert "late_answer" not in kept and kept["note"] == (
        f"If an answer comes, it is kept for this room; {READ}(correlation_id='{kept['correlation_id']}') shows it.")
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
    report, _ = skill.reports.late_report(service.outbox.get(letter), ANSWER)
    service.outbox.transition(letter, state=store.POSTING, reply_text=ANSWER, late_report=report,
                              proof=skill.common.REPLY_PROOFS["codex"])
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
        reply_text=ANSWER, late_report=skill.reports.late_report(twice, ANSWER)[0], proof=c.REPLY_PROOFS["codex"])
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


def test_a_report_longer_than_the_hosts_limit_is_cut_to_it_and_names_the_read_that_shows_the_rest(skill):
    limit, corr_id = skill.reports.LATE_TEXT_MAX, "dag-0123456789ab"
    record = {"corr_id": corr_id, "program": "cursor", "session_id": SID}
    whole, kept = skill.reports.late_report(record, "a" * limit)
    assert (whole["text"], kept) == ("a" * limit, limit)
    text = "".join(str(n % 10) for n in range(limit * 3))
    cut, kept = skill.reports.late_report(record, text)
    head, mark, tail = cut["text"].partition("\n[cut: ")
    assert len(cut["text"]) == limit and len(head) == kept and mark and text.startswith(head)
    assert tail == (f"{len(text) - len(head)} more characters of {len(text)}. A reply turn can only finish, so an "
                    "ordinary task in the room that sent this letter reads the whole answer in parts with "
                    f"{READ}(correlation_id='{corr_id}')]")
    assert (cut["report_id"], cut["label"]) == (
        corr_id, f"Cursor chat {skill.common.short_id(SID)}, answering Ouroboros letter {corr_id}")


def test_a_long_answer_is_kept_whole_and_read_in_parts_that_name_the_next_call(skill, seam, masker, monkeypatch):
    service = _service(skill)
    page = skill.reports.REPLY_PAGE_CHARS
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


@pytest.mark.parametrize("failure_at", ["reader", "service"])
def test_withholding_a_peer_answer_rolls_back_position_but_keeps_its_timing(skill, seam, masker, monkeypatch, failure_at):
    service = _service(skill)
    c, cc = skill.common, skill.claude_code
    start = {"offset": 10, "pre_send_state": "busy"}
    letter = _letter(service, skill, "claude_code", delivery=c.SEND_NOW, pre_send_watermark=start)
    _waiting(service, skill, letter)
    facts = {"took": True, "turn_effect": "separate"}

    def progress(mark, corr_id, *_):
        assert mark["offset"] == 10
        if failure_at == "reader" and masker.fails:
            return "unmasked", None, {**mark, **facts}
        return "replied", "hunter2-example", {**mark, **facts, "offset": 20}

    monkeypatch.setattr(cc, "progress", progress)
    monkeypatch.setattr(cc, "read", lambda sid, last_n: {"turns": []})
    masker.fails = True
    passive = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    assert passive["observed_reply_withheld"] and passive["reply_status"] == "withheld"
    assert passive["letter_taken"] and passive["missed_now"] and "observed_reply" not in passive
    kept = service._check(service.outbox.get(letter), carrier="watcher")
    assert kept["pre_send_watermark"] == {**start, **facts} and kept["missed_now"]
    assert "hunter2-example" not in json.dumps([kept, passive])
    masker.fails = False
    done = service._check(kept, carrier="watcher")
    assert done["reply_text"] == "[masked]" and done["pre_send_watermark"]["offset"] == 20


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
    for program, delivery in [*((p, "now") for p in skill.common.PROGRAMS), ("codex", "next_turn")]:
        refused = service.send(_ctx(project_id="p1", call_ref="ref-example-1"), program, SID, ASK, wait_sec=0,
                               delivery=delivery)
        assert refused["status"] == skill.common.FAILED and refused["late_answer"] is None
        assert "project_closed" in refused["detail"] and "correlation_id" not in refused
        if (program, delivery) == ("codex", "now"):
            assert (refused["program"], refused["session_id"]) == (program, SID)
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


@pytest.mark.parametrize("windows", [False, True])
def test_the_command_printed_in_a_letter_reaches_the_room_that_asked_and_no_other(skill, seam, masker, monkeypatch,
                                                                                  tmp_path, windows):
    """Real letters: the command each prints is run by this installation's CLI in the folder where the chat works,
    through the command door into real rooms; the transport and the way to the server are doubles. That folder is
    another Project's, or two Projects share it, and the one that asked may have none."""
    from ouroboros import cli, dialogue_store, packaged_cli, projects_registry
    from ouroboros.gateway import control
    from supervisor import message_bus

    root, theirs, shared = tmp_path / "data", tmp_path / "their repo", tmp_path / "shared repo"
    for folder in (root, theirs, shared):
        folder.mkdir()
    rooms = {None: 1}
    for name, folder in (("loose", ""), ("theirs", theirs), ("pair-a", shared), ("pair-b", shared)):
        rooms[name] = projects_registry.create_project(root, name, working_dir=str(folder))["chat_id"]
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = lambda frame: None
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(packaged_cli, "installed_command", lambda: ["ouroboros"])
    monkeypatch.setattr(skill.common, "windows", lambda: windows)
    place, receipts, letters = {}, [], _codex_chat(skill, monkeypatch)
    service = _service(skill, room=lambda task_id: place, installation=str(root))

    def ask(asking, folder, ctx=None):
        """The signature of a letter that the room ``asking`` sends to a new chat working in ``folder``."""
        place.clear()
        place.update(asking)
        monkeypatch.setattr(skill.codex, "target", lambda session_id: (
            {"cwd": str(folder), "name": "Example chat", "watermark": {"thread": session_id}}, "", ""))
        out = service.send(ctx or _ctx(), "codex", f"{SID[:-4]}{len(letters):04}", ASK, 0, delivery="next_turn")
        assert out["status"] == skill.common.DELIVERED_WAITING and letters[-1].endswith(ASK), out
        return letters[-1].splitlines()[1]

    def post(method, path, body):
        async def read():
            return body

        app = SimpleNamespace(state=SimpleNamespace(drive_root=root))
        answer = asyncio.run(control.api_command(SimpleNamespace(app=app, json=read)))
        if answer.status_code != 200:
            raise cli.CLIError(json.loads(answer.body)["reason_code"])
        return json.loads(answer.body)

    def run(signature, folder):
        words = (signature.split("standard input: ", 1)[1].split(" (or --text-file", 1)[0] if windows else
                 signature.split("run: ", 1)[1].rsplit(")", 1)[0].replace("<message>", ANSWER))
        monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(ANSWER.encode("utf-8"))))
        monkeypatch.chdir(folder)
        args = cli.build_parser().parse_args(shlex.split(words)[1:])
        assert args.func(args) == 0
        return receipts.pop()

    monkeypatch.setattr(cli, "_print_json", receipts.append)
    monkeypatch.setattr(cli, "_note_destination",
                        lambda args, named: SimpleNamespace(request=post) if named[0] == str(root) else None)
    for asking, folder, project in (({"project_id": "loose", "incarnation": "i1"}, theirs, "loose"),
                                    ({"project_id": "pair-b", "incarnation": "i1"}, shared, "pair-b"),
                                    ({"chat_id": 1}, theirs, None)):
        receipt = run(ask(asking, folder), folder)
        assert (receipt["project_id"], receipt["chat_id"]) == (project, rooms[project])
    saved = dialogue_store.rooms(root)
    assert {room["chat_id"] for room in saved} == {rooms["loose"], rooms["pair-b"], 1}

    late = [ask({"project_id": name, "incarnation": "i1"}, theirs) for name in ("loose", "pair-a")]
    projects_registry.update_project(root, "loose", closed={"at": PAST, "by": "owner", "note": "done"})
    projects_registry.begin_project_deletion(root, "pair-a")
    assert projects_registry.delete_project(root, "pair-a")
    for signature in late:  # one room closed since, one deleted: refused, and no row is saved there or in Main
        with pytest.raises(cli.CLIError, match="project_closed"):
            run(signature, theirs)
    assert dialogue_store.rooms(root) == saved
    for elsewhere in (_ctx(), _ctx(chat_id=5550001)):  # work without a room, another conversation: no note gets there
        assert "chat send" not in ask({}, theirs, elsewhere)


def test_a_letter_is_read_only_in_the_room_that_sent_it(skill, seam, masker, monkeypatch):
    project = {"project_id": "p1", "incarnation": "i1"}
    places = {"abcd1234": project, "ef567890": dict(project), "main0000": {"chat_id": 1},
              "moved000": {"project_id": "p1", "incarnation": "i2"}, "hidden00": {}}
    service = _service(skill, room=lambda task_id: places[task_id])
    c, store = skill.common, skill.store
    letter = _letter(service, skill, "codex", SID, return_to=project, room="Example project")
    kept = service.outbox.transition(letter, state=store.REPLIED, status=c.DELIVERED_REPLIED, reply_text=ANSWER,
                                     delivered_by="kept_for_read", proof=c.REPLY_PROOFS["codex"])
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


@pytest.mark.parametrize("program, legacy_proof", [
    ("codex", None), ("codex", "turn"), ("cursor", "turn"), ("cursor", "cursor_sole_input_v1"),
    ("claude_code", "turn"), ("antigravity", "turn"),
])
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
    current = skill.common.REPLY_PROOFS
    for corr_id, proof in ((old, legacy_proof), (good, current[program]), (other, current["antigravity"])):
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


@pytest.mark.parametrize("program", ["codex", "cursor", "claude_code", "antigravity"])
def test_an_old_shared_answer_never_becomes_an_inline_or_late_reply(skill, seam, monkeypatch, program):
    store, c, posted = skill.store, skill.common, []
    project = {"project_id": "p1", "incarnation": "i1"}
    service = _service(skill, room=lambda task: project if task == "abcd1234" else {"chat_id": 1},
                       late_result=lambda report: posted.append(report) or (200, {"ok": True}))
    monkeypatch.setattr(getattr(skill, program), "read", lambda sid, last_n: {"turns": []})
    letter = _letter(service, skill, program, SID, return_to=project, call_ref="ref-old")
    old = service.outbox.transition(letter, state=store.POSTING, carrier="watcher", proof="turn",
                                    status=c.DELIVERED_REPLIED, reply_text=ANSWER,
                                    late_report={"report_id": letter, "text": ANSWER, "label": "old reply"})
    for ctx in (_ctx(project_id="p1"), _ctx("other-room")):
        visible = service.read(correlation_id=letter, ctx=ctx)
        assert visible["correlation"]["status"] == c.REPLY_AMBIGUOUS and ANSWER not in json.dumps(visible)
    assert skill.reports.answered(old)["status"] == c.REPLY_AMBIGUOUS and service.outbox.get(letter) == old
    held = service._check(old, carrier="watcher")
    assert posted == [] and held["state"] == store.FAILED and held["unproved"]["reply_text"] == ANSWER
    assert held["unproved"]["late_report"] == old["late_report"] and held["unproved"]["proof"] == "turn"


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
                          (store._STEER_SCAN, ("codex", SID, "new-body", skill.codex._LOOKS)),
                          (store._CODEX_HOLDER_SQL, {"sid": SID, "body": "new-body", "turn": "turn-2",
                              "lifecycle": "busy", "boundary": 100, "path": "rollout.jsonl",
                              "workspace": "/example/project", "source": "vscode", "file_id": "[1,2]",
                              "now": store.now_iso(), "steer": True, "successor": True, "defer": False})):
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


def test_watcher_opens_after_panic_and_hands_off_to_codex_with_a_full_default_pool(skill, monkeypatch):
    service = skill.service.Service(skill.state)
    inbox = skill.codex_inbox
    gate, opened = threading.Event(), threading.Event()
    registered, checks = [], []

    async def listen(*args, **kwargs):
        return SimpleNamespace(sockets=[SimpleNamespace(getsockname=lambda: ("test", 1))], close=lambda: None)

    def host_ok():
        # Panic during _start. The very next idle pass has to open the epoch.
        checks.append(threading.get_ident())
        return len(checks) > 1

    publish = service._publish
    monkeypatch.setattr(service, "_publish", lambda: publish() or opened.set())
    monkeypatch.setattr(service, "_repair", lambda *_: None)
    monkeypatch.setattr(service, "_host_ok", host_ok)
    monkeypatch.setattr(asyncio, "start_server", listen)
    monkeypatch.setattr(inbox.inbox, "supported", lambda: True)
    monkeypatch.setattr(inbox.Inbox, "_open_registration", lambda _: registered.append(threading.get_ident()))
    monkeypatch.setattr(inbox.Inbox, "_registered", lambda *_: True)
    monkeypatch.setattr(inbox._Socket, "open", lambda *_: True)
    monkeypatch.setattr(skill.codex, "active_offer_turn", lambda _: True)

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        started = asyncio.Event()

        def occupy():
            loop.call_soon_threadsafe(started.set)
            gate.wait(10)

        busy = loop.run_in_executor(None, occupy)
        await started.wait()
        peers = asyncio.Queue()
        monkeypatch.setattr(loop, "sock_accept", lambda _: peers.get())
        watcher = asyncio.create_task(service.watch_forever())
        try:
            with ThreadPoolExecutor(max_workers=1) as probe:
                assert await loop.run_in_executor(probe, opened.wait, 2)
            assert registered and service.epoch
            text = "[Message from Ouroboros · room: synthetic] hello"
            ref = _letter(service, skill, codex_offer=True,
                          pre_send_watermark={"steer_turn_id": TURN, "letter_sha256": skill.common.letter_digest(text)})
            offers = service._codex_inbox
            request = {"epoch": service.epoch, "corr_id": ref, "text": text}
            assert (await asyncio.wait_for(offers.accept(request, service.secret), 2))["ok"]
            for op, seconds in (("notice", inbox.inbox.NOTICE_SECONDS), ("read", inbox.inbox.READ_SECONDS)):
                client, peer = socket.socketpair()
                with client:
                    client.setblocking(False)
                    peers.put_nowait((peer, None))
                    control = {"op": op, "address": [SID, TURN], "remaining_seconds": seconds}
                    await loop.sock_sendall(client, (json.dumps(control) + "\n").encode())
                    response = await inbox._control(client, time.monotonic() + seconds)
                    assert response == ({"available": True} if op == "notice" else {"text": text})
                    if op == "read":
                        await loop.sock_sendall(client, b'{"ack":true}\n')
            await asyncio.wait_for(asyncio.shield(offers.tasks[ref]), 2)
            assert service.outbox.get(ref)["state"] == skill.store.STEERED
            assert threading.get_ident() not in registered + checks and not busy.done()
        finally:
            gate.set()
            watcher.cancel()
            with pytest.raises(asyncio.CancelledError):
                await watcher
            await busy

    asyncio.run(run())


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
    for status in ("ok", c.DELIVERED_REPLIED, c.DELIVERED_STEERED, c.DELIVERED_WAITING,
                   c.QUEUED_NEXT_TURN, c.QUEUED_HELD):
        assert json.loads(answer({"status": status})) == {"status": status}


# -- Send intent, placement and return across adapters -------------------------------------------------------

@pytest.fixture
def delivery_skill(skill, codex_carrier, monkeypatch):
    from ouroboros import packaged_cli

    monkeypatch.setattr(packaged_cli, "installed_command", lambda: ["ouroboros"])
    monkeypatch.setattr(skill.common, "redact", lambda text, *a, **kw: str(text))
    monkeypatch.setattr(skill.connect, "settings", lambda *a: {"auto_connect": True})
    monkeypatch.setattr(skill.connect, "run_action", _unexpected)
    # A regressed route must fail rather than reaching a real client.
    for adapter in (skill.antigravity, skill.claude_code, skill.codex, skill.cursor):
        for name in ("target", "send", "progress"):
            monkeypatch.setattr(adapter, name, _unexpected)
        monkeypatch.setattr(adapter, "read", lambda *a, **kw: {"turns": []})
    for name in ("live_target", "deliver", "reconcile_queue"):
        monkeypatch.setattr(skill.codex, name, _unexpected)
    monkeypatch.setattr(skill.cursor, "local_session", _unexpected)
    monkeypatch.setattr(skill.codex, "observe_take", lambda record: False)
    skill.sender = SimpleNamespace(task_id="sender", current_chat_id=1, call_ref="0a" * 16)
    return skill


def _codex(skill, monkeypatch, *, wire, queue=_unexpected):
    target_modes, live, reconciled = [], [], []
    row = {"id": SID, "observed": "busy", "watermark": {"offset": 27, "thread": SID}}

    def target(sid, *, for_live=False):
        assert sid == SID
        target_modes.append(for_live)
        return row, "", ""

    def live_target(candidate):
        assert candidate is row
        live.append(candidate)
        return {**candidate, "steer_turn_id": DELIVERY_TURN}, "", ""

    monkeypatch.setattr(skill.codex, "target", target)
    monkeypatch.setattr(skill.codex, "live_target", live_target)
    monkeypatch.setattr(skill.codex_inbox, "_handoff", wire)
    monkeypatch.setattr(skill.codex, "deliver", queue)

    def reconcile(box, sid, *, steer_body_sha256=None):
        reconciled.append((sid, steer_body_sha256))

    monkeypatch.setattr(skill.codex, "reconcile_queue", reconcile)
    return target_modes, live, reconciled


def _ack(skill, svc, ref, status):
    c = skill.common
    svc.outbox.transition(ref, states={skill.store.PENDING_SEND}, state=skill.store.WAITING,
                          authority_epoch=DELIVERY_EPOCH, status=c.SENT_UNCONFIRMED, transport_status=c.SENT_UNCONFIRMED)
    assert skill.codex_inbox._settle(svc, ref, DELIVERY_EPOCH, status)
    return c.OFFERED_CURRENT_TURN


@pytest.mark.parametrize("program, options, refusal", [
    ("codex", {"delivery": "later"}, "failed"),
    ("codex", {"delivery": "Next_turn"}, "failed"),
    ("codex", {"delivery": None}, "failed"),
    ("codex", {"delivery": ["next_turn"]}, "failed"),
    ("codex", {"current_turn_only": "false"}, "failed"),
    ("codex", {"current_turn_only": True, "delivery": "next_turn"}, "failed"),
    ("codex", {"cursor_send_now_for": DELIVERY_TURN, "delivery": "next_turn"}, "failed"),
    ("cursor", {"cursor_send_now_for": DELIVERY_TURN, "delivery": "next_turn"}, "failed"),
    ("codex", {"cursor_send_now_for": DELIVERY_TURN}, "failed"),
    ("claude_code", {"delivery": "next_turn"}, "failed"),
    ("antigravity", {"delivery": "next_turn"}, "failed"),
    *[(p, {"current_turn_only": True}, "current_turn_unavailable")
      for p in ("cursor", "claude_code", "antigravity")],
])
def test_registered_send_refusals_precede_even_the_correlation_lookup(delivery_skill, monkeypatch, program, options, refusal):
    svc, send = _registered_send(delivery_skill, monkeypatch)
    if refusal == "failed":
        monkeypatch.setattr(svc, "_may_act", _unexpected)
    monkeypatch.setattr(svc.outbox, "get", _unexpected)
    monkeypatch.setattr(svc, "_origin", _unexpected)
    out = send(CORRECTION, program=program, call_ref="fixture-refused", **options,
               reply_to_correlation_id="dag-0123456789ab")
    assert (out["ok"], out["status"], out["late_answer"]) == (False, refusal, None)
    assert not svc.outbox.db.exists()


@pytest.mark.parametrize("options", [{}, {"delivery": "now"}, {"current_turn_only": False},
                                     {"current_turn_only": None}, {"current_turn_only": True}])
def test_default_now_steers_past_confirmed_queue_without_moving_it(delivery_skill, monkeypatch, options):
    c, st = delivery_skill.common, delivery_skill.store
    svc = delivery_skill.service.Service(delivery_skill.state, late_result=_unexpected)
    queued, sent = [], []

    def queue(row, letter, *, delivery):
        assert delivery == "next_turn"
        queued.append(letter)
        return {"status": c.QUEUED_NEXT_TURN, "detail": "queued", "native_message_id": "first-in-queue"}

    def wire(root, ref, letter, may_act, deadline):
        assert root == svc.state_dir and may_act()
        pending, = svc.outbox.pending()
        assert pending["corr_id"] == ref and pending["pre_send_watermark"]["steer_turn_id"] == DELIVERY_TURN
        sent.append(letter)
        return _ack(delivery_skill, svc, ref, c.DELIVERED_STEERED)

    target_modes, live, reconciled = _codex(delivery_skill, monkeypatch, wire=wire, queue=queue)
    earlier = svc.send(delivery_skill.sender, "codex", SID, "This can wait.", wait_sec=0, delivery="next_turn")
    saved = svc.outbox.get(earlier["correlation_id"])
    assert earlier["status"] == c.QUEUED_NEXT_TURN and saved["state"] == st.WAITING
    result = json.loads(delivery_skill.plugin._answer(svc.send(delivery_skill.sender, "codex", SID, CORRECTION, **options)))
    assert result["status"] == c.DELIVERED_STEERED and result.get("ok") is not False
    assert result["letter_taken"] is True and result["turn_id"] == DELIVERY_TURN and result["turn_effect"] == "steered"
    assert result["reply_status"] == "not_separate"
    assert result["late_answer"] is None and "watched_until" not in result and "reply_text" not in result
    record = svc.outbox.get(result["correlation_id"])
    assert (record["state"], record["lease"]) == (st.STEERED, 0)
    assert "sent_message_id" not in record["pre_send_watermark"]  # this receiver has no native queue entry
    readback = svc.read(correlation_id=result["correlation_id"], ctx=delivery_skill.sender)["correlation"]
    assert {key: readback[key] for key in ("status", "turn_effect", "reply_status", "letter_taken")} == {
        key: result[key] for key in ("status", "turn_effect", "reply_status", "letter_taken")}
    assert svc.outbox.active() == [saved]
    assert len(queued) == len(sent) == 1 and sent[0].endswith(CORRECTION)
    assert "Sent by Ouroboros, not typed directly by the user" in sent[0]
    assert target_modes == [False, True] and len(live) == 1
    assert reconciled == [(SID, None), (SID, c.letter_digest(CORRECTION))]
    assert not svc.outbox.queue_holders(SID, 1, steer_body_sha256=c.letter_digest(CORRECTION))
    assert svc.send(delivery_skill.sender, "codex", SID, "Second deferred letter", wait_sec=0, delivery="next_turn")["status"] == c.FAILED
    assert len(queued) == 1 and svc.outbox.get(earlier["correlation_id"]) == saved


@pytest.mark.parametrize("route", ["steer", "next_turn"])
@pytest.mark.parametrize("when", ["same_turn", "new_turn", "expired"])
@pytest.mark.parametrize("same_body", [True, False])
def test_a_settled_codex_offer_stops_holding_different_letters_outside_its_turn(delivery_skill, route, when, same_body):
    c, st = delivery_skill.common, delivery_skill.store
    outbox = delivery_skill.service.Service(delivery_skill.state).outbox
    old = outbox.begin(check_queue=True, program="codex", session_id=SID, body_sha256="original",
                       codex_offer=True, pre_send_watermark={"steer_turn_id": DELIVERY_TURN},
                       expires_at="2000-01-01T00:00:00+00:00" if when == "expired" else "2999-01-01T00:00:00+00:00")
    ended = outbox.transition(old["corr_id"], state=st.UNKNOWN, status=c.SENT_UNCONFIRMED,
                              transport_status=c.SENT_UNCONFIRMED)
    turn = "turn-b" if when == "new_turn" else DELIVERY_TURN
    mark = {"steer_turn_id": turn} if route == "steer" else {"live_turn_id": turn}
    recipient = outbox.begin(check_queue=True, program="codex", session_id=SID, pre_send_watermark=mark,
                             delivery=c.SEND_NOW if route == "steer" else c.NEXT_TURN,
                             body_sha256="original" if same_body else "different")
    # Neither type of ID alone proves a new turn. Registered sends with lifecycle evidence are covered separately.
    assert (recipient["corr_id"] == old["corr_id"]) is (same_body or when != "expired")
    assert outbox.get(old["corr_id"]) == ended


def test_unconfirmed_direct_holds_both_roads_without_replay_or_reply(delivery_skill, monkeypatch):
    c = delivery_skill.common
    sent = []

    def wire(root, ref, text, may_act, deadline):
        sent.append(text)
        return _ack(delivery_skill, svc, ref, c.SENT_UNCONFIRMED)

    _codex(delivery_skill, monkeypatch, wire=wire)
    svc = delivery_skill.service.Service(delivery_skill.state, late_result=_unexpected)
    first = svc.send(delivery_skill.sender, "codex", SID, CORRECTION, wait_sec=0)
    assert first["status"] == c.SENT_UNCONFIRMED
    corr = first["correlation_id"]
    for delivery in ("now", "next_turn"):
        assert svc.send(delivery_skill.sender, "codex", SID, "Later letter", wait_sec=0, delivery=delivery)["status"] == c.FAILED
    assert len(sent) == 1 and svc.outbox.get(corr)["pre_send_watermark"]["steer_turn_id"] == DELIVERY_TURN
    # Even a separate answer the passive reader thinks it found does not belong to an active-turn-only send.
    monkeypatch.setattr(delivery_skill.codex, "progress", lambda mark, *a: ("replied", DELIVERY_ANSWER, mark))
    observed = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert observed["offer_status"] == "unknown" and DELIVERY_ANSWER not in json.dumps(observed)
    assert svc.outbox.get(corr)["state"] == delivery_skill.store.UNKNOWN
    assert svc.send(delivery_skill.sender, "codex", SID, "Again", wait_sec=0)["status"] == c.FAILED and len(sent) == 1


@pytest.mark.parametrize("wait, elapsed", [(0, 1), (25, 1), (90, 96)])
def test_codex_offer_has_a_tool_deadline_separate_from_wait_and_watch(delivery_skill, monkeypatch, wait, elapsed):
    c, svc = delivery_skill.common, delivery_skill.service.Service(delivery_skill.state)
    clock, calls = [0.0], []
    monkeypatch.setattr(delivery_skill.service, "time", SimpleNamespace(monotonic=lambda: clock[0],
                                                               time=delivery_skill.service.time.time, sleep=_unexpected))

    def wire(root, ref, text, may_act, deadline):
        calls.append(text)
        assert root == svc.state_dir and may_act() and deadline == 105
        assert svc.outbox.get(ref)["pre_send_watermark"]["steer_turn_id"] == DELIVERY_TURN
        return c.CURRENT_TURN_UNAVAILABLE

    _codex(delivery_skill, monkeypatch, wire=wire)
    original = delivery_skill.codex.live_target

    def lookup(row):
        clock[0] += elapsed
        return original(row)

    monkeypatch.setattr(delivery_skill.codex, "live_target", lookup)
    result = svc.send(delivery_skill.sender, "codex", SID, CORRECTION, wait_sec=wait)
    assert result["status"] == c.CURRENT_TURN_UNAVAILABLE and len(calls) == 1
    assert result["late_answer"] is None and not svc.outbox.active()
    record = svc.outbox.get(result["correlation_id"])
    assert not {"state_dir", "offer_timeout"} & (record.keys() | record["pre_send_watermark"].keys())


@pytest.mark.parametrize("evidence, wait, wanted, reply_status", [
    ("take", 2, "delivered_waiting", "pending"),
    ("answer", 2, "delivered_replied", "replied"),
    ("shared", 2, "reply_ambiguous", "ambiguous"),
    ("no_text", 2, "failed", "unavailable"),
    ("mirrored", 2, "queued_next_turn", "unknown"),  # no reply is owed by a chat that took nothing yet
    ("late", 0, "queued_next_turn", "unknown"),
])
def test_codex_deferred_letter_needs_exact_native_input_and_keeps_late_watch(
        codex_now, monkeypatch, evidence, wait, wanted, reply_status):
    skill = codex_now
    c, st, path = skill.common, skill.store, skill.log
    sent, reports, clock = [], [], [0.0]

    def log(kind, **payload):
        with path.open("a", encoding="utf-8") as target:
            target.write(json.dumps({"type": "event_msg", "payload": {"type": kind, **payload}}) + "\n")

    log("task_complete", turn_id="previous-turn", thread_id=SID, last_agent_message="Unrelated final.")

    def took(*, finish=False):
        log("user_message", turn_id=DELIVERY_TURN, thread_id=SID, message=sent[0])
        if finish:
            log("task_complete", turn_id=DELIVERY_TURN, thread_id=SID, last_agent_message=DELIVERY_ANSWER)

    def queue(argv, **kwargs):
        text = argv[-1]
        sent.append(text)
        log("task_started", turn_id=DELIVERY_TURN, thread_id=SID, turn_attribution={"turn_trigger": "queue"})
        if evidence == "mirrored":
            with path.open("a", encoding="utf-8") as target:
                target.write(json.dumps({"type": "response_item", "payload": {
                    "type": "message", "role": "user", "content": text}}) + "\n")
        return subprocess.CompletedProcess(argv, 0, f"Queued message m-idle for thread {SID}.\n", "")

    def tick(seconds):
        clock[0] += seconds
        if clock[0] == 1.0 and evidence in ("take", "answer", "shared", "no_text"):
            took(finish=evidence == "answer")
            if evidence == "shared":
                log("user_message", turn_id=DELIVERY_TURN, thread_id=SID, message="A distinct input")
                log("task_complete", turn_id=DELIVERY_TURN, thread_id=SID, last_agent_message=DELIVERY_ANSWER)
            if evidence == "no_text":
                log("task_complete", turn_id=DELIVERY_TURN, thread_id=SID, last_agent_message="")

    monkeypatch.setattr(skill.codex, "send", lambda row, text, *, delivery: skill.native_send(
        row, text, run=queue, delivery=delivery))
    monkeypatch.setattr(skill.service, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time, sleep=tick))
    svc, send = _registered_send(skill, monkeypatch)
    svc.late_result = lambda report: (reports.append(report) or 200, {"ok": True})
    sender = SimpleNamespace(task_id="sender", current_chat_id=1, call_ref="fixture-call")

    result = send(CORRECTION, wait_sec=wait, call_ref=sender.call_ref, delivery="next_turn")
    assert len(sent) == 1 and sent[0].endswith(CORRECTION)
    assert (result["status"], result["reply_status"], result["native_message_id"], result["initial_thread_state"]) == (
        wanted, reply_status, "m-idle", "idle")
    ref = result["correlation_id"]
    assert (result.get("letter_taken") is True) == (evidence in ("take", "answer", "shared", "no_text"))
    if result.get("letter_taken"):
        assert "has not confirmed a take" not in result.get("detail", "")
    else:
        assert "has not confirmed a take" in result["detail"] and result["letter_fate"] == "queued"
    assert not reports
    if evidence == "answer":
        assert result["late_answer"]["text"] == DELIVERY_ANSWER
        assert svc.outbox.get(ref)["state"] == st.POSTING
    else:
        assert result["late_answer"] is None and "reply_text" not in result
    if evidence not in ("mirrored", "late"):
        return

    assert clock[0] == wait  # a receipt alone does not end the observation window early
    assert result.get("ok") is not False and "placement_status" not in result and "missed_now" not in result
    assert "watched_until" in result
    saved = svc.outbox.get(ref)
    assert (saved["state"], saved["carrier"]) == (st.WAITING, "watcher")
    reading = svc.read(correlation_id=ref, ctx=sender)["correlation"]
    assert reading["status"] == c.QUEUED_NEXT_TURN and reading["reply_status"] == "unknown"
    assert send("Another letter", delivery="next_turn")["status"] == c.FAILED and len(sent) == 1
    if evidence == "late":
        took(finish=True)
        assert svc._check(svc.outbox.get(ref), carrier="watcher")["state"] == st.REPLIED
        report, = reports
        assert report["report_id"] == ref and report["text"] == DELIVERY_ANSWER
        assert "missed" not in report["label"]
        readback = svc.read(correlation_id=ref, ctx=sender)["correlation"]
        assert readback["status"] == c.DELIVERED_REPLIED and "placement_status" not in readback


@pytest.mark.parametrize("roads", [(False, False), (True, True), (False, True)])
def test_codex_pending_reservations_exclude_every_competing_road(delivery_skill, roads):
    box = delivery_skill.service.Service(delivery_skill.state).outbox
    assert box.get("not-present") is None  # create the test store before racing reservations, not schema startup
    ready = Barrier(2, timeout=5)

    def reserve(i):
        ready.wait()
        return box.begin(check_queue=True, program="codex", session_id=SID, corr_id=f"dag-attempt-{i}",
                         pre_send_watermark={"steer_turn_id": DELIVERY_TURN} if roads[i] else {})["corr_id"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        refs = list(executor.map(reserve, range(2)))
    assert refs[0] == refs[1] and len(box.pending()) == 1
    box.recover(now=box.get(refs[0])["created"] + delivery_skill.store.RECOVER_SEC + 1)
    assert box.get(refs[0])["state"] == delivery_skill.store.UNKNOWN
    assert box.begin(check_queue=True, program="codex", session_id=SID,
                     pre_send_watermark={"steer_turn_id": DELIVERY_TURN})["corr_id"] == refs[0]


def test_strict_requires_a_bound_turn_and_checks_stop_before_transport(delivery_skill, monkeypatch):
    c, st = delivery_skill.common, delivery_skill.store
    _codex(delivery_skill, monkeypatch, wire=_unexpected)
    stop = False
    svc = delivery_skill.service.Service(delivery_skill.state, stop_state=lambda: {"status": "stop" if stop else "continue"})
    live_target = delivery_skill.codex.live_target
    monkeypatch.setattr(delivery_skill.codex, "live_target", lambda row, **kw: (row, "", ""))
    for options in ({}, {"current_turn_only": True}):
        refusal = svc.send(delivery_skill.sender, "codex", SID, CORRECTION, **options)
        assert (refusal["status"], refusal["session_id"]) == (c.CURRENT_TURN_UNAVAILABLE, SID)
    assert not svc.outbox.db.exists()
    monkeypatch.setattr(delivery_skill.codex, "live_target", live_target)
    begin = svc.outbox.begin

    def reserve_then_stop(**kwargs):
        nonlocal stop
        result = begin(**kwargs)
        stop = True
        return result

    monkeypatch.setattr(svc.outbox, "begin", reserve_then_stop)
    report = svc.send(delivery_skill.sender, "codex", SID, CORRECTION, current_turn_only=True)
    assert report["status"] == c.FAILED and "before sending" in report["detail"]
    assert svc.outbox.get(report["correlation_id"])["state"] == st.FAILED
    assert not svc.outbox.active() and not svc.outbox.flag.exists()


@pytest.mark.parametrize("sent_status", ["delivered_waiting", "queued_next_turn"])
def test_cursor_queue_mode_is_not_placement_and_a_proven_late_reply_keeps_its_qualification(
        delivery_skill, monkeypatch, sent_status):
    from ouroboros.extension_late_result import report_input

    c, cu = delivery_skill.common, delivery_skill.cursor
    missed = sent_status == c.QUEUED_NEXT_TURN
    sent, reports = [], []
    monkeypatch.setattr(cu, "target", lambda sid, turn: ({"sessionId": sid}, "", ""))
    monkeypatch.setattr(cu, "watermark", lambda row: {})

    def wire(row, letter, *, now_for, may_act):
        assert row["sessionId"] == SID and now_for == (DELIVERY_TURN if missed else "") and may_act()
        sent.append(letter)
        return sent_status, "physical placement", False, {"turn_id": "new-turn", "message_id": "message",
            "mark": {"took": not missed}, "receipt": {"delivered_as": c.QUEUE_DELIVERY}}

    monkeypatch.setattr(cu, "send", wire)

    def return_to_sender(report):
        report_input(report)  # validate this exact label and attributed text as the real recipient reads them
        reports.append(report)
        return 200, {"ok": True}

    svc = delivery_skill.service.Service(delivery_skill.state, late_result=return_to_sender)
    result = json.loads(delivery_skill.plugin._answer(svc.send(delivery_skill.sender, "cursor", SID, CORRECTION, wait_sec=0,
                                                      cursor_send_now_for=DELIVERY_TURN if missed else None)))
    assert result["delivered_as"] == c.QUEUE_DELIVERY
    assert result["status"] == (c.MISSED_NOW if missed else c.DELIVERED_WAITING)
    if missed:
        assert result["placement_status"] == c.QUEUED_NEXT_TURN
    assert (result.get("ok") is False) is missed and ("missed_now" in result) is missed
    assert (result["letter_fate"], result["reply_status"], result["turn_effect"]) == (
        ("queued", "unknown", "queued") if missed else ("taken", "pending", "unknown"))
    assert result["late_answer"] is None and not reports
    corr = result["correlation_id"]
    assert svc.outbox.get(corr)["transport_status"] == sent_status
    assert svc.send(delivery_skill.sender, "cursor", SID, "Second letter", wait_sec=0)["status"] == c.FAILED and len(sent) == 1
    monkeypatch.setattr(cu, "progress", lambda sid, mark, corr_id: ("replied", DELIVERY_ANSWER, {**mark, "took": True}))
    after = svc._check(svc.outbox.get(corr), carrier="watcher")
    proof, = reports
    assert proof["call_ref"] == delivery_skill.sender.call_ref and proof["report_id"] == corr and proof["text"] == DELIVERY_ANSWER
    assert ("missed requested timing" in proof["label"]) is missed
    assert after["state"] == delivery_skill.store.REPLIED and after["proof"] == c.CURSOR_REPLY_PROOF
    readback = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert readback["status"] == (c.MISSED_NOW if missed else c.DELIVERED_REPLIED)
    assert readback["reply_status"] == "replied" and readback["letter_taken"] is True
    if missed:
        assert readback["placement_status"] == c.DELIVERED_REPLIED
    foreign = SimpleNamespace(task_id="other", current_chat_id=2)
    assert DELIVERY_ANSWER not in json.dumps(svc.read(correlation_id=corr, ctx=foreign))


def _peer_channel(skill, monkeypatch, service, program):
    adapter = skill.claude_code if program == "claude_code" else skill.antigravity
    row = {"canonical": "fixture-profile", "authority_epoch": DELIVERY_EPOCH}
    monkeypatch.setattr(skill.claude_code, "target", lambda *a, **kw: (row, "", ""))
    monkeypatch.setattr(service, "_antigravity_target", lambda *a, **kw: (row, "", ""))
    monkeypatch.setattr(service, "_admit", lambda *a, **kw: None)
    monkeypatch.setattr(adapter, "watermark", lambda row: {})
    return adapter


@pytest.mark.parametrize("program, observed", [("claude_code", "steered"), ("antigravity", "ambiguous")])
@pytest.mark.parametrize("in_time", [True, False])
def test_peer_now_only_claims_a_take_with_native_evidence(delivery_skill, monkeypatch, program, observed, in_time):
    c = delivery_skill.common
    svc = delivery_skill.service.Service(delivery_skill.state, late_result=_unexpected)
    adapter = _peer_channel(delivery_skill, monkeypatch, svc, program)
    sends, ticks, looks = [], [0.0], []
    monkeypatch.setattr(adapter, "send", lambda row, text, **kw:
                        sends.append(text) or (c.DELIVERED_WAITING, "the carrier accepted the letter"))
    monkeypatch.setattr(delivery_skill.service, "time", SimpleNamespace(monotonic=lambda: ticks[0],
                        time=delivery_skill.service.time.time, sleep=lambda sec: ticks.__setitem__(0, ticks[0] + sec)))
    effect = "steered" if observed == "steered" else "unknown"
    expected = c.DELIVERED_STEERED if observed == "steered" else c.REPLY_AMBIGUOUS
    reply_status = "not_separate" if observed == "steered" else "ambiguous"

    def progress(mark, *_):
        looks.append(ticks[0])
        if in_time or ticks[0] > 2:
            return observed, None, {**mark, "took": True, "turn_effect": effect}
        return "queued", None, mark  # the adapter saw no exact consumption; it did not see a queue entry

    monkeypatch.setattr(adapter, "progress", progress)
    initial = json.loads(delivery_skill.plugin._answer(svc.send(delivery_skill.sender, program, SID, CORRECTION, wait_sec=2)))
    corr = initial["correlation_id"]
    saved = svc.outbox.get(corr)
    assert saved["transport_status"] == c.DELIVERED_WAITING and initial["late_answer"] is None
    if in_time:
        assert (initial["status"], initial["turn_effect"], initial["reply_status"], initial["letter_taken"]) == (
            expected, effect, reply_status, True)
        assert "missed_now" not in initial and looks == [1.0]
    else:
        assert (initial["ok"], initial["status"], initial["placement_status"], initial["turn_effect"]) == (
            False, c.MISSED_NOW, c.SENT_UNCONFIRMED, "unknown")
        assert (initial["letter_fate"], initial["reply_status"]) == ("unconfirmed", "unknown")
        assert "letter_taken" not in initial
        assert delivery_skill.reports._NEXT["unconfirmed"] in initial["guidance"]
        assert delivery_skill.reports._READ_ON in initial["guidance"] and looks == [1.0, 2.0]
        assert (saved["state"], saved["carrier"], saved["missed_now"]) == (delivery_skill.store.WAITING, "watcher", True)
        pending = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
        assert pending["observed"] == "unconfirmed" and pending["placement_status"] == c.SENT_UNCONFIRMED
        assert pending["turn_effect"] == "unknown" and "letter_taken" not in pending
        ticks[0] += 1.0
        before = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
        assert before["observed"] == observed and before["letter_taken"]
        assert before["reply_status"] == reply_status and before["turn_effect"] == effect
        assert (before["status"], before["placement_status"]) == (c.MISSED_NOW, expected)
        assert "last_error" not in before and svc.outbox.get(corr) == saved
        saved = svc._check(svc.outbox.get(corr), carrier="watcher")
    assert saved["status"] == expected and not saved.get("late_report") and "reply_text" not in saved
    assert len(sends) == 1 and not svc.outbox.active() and not svc.outbox.flag.exists()
    readback = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert readback["turn_effect"] == effect and readback["reply_status"] == reply_status and readback["letter_taken"]
    assert readback.get("missed_now", False) == (not in_time)


@pytest.mark.parametrize("program", ["claude_code", "antigravity"])
def test_peer_ambiguity_before_any_take_keeps_the_placement_and_records_the_timing(delivery_skill, monkeypatch, program):
    c, st = delivery_skill.common, delivery_skill.store
    svc = delivery_skill.service.Service(delivery_skill.state, late_result=_unexpected)
    adapter = _peer_channel(delivery_skill, monkeypatch, svc, program)
    monkeypatch.setattr(adapter, "send", lambda row, text, **kw: (
        c.DELIVERED_WAITING, "accepted at the recipient queue; when the chat takes it is not confirmed"))
    looks, ticks = [], [0.0]
    monkeypatch.setattr(delivery_skill.service, "time", SimpleNamespace(monotonic=lambda: ticks[0],
                        time=delivery_skill.service.time.time, sleep=lambda sec: ticks.__setitem__(0, ticks[0] + sec)))
    monkeypatch.setattr(adapter, "progress", lambda mark, *a: looks.append(ticks[0]) or ("ambiguous", None, mark))
    initial = json.loads(delivery_skill.plugin._answer(svc.send(delivery_skill.sender, program, SID, CORRECTION, wait_sec=2)))
    corr = initial["correlation_id"]
    saved = svc.outbox.get(corr)
    assert looks == [1.0] and saved["transport_status"] == c.DELIVERED_WAITING
    assert (initial["ok"], initial["status"], initial["placement_status"], initial["missed_now"]) == (
        False, c.MISSED_NOW, c.SENT_UNCONFIRMED, True)
    assert (initial["turn_effect"], initial["reply_status"], "letter_taken" in initial) == (
        "unknown", "unavailable", False)
    assert initial["late_answer"] is None
    assert (saved["state"], saved["status"], saved["missed_now"]) == (st.FAILED, c.SENT_UNCONFIRMED, True)
    assert not svc.outbox.active() and not svc.outbox.flag.exists()
    reading = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert (reading["state"], reading["status"], reading["placement_status"], reading["missed_now"]) == (
        st.FAILED, c.MISSED_NOW, c.SENT_UNCONFIRMED, True)
    assert reading["reply_status"] == "unavailable" and "letter_taken" not in reading


@pytest.mark.parametrize("program", ["claude_code", "antigravity"])
def test_an_answer_within_the_wait_carries_no_stale_acceptance_detail(delivery_skill, monkeypatch, program):
    c, st = delivery_skill.common, delivery_skill.store
    svc = delivery_skill.service.Service(delivery_skill.state, late_result=_unexpected)
    adapter = _peer_channel(delivery_skill, monkeypatch, svc, program)
    monkeypatch.setattr(adapter, "send", lambda row, text, **kw: (
        c.DELIVERED_WAITING, "accepted at the recipient queue; neither when the chat takes it nor a separate "
        "answer is confirmed"))
    ticks = [0.0]
    monkeypatch.setattr(delivery_skill.service, "time", SimpleNamespace(monotonic=lambda: ticks[0],
                        time=delivery_skill.service.time.time, sleep=lambda sec: ticks.__setitem__(0, ticks[0] + sec)))
    monkeypatch.setattr(adapter, "progress", lambda mark, *a: ("replied", DELIVERY_ANSWER, {**mark, "took": True}))
    initial = json.loads(delivery_skill.plugin._answer(svc.send(delivery_skill.sender, program, SID, CORRECTION, wait_sec=2)))
    corr = initial["correlation_id"]
    assert (initial["status"], initial["reply_status"], initial["letter_taken"], initial["turn_effect"]) == (
        c.DELIVERED_REPLIED, "replied", True, "unknown")
    assert "detail" not in initial and "accepted at the recipient queue" not in json.dumps(initial)
    assert initial["late_answer"]["text"] == DELIVERY_ANSWER and initial["late_answer"]["report_id"] == corr
    saved = svc.outbox.get(corr)
    assert (saved["state"], saved["proof"]) == (st.POSTING, c.REPLY_PROOFS[program])


@pytest.mark.parametrize("reason, status", [
    ("authentication_failed", "auth_required"), ("no_text", "failed"), ("engine_error", "failed"),
])
def test_passive_claude_interruption_matches_the_watcher(delivery_skill, monkeypatch, reason, status):
    c, st = delivery_skill.common, delivery_skill.store
    svc = delivery_skill.service.Service(delivery_skill.state, late_result=_unexpected)
    adapter = _peer_channel(delivery_skill, monkeypatch, svc, "claude_code")
    monkeypatch.setattr(adapter, "send", lambda *a, **kw: (c.SENT_UNCONFIRMED, "transport receipt lost"))
    initial = svc.send(delivery_skill.sender, "claude_code", SID, CORRECTION, wait_sec=0)
    corr = initial["correlation_id"]
    saved = svc.outbox.get(corr)
    assert (saved["status"], saved["last_error"], saved["missed_now"]) == (
        c.SENT_UNCONFIRMED, "transport receipt lost", True)
    monkeypatch.setattr(adapter, "progress", lambda mark, *a: (
        "interrupted", None, {**mark, "took": True, "turn_effect": "separate", "closed": reason}))

    passive = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert passive["observed"] == "interrupted" and svc.outbox.get(corr) == saved
    assert (passive["status"], passive["placement_status"], passive["missed_now"]) == (
        c.MISSED_NOW, status, True)
    assert (passive["letter_taken"], passive["turn_effect"], passive["reply_status"]) == (
        True, "separate", "unavailable")
    assert "observed_reply" not in passive and passive["last_error"] != saved["last_error"]
    svc.watch_once()
    closed = svc.outbox.get(corr)
    assert (closed["state"], closed["status"], closed["last_error"]) == (
        st.FAILED, status, passive["last_error"])
    assert closed["missed_now"] is True and c.letter_taken(closed)
    assert closed["transport_status"] == saved["transport_status"] and not closed.get("late_report")


@pytest.mark.parametrize("program", ["claude_code", "antigravity"])
@pytest.mark.parametrize("sender_gone", [False, True])
def test_a_late_peer_reply_keeps_the_original_missed_now_without_claiming_deferral(
        delivery_skill, monkeypatch, program, sender_gone):
    c, reports = delivery_skill.common, []
    svc = delivery_skill.service.Service(delivery_skill.state, late_result=lambda report: reports.append(report) or (200, {"ok": True}))
    adapter = _peer_channel(delivery_skill, monkeypatch, svc, program)
    monkeypatch.setattr(adapter, "send", lambda *a, **kw: (c.SENT_UNCONFIRMED, "transport receipt lost"))
    if sender_gone:
        monkeypatch.setattr(delivery_skill.service, "time", SimpleNamespace(
            time=time.time, monotonic=time.monotonic, sleep=_raises(RuntimeError("sender exited during wait"))))
        with pytest.raises(RuntimeError, match="sender exited during wait"):
            svc.send(delivery_skill.sender, program, SID, CORRECTION, wait_sec=2)
        row, = svc.outbox.active()
        assert (row["state"], row["carrier"]) == (delivery_skill.store.WAITING, "inline")
        assert not row.get("missed_now") and not c.letter_taken(row)
        corr = row["corr_id"]
        svc.outbox.transition(corr, lease=time.time() - 1)
    else:
        initial = svc.send(delivery_skill.sender, program, SID, CORRECTION, wait_sec=0)
        assert (initial["status"], initial["placement_status"], initial["late_answer"]) == (
            c.MISSED_NOW, c.SENT_UNCONFIRMED, None)
        assert initial["detail"] == "transport receipt lost"
        corr = initial["correlation_id"]
    monkeypatch.setattr(adapter, "send", _unexpected)
    monkeypatch.setattr(adapter, "progress", lambda mark, *a: ("replied", DELIVERY_ANSWER, {**mark, "took": True}))
    assert svc.watch_once() == 0
    kept = svc.outbox.get(corr)
    report, = reports
    assert report["report_id"] == corr and report["text"] == DELIVERY_ANSWER and report["call_ref"] == delivery_skill.sender.call_ref
    assert "take not confirmed within the wait" in report["label"]
    assert "missed requested timing" not in report["label"] and "deferred" not in report["label"]
    assert kept["state"] == delivery_skill.store.REPLIED and not svc.outbox.active()
    assert kept["proof"] == c.REPLY_PROOFS[program]
    seen = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert (seen["status"], seen["placement_status"], seen["reply_status"], seen["turn_effect"], seen["letter_taken"]) == (
        c.MISSED_NOW, c.DELIVERED_REPLIED, "replied", "unknown", True)


@pytest.mark.parametrize("later", ["taken", "posting", "renewed_posting"])
def test_expired_peer_handoff_rechecks_the_current_row(delivery_skill, monkeypatch, later):
    c, st = delivery_skill.common, delivery_skill.store
    svc = delivery_skill.service.Service(delivery_skill.state)
    row = svc.outbox.begin(program="claude_code", session_id=SID, delivery=c.SEND_NOW)
    corr = row["corr_id"]
    stale = svc.outbox.transition(corr, state=st.WAITING, status=c.SENT_UNCONFIRMED, lease=time.time() - 1)
    changes = ({"pre_send_watermark": {"took": True}} if later == "taken" else {"state": st.POSTING})
    if later == "renewed_posting":
        changes["lease"] = time.time() + 60
    svc.outbox.transition(corr, **changes)
    monkeypatch.setattr(svc.outbox, "active", lambda: [stale])
    monkeypatch.setattr(svc, "_check", lambda record, **kw: record)

    assert svc.watch_once() == 1
    current = svc.outbox.get(corr)
    assert not current.get("missed_now")
    assert current["carrier"] == ("inline" if later == "renewed_posting" else "watcher")


@pytest.mark.parametrize("program", ["claude_code", "antigravity"])
@pytest.mark.parametrize("edge, early_take", [("wake", False), ("commit", False), ("commit", True)])
def test_expired_peer_sender_cannot_renew_its_lease_with_a_reply(delivery_skill, monkeypatch, program, edge, early_take):
    c, st, reports, sends = delivery_skill.common, delivery_skill.store, [], []
    svc = delivery_skill.service.Service(
        delivery_skill.state, late_result=lambda report: reports.append(report) or (200, {"ok": True}))
    adapter = _peer_channel(delivery_skill, monkeypatch, svc, program)
    monkeypatch.setattr(adapter, "send", lambda row, text, **kw:
                        sends.append(text) or (c.DELIVERED_WAITING, "accepted"))
    ticks, wall = [0.0], time.time()

    def tick(seconds):
        ticks[0] += 8 if edge == "wake" else seconds  # wait=2 plus the five-second custody margin

    def progress(mark, *_):
        took = {**mark, "took": True}
        return ("running", None, took) if early_take and ticks[0] == 1 else ("replied", DELIVERY_ANSWER, took)

    monkeypatch.setattr(adapter, "progress", progress)
    monkeypatch.setattr(delivery_skill.service, "time", SimpleNamespace(
        monotonic=lambda: ticks[0], time=lambda: wall + ticks[0], sleep=tick))
    if edge == "commit":
        transition = svc.outbox.transition

        def delayed_transition(*args, **changes):
            if changes.get("by") == "inline" and changes.get("state") == st.POSTING:
                ticks[0] = 8  # the old lease expires after observing the reply, just before the CAS
            return transition(*args, **changes)

        monkeypatch.setattr(svc.outbox, "transition", delayed_transition)

    initial = svc.send(delivery_skill.sender, program, SID, CORRECTION, wait_sec=2)
    corr = initial["correlation_id"]
    saved = svc.outbox.get(corr)
    expected = c.DELIVERED_WAITING if early_take else c.MISSED_NOW
    assert initial["status"] == expected and initial["late_answer"] is None
    assert (saved["state"], saved["carrier"], saved["lease"]) == (st.WAITING, "watcher", 0)
    assert saved.get("missed_now", False) is (not early_take)
    assert c.letter_taken(saved) is early_take and not reports

    done = svc._check(saved, carrier="watcher")
    assert (done["state"], done["status"], c.letter_taken(done)) == (st.REPLIED, c.DELIVERED_REPLIED, True)
    assert done.get("missed_now", False) is (not early_take)
    report, = reports
    assert (report["report_id"], report["text"], len(sends)) == (corr, DELIVERY_ANSWER, 1)
    readback = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert readback["status"] == (c.DELIVERED_REPLIED if early_take else c.MISSED_NOW)
    assert readback["reply_status"] == "replied"


def test_claude_follow_up_uses_exact_take_after_lost_transport_receipt(delivery_skill, monkeypatch):
    c, st = delivery_skill.common, delivery_skill.store
    svc, targets, sends = delivery_skill.service.Service(delivery_skill.state), [], []
    profile = "/fixture/canonical-profile"
    row = {"canonical": profile}

    def target(sid, *, profile=""):
        targets.append((sid, profile))
        return (row, "", "") if len(targets) < 3 else (None, c.SESSION_NOT_RUNNING, "the original profile is closed")

    monkeypatch.setattr(delivery_skill.claude_code, "target", target)
    monkeypatch.setattr(delivery_skill.claude_code, "watermark", lambda row: {})
    monkeypatch.setattr(delivery_skill.claude_code, "send", lambda row, text, **kw:
                        sends.append(text) or (c.SENT_UNCONFIRMED, "transport receipt lost"))
    first = svc.send(delivery_skill.sender, "claude_code", SID, CORRECTION, wait_sec=0)["correlation_id"]

    def follow():
        return svc.send(delivery_skill.sender, "claude_code", SID, "A different correction", wait_sec=0, reply_to_correlation_id=first)

    assert follow()["reply_to"]["basis"] == "declared" and targets == [(SID, "")] and len(sends) == 1
    monkeypatch.setattr(delivery_skill.claude_code, "progress", lambda mark, *_: ("ambiguous", None, {**mark, "took": True}))
    ended = svc._check(svc.outbox.get(first), carrier="watcher")
    assert (ended["state"], ended["status"], ended["transport_status"]) == (
        st.FAILED, c.REPLY_AMBIGUOUS, c.SENT_UNCONFIRMED)
    assert follow()["reply_to"]["basis"] == "our_letter" and len(sends) == 2
    refused = follow()
    assert refused["status"] == c.SESSION_NOT_RUNNING and len(sends) == 2
    svc.outbox.transition(first, profile="")  # the take cannot authorize a throwaway unbound lookup
    assert follow()["reply_to"]["basis"] == "declared"
    assert targets == [(SID, ""), (SID, profile), (SID, profile)]  # no lookup of an identically named other profile


@pytest.mark.parametrize("case", ["waiting", "absorbed", "legacy_waiting", "legacy_expired", "legacy_foreign",
                                  "missing_session", "legacy_empty_session"])
def test_claude_follow_up_can_prove_a_distinct_question_before_poll_or_after_upgrade(skill, masker, monkeypatch, case):
    from ouroboros import packaged_cli

    cc, svc = skill.claude_code, skill.service.Service(skill.state, late_result=_unexpected)
    root, sends, looks = skill.home.resolve(), [], []
    path = root / "projects" / "-work" / f"{SID}.jsonl"
    path.parent.mkdir(parents=True)
    _append(path, {"type": "user", "sessionId": SID, "message": {"role": "user", "content": "Earlier"}})
    monkeypatch.setattr(packaged_cli, "installed_command", lambda: ["ouroboros"])
    monkeypatch.setattr(cc, "config_roots", lambda: [root])
    monkeypatch.setattr(cc, "live_sessions", lambda *_: ([{"sessionId": SID, "cwd": "/work", "status": "busy"}], ""))
    monkeypatch.setattr(cc, "carrier_unavailable", lambda *_: "")
    monkeypatch.setattr(cc, "read", lambda *a, **kw: {"turns": []})
    monkeypatch.setattr(cc, "send", lambda row, text, **kw:
                        sends.append((row["profile"], text)) or ("sent_unconfirmed", "lost receipt"))
    expired = case == "legacy_expired"
    if case.startswith("legacy"):
        mark = {"path": str(path), "offset": path.stat().st_size, **({"seen": False} if expired else {})}
        ref, signed = _legacy_letter(svc, skill, "claude_code", mark, profile=str(root))
        svc.outbox.transition(ref, carrier="watcher", lease=0, sent_at=PAST, transport_status="sent_unconfirmed",
                              state="expired" if expired else "waiting_reply", via_hook=False,
                              status="failed" if expired else "sent_unconfirmed", transport_detail="lost receipt",
                              **({"at_expiry": "unclaimed", "expires_at": PAST} if expired else {}))
    else:
        ref = svc.send(_ctx(), "claude_code", SID, ASK, wait_sec=0)["correlation_id"]
        _, signed = sends.pop()
    saved, window = svc.outbox.get(ref), cc._window
    monkeypatch.setattr(cc, "_window", lambda handle, start, end: looks.append(start) or window(handle, start, end))

    def follow(text=CORRECTION, chat=1):
        return svc.send(_ctx("later", chat), "claude_code", SID, text, wait_sec=0, reply_to_correlation_id=ref)

    origin = {"kind": "peer", "plugin": cc.COMMAND, "verifiedPeerPid": 1234, "body": signed}
    prompt = f"<cross-session-message>\n{signed}\n</cross-session-message>"
    peer = {"type": "user", "sessionId": SID, "isMeta": True, "origin": origin,
            "message": {"role": "user", "content": prompt}}
    answer = ({"type": "assistant", "sessionId": SID, "uuid": "leaf", "message": {
        "role": "assistant", "content": [{"type": "text", "text": ANSWER}], "stop_reason": "end_turn"}},
        {"type": "last-prompt", "sessionId": SID, "leafUuid": "leaf"})
    if case in ("waiting", "legacy_foreign"):
        _append(path, {**peer, "sessionId": OTHER}, {**peer, "origin": {"kind": "human"}})
    elif case == "missing_session":
        del peer["sessionId"]
        _append(path, peer, *answer)
    elif case == "legacy_empty_session":
        _append(path, {**peer, "sessionId": ""}, *answer)
    facts = svc.read(correlation_id=ref, ctx=_ctx())["correlation"]
    assert "letter_taken" not in facts and len(looks) == 1
    assert not {"reply_text", "observed_reply"} & facts.keys()
    assert follow()["reply_to"]["basis"] == "declared"
    if case in ("legacy_foreign", "missing_session", "legacy_empty_session"):
        assert looks == [saved["pre_send_watermark"]["offset"]] * 2
        assert not sends and svc.outbox.get(ref) == saved
        return
    if case == "absorbed":
        _append(path, {"type": "attachment", "sessionId": SID, "isSidechain": False, "attachment": {
            "type": "queued_command", "commandMode": "prompt", "source_uuid": SID, "delivery_id": OTHER,
            "origin": origin, "prompt": prompt}})
        assert follow()["reply_to"]["basis"] == "declared"  # only one half of the take
        _append(path, {"type": "queue-operation", "sessionId": SID, "operation": "remove", "reason": "absorbed_mid_turn",
                       "commandUuid": SID, "deliveryId": OTHER, "content": prompt})
    else:
        _append(path, peer)
    if case.startswith("legacy"):
        _append(path, *answer)
    looks.clear()
    assert follow(chat=2)["reply_to"]["basis"] == "declared" and not looks
    with monkeypatch.context() as changed:
        foreign = {**saved["pre_send_watermark"], "session_id": OTHER}
        changed.setattr(svc.outbox, "get", lambda _: {**saved, "pre_send_watermark": foreign})
        assert follow()["reply_to"]["basis"] == "declared" and not looks
    facts = svc.read(correlation_id=ref, ctx=_ctx())["correlation"]
    assert facts["letter_taken"] and ("take_seen_after_watch" in facts) is expired and len(looks) == 1
    assert not {"reply_text", "observed_reply"} & facts.keys() and facts.get("missed_now") == saved.get("missed_now")
    assert not sends  # the look itself never sent a letter
    looks.clear()
    assert follow()["reply_to"]["basis"] == "our_letter" and looks == [saved["pre_send_watermark"]["offset"]]
    [(profile, second)] = sends
    assert profile == str(root) and second.endswith(CORRECTION) and svc.outbox.get(ref) == saved


@pytest.mark.parametrize("pre_state, inline_answer, missed", [
    ("busy", False, True), ("running", True, True), ("idle", False, False), ("unknown", True, False),
])
def test_claude_separate_take_reports_timing_without_losing_its_answer(
        delivery_skill, monkeypatch, pre_state, inline_answer, missed):
    c, st = delivery_skill.common, delivery_skill.store
    reports, sends, ticks = [], [], [0.0]
    svc = delivery_skill.service.Service(delivery_skill.state, late_result=lambda report: reports.append(report) or (200, {
        "ok": True, "delivery": "tool_result" if inline_answer else "mailbox",
    }))
    row = {"canonical": "fixture-profile", "status": pre_state}
    monkeypatch.setattr(delivery_skill.claude_code, "target", lambda *a, **kw: (row, "", ""))
    monkeypatch.setattr(delivery_skill.claude_code, "watermark", lambda row: {"pre_send_state": row["status"]})
    monkeypatch.setattr(delivery_skill.claude_code, "send", lambda row, text, **kw:
                        sends.append(text) or (c.DELIVERED_WAITING, "carrier accepted the letter"))
    phase = ["replied" if inline_answer else "running"]
    monkeypatch.setattr(delivery_skill.claude_code, "progress", lambda mark, *_: (
        phase[0], DELIVERY_ANSWER if phase[0] == "replied" else None, {**mark, "took": True, "turn_effect": "separate"}))

    def tick(seconds):
        ticks[0] += seconds
        if ticks[0] != 1.0:
            return
        row, = svc.outbox.active()
        corr = row["corr_id"]
        before = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
        assert (before["turn_effect"], before["letter_taken"], before.get("missed_now", False)) == (
            "separate", True, missed)
        assert svc.outbox.get(corr) == row and not reports  # passive observation is not a delivery

    monkeypatch.setattr(delivery_skill.service, "time", SimpleNamespace(monotonic=lambda: ticks[0],
                        time=delivery_skill.service.time.time, sleep=tick))
    initial = json.loads(delivery_skill.plugin._answer(svc.send(delivery_skill.sender, "claude_code", SID, CORRECTION, wait_sec=2)))
    corr = initial["correlation_id"]
    expected = c.DELIVERED_REPLIED if inline_answer else c.DELIVERED_WAITING
    assert (initial["status"], initial.get("placement_status"), initial.get("missed_now", False)) == (
        c.MISSED_NOW if missed else expected, expected if missed else None, missed)
    assert (initial.get("ok") is False) == missed
    assert (initial["turn_effect"], initial["letter_taken"], initial["reply_status"]) == (
        "separate", True, "replied" if inline_answer else "pending")
    assert not reports and len(sends) == 1
    if missed or pre_state == "unknown":
        advice = delivery_skill.reports
        assert (advice._READ_ON in initial["guidance"]) is not inline_answer
        assert (advice._NO_RESEND if inline_answer else advice._READ_ON) in initial["guidance"]
        assert (advice._ESCALATE in initial["guidance"]) is missed

    phase[0] = "replied"
    saved = svc.outbox.get(corr)
    assert saved.get("missed_now", False) == missed
    if inline_answer:
        assert initial["late_answer"]["text"] == DELIVERY_ANSWER and saved["state"] == st.POSTING
        assert saved["late_report"] == initial["late_answer"]
    else:
        assert initial["late_answer"] is None and saved["carrier"] == "watcher"
    assert svc._check(saved, carrier="watcher")["state"] == st.REPLIED
    report, = reports
    assert (report["call_ref"], report["report_id"], report["text"]) == (delivery_skill.sender.call_ref, corr, DELIVERY_ANSWER)
    assert ("missed requested timing" in report["label"]) == missed
    assert "deferred" not in report["label"]
    final = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert (final["status"], final["reply_status"], final["turn_effect"], final["letter_taken"]) == (
        c.MISSED_NOW if missed else c.DELIVERED_REPLIED, "replied", "separate", True)


def test_cursor_explicit_next_turn_rechecks_registration_under_admission_lock(delivery_skill, monkeypatch):
    c, cu = delivery_skill.common, delivery_skill.cursor
    svc = delivery_skill.service.Service(delivery_skill.state)
    delivery_skill.state.mkdir()
    (delivery_skill.state / "authority.json").write_text(json.dumps({"epoch": DELIVERY_EPOCH}), encoding="utf-8")
    health = iter([True, False, True, True])  # removed between lookup and queue, then already connected
    monkeypatch.setattr(delivery_skill.connect, "cursor_status", lambda state: {"enabled": next(health)})
    monkeypatch.setattr(delivery_skill.connect, "connection_lock", lambda state: nullcontext())
    monkeypatch.setattr(svc, "_live_epoch", lambda: DELIVERY_EPOCH)
    monkeypatch.setattr(cu, "local_session", lambda sid: "" if sid == SID else c.SESSION_NOT_FOUND)
    monkeypatch.setattr(cu, "target", lambda sid: (None, c.SESSION_BUSY, "running now"))
    monkeypatch.setattr(cu, "_meta", lambda sid: {})
    monkeypatch.setattr(cu, "watermark", lambda row: {})

    result = svc.send(delivery_skill.sender, "cursor", SID, CORRECTION, wait_sec=0, delivery="next_turn")
    assert result["status"] == c.ADAPTER_NOT_CONNECTED and not svc.outbox.cursor_slot(SID)
    queued = svc.send(delivery_skill.sender, "cursor", SID, CORRECTION, wait_sec=0, delivery="next_turn")
    assert queued["status"] == c.QUEUED_NEXT_TURN
    assert svc.outbox.cursor_slot(SID)["corr_id"] == queued["correlation_id"]
    assert svc.outbox.get(queued["correlation_id"])["via_hook"] is True


def test_cursor_interrupted_prior_turn_does_not_confirm_the_letter_or_its_reply(delivery_skill, monkeypatch):
    c, cu = delivery_skill.common, delivery_skill.cursor
    svc = delivery_skill.service.Service(delivery_skill.state, late_result=_unexpected)
    monkeypatch.setattr(cu, "target", lambda sid, turn: ({"sessionId": sid}, "", ""))
    monkeypatch.setattr(cu, "watermark", lambda row: {})

    def wire(row, letter, *, now_for, may_act):
        assert row["sessionId"] == SID and now_for == DELIVERY_TURN and may_act()
        return c.SENT_UNCONFIRMED, "prior turn stopped, new placement not observed", False, {
            "turn_id": "new-turn", "message_id": "new-letter", "receipt": {"turn_effect": "interrupted"}}

    monkeypatch.setattr(cu, "send", wire)
    initial = svc.send(delivery_skill.sender, "cursor", SID, CORRECTION, wait_sec=0, cursor_send_now_for=DELIVERY_TURN)
    assert initial["status"] == c.SENT_UNCONFIRMED and initial["turn_effect"] == "interrupted"
    assert initial["reply_status"] == "unknown" and "letter_taken" not in initial
    corr = initial["correlation_id"]
    monkeypatch.setattr(cu, "progress", lambda sid, mark, ref: ("running", None, {**mark, "took": True}))
    taken = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert taken["turn_effect"] == "interrupted" and taken["reply_status"] == "pending" and taken["letter_taken"]
    monkeypatch.setattr(cu, "progress", lambda sid, mark, ref: ("ambiguous", DELIVERY_ANSWER, {**mark, "took": True}))
    svc._check(svc.outbox.get(corr), carrier="watcher")
    no_reply = svc.read(correlation_id=corr, ctx=delivery_skill.sender)["correlation"]
    assert no_reply["turn_effect"] == "interrupted" and no_reply["reply_status"] == "ambiguous"
    assert no_reply["letter_taken"] and DELIVERY_ANSWER not in json.dumps(no_reply)


def test_cursor_now_refuses_missing_route_or_turn_id_without_hook_or_reservation(delivery_skill, monkeypatch):
    c, cu = delivery_skill.common, delivery_skill.cursor
    cases = iter([(None, "", "the socket is absent"), (None, c.SESSION_BUSY, f"read turn {DELIVERY_TURN}")])
    monkeypatch.setattr(cu, "target", lambda sid, now_for: next(cases))
    svc = delivery_skill.service.Service(delivery_skill.state)
    monkeypatch.setattr(svc, "_cursor_hook_target", _unexpected)
    assert svc.send(delivery_skill.sender, "cursor", SID, CORRECTION)["status"] == c.ADAPTER_NOT_CONNECTED
    busy = svc.send(delivery_skill.sender, "cursor", SID, CORRECTION)
    assert busy["status"] == c.SESSION_BUSY and DELIVERY_TURN in busy["detail"]
    assert not svc.outbox.db.exists()


def test_cursor_socket_refusal_after_lookup_never_downgrades_to_the_hook(delivery_skill, monkeypatch):
    c, cu = delivery_skill.common, delivery_skill.cursor
    monkeypatch.setattr(cu, "target", lambda sid, now_for: ({"sessionId": sid}, "", ""))
    monkeypatch.setattr(cu, "watermark", lambda row: {})
    monkeypatch.setattr(cu, "send", lambda *a, **kw: (c.PROTOCOL_UNSUPPORTED, "send method refused", True, {}))
    svc = delivery_skill.service.Service(delivery_skill.state)
    monkeypatch.setattr(svc, "_cursor_hook_target", _unexpected)
    result = svc.send(delivery_skill.sender, "cursor", SID, CORRECTION, wait_sec=0)
    assert result["status"] == c.PROTOCOL_UNSUPPORTED and result["late_answer"] is None
    assert not svc.outbox.cursor_slot(SID) and not svc.outbox.active()


# -- Codex native index, rollout, queue and current-turn evidence -------------------------------------------

def _row(kind, **payload):
    return {"type": "event_msg", "payload": {"type": kind, **payload}}


def _append(path, *rows):
    with path.open("ab") as out:
        for row in rows:
            out.write(row if isinstance(row, bytes) else json.dumps(row).encode() + b"\n")


@pytest.fixture
def codex_now(skill, codex_carrier, tmp_path, monkeypatch):
    skill.log, skill.db = skill.home / "synthetic.jsonl", skill.home / "state_1.sqlite"
    conn = sqlite3.connect(skill.db)
    try:
        with conn:
            conn.execute(f"CREATE TABLE threads ({', '.join(skill.codex._COLUMNS)})")
            conn.execute("INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         (SID, str(skill.log), str(tmp_path), "test", "", 0, 1, "", "vscode"))
    finally:
        conn.close()
    monkeypatch.setattr(skill.codex, "codex_home", lambda: skill.home)
    monkeypatch.setattr(skill.codex, "binary", lambda: "fixture-native-codex")
    skill.native_send = codex_carrier
    return skill


def _target(skill):
    row, failure, detail = skill.codex.target(SID, for_live=True)
    if failure:
        return row, failure, detail
    return skill.codex.live_target(row)


def _offer_record(target):
    return {"session_id": target["id"], "workspace_path": str(target["cwd"] or ""),
            "pre_send_watermark": target["watermark"]}


def _registered_send(skill, monkeypatch):
    from ouroboros import packaged_cli

    plugin = skill.plugin
    service, tools = skill.service.Service(skill.state), {}
    # Stub installation/host wiring only; the registered handler still calls the real Service.
    monkeypatch.setattr(packaged_cli, "installed_command", lambda: ["ouroboros"])
    monkeypatch.setattr(plugin, "Service", lambda *args, **kw: service)
    monkeypatch.setenv("OUROBOROS_EXTENSION_PROCESS_CHILD", "1")
    plugin.register(SimpleNamespace(get_runtime_info=lambda: {}, get_state_dir=lambda: skill.state, log=None,
                                    register_tool=lambda name, handler, **kw: tools.__setitem__(name, handler)))

    def send(message, *, wait_sec=0, call_ref="", program="codex", session_id=SID, **options):
        ctx = SimpleNamespace(task_id="sender", current_chat_id=1, call_ref=call_ref)
        return json.loads(tools["desktop_agent_send"](ctx, program, session_id, message, wait_sec=wait_sec, **options))

    return service, send


@pytest.mark.parametrize("mode", ["normal", "beyond-400k", "clipped-native-item"])
def test_exact_active_offer_address_does_not_need_cli_or_defer(codex_now, monkeypatch, mode):
    skill = codex_now
    _append(skill.log, _row("task_started", turn_id=TURN), _row("user_message", message="owner's first input"))
    if mode != "normal":
        limit = skill.common.TAIL_BYTES if mode == "beyond-400k" else skill.codex._WINDOW
        _append(skill.log, _row("agent_message", message="x" * limit))
    if mode == "clipped-native-item":
        _append(skill.log, _row("item_completed", turn_id=TURN, thread_id=SID,
                               item={"type": "McpToolCall"}))
    monkeypatch.setattr(skill.codex, "binary", _unexpected)
    target, failure, _ = _target(skill)
    assert not failure and target["steer_turn_id"] == TURN
    _append(skill.log, _row("token_count"))  # valid activity in the same turn does not invalidate the address
    assert skill.codex.active_offer_turn(_offer_record(target)) is True
    # A later final from this shared turn is never attributed to the offered letter.
    _append(skill.log, _row("task_complete", turn_id=TURN, last_agent_message="shared answer"))
    assert skill.codex.progress({**target["watermark"], "took": True}, "our-ref")[:2] == ("steered", None)


@pytest.mark.parametrize("suffix", [[], [_row("turn_aborted", turn_id=TURN)],
    [_row("task_started", turn_id=[])], [_row("task_complete", turn_id=TURN, thread_id=OTHER)],
    [_row("task_complete", turn_id=TURN), b"{\n"], [_row("task_complete", turn_id=TURN), b'{"type"'],
    [_row("task_complete", turn_id=TURN), _row("user_message", message="fresh input without ID")]])
def test_no_proof_means_no_route(codex_now, monkeypatch, suffix):
    _append(codex_now.log, *suffix)
    monkeypatch.setattr(codex_now.codex, "binary", _unexpected)
    assert _target(codex_now)[0:2] == (None, "current_turn_unavailable")


def test_long_turn_without_native_identity_stays_unknown(codex_now, monkeypatch):
    skill = codex_now
    _append(skill.log, _row("task_started", turn_id=TURN),
            _row("agent_message", message="x" * skill.codex._WINDOW), _row("token_count"))
    monkeypatch.setattr(skill.codex, "binary", _unexpected)
    assert _target(skill)[0:2] == (None, "current_turn_unavailable")


@pytest.mark.parametrize("event, reason", [
    (_row("task_complete", turn_id=TURN), "No turn is running"),
    (_row("turn_aborted", turn_id=TURN), "thread interrupted"),
    (_row("token_count"), "current turn could not be verified"),
])
@pytest.mark.parametrize("options", [{}, {"delivery": "now"}, {"current_turn_only": False},
                                     {"current_turn_only": None}, {"current_turn_only": True}])
def test_registered_codex_now_refuses_without_cli_or_reservation(codex_now, monkeypatch, event, reason, options):
    skill = codex_now
    _append(skill.log, event)
    service, send = _registered_send(skill, monkeypatch)
    # A completed rollout looks the same whether the desktop has the thread loaded or not. Neither can queue.
    for name in ("binary", "send", "deliver", "reconcile_queue"):
        monkeypatch.setattr(skill.codex, name, _unexpected)
    monkeypatch.setattr(skill.codex_inbox, "send", _unexpected)
    monkeypatch.setattr(service.outbox, "begin", _unexpected)
    result = send(LETTER, call_ref="no-current-turn", **options)
    assert (result["ok"], result["status"]) == (False, "current_turn_unavailable")
    assert (result["program"], result["session_id"], result["late_answer"]) == ("codex", SID, None)
    assert reason in result["detail"] and "No letter was sent or queued" in result["detail"]
    assert not {"watched_until", "correlation_id", "missed_now", "native_message_id"} & result.keys()
    assert not service.outbox.db.exists() and not service.outbox.flag.exists()


def test_registered_codex_now_rejects_a_partial_id_before_lookup(codex_now, monkeypatch):
    skill = codex_now
    service, send = _registered_send(skill, monkeypatch)
    monkeypatch.setattr(skill.codex, "binary", _unexpected)
    monkeypatch.setattr(skill.codex, "threads", _unexpected)
    monkeypatch.setattr(service.outbox, "begin", _unexpected)
    result = send(LETTER, session_id=SID[:8], call_ref="bad-thread")
    assert (result["ok"], result["status"], result["session_id"], result["late_answer"]) == (
        False, "session_not_found", SID[:8], None)
    assert not service.outbox.db.exists()


@pytest.mark.parametrize("options", [{}, {"delivery": "now"}, {"current_turn_only": False},
                                     {"current_turn_only": None}])
def test_registered_busy_codex_without_receiver_does_not_fall_back_to_queue(codex_now, monkeypatch, options):
    skill = codex_now
    _append(skill.log, _row("task_started", turn_id=TURN, thread_id=SID))
    service, send = _registered_send(skill, monkeypatch)
    for name in ("binary", "send", "deliver"):
        monkeypatch.setattr(skill.codex, name, _unexpected)

    def absent(root, ref, text, may_act, deadline):
        record = service.outbox.get(ref)
        assert record["pre_send_watermark"]["steer_turn_id"] == TURN and record["delivery"] == "now"
        assert text.endswith(LETTER)
        return "current_turn_unavailable"

    monkeypatch.setattr(skill.codex_inbox, "_handoff", absent)
    previous = "dag-0000000000c1"
    result = send(LETTER, call_ref="no-receiver", reply_to_correlation_id=previous, **options)
    assert (result["ok"], result["status"], result["program"], result["session_id"], result["late_answer"]) == (
        False, "current_turn_unavailable", "codex", SID, None)
    assert result["reply_to"] == {"correlation_id": previous, "basis": "declared"}
    assert service.outbox.get(result["correlation_id"])["state"] == skill.store.FAILED
    assert not {"native_message_id", "letter_taken", "watched_until"} & result.keys()
    assert service.outbox.active() == []


@pytest.mark.parametrize("change", ["finished", "next", "replacement", "closed", "missing", "torn"])
def test_active_turn_is_checked_again_before_offer(codex_now, change):
    skill = codex_now
    _append(skill.log, _row("task_started", turn_id=TURN))
    target, failure, _ = _target(skill)
    assert not failure
    if change == "finished":
        _append(skill.log, _row("task_complete", turn_id=TURN))
    elif change == "next":
        _append(skill.log, _row("task_complete", turn_id=TURN), _row("task_started", turn_id="turn-b"))
    elif change == "replacement":
        other = skill.log.with_suffix(".new")
        other.write_bytes(skill.log.read_bytes())
        other.replace(skill.log)
    elif change == "closed":
        conn = sqlite3.connect(skill.db)
        try:
            with conn:
                conn.execute("UPDATE threads SET archived = 1 WHERE id = ?", (SID,))
        finally:
            conn.close()
    elif change == "missing":
        skill.log.unlink()
    else:
        _append(skill.log, b'{"type"')
    assert skill.codex.active_offer_turn(_offer_record(target)) is (None if change in ("missing", "torn") else False)


@pytest.mark.parametrize("thread_state", ["idle", "busy", "unknown"])
@pytest.mark.parametrize("receipt", ["confirmed", "timeout"])
def test_registered_codex_explicit_deferral_uses_one_native_queue(codex_now, monkeypatch, thread_state, receipt):
    skill, calls = codex_now, []
    if thread_state == "unknown":
        _append(skill.log, _row("token_count"))  # a valid rollout with no lifecycle witness
    else:
        _append(skill.log, _row("task_started", turn_id=TURN, thread_id=SID))
    if thread_state == "idle":
        _append(skill.log, _row("task_complete", turn_id=TURN, thread_id=SID))

    def queue(argv, **kwargs):
        calls.append(argv)
        if receipt == "timeout":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0, f"Queued message native-id for thread {SID}.\n", "")

    # Explicit deferral needs neither the local receiver nor a proof that the thread is loaded.
    monkeypatch.setattr(skill.codex_inbox.inbox, "supported", _unexpected)
    monkeypatch.setattr(skill.codex_inbox, "send", _unexpected)
    monkeypatch.setattr(skill.codex, "send", lambda row, text, *, delivery: skill.native_send(
        row, text, run=queue, delivery=delivery))
    service, send = _registered_send(skill, monkeypatch)
    result = send(LETTER, call_ref="fixture-deferred", delivery="next_turn")
    argv, = calls
    assert argv[:5] == ["fixture-native-codex", "queue", "--thread", SID, "--message"] and argv[5].endswith(LETTER)
    assert result["late_answer"] is None and result["reply_status"] == "unknown"
    assert result["letter_fate"] == ("queued" if receipt == "confirmed" else "unconfirmed")
    assert not {"letter_taken", "missed_now", "placement_status"} & result.keys()
    saved = service.outbox.get(result["correlation_id"])
    assert (saved["state"], saved["carrier"], saved["delivery"]) == ("waiting_reply", "watcher", "next_turn")
    if receipt == "confirmed":
        assert result["status"] == "queued_next_turn" and result.get("ok") is not False
        assert (result["native_message_id"], result["initial_thread_state"]) == ("native-id", thread_state)
        assert saved["native_message_id"] == "native-id" and saved["initial_thread_state"] == thread_state
    else:
        assert (result["ok"], result["status"]) == (False, "sent_unconfirmed")
        assert saved["transport_status"] == "sent_unconfirmed" and "native_message_id" not in saved
    assert send("Another letter", delivery="next_turn")["ok"] is False and len(calls) == 1
    if thread_state == "busy":
        _append(skill.log, _row("task_complete", turn_id=TURN, thread_id=SID, last_agent_message="Earlier answer."))
    next_id = "next-turn"
    _append(skill.log, _row("task_started", turn_id=next_id, thread_id=SID, turn_attribution={"turn_trigger": "queue"}),
            _row("user_message", turn_id=next_id, thread_id=SID, message=argv[5]))
    sender = SimpleNamespace(task_id="sender", current_chat_id=1)
    taken = service.read(correlation_id=result["correlation_id"], ctx=sender)["correlation"]
    assert taken["letter_taken"] is True and taken["status"] == "delivered_waiting" and len(calls) == 1
    assert "reply_text" not in taken and "observed_reply" not in taken
    assert "has not confirmed a take" not in taken.get("last_error", "")
    _append(skill.log, _row("task_complete", turn_id=next_id, thread_id=SID, last_agent_message=DELIVERY_ANSWER))
    settled = service._check(service.outbox.get(result["correlation_id"]), carrier="watcher")
    assert (settled["status"], settled["reply_text"]) == ("delivered_replied", DELIVERY_ANSWER)
    assert settled["transport_status"] == result["status"] and len(calls) == 1


def test_busy_now_refuses_before_booking_without_receiver_platform(codex_now, monkeypatch):
    """Without the peer receiver's platform, a current-turn letter to a running Codex turn is refused before
    anything is reserved, with the platform's own reason."""
    skill = codex_now
    _append(skill.log, _row("task_started", turn_id=TURN, thread_id=SID))
    service, send = _registered_send(skill, monkeypatch)
    monkeypatch.setattr(skill.codex_inbox.inbox, "supported", lambda: False)
    monkeypatch.setattr(skill.codex, "binary", _unexpected)
    for options in ({}, {"current_turn_only": True}):
        result = send(LETTER, **options)
        assert (result["ok"], result["status"]) == (False, "current_turn_unavailable")
        assert result["detail"] == skill.codex.PEER_RECEIVER_PLATFORM
        assert (result["program"], result["session_id"]) == ("codex", SID)
        assert "read_letter" not in result["detail"] and "hooks" not in result["detail"]
        assert "correlation_id" not in result and not service.outbox.db.exists()


@pytest.mark.parametrize("cli", ["absent", "wrapper", "native"])
def test_codex_listing_does_not_require_queue_cli_or_probe_exact_turn(codex_now, monkeypatch, cli):
    skill = codex_now
    _append(skill.log, _row("task_started", turn_id=TURN, thread_id=SID))
    exe = {"absent": "", "wrapper": "fixture.cmd", "native": "fixture-native-codex"}[cli]
    monkeypatch.setattr(skill.codex, "binary", lambda: exe)
    monkeypatch.setattr(skill.codex, "shell_wrapper", lambda value: value.endswith(".cmd"))
    service, send = _registered_send(skill, monkeypatch)
    # The existing read-only index is enough to list; no rollout observation, app or receiver probe belongs here.
    with monkeypatch.context() as limited:
        limited.setattr(skill.codex, "_snapshot", _unexpected)
        result = service.list("codex")["programs"]["codex"]
    page, = result["sessions"]
    assert result["installed"] is (None if cli == "absent" else True)
    assert result["bridge_status"] == ("next_turn_available" if cli == "native" else "unknown")
    assert page["session_id"] == SID and page["send_capable"] is None and page["live"] is None
    assert page["next_turn_capable"] is (cli == "native")
    if cli == "native":
        assert (page["transport"], page["delivery"]) == ("codex_queue", "next_turn")
    else:
        assert not {"transport", "delivery"} & page.keys()

    def handoff(root, ref, text, may_act, deadline):
        record = service.outbox.get(ref)
        assert record["pre_send_watermark"]["steer_turn_id"] == TURN and may_act()
        assert _arm(service.outbox, ref)
        service.outbox.transition(ref, states={"waiting_reply"}, status="sent_unconfirmed")
        assert skill.codex_inbox._settle(service, ref, "epoch-a", "delivered_steered", notify=False)
        return "offered_current_turn"

    monkeypatch.setattr(skill.codex_inbox, "_handoff", handoff)
    assert send(LETTER, current_turn_only=True)["status"] == "delivered_steered"
    if cli != "native":
        refused = send("Explicit follow-up", delivery="next_turn")
        assert refused["status"] == ("adapter_not_connected" if cli == "absent" else "unsupported")


def _original_letter(skill, monkeypatch, reports):
    def native_queue(argv, **kwargs):
        _append(skill.log, _row("task_started", turn_id=TURN),
                _row("user_message", message=argv[-1], turn_id=TURN, thread_id=SID))
        return subprocess.CompletedProcess(argv, 0, f"Queued message m-1 for thread {SID}.\n", "")

    def returned(report):
        reports.append(report)
        return 200, {"ok": True, "delivery": "reply_turn"}

    _append(skill.log, _row("task_started", turn_id="prior"), _row("task_complete", turn_id="prior"))
    monkeypatch.setattr(skill.codex, "send", lambda row, text, **kw: skill.native_send(row, text, run=native_queue, **kw))
    writer = skill.service.Service(skill.state)
    ctx = SimpleNamespace(project_id="project-a", task_id="task-a", call_ref="call-a")
    sent = writer.send(ctx, "codex", SID, "Check the original build.", wait_sec=0, delivery="next_turn")
    corr_id = sent["correlation_id"]
    assert writer.outbox.get(corr_id)["state"] == "waiting_reply"
    return ctx, corr_id, writer, skill.service.Service(skill.state, late_result=returned)


@pytest.mark.parametrize("outcome", ["taken", "unknown", "not_taken"])
def test_final_on_our_queued_letter_must_exclude_a_cooperative_steer(codex_now, monkeypatch, outcome):
    skill, reports = codex_now, []
    ctx, corr_id, writer, reader = _original_letter(skill, monkeypatch, reports)
    other_ctx = SimpleNamespace(project_id="project-b", task_id="task-b", call_ref="call-b")
    final = "The final words of the completed turn."

    def handoff(root, ref, text, may_act, deadline):
        offered = writer.outbox.get(ref)
        assert offered["session_id"] == SID and offered["pre_send_watermark"]["steer_turn_id"] == TURN and may_act()
        writer.outbox.transition(ref, states={"pending_send"}, state="waiting_reply", authority_epoch="example",
                                 status="offered_current_turn", transport_status="sent_unconfirmed")
        if outcome != "not_taken":
            writer.outbox.transition(ref, states={"waiting_reply"}, status="sent_unconfirmed")
            _append(skill.log, _row("item_completed", thread_id=SID, turn_id=TURN, item={"type": "McpToolCall"}))
        _append(skill.log, _row("task_complete", turn_id=TURN, thread_id=SID, last_agent_message=final))
        # T already finished, but B has not yet recorded its result. Neither reader may publish T as A's reply.
        original = reader.outbox.get(corr_id)
        passive = reader.read(correlation_id=corr_id, ctx=ctx)["correlation"]
        assert passive["observed"] == "attribution_pending" and "observed_reply" not in passive
        assert reader.outbox.get(corr_id) == original  # the passive look wrote nothing
        waiting = reader._check(original, carrier="watcher")
        assert waiting["state"] == "waiting_reply" and not reports
        assert waiting["pre_send_watermark"]["offset"] == original["pre_send_watermark"]["offset"]
        assert "answered" not in waiting["pre_send_watermark"] and waiting["pre_send_watermark"]["took"] is True
        skill.codex_inbox._settle(writer, ref, "example", {
            "taken": "delivered_steered", "unknown": "sent_unconfirmed", "not_taken": "current_turn_unavailable"}[outcome])
        return "offered_current_turn"

    monkeypatch.setattr(skill.codex_inbox, "_handoff", handoff)
    steer = writer.send(other_ctx, "codex", SID, "Check the new instruction instead.", wait_sec=0)
    assert steer["status"] == {"taken": "delivered_steered", "unknown": "sent_unconfirmed",
                               "not_taken": "missed_now"}[outcome]
    passive = reader.read(correlation_id=corr_id, ctx=ctx)["correlation"]
    reader._check(reader.outbox.get(corr_id), carrier="watcher")
    kept = reader.read(correlation_id=corr_id, ctx=ctx)["correlation"]
    if outcome == "not_taken":
        assert passive["observed_reply"] == kept["reply_text"] == final
        assert len(reports) == 1 and reports[0]["call_ref"] == "call-a" and reports[0]["text"] == final
    else:
        assert passive["observed"] == "ambiguous" and "observed_reply" not in passive
        assert kept.get("placement_status", kept["status"]) == "reply_ambiguous"
        assert "reply_text" not in kept and not reports
    assert steer["correlation_id"] not in json.dumps(passive)
    assert "reply_text" not in reader.read(correlation_id=corr_id, ctx=other_ctx)["correlation"]


def _record_steer(outbox, *, session_id=SID, turn_id=TURN, settle=True):
    record = outbox.begin(program="codex", session_id=session_id, pre_send_watermark={"steer_turn_id": turn_id})
    if settle:
        outbox.transition(record["corr_id"], state="steered", transport_status="delivered_steered")
    return record["corr_id"]


def test_codex_reply_conflict_is_only_for_the_same_thread_and_turn(codex_now, monkeypatch):
    skill, reports = codex_now, []
    ctx, corr_id, writer, reader = _original_letter(skill, monkeypatch, reports)
    _record_steer(writer.outbox, session_id=OTHER)
    _record_steer(writer.outbox, turn_id="another-turn")
    _append(skill.log, _row("task_complete", turn_id=TURN, last_agent_message="The original answer."))
    passive = reader.read(correlation_id=corr_id, ctx=ctx)["correlation"]
    assert passive["observed_reply"] == "The original answer."
    reader._check(reader.outbox.get(corr_id), carrier="watcher")
    assert len(reports) == 1 and reports[0]["text"] == "The original answer."


@pytest.mark.parametrize(("form", "shared"), [
    ("legacy-result", True), ("paginated-result", True), ("qualified-call", True),
    ("namespaced-call", True), ("bare-namespace", True), ("named-output", True), ("old-cursor", True),
    ("other-server", False), ("other-tool", False), ("other-turn", False), ("anonymous-output", False),
])
def test_native_peer_evidence_applies_without_a_shared_outbox(codex_now, monkeypatch, form, shared):
    from desktop_agents.lib.store import Outbox

    skill, reports = codex_now, []
    ctx, corr_id, writer, reader = _original_letter(skill, monkeypatch, reports)
    peer = Outbox(skill.state.with_name("other-installation"))
    peer_ref = _record_steer(peer)
    assert writer.outbox.get(peer_ref) is None

    server, tool = "ouroboros_peer_inbox", "read_letter"
    call = "call-1"
    letter = f"[Message from Ouroboros · room: elsewhere · ref: {peer_ref}]\n\nThe other installation's correction."
    result = {"content": [{"type": "text", "text": letter}]}
    if form == "legacy-result":
        activity = _row("mcp_tool_call_end", turn_id=TURN, call_id=call,
                        invocation={"server": server, "tool": tool, "arguments": {}},
                        duration={"secs": 0, "nanos": 1}, result={"Ok": result})
    elif form in ("paginated-result", "other-server", "other-tool", "other-turn"):
        activity = _row("item_completed", thread_id=SID, turn_id="older-turn" if form == "other-turn" else TURN,
                        item={"type": "McpToolCall", "id": call, "status": "completed", "arguments": {},
                              "server": "another_inbox" if form == "other-server" else server,
                              "tool": "review_letter" if form == "other-tool" else tool, "result": result})
    elif form in ("named-output", "anonymous-output"):
        identity = {"name": tool, "namespace": f"mcp__{server}"} if form == "named-output" else {}
        activity = {"type": "response_item", "payload": {"type": "function_call_output", "call_id": call,
                    "output": [{"type": "input_text", "text": letter}], **identity}}
    else:
        # Legacy qualified name and current split namespace: neither call has a recorded result.
        identity = {"name": f"mcp__{server}__{tool}"} if form == "qualified-call" else {
            "name": tool, "namespace": server if form == "bare-namespace" else f"mcp__{server}"}
        activity = {"type": "response_item", "payload": {"type": "function_call", "call_id": call,
                    "arguments": "{}", **identity}}

    _append(skill.log, activity)
    watching = reader._check(reader.outbox.get(corr_id), carrier="watcher")
    assert watching["state"] == "waiting_reply" and watching["pre_send_watermark"]["took"] is True
    assert watching["pre_send_watermark"]["offset"] == skill.log.stat().st_size and not reports
    if form == "old-cursor":
        # Reopen a watch saved by an older reader already past the call, with no proof about its prefix.
        mark = watching["pre_send_watermark"]
        old_turn = {k: v for k, v in mark["turn"].items() if k not in ("peer_checked", "dirty")}
        watching = reader.outbox.transition(corr_id, pre_send_watermark={**mark, "turn": old_turn})

    final = "The final words of the completed turn."
    _append(skill.log, _row("task_complete", turn_id=TURN, last_agent_message=final))
    passive = reader.read(correlation_id=corr_id, ctx=ctx)["correlation"]
    assert passive["letter_taken"] is True and reader.outbox.get(corr_id) == watching
    settled = reader._check(watching, carrier="watcher")
    if shared:
        assert passive["observed"] == "ambiguous" and "observed_reply" not in passive
        assert settled["status"] == "reply_ambiguous" and not settled.get("reply_text") and not reports
    else:
        assert passive["observed_reply"] == settled["reply_text"] == final
        assert [report["text"] for report in reports] == [final]
    assert settled["pre_send_watermark"]["took"] is True
    assert peer_ref not in json.dumps(passive)


@pytest.mark.parametrize("steer", ["taken", "recovered", "pending"])
def test_final_watch_keeps_conflict_evidence_across_restart_and_expiry(codex_now, monkeypatch, steer):
    from desktop_agents.lib.store import RETAIN_SEC

    skill, reports = codex_now, []
    ctx, corr_id, writer, reader = _original_letter(skill, monkeypatch, reports)
    steer_id = _record_steer(writer.outbox, settle=steer == "taken")
    if steer == "recovered":
        writer.outbox.transition(steer_id, created=0)
        assert writer.outbox.recover() == 1 and writer.outbox.get(steer_id)["state"] == "unknown"
    unrelated = _record_steer(writer.outbox, session_id=OTHER)
    _append(skill.log, _row("item_completed", thread_id=SID, turn_id=TURN, item={"type": "McpToolCall"}),
            _row("task_complete", turn_id=TURN, last_agent_message="This might include the late instruction."))
    writer.outbox.transition(corr_id, expires_at="2000-01-01T00:00:00+00:00")
    future = time.time() + RETAIN_SEC + 5
    reader.outbox.compact(now=future)  # as on startup before the last look at the expired reply watch
    assert reader.outbox.get(unrelated) is None and reader.outbox.get(steer_id) is not None
    assert reader.read(correlation_id=corr_id, ctx=ctx)["correlation"]["observed"] == "ambiguous"
    waiting = reader.outbox.get(corr_id)
    ended = reader._check(waiting, carrier="watcher")
    assert ended["status"] == "reply_ambiguous" and not reports
    if steer != "pending":
        reader.outbox.compact(now=future)
        assert reader.outbox.get(steer_id) is None  # the ended watch releases the evidence
        assert reader._progress(waiting)[:2] == ("unconfirmed", None)  # a stale passive look cannot revive a reply


def _reserve(skill, box, body, *, offer=False, legacy=False):
    from desktop_agents.lib.store import new_corr_id

    row, failure, _ = _target(skill) if offer else skill.codex.target(SID)
    assert not failure
    ref = new_corr_id()
    signed = f"[Message from Ouroboros · ref: {ref}]\n\n{body}"
    held = box.begin(check_queue=True, corr_id=ref, program="codex", session_id=SID,
                     workspace_path=str(row["cwd"] or ""), delivery="now" if offer else "next_turn",
                     pre_send_watermark={**row["watermark"], "letter_sha256": skill.common.letter_digest(signed)},
                     **({"body_sha256": skill.common.letter_digest(body)} if not legacy else {}),
                     **({"codex_offer": True, "status": "sent_unconfirmed"} if offer else {}))
    return ref, signed, held


def _arm(box, ref):
    return box.transition(ref, states={"pending_send"}, state="waiting_reply", status="offered_current_turn",
                          transport_status="sent_unconfirmed", authority_epoch="epoch-a")


def _queued(box, ref):
    return box.transition(ref, states={"pending_send"}, state="waiting_reply", status="queued_next_turn",
                          transport_status="queued_next_turn", native_message_id="native-id")


def test_codex_106_lost_queue_receipt_needs_a_witnessed_native_take(codex_now, monkeypatch):
    skill, cx = codex_now, codex_now.codex
    svc = _service(skill, notify=_unexpected)
    _append(skill.log, _row("task_complete", turn_id="old"))
    snapshot = cx.target(SID)[0]["watermark"]
    ref, signed = _legacy_letter(svc, skill, "codex", {k: snapshot[k] for k in ("path", "thread", "offset", "file")})
    svc.outbox.transition(ref, created=time.time() - skill.store.RECOVER_SEC - 1)
    assert svc.outbox.recover() == 1
    ended = svc.outbox.get(ref)
    assert ended["state"] == "unknown" and "delivery" not in ended and "body_sha256" not in ended
    _append(skill.log, _row("task_started", thread_id=SID, turn_id=TURN),
            _row("user_message", thread_id=OTHER, turn_id=TURN, message=signed))
    assert svc.read(correlation_id=ref, ctx=_ctx())["correlation"]["letter_fate"] == "watch_ended"
    _append(skill.log, _row("user_message", thread_id=SID, turn_id=TURN, message=signed),
            _row("task_complete", turn_id=TURN, last_agent_message=ANSWER))
    source = ended["pre_send_watermark"]
    for key in ("thread", "offset", "file", "letter_sha256"):
        assert not cx.observe_take({**ended, "pre_send_watermark": {k: v for k, v in source.items() if k != key}})
    for change in ({"delivery": "now"}, {"delivery": None}, {"codex_offer": True},
                   {"pre_send_watermark": {**source, "steer_turn_id": TURN}}):
        assert not cx.observe_take({**ended, **change})
    look, calls = cx._read_on, []
    monkeypatch.setattr(cx, "_read_on", lambda *a, **kw: calls.append(a) or look(*a, **kw))
    facts = svc.read(correlation_id=ref, ctx=_ctx())["correlation"]
    assert calls == [(skill.log, source["offset"], source["file"])]
    assert facts["take_seen_after_watch"] and facts["letter_fate"] == "taken" and facts["status"] == "unknown"
    assert not {"observed_reply", "reply_text"} & facts.keys() and svc.outbox.due_notices()
    svc.watch_once()  # one new look silences the untaken notice, without moving either cursor or releasing the hold
    assert len(calls) == 2 and not svc.outbox.due_notices() and svc.outbox.get(ref) == ended


@pytest.mark.parametrize("first", ["offer", "queue"])
def test_codex_offer_and_explicit_deferral_coexist_in_either_order(codex_now, first):
    from desktop_agents.lib.store import Outbox

    skill = codex_now
    box = Outbox(skill.state)
    _append(skill.log, _row("task_started", turn_id=TURN))
    if first == "offer":
        offer, _, saved = _reserve(skill, box, "A correction for this turn.", offer=True)
        assert saved["corr_id"] == offer and _arm(box, offer)
    queue, signed, saved = _reserve(skill, box, "A separate follow-up.")
    assert saved["corr_id"] == queue and _queued(box, queue)
    if first != "offer":
        offer, _, saved = _reserve(skill, box, "A correction for this turn.", offer=True)
        assert saved["corr_id"] == offer and _arm(box, offer)

    reader = Outbox(skill.state)
    stored_offer, stored_queue = reader.get(offer), reader.get(queue)
    assert [row["corr_id"] for row in reader.queue_holders(SID, 1)] == [queue]
    assert _reserve(skill, reader, "No second offer.", offer=True)[2]["corr_id"] == offer
    assert _reserve(skill, reader, "No second queue entry.")[2]["corr_id"] == queue
    assert reader.get(offer) == stored_offer and reader.get(queue) == stored_queue
    assert "A correction for this turn." not in json.dumps(stored_offer)
    assert "A separate follow-up." not in json.dumps(stored_queue)

    # The stale offer names only TURN; a native take in its successor frees the queue slot through the separate
    # reconciliation cursor. It neither moves the offer nor claims a take on its behalf.
    _append(skill.log, _row("task_complete", turn_id=TURN), _row("task_started", turn_id="turn-b"),
            _row("user_message", message=signed, turn_id="turn-b", thread_id=SID))
    assert skill.codex.active_offer_turn(stored_offer) is False
    skill.codex.reconcile_queue(reader, SID)
    assert reader.get(queue) == {**stored_queue, "queue_observation": {"took": True}}
    assert reader.get(offer) == stored_offer
    # With only the offer left, an idle rollout cannot establish a current-turn route.
    _append(skill.log, _row("task_complete", turn_id="turn-b"))
    assert _target(skill)[0:2] == (None, "current_turn_unavailable")
    next_ref, _, next_saved = _reserve(skill, reader, "A new explicit deferral.")
    assert next_saved["corr_id"] == next_ref


@pytest.mark.parametrize("prior", ["unknown", "legacy-queue"])
def test_native_take_releases_the_holder_without_rewriting_its_outcome(codex_now, prior):
    from desktop_agents.lib.store import Outbox, RECOVER_SEC

    skill, correction = codex_now, "A correction now, not a replay."
    box = Outbox(skill.state)
    _append(skill.log, _row("task_started", turn_id=TURN))
    queue, signed, saved = _reserve(skill, box, "An earlier native letter.", legacy=prior == "legacy-queue")
    if prior == "unknown":
        assert box.recover(now=saved["created"] + RECOVER_SEC + 1) == 1
        assert box.get(queue)["state"] == "unknown"
    else:
        assert _queued(box, queue)

    selection = {"steer_body_sha256": skill.common.letter_digest(correction)}
    skill.codex.reconcile_queue(box, SID, **selection)
    _, _, refused = _reserve(skill, box, correction, offer=True)
    assert refused["corr_id"] == queue
    assert refused["hold_kind"] == ("unconfirmed" if prior == "unknown" else "queued_body_unknown")
    if prior == "legacy-queue":
        assert "no comparable body digest" in skill.codex.held_detail(refused, True)

    _append(skill.log, _row("task_complete", turn_id=TURN), _row("task_started", turn_id="turn-b"),
            _row("user_message", message=signed, turn_id="turn-b", thread_id=SID))
    original = box.get(queue)
    if prior == "legacy-queue":
        latest, failure, _ = skill.codex.target(SID)
        assert not failure
        # An old reader may already have passed the take. Its watermark lacks the thread coordinate.
        mark = {**original["pre_send_watermark"], **latest["watermark"]}
        mark.pop("thread")
        # Exercise a fresh legacy look from that saved cursor, not the earlier empty queue observation.
        original = box.transition(queue, pre_send_watermark=mark, queue_observation=None)
    skill.codex.reconcile_queue(box, SID, **selection)
    assert box.get(queue) == {**original, "queue_observation": {"took": True}}
    offer, _, saved = _reserve(skill, box, correction, offer=True)
    assert saved["corr_id"] == offer and saved["pre_send_watermark"]["steer_turn_id"] == "turn-b"


@pytest.mark.parametrize("first", ["offer", "queue"])
def test_codex_cannot_switch_routes_by_repackaging_the_same_body(codex_now, first):
    from desktop_agents.lib.store import Outbox

    skill = codex_now
    box = Outbox(skill.state)
    _append(skill.log, _row("task_started", turn_id=TURN))
    offering = first == "offer"
    ref, signed, saved = _reserve(skill, box, "Recheck this.\nUse the new value.", offer=offering)
    assert saved["corr_id"] == ref and (_arm if offering else _queued)(box, ref)
    _, new_signed, refusal = _reserve(skill, box, "Recheck this.\r\nUse the new value.\n", offer=not offering)
    assert skill.common.letter_digest(signed) != skill.common.letter_digest(new_signed)
    assert refusal["corr_id"] == ref and refusal["hold_kind"] == ("offer" if offering else "queued")
    detail = skill.codex.held_detail(refusal, False)
    assert ref not in detail and ("not queued" if offering else "queue receipt") in detail
    assert ref in skill.codex.held_detail(refusal, True) and not box.pending()


@pytest.mark.parametrize("phase", ["pending", "claimed", "lost-ack", "legacy-offer", "legacy-native-unknown"])
def test_codex_holds_different_body_without_proof_of_safe_coexistence(codex_now, phase):
    from desktop_agents.lib.store import Outbox

    skill = codex_now
    box = Outbox(skill.state)
    _append(skill.log, _row("task_started", turn_id=TURN))
    legacy_native = phase == "legacy-native-unknown"
    ref, _, saved = _reserve(skill, box, "An earlier letter.", offer=not legacy_native, legacy="legacy-" in phase)
    assert saved["corr_id"] == ref
    if legacy_native:
        box.transition(ref, state="waiting_reply", transport_status="sent_unconfirmed")
    elif phase != "pending":
        _arm(box, ref)
        if phase != "legacy-offer":
            box.transition(ref, states={"waiting_reply"}, status="sent_unconfirmed")
        if phase == "lost-ack":
            assert skill.codex_inbox._settle(skill.service.Service(skill.state), ref, "epoch-a", "sent_unconfirmed", notify=False)
    before = box.get(ref)
    for offer in (False, True):
        _, _, refusal = _reserve(skill, box, "A wholly different letter.", offer=offer)
        assert refusal["corr_id"] == ref
        detail = skill.codex.held_detail(refusal, False)
        if phase == "legacy-offer":
            assert "offered to its original Codex turn, not queued" in detail
        else:
            assert "handoff is unconfirmed" in detail and "Codex queue" not in detail
    assert box.get(ref) == before


@pytest.mark.parametrize("delivery", ["now", "next_turn"])
@pytest.mark.parametrize("after", ["idle", "successor", "same", "torn", "malformed", "replaced", "missing", "clipped"])
def test_registered_codex_send_bypasses_only_a_different_body_after_verified_turn_change(
        codex_now, monkeypatch, delivery, after):
    skill = codex_now
    service, send = _registered_send(skill, monkeypatch)
    offered, queued = [], []
    successor = "turn-b"

    def handoff(root, ref, text, may_act, deadline):
        assert root == skill.state and may_act()
        turn = service.outbox.get(ref)["pre_send_watermark"]["steer_turn_id"]
        offered.append((ref, turn, text))
        _arm(service.outbox, ref)
        service.outbox.transition(ref, states={"waiting_reply"}, status="sent_unconfirmed")
        outcome = "sent_unconfirmed" if turn == TURN else "delivered_steered"
        assert skill.codex_inbox._settle(service, ref, "epoch-a", outcome, notify=False)
        return "offered_current_turn"

    def native_queue(argv, **kwargs):
        queued.append(argv)
        return subprocess.CompletedProcess(argv, 0, f"Queued message m-new for thread {SID}.\n", "")

    monkeypatch.setattr(skill.codex_inbox, "_handoff", handoff)
    monkeypatch.setattr(skill.codex, "send", lambda row, text, **kw: skill.native_send(row, text, run=native_queue, **kw))
    _append(skill.log, _row("task_started", turn_id=TURN, thread_id=SID),
            _row("user_message", message="Original user input.", turn_id=TURN, thread_id=SID))
    first = send(LETTER)
    ref = first["correlation_id"]
    held = service.outbox.get(ref)
    assert held["state"] == "unknown" and held["transport_status"] == "sent_unconfirmed"
    if after in ("idle", "torn", "malformed", "replaced"):
        _append(skill.log, _row("task_complete", turn_id=TURN, thread_id=SID))
    if after == "successor":
        _append(skill.log, _row("task_started", turn_id=successor, thread_id=SID))
    elif after in ("torn", "malformed"):
        _append(skill.log, b'{"type"' if after == "torn" else b'{\n')
    elif after == "replaced":
        other = skill.log.with_suffix(".new")
        other.write_bytes(skill.log.read_bytes())
        other.replace(skill.log)
    elif after == "missing":
        skill.log.unlink()
    elif after == "clipped":
        monkeypatch.setattr(skill.codex, "_WINDOW", 400)
        monkeypatch.setattr(skill.common, "TAIL_BYTES", 400)
        _append(skill.log, _row("task_started", turn_id=successor, thread_id=SID),
                _row("agent_message", message="x" * 400),
                _row("item_completed", turn_id=successor, thread_id=SID, item={"type": "McpToolCall"}))

    repeated = send(LETTER, delivery=delivery)
    assert repeated["ok"] is False and len(offered) == 1 and not queued
    later = send("A distinctly new instruction.", delivery=delivery)
    if after == "successor" or after == "idle" and delivery == "next_turn":
        fresh = service.outbox.get(later["correlation_id"])
        assert fresh["corr_id"] != ref
        if after == "successor" and delivery == "now":
            assert later["status"] == "delivered_steered" and len(offered) == 2 and not queued
            assert offered[-1][1] == successor
        else:
            assert len(offered) == 1 and len(queued) == 1
            assert fresh["transport_status"] == "queued_next_turn" and fresh["native_message_id"] == "m-new"
    else:
        assert later["ok"] is False and len(offered) == 1 and not queued
        unavailable = delivery == "now" and after in ("idle", "torn", "malformed", "missing", "replaced")
        assert later["status"] == ("current_turn_unavailable" if unavailable else "failed")
        if unavailable:
            assert (later["session_id"], later.get("correlation_id")) == (SID, None)
    assert service.outbox.get(ref) == held


@pytest.mark.parametrize("after", ["successor", "same", "clipped", "replaced"])
def test_codex_successor_need_not_wait_for_a_stale_unclaimed_offers_next_watch(codex_now, monkeypatch, after):
    skill = codex_now
    service, send = _registered_send(skill, monkeypatch)
    box = service.outbox
    _append(skill.log, _row("task_started", turn_id=TURN, thread_id=SID))
    ref, _, saved = _reserve(skill, box, LETTER, offer=True)
    assert saved["corr_id"] == ref and _arm(box, ref)
    before = box.get(ref)
    if after != "same":
        # The start can be the very next row: its byte position equals the saved offset.
        _append(skill.log, _row("task_started", turn_id="turn-b", thread_id=SID))
    if after == "clipped":
        monkeypatch.setattr(skill.codex, "_WINDOW", 400)
        _append(skill.log, _row("agent_message", message="x" * 400),
                _row("item_completed", turn_id="turn-b", thread_id=SID, item={"type": "McpToolCall"}))
    if after == "replaced":
        other = skill.log.with_suffix(".new")
        other.write_bytes(skill.log.read_bytes())
        other.replace(skill.log)
    offers = []

    def arm(root, new, *args):
        offers.append(_arm(box, new)["pre_send_watermark"]["steer_turn_id"])
        return "offered_current_turn"

    monkeypatch.setattr(skill.codex_inbox, "_handoff", arm)
    assert send(LETTER)["ok"] is False  # an unclaimed body may not be repeated
    outcome = send("Different instruction.")
    assert box.get(ref) == before
    if after == "successor":
        assert outcome["status"] == "offered_current_turn" and offers == ["turn-b"]
        assert send("No second offer in B.")["ok"] is False and len(offers) == 1
        assert skill.codex.active_offer_turn(before) is False
        assert skill.codex_inbox._settle(service, ref, "epoch-a", "withdraw")["state"] == "expired"
        assert box.get(outcome["correlation_id"])["status"] == "offered_current_turn"
    else:
        assert not offers and outcome["ok"] is False


@pytest.mark.parametrize("delivery", ["now", "next_turn"])
@pytest.mark.parametrize("earlier", ["pending_offer", "claimed_offer", "unknown_native"])
def test_verified_new_turn_does_not_release_live_or_native_unknown_holds(codex_now, monkeypatch, delivery, earlier):
    skill = codex_now
    service, send = _registered_send(skill, monkeypatch)
    _append(skill.log, _row("task_started", turn_id=TURN, thread_id=SID))
    ref, _, saved = _reserve(skill, service.outbox, LETTER, offer=earlier != "unknown_native")
    assert saved["corr_id"] == ref
    if earlier == "claimed_offer":
        _arm(service.outbox, ref)
        service.outbox.transition(ref, states={"waiting_reply"}, status="sent_unconfirmed")
    elif earlier == "unknown_native":
        service.outbox.transition(ref, state="unknown", transport_status="sent_unconfirmed")
    held = service.outbox.get(ref)
    _append(skill.log, _row("task_complete", turn_id=TURN, thread_id=SID),
            _row("task_started", turn_id="turn-b", thread_id=SID))
    result = send("A distinctly new instruction.", delivery=delivery)
    assert (result["ok"], result["status"]) == (False, "failed") and "unconfirmed" in result["detail"]
    # Queue reconciliation may update its observation cursor, but never resolve or supersede the hold.
    assert {k: v for k, v in service.outbox.get(ref).items() if k != "queue_observation"} == held


@pytest.mark.parametrize("suffix", [b'{"type"', b'{\n'])
def test_explicit_deferral_still_works_without_native_turn_proof(codex_now, monkeypatch, suffix):
    skill = codex_now
    service, send = _registered_send(skill, monkeypatch)
    _append(skill.log, suffix)
    queued = []

    def native_queue(argv, **kwargs):
        queued.append(argv)
        return subprocess.CompletedProcess(argv, 0, f"Queued message m-new for thread {SID}.\n", "")

    monkeypatch.setattr(skill.codex, "send", lambda row, text, **kw: skill.native_send(row, text, run=native_queue, **kw))
    result = send(LETTER, delivery="next_turn")
    assert result["status"] == "queued_next_turn" and len(queued) == 1
    assert service.outbox.get(result["correlation_id"])["initial_thread_state"] == "unknown"


def _file_numbers(skill, monkeypatch, dev, ino):
    """The rollout's device and inode as another system would number them, its size and time as they are."""
    def look(real):
        def stat(target):
            info = real(target)
            return SimpleNamespace(st_dev=dev, st_ino=ino, st_size=info.st_size, st_mtime_ns=info.st_mtime_ns)
        return stat

    there = {**vars(os), "fstat": look(os.fstat), "stat": look(os.stat)}
    monkeypatch.setattr(skill.codex, "os", SimpleNamespace(**there))


@pytest.mark.parametrize("dev, ino", [(2 ** 63, 5), (2 ** 64 - 1, 2 ** 64 - 1), (1, 2 ** 127 + 3)])
def test_a_deferred_codex_letter_is_saved_once_and_answered_whatever_numbers_its_file_has(codex_now, monkeypatch,
                                                                                          dev, ino):
    """Python 3.12 on Windows gives devices of up to 64 bits and inodes of up to 128, past SQLite's own integer."""
    skill = codex_now
    service, send = _registered_send(skill, monkeypatch)
    _file_numbers(skill, monkeypatch, dev, ino)
    _append(skill.log, _row("task_started", turn_id=TURN, thread_id=SID),
            _row("task_complete", turn_id=TURN, thread_id=SID))
    queued = []

    def native_queue(argv, **kwargs):
        queued.append(argv)
        return subprocess.CompletedProcess(argv, 0, f"Queued message m-new for thread {SID}.\n", "")

    monkeypatch.setattr(skill.codex, "send",
                        lambda row, text, **kw: skill.native_send(row, text, run=native_queue, **kw))
    result = send(LETTER, delivery="next_turn")
    assert result["status"] == "queued_next_turn", result
    [saved] = service.outbox.active()  # one record, every digit kept
    assert saved["corr_id"] == result["correlation_id"] and saved["pre_send_watermark"]["file"][:2] == [dev, ino]
    assert send(LETTER, delivery="next_turn")["ok"] is False and len(queued) == 1  # it holds its thread meanwhile
    _append(skill.log, _row("task_started", turn_id="turn-b", thread_id=SID),
            _row("user_message", message=queued[0][-1], turn_id="turn-b", thread_id=SID),
            _row("task_complete", turn_id="turn-b", thread_id=SID, last_agent_message=ANSWER))
    assert service.read(correlation_id=saved["corr_id"], ctx=_ctx())["correlation"]["observed_reply"] == ANSWER


@pytest.mark.parametrize("before, now, same", [
    ([2 ** 64 - 1, 2 ** 128 - 1], (2 ** 64 - 1, 2 ** 128 - 1), True),
    ([2 ** 64 - 1, 2 ** 128 - 1], (2 ** 64 - 1, 2 ** 128 - 2), False),  # neighbours that one REAL would make equal
    ([2 ** 64 - 1, 7], (2 ** 64 - 2, 7), False), ([2 ** 63 - 1, 7], (2 ** 63, 7), False),
    ([16777234, 4242], (16777234, 4242), True), ([16777234, 4242], (16777234, 4243), False),  # as every row was before
    (None, (7, 7), False), (["7", "7"], (7, 7), False),  # an identity that is missing or no pair of whole numbers
    ([None, None], (None, None), False), ([1.5, 7], (1.5, 7), False)])
def test_an_unconfirmed_codex_letter_gives_way_only_on_the_same_file(codex_now, monkeypatch, before, now, same):
    from desktop_agents.lib.store import Outbox

    skill = codex_now
    box = Outbox(skill.state)
    _file_numbers(skill, monkeypatch, *now)
    _append(skill.log, _row("task_started", turn_id=TURN, thread_id=SID))
    ref, _, _ = _reserve(skill, box, "An earlier letter.", offer=True)
    mark = box.get(ref)["pre_send_watermark"]
    mark["file"] = before and [*before, mark["file"][2]]
    earlier = box.transition(ref, state="unknown", transport_status="sent_unconfirmed", pre_send_watermark=mark)
    _append(skill.log, _row("task_started", turn_id="turn-b", thread_id=SID))
    new, _, saved = _reserve(skill, box, "A wholly different letter.")
    assert saved["corr_id"] == (new if same else ref) and box.get(ref) == earlier
    if same:  # the file grew, so its tail digest moved; its numbers did not
        assert saved["pre_send_watermark"]["file"][:2] == before and saved["pre_send_watermark"]["file"] != mark["file"]


# -- what became of a letter: one fate, apart from its timing and its answer -------------------------------------

ROOM = {"project_id": "p1", "incarnation": "i1"}
PROGRAMS = ("claude_code", "codex", "cursor", "antigravity")


def _looks(skill, monkeypatch, program, look) -> None:
    """A program's looks at its chat, doubled: ``look`` holds what is ``seen``, the ``reply`` and what they prove."""
    adapter = getattr(skill, program)

    def progress(*args):
        mark = next(arg for arg in args if isinstance(arg, dict))
        return look["seen"], look.get("reply"), {**mark, **look.get("mark", {})}

    def letter_answer(session_id, mark):  # the hook's letter: the mark it is given takes what the chat proves
        mark.update(look.get("mark", {}))
        return "running", None

    monkeypatch.setattr(adapter, "progress", progress)
    monkeypatch.setattr(adapter, "read", lambda *args, **kw: {"turns": []})
    monkeypatch.setattr(skill.cursor, "letter_answer", letter_answer)
    monkeypatch.setattr(skill.codex, "observe_take", lambda record: look.get("mark", {}).get("took") is True)


def _road(skill, monkeypatch, service, program, sent, look) -> dict:
    """One program's ordinary road with only its lookup, its wire (which answers ``sent``) and its looks doubled;
    returns the arguments its send needs beside the message."""
    _looks(skill, monkeypatch, program, look)
    c, detail = skill.common, "the client's own words"
    if program in ("claude_code", "antigravity"):
        adapter = _peer_channel(skill, monkeypatch, service, program)
        monkeypatch.setattr(adapter, "send", lambda *args, **kw: (sent, detail))
        return {}
    row = {"id": SID, "sessionId": SID, "watermark": {}}
    monkeypatch.setattr(getattr(skill, program), "target", lambda *args, **kw: (row, "", ""))
    if program == "cursor":
        monkeypatch.setattr(skill.cursor, "watermark", lambda row: {})
        monkeypatch.setattr(skill.cursor, "send", lambda *args, **kw: (sent, detail, False, {}))
        return {}
    monkeypatch.setattr(skill.codex, "reconcile_queue", lambda *args, **kw: None)
    monkeypatch.setattr(skill.codex, "deliver", lambda *args, **kw: {"status": sent, "detail": detail})
    return {"delivery": c.NEXT_TURN}


def _untaken(skill, monkeypatch, program, grant, look, **readers):
    """A service, and its letter whose watch the watcher's own last look ended with no take confirmed. ``grant`` says
    whether a letter that waits for the watcher's grant (a sidecar's, a hook's) got one."""
    _looks(skill, monkeypatch, program, look)
    service = skill.service.Service(skill.state, **readers)
    hook = program == "cursor" and bool(grant)
    letter = _letter(service, skill, program, return_to=dict(ROOM), session_title=ASK, expires_at=PAST,
                     delivery="next_turn" if hook or program == "codex" else "now",
                     **({"authority_epoch": EPOCH} if grant else {}), **({"via_hook": True} if hook else {}))
    _waiting(service, skill, letter, **({"granted_at": skill.store.now_iso()} if grant == "granted" else {}))
    ended = service._check(service.outbox.get(letter), carrier="watcher")
    assert ended["state"] == skill.store.EXPIRED and not service.outbox.active()
    return service, ended


@pytest.mark.parametrize("program", ["claude_code", "antigravity"])
def test_a_legacy_peer_watch_without_delivery_has_no_queue_receipt(delivery_skill, monkeypatch, program):
    svc = delivery_skill.service.Service(delivery_skill.state)
    look = {"seen": "queued"}
    _looks(delivery_skill, monkeypatch, program, look)
    ref = _letter(svc, delivery_skill, program)
    record = _waiting(svc, delivery_skill, ref, transport_status="sent_unconfirmed")
    assert "delivery" not in record and "authority_epoch" not in record
    for state in ("queued", "running"):
        look["seen"] = state
        facts = svc.read(correlation_id=ref, ctx=_ctx())["correlation"]
        assert facts["observed"] == facts["letter_fate"] == "unconfirmed" and facts["turn_effect"] == "unknown"
        assert svc._check(record, carrier="watcher")["state"] == delivery_skill.store.WAITING
    look["mark"] = {"took": True}
    assert svc.read(correlation_id=ref, ctx=_ctx())["correlation"]["letter_fate"] == "taken"


def test_legacy_stop_before_transport_is_distinct_from_a_lost_sender(delivery_skill):
    skill = delivery_skill
    svc = skill.service.Service(skill.state, notify=_unexpected)
    mark = {"path": str(skill.home / "projects" / "-work" / f"{SID}.jsonl"), "offset": 0,
            "session_id": SID, "prior_prompt": None, "pre_send_state": "idle"}
    ref, _ = _legacy_letter(svc, skill, "claude_code", mark, profile=str(skill.home), delivery="now")
    stopped = svc.outbox.transition(ref, state="failed", status="failed", last_error="stopped before sending")
    assert svc.read(correlation_id=ref, ctx=_ctx(), check_reply=False)["correlation"]["letter_fate"] == "not_sent"
    assert svc.outbox.get(ref) == stopped and not svc.outbox.due_notices(now=time.time() + 3600)
    # A pending send abandoned by its worker has neither field either, but ends unknown.
    lost, _ = _legacy_letter(svc, skill, "claude_code", mark, profile=str(skill.home), delivery="now")
    assert svc.outbox.recover(now=time.time() + 3600) == 1
    assert svc.read(correlation_id=lost, ctx=_ctx(), check_reply=False)["correlation"]["letter_fate"] == "watch_ended"


@pytest.mark.parametrize("version", ["1.0.0", "1.0.1", "1.0.6", "1.1.7"])
def test_antigravity_failed_after_grant_needs_evidence_of_a_prelaunch_refusal(skill, monkeypatch, version):
    ag, svc = skill.antigravity, skill.service.Service(skill.state)
    monkeypatch.setattr(ag, "read", lambda *_: {"turns": []})
    path = ag.transcript(SID)
    path.parent.mkdir(parents=True)
    _append(path, {"type": "USER_INPUT", "source": "USER", "content": "Earlier"})
    stat = path.stat()
    mark = {"path": str(path), "offset": stat.st_size, "file": [stat.st_dev, stat.st_ino]}
    if version == "1.0.6":  # pre_send_state first appeared in 1.0.5, even when the state was unknown
        mark["pre_send_state"] = "unknown"
    # Even if the watermark failed, delivery distinguishes a sender that records the requested timing.
    mode = {"delivery": "now"} if version == "1.1.7" else {}
    ref, signed = _legacy_letter(svc, skill, "antigravity", {} if mode else mark, **mode)
    detail = "exit 1" if version == "1.0.0" else "agentapi could not be started (launch_failed, exe); nothing sent"
    ended = svc.outbox.transition(ref, authority_epoch=EPOCH, granted_at=PAST, sent_at=PAST, via_hook=False,
                                  state="failed", status="failed", transport_status="failed",
                                  transport_detail=detail, last_error=detail)
    uncertain = version in ("1.0.0", "1.0.1")  # identical durable facts, however the detail was worded
    seen = svc.read(correlation_id=ref, ctx=_ctx())["correlation"]
    assert seen["letter_fate"] == ("watch_ended" if uncertain else "not_sent") and "letter_taken" not in seen
    if version == "1.0.0":
        _append(path, {"type": "SYSTEM_MESSAGE", "source": "SYSTEM", "content": signed})
        taken = svc.read(correlation_id=ref, ctx=_ctx())["correlation"]
        assert taken["take_seen_after_watch"] and taken["letter_fate"] == "taken"
        assert taken["status"] == "failed" and taken["reply_status"] == "unavailable"
    assert svc.outbox.get(ref) == ended and not svc.outbox.active()


@pytest.mark.parametrize("grant_won", [True, False])
def test_a_sidecar_wait_left_by_an_older_sender_rechecks_the_grant(delivery_skill, grant_won):
    svc = delivery_skill.service.Service(delivery_skill.state)
    ref = _letter(svc, delivery_skill, "antigravity", authority_epoch=EPOCH)
    _waiting(svc, delivery_skill, ref)
    stale = svc.outbox.transition(ref, status="sent_unconfirmed", transport_status="sent_unconfirmed")
    if grant_won:
        granted = svc.outbox.transition(ref, granted_at=delivery_skill.store.now_iso())
    current = svc._check(stale, carrier="watcher")
    if grant_won:
        assert current == granted and svc.outbox.active() == [granted]
    else:
        assert not svc.outbox.active() and delivery_skill.common.letter_fate(current) == "not_delivered"


@pytest.mark.parametrize("program, sent, seen, fate", [
    *((program, "failed", "", "not_sent") for program in PROGRAMS),
    ("claude_code", "delivered_waiting", "queued", "unconfirmed"),  # accepted, and no take seen: no queue place either
    ("antigravity", "delivered_waiting", "queued", "unconfirmed"),
    ("codex", "sent_unconfirmed", "queued", "unconfirmed"), ("cursor", "sent_unconfirmed", "unconfirmed", "unconfirmed"),
    ("codex", "queued_next_turn", "queued", "queued"), ("cursor", "queued_next_turn", "queued", "queued"),
    ("codex", "queued_held", "queued_held", "held"), ("cursor", "queued_held", "queued_held", "held")])
def test_a_send_and_a_read_say_one_fate_and_promise_no_answer_before_a_take(delivery_skill, monkeypatch, program, sent,
                                                                            seen, fate):
    look, reference = {"seen": seen}, "0b" * 16
    svc = delivery_skill.service.Service(delivery_skill.state, notify=_unexpected)
    how = _road(delivery_skill, monkeypatch, svc, program, sent, look)
    ctx = _ctx(call_ref=reference)
    ctx.task_metadata["root_task_id"] = "root5678"
    out = svc.send(ctx, program, SID, CORRECTION, wait_sec=0, **how)
    said, corr = out["guidance"], out["correlation_id"]
    assert list(out)[:2] == ["status", "letter_fate"] and out["letter_fate"] == fate and "letter_taken" not in out
    assert out["reply_status"] == ("unavailable" if fate == "not_sent" else "unknown")
    # Even for an authorized deferral the sender judges whether work depends on receipt.
    advice = delivery_skill.reports
    assert advice._NEXT[fate] in said and advice._ESCALATE in said
    assert (advice._CLAUDE_HOLD in said) is ((program, fate) == ("claude_code", "unconfirmed"))
    record = svc.outbox.get(corr)
    assert record["transport_status"] == sent and not svc.outbox.due_notices(now=time.time() + 3600)

    def read(reader):
        return svc.read(correlation_id=corr, ctx=reader)["correlation"]

    facts = read(_ctx("later001"))  # a later task of the same room
    if program == "claude_code" and fate == "unconfirmed":
        assert facts["guidance"] == said
    assert (facts["letter_fate"], facts["reply_status"]) == (fate, out["reply_status"])
    assert (facts["origin_task_id"], facts["origin_root_task_id"]) == ("abcd1234", "root5678")
    foreign = read(_ctx("other999", chat_id=2))
    assert set(foreign) <= {"corr_id", "state", "status", "created_at", "answer_kept_for"}
    assert reference not in json.dumps([out, facts, foreign])
    if fate != "not_sent":
        with monkeypatch.context() as blind:  # a look that failed names no earlier queue place as the present one
            blind.setattr(getattr(delivery_skill, program), "progress", _raises(OSError("unreadable")))
            assert read(_ctx())["letter_fate"] == "unconfirmed"
        look.update(seen="running", mark={"took": True})
        taken = read(_ctx())
        assert (taken["letter_fate"], taken["letter_taken"], taken["reply_status"]) == ("taken", True, "pending")
        assert taken.get("missed_now") == out.get("missed_now") and "take_seen_after_watch" not in taken
    assert svc.outbox.get(corr) == record  # every look only looked


@pytest.mark.parametrize("program, grant", [
    ("claude_code", ""), ("codex", ""), ("cursor", ""), ("cursor", "granted"), ("antigravity", "granted"),
    ("cursor", "none"), ("antigravity", "none")])
def test_a_watch_that_ends_untaken_owes_its_room_one_line_that_outlives_the_process(skill, seam, monkeypatch, program,
                                                                                    grant):
    controls, notes = _Controls(), []
    readers = {"notify": lambda *note: notes.append(note) or (200, {"ok": True}), "room": lambda task_id: dict(ROOM),
               "panic": controls.panic_now}
    service, ended = _untaken(skill, monkeypatch, program, grant, {"seen": "queued"}, **readers)
    key = f"peer-untaken:{ended['corr_id']}"
    assert [row["key"] for row in service.outbox.due_notices()] == [key] and service.outbox.flag.exists() and not notes
    controls.panic = True
    later = skill.service.Service(skill.state, **readers)  # the next process, its first pass during Panic
    later.watch_once()
    assert not notes and [row["key"] for row in later.outbox.due_notices()] == [key]
    controls.panic = False
    later.watch_once()
    later.watch_once()
    [(project, posted, text, incarnation)] = notes
    assert (project, posted, incarnation) == ("p1", key, "i1") and len(text) <= 400 and "\n" not in text
    assert text.startswith(f"{skill.common.DISPLAY[program]} chat ") and ended["corr_id"] in text
    assert ("never handed over" in text) is (grant == "none") and "It was not sent again." in text
    assert ASK not in text and "desktop_agent" not in text  # no words of the chat or letter, no call only a model makes
    assert not later.outbox.flag.exists() and later.outbox.get(ended["corr_id"]) == ended
    facts = later.read(correlation_id=ended["corr_id"], ctx=_ctx())["correlation"]
    assert (facts["letter_fate"], facts["reply_status"]) == (
        "not_delivered" if grant == "none" else "watch_ended", "unavailable")


@pytest.mark.parametrize("program, grant", [
    ("claude_code", ""), ("codex", ""), ("cursor", ""), ("cursor", "granted"), ("antigravity", "granted")])
def test_a_take_seen_after_the_watch_is_a_fact_of_its_own_and_silences_the_line(skill, seam, monkeypatch, program,
                                                                               grant):
    look = {"seen": "queued"}
    service, ended = _untaken(skill, monkeypatch, program, grant, look, notify=_unexpected,
                              room=lambda task_id: dict(ROOM))
    letter = ended["corr_id"]
    assert "take_seen_after_watch" not in service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    look["mark"] = {"took": True}
    facts = service.read(correlation_id=letter, ctx=_ctx())["correlation"]
    assert (facts["state"], facts["letter_fate"], facts["take_seen_after_watch"]) == ("expired", "taken", True)
    assert facts["reply_status"] == "unavailable" and "reply_text" not in facts and facts["at_expiry"]
    kept = service.read(correlation_id=letter, ctx=_ctx(), check_reply=False)["correlation"]
    assert kept["letter_fate"] == "watch_ended" and "take_seen_after_watch" not in kept  # nobody looked
    service.watch_once()  # its last look, right before the line, finds the take as well
    assert not service.outbox.due_notices(now=time.time() + 3600) and not service.outbox.flag.exists()
    assert service.outbox.get(letter) == ended  # how the watch ended stands, and nothing opens again


@pytest.mark.parametrize("change", ["stopped", "reopened", "busy", "held"])
def test_an_untaken_line_goes_only_to_the_unchanged_room_of_work_that_still_stands(skill, seam, monkeypatch, change):
    waits = change in ("busy", "held")
    notes, room, source = [], dict(ROOM), {"state": change if waits else "gone" if change == "stopped" else ""}
    service, _ = _untaken(skill, monkeypatch, "claude_code", "", {"seen": "queued"}, room=lambda task_id: dict(room),
                          notify=lambda *note: notes.append(note) or (200, {"ok": True}),
                          origin=lambda record, **kw: source["state"])
    if change == "reopened":
        room["incarnation"] = "i2"
    due = service.outbox.due_notices
    monkeypatch.setattr(service.outbox, "due_notices", lambda: due(now=time.time() + 60))
    with monkeypatch.context() as blocked:
        blocked.setattr(service, "_late_take", _unexpected)
        service.watch_once()
    assert not notes and bool(service.outbox.due_notices()) is waits  # never sent to Main instead
    source["state"] = ""
    service.watch_once()
    assert len(notes) == waits and not service.outbox.due_notices()


@pytest.mark.parametrize("during_look", ["taken", "gone", "panic", "off"])
def test_untaken_notice_checks_for_a_take_between_source_and_final_controls(skill, seam, monkeypatch, during_look):
    live, controls, source = threading.Event(), _Controls(), {"state": "", "checked": False}
    live.set()

    def origin(record, **kw):
        source["checked"] = True
        return source["state"]

    service, _ = _untaken(skill, monkeypatch, "claude_code", "", {"seen": "queued"}, room=lambda _: dict(ROOM),
                          notify=_unexpected, panic=controls.panic_now, origin=origin)

    def look(record):
        assert source["checked"]
        if during_look == "gone":
            source["state"] = "gone"
        if during_look == "off":
            live.clear()
        if during_look == "panic":
            controls.panic = True
        return during_look == "taken"

    monkeypatch.setattr(service, "_late_take", look)
    service.watch_once(live)
    assert bool(service.outbox.due_notices()) is (during_look in ("panic", "off"))


@pytest.mark.parametrize("end", ["inline", "sender_lost", "serialization_failed", "late_take"])
def test_an_inline_untaken_end_owes_one_independent_room_notice(delivery_skill, monkeypatch, end):
    notes, ticks = [], [0.0]
    svc = delivery_skill.service.Service(delivery_skill.state, notify=lambda *note: notes.append(note) or (200, {"ok": True}))
    look = {"seen": "ambiguous"}
    _road(delivery_skill, monkeypatch, svc, "claude_code", "delivered_waiting", look)
    monkeypatch.setattr(delivery_skill.service, "time", SimpleNamespace(
        monotonic=lambda: ticks[0], time=time.time, sleep=lambda sec: ticks.__setitem__(0, ticks[0] + sec)))
    due = svc.outbox.due_notices
    if end == "sender_lost":
        monkeypatch.setattr(delivery_skill.reports, "send_status", _raises(RuntimeError("the sender stopped")))
        with pytest.raises(RuntimeError, match="the sender stopped"):
            svc.send(_ctx(), "claude_code", SID, CORRECTION, wait_sec=2)
    else:
        out = svc.send(_ctx(), "claude_code", SID, CORRECTION, wait_sec=2)
        assert (out["letter_fate"], out["reply_status"], out["missed_now"]) == ("watch_ended", "unavailable", True)
        if end == "serialization_failed":
            out["cycle"] = out
            with pytest.raises(ValueError):  # the plugin cannot return this result to the host
                delivery_skill.plugin._answer(out)
        if end == "late_take":
            look.update(seen="running", mark={"took": True})
    [owed] = due(now=time.time() + 60)
    assert not due() and owed["key"] == f"peer-untaken:{owed['corr_id']}"
    monkeypatch.setattr(svc.outbox, "due_notices", lambda: due(now=time.time() + 60))
    monkeypatch.setattr(svc.outbox, "transition", _unexpected)  # no answer pointer for an untaken letter
    svc.watch_once()
    svc.watch_once()
    assert [(note[0], note[1]) for note in notes] == ([] if end == "late_take" else [(None, owed["key"])])
    assert not svc.outbox.due_notices()


def test_a_send_is_guided_by_the_snapshot_it_shows(delivery_skill, monkeypatch):
    """Claude's separate take proven just after the result was built is the next read's fact, not this status's."""
    svc = delivery_skill.service.Service(delivery_skill.state)
    _road(delivery_skill, monkeypatch, svc, "claude_code", "delivered_waiting", {"seen": "queued"})
    shown = delivery_skill.reports.send_status

    def taken_meanwhile(corr_id, *args, **kw):
        out = shown(corr_id, *args, **kw)
        svc.outbox.transition(corr_id, pre_send_watermark={"took": True, "turn_effect": "separate",
                                                           "pre_send_state": "busy"})
        return out

    monkeypatch.setattr(delivery_skill.reports, "send_status", taken_meanwhile)
    out = svc.send(_ctx(), "claude_code", SID, CORRECTION, wait_sec=0)
    assert out["letter_fate"] == "unconfirmed" and "letter_taken" not in out
    assert delivery_skill.reports._NEXT["unconfirmed"] in out["guidance"]
    assert svc.read(correlation_id=out["correlation_id"], ctx=_ctx())["correlation"]["letter_fate"] == "taken"


@pytest.mark.parametrize("kind", ["peer-untaken", "peer-reply"])
def test_a_letters_end_and_the_line_about_it_are_one_write(skill, seam, masker, monkeypatch, kind):
    notes, answered = [], kind == "peer-reply"
    _looks(skill, monkeypatch, "claude_code", {"seen": "replied", "reply": ANSWER, "mark": {"took": True}} if answered
           else {"seen": "queued"})
    readers = {"notify": lambda *note: notes.append(note) or (200, {"ok": True})}
    service = skill.service.Service(skill.state, **readers)
    letter = _letter(service, skill, "claude_code", delivery="now", expires_at=PAST)
    waiting, insert = _waiting(service, skill, letter), service.outbox._insert_notice

    def lost_after_insert(*args):
        insert(*args)
        raise sqlite3.OperationalError("synthetic write failure")

    with monkeypatch.context() as disk:
        disk.setattr(service.outbox, "_insert_notice", lost_after_insert)
        with pytest.raises(sqlite3.OperationalError, match="synthetic write failure"):
            service._check(waiting, carrier="watcher")
    assert service.outbox.get(letter) == waiting and not service.outbox.due_notices(now=time.time() + 60)
    monkeypatch.setattr(service, "_keep", lambda kept, *args, **kw: kept)  # the process ends right after that write
    service._check(waiting, carrier="watcher")
    [owed] = service.outbox.due_notices()
    assert owed["key"] == f"{kind}:{letter}" and ANSWER not in owed["text"] and not notes
    later = skill.service.Service(skill.state, **readers)
    later.watch_once()
    later.watch_once()
    assert [(note[0], note[1]) for note in notes] == [(None, f"{kind}:{letter}")]
    assert later.outbox.get(letter).get("pointer") == ("noted" if answered else None)


@pytest.mark.parametrize("claimed", [False, True])
@pytest.mark.parametrize("broken", ["{ cut off", "{}"])
def test_a_cursor_place_that_cannot_be_read_may_still_hold_the_letter(skill, seam, monkeypatch, claimed, broken):
    monkeypatch.setattr(skill.cursor, "read", lambda session_id, last_n: {"turns": []})
    service = _service(skill)
    letter = _hook_letter(service, skill)
    waiting = _waiting(service, skill, letter)
    place = _queue(service, SID, letter)
    if claimed:
        _claim(service, SID)
        place = service.outbox._slot(SID, ".taken")
    place.write_text(broken, encoding="utf-8")
    after = service._check(waiting, carrier="watcher")
    assert after["state"] == skill.store.WAITING and "could not be read" in after["last_error"]
    assert service.outbox.withdraw_cursor(SID, letter) is False and place.exists()
    assert service.outbox.get(letter) == waiting  # nothing decided: the next look asks again
    assert service.read(correlation_id=letter, ctx=_ctx())["correlation"]["letter_fate"] == "unconfirmed"
