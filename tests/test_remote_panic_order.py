"""Panic's remote steps without an engine, SSH, spawn or signal: the known remote stops are scheduled before their
intent is written and never joined; a start whose answer was lost is looked up only by its task group on its recorded
store, through a tunnel already open; the local SSH forwards Panic stops are the process ledger's, whatever Settings
name; and this process's accepted Panic stops every renewal before its flag lands."""

from __future__ import annotations

import ast
import inspect
import pathlib
import sys
import textwrap
import threading
from types import SimpleNamespace

import pytest

from ouroboros import (delegate_custody, install_identity, process_custody, remote_deadline, remote_engines,
                       remote_stops, server_control)

_REF = {"kind": "remote", "connection": "removed", "ssh_host": "unreachable.invalid", "engine_home": "/engine",
        "store": "s", "principal": "SHA256:test-host-key/1000", "remote_root": "/copies"}


def _tunnel_doubles(monkeypatch, seen, published=None):
    """Doubles for every effect of a forward's stop and for the ownership read: no signal, unlink or identity write."""
    monkeypatch.setattr(install_identity, "require_owned_root", lambda path: pathlib.Path(path))
    monkeypatch.setattr(remote_engines, "published", published or (lambda _name, _root=None: None))
    monkeypatch.setattr(remote_engines, "_stop_tunnel", lambda name, **kw: seen.append(("stop", name, kw)) or {
        "stopped": [], "unconfirmed": []})
    monkeypatch.setattr(remote_engines, "_unpublish",
                        lambda name, _root=None, **_kw: seen.append(("unpublish", name)) or True)
    monkeypatch.setattr(remote_engines, "_note", lambda *_a, **_k: None)


def test_panic_schedules_each_known_stop_before_writing_its_intent_from_the_same_read(monkeypatch, tmp_path):
    events = []
    run = SimpleNamespace(run_id="run-known", engine_ref=dict(_REF))
    start = {"invocation_id": "inv-sent", "engine_ref": dict(_REF)}
    monkeypatch.setattr(remote_stops, "remote_configured", lambda _root: True)
    monkeypatch.setattr(remote_stops, "_open_remote_runs", lambda _root: events.append("runs") or [run])
    monkeypatch.setattr(remote_stops, "_open_remote_starts", lambda _root: events.append("starts") or [start])

    def thread(*, target, args, name, daemon):
        assert daemon
        return SimpleNamespace(start=lambda: events.append((name, *args[:2]) if len(args) > 1 else name))

    def owe(root, *, runs, starts):
        assert root == tmp_path and runs == [run] and starts == [start]
        events.append("owe")
        raise OSError("simulated unwritten intent")  # the boot writes it from the Panic input

    monkeypatch.setattr(remote_stops, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(remote_stops, "record_owed_stops", owe)
    assert remote_stops.panic_stop_work(tmp_path) == {"requested": True, "owed": None, "remote_stops_scheduled": 2,
                                                      "remote_model_scan_scheduled": True}
    assert events == ["panic-remote-model-scan", "runs", ("panic-remote-run", "run", "run-known"), "starts",
                      ("panic-remote-start", "start", "inv-sent"), "owe"]


@pytest.mark.parametrize("unreadable", ["runs", "starts"])
def test_one_unreadable_side_keeps_the_other_sides_stops_and_intents(monkeypatch, tmp_path, unreadable):
    run = SimpleNamespace(run_id="run-known", engine_ref=dict(_REF), containment_fault=None)
    start = {"invocation_id": "inv-sent", "engine_ref": dict(_REF)}
    scheduled, written = [], []

    def side(name, value):
        def read(_root):
            if unreadable == name:
                raise OSError(f"{name} unreadable")
            return value
        return read

    monkeypatch.setattr(remote_stops, "remote_configured", lambda _root: True)
    monkeypatch.setattr(remote_stops, "_open_remote_runs", side("runs", [run]))
    monkeypatch.setattr(remote_stops, "_open_remote_starts", side("starts", [start]))
    monkeypatch.setattr(remote_stops, "_schedule", lambda _target, name, *_args: scheduled.append(name) or True)
    monkeypatch.setattr(remote_deadline, "mark_owed", lambda _root: 0)
    monkeypatch.setattr(delegate_custody, "record_containment_fault",
                        lambda _root, row, *_a, **_k: written.append(row.run_id) or True)
    monkeypatch.setattr(delegate_custody, "emit", lambda _root, _kind, row: written.append(row["invocation_id"]) or True)
    outcome = remote_stops.panic_stop_work(tmp_path)
    kept = ("panic-remote-start", "inv-sent") if unreadable == "runs" else ("panic-remote-run", "run-known")
    assert scheduled == ["panic-remote-model-scan", kept[0]] and written == [kept[1]]
    assert outcome["owed"] is None  # the unread side raises once the other's intents were tried; the boot writes it


def test_a_start_whose_answer_was_lost_is_looked_up_by_its_task_group_on_its_recorded_store_only(monkeypatch):
    seen = []

    class Client:  # no start_run: nothing can send the start again
        def task_group_members(self, group, *, expected_store):
            seen.append(("group", group, expected_store))
            return ["run-a", "job-b"], {}

        def cancel_run(self, member, *, reason, wait):
            seen.append(("cancel", member, reason, wait))
            return {"accepted": True}

        def close(self):
            seen.append("closed")

    monkeypatch.setattr(remote_engines, "bound_gateway", lambda ref, **kw: seen.append(("bound", kw)) or Client())
    monkeypatch.setattr(remote_stops, "task_group_id", lambda invocation: f"group-of-{invocation}")
    assert remote_stops._best_effort_stop("start", "inv-sent", dict(_REF)) == "accepted"
    assert seen == [("bound", {"timeout_sec": remote_stops._PANIC_STOP_SEC, "attach": False}),  # no new SSH session
                    ("group", "group-of-inv-sent", "s"), ("cancel", "run-a", "owner_panic", False),
                    ("cancel", "job-b", "owner_panic", False), "closed"]


@pytest.mark.parametrize(("receipt", "word"), [({"accepted": True}, "accepted"), ({"accepted": False}, "not_accepted"),
                                               ({}, "requested")])
def test_a_cancel_counts_as_accepted_only_on_the_engines_explicit_yes(monkeypatch, receipt, word):
    client = SimpleNamespace(cancel_run=lambda run, *, reason, wait: dict(receipt), close=lambda: None)
    monkeypatch.setattr(remote_engines, "bound_gateway", lambda ref, **kw: client)
    assert remote_stops._best_effort_stop("run", "run-known", dict(_REF)) == word


def test_an_empty_task_group_is_not_found_and_cancels_nothing(monkeypatch):
    client = SimpleNamespace(task_group_members=lambda group, *, expected_store: ([], {}),
                             cancel_run=lambda *_a, **_k: pytest.fail("nothing to cancel"), close=lambda: None)
    monkeypatch.setattr(remote_engines, "bound_gateway", lambda ref, **kw: client)
    monkeypatch.setattr(remote_stops, "task_group_id", lambda invocation: invocation)
    assert remote_stops._best_effort_stop("start", "inv-sent", dict(_REF)) == "not_found"


def test_panic_stops_only_the_ledger_entries_it_read_for_each_forward_whatever_settings_say(monkeypatch, tmp_path):
    entry = {"pid": 41, "purpose": remote_engines.tunnel_purpose("removed"), "scope": "daemon"}
    rows = [entry, {"pid": 42, "purpose": remote_engines.tunnel_purpose("removed"), "scope": "session"},
            {"pid": 43, "purpose": "claudexor_daemon", "scope": "daemon"},
            {"pid": 44, "purpose": remote_engines.tunnel_purpose("../outside"), "scope": "daemon"}]
    seen = []
    _tunnel_doubles(monkeypatch, seen)
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda _root: (True, rows))
    monkeypatch.setattr(remote_engines, "engine_connection_rows", lambda *_a, **_k: pytest.fail("Settings are not custody"))
    assert not tmp_path.joinpath(*remote_stops.TUNNEL_HOME).exists()  # the folder is gone; the ledger still answers
    assert server_control._remote_panic_step(tmp_path, settle=True) == {
        "requested": True, "tunnels": {"removed": {"stopped": [], "unconfirmed": [], "unpublished": False}}}
    assert seen == [("stop", "removed", {"timeout_sec": 0, "root": tmp_path.resolve(), "expected_entries": [entry]})]


def test_an_unreadable_ledger_or_tunnel_home_is_said_never_none(monkeypatch, tmp_path):
    lenient, seen = [{"pid": 41, "purpose": remote_engines.tunnel_purpose("vps"), "scope": "daemon"}], []
    _tunnel_doubles(monkeypatch, seen)
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda _root: (False, []))
    monkeypatch.setattr(process_custody, "_read_ledger", lambda _root: list(lenient))
    report = remote_stops.close_forwards(tmp_path)
    assert report["error"] == "process_custody_unreadable" and seen[0][2]["expected_entries"] == lenient
    lenient.clear()
    assert remote_stops.close_forwards(tmp_path) == {"requested": True, "tunnels": {}, "error": "process_custody_unreadable"}
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda _root: (True, []))
    tmp_path.joinpath(*remote_stops.TUNNEL_HOME).mkdir(parents=True)
    with monkeypatch.context() as patched:
        patched.setattr(pathlib.Path, "iterdir", lambda _self: (_ for _ in ()).throw(PermissionError("denied")))
        unlisted = remote_stops.close_forwards(tmp_path)
    assert unlisted == {"requested": True, "tunnels": {}, "error": "tunnel_home_unreadable"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX directory links")
def test_a_publication_is_dropped_only_while_its_generation_stays_and_never_through_a_link(monkeypatch, tmp_path):
    home, seen = tmp_path.joinpath(*remote_stops.TUNNEL_HOME), []
    (home / "reached").mkdir(parents=True)  # a folder without a known publication names nothing
    _tunnel_doubles(monkeypatch, seen)
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda _root: (True, []))
    assert remote_stops.close_forwards(tmp_path) == {"requested": True, "remote_engines": 0} and seen == []
    first = {"connection": "kept", "pid": 7, "port": 9, "control_path": "/c", "principal": "p"}
    answers = {"kept": [first, first], "moved": [{**first, "connection": "moved"}, {**first, "pid": 8}]}
    for name in ("kept", "moved", "elsewhere"):
        (home / name).mkdir()
    (home / "linked").symlink_to(home / "elsewhere", target_is_directory=True)
    monkeypatch.setattr(remote_engines, "published", lambda name, _root=None: (answers.get(name) or [None]).pop(0))
    report = remote_stops.close_forwards(tmp_path)
    assert sorted(report["tunnels"]) == ["kept", "moved"]  # never the link, never a folder it does not know
    assert report["tunnels"]["kept"]["unpublished"] and not report["tunnels"]["moved"]["unpublished"]
    assert [item for item in seen if item[0] == "unpublish"] == [("unpublish", "kept")]
    assert all(item[2]["expected_entries"] == [] for item in seen if item[0] == "stop")  # a publication signals nothing


def test_a_named_entry_not_stopped_is_unconfirmed_and_a_newer_held_generation_stays_held(monkeypatch, tmp_path):
    entry, asked = {"pid": 41, "purpose": remote_engines.tunnel_purpose("removed"), "scope": "daemon"}, []
    newer = SimpleNamespace(pid=99, wait=lambda **_kw: pytest.fail("a newer generation is never reaped here"))
    monkeypatch.setitem(remote_engines._HELD, "removed", newer)
    monkeypatch.setattr(process_custody, "pending_process_stops", lambda _root, _purposes: [])  # nothing measured
    monkeypatch.setattr(process_custody, "stop_ledgered_processes",
                        lambda *_a, **kw: asked.append(kw["expected_entries"]) or [])
    assert remote_engines._stop_tunnel("removed", timeout_sec=0, root=tmp_path, expected_entries=[entry]) == {
        "stopped": [], "unconfirmed": ["process 41 stays in custody: its stop is not confirmed"]}
    monkeypatch.setattr(process_custody, "stop_ledgered_processes", lambda *_a, **_kw: [41])
    assert remote_engines._stop_tunnel("removed", timeout_sec=0, root=tmp_path, expected_entries=[entry]) == {
        "stopped": [41], "unconfirmed": []}
    assert asked == [[entry]] and remote_engines._HELD["removed"] is newer  # its own Popen of another pid stays


def test_the_public_panic_close_takes_the_one_path_on_this_installations_root(monkeypatch):
    from ouroboros import config

    calls = []
    monkeypatch.setattr(remote_stops, "close_forwards", lambda root, names=None: calls.append((root, names)) or {})
    remote_engines.panic_close(["vps"])
    remote_engines.panic_close()
    assert calls == [(config.DATA_DIR, ["vps"]), (config.DATA_DIR, None)]  # never another root, never Settings


def test_another_installations_root_is_refused_before_anything_is_read(monkeypatch, tmp_path):
    def foreign(path):
        raise install_identity.StoreForeign(path, path)

    monkeypatch.setattr(install_identity, "require_owned_root", foreign)
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda _root: pytest.fail("read before ownership"))
    with pytest.raises(install_identity.StoreForeign):
        remote_stops.close_forwards(tmp_path)


@pytest.mark.parametrize("outcome", ["removed", "unlink_failed", "lock_busy"])
def test_panic_reports_only_completed_publication_cleanup(monkeypatch, tmp_path, outcome):
    from ouroboros import platform_layer

    folder = tmp_path.joinpath(*remote_stops.TUNNEL_HOME, "vps")
    folder.mkdir(parents=True)
    token, descriptor = folder / "token", folder / "control-api.json"
    token.write_text("synthetic token", encoding="utf-8")
    descriptor.write_text("{}", encoding="utf-8")
    facts = {"connection": "vps", "pid": 41, "port": 99, "control_path": "",
             "principal": "fake", "tokenPath": str(token)}
    unpublish, seen = remote_engines._unpublish, []
    _tunnel_doubles(monkeypatch, seen, lambda _name, _root=None: facts)
    monkeypatch.setattr(remote_engines, "_unpublish", unpublish)
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda _root: (True, []))

    def acquire(path, *, timeout_sec, **_kw):
        assert path == folder / "attach.lock" and timeout_sec == 0
        return None if outcome == "lock_busy" else 41

    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", acquire)
    monkeypatch.setattr(platform_layer, "release_exclusive_file_lock", lambda *_a: None)
    unlink = pathlib.Path.unlink

    def remove(path, **kw):
        if path == token and outcome == "unlink_failed":
            raise PermissionError("injected local write refusal")
        return unlink(path, **kw)

    monkeypatch.setattr(pathlib.Path, "unlink", remove)
    report = remote_stops.close_forwards(tmp_path)["tunnels"]["vps"]
    assert report["stopped"] == [] and report["unconfirmed"] == []
    assert report["unpublished"] is (outcome == "removed")
    assert report.get("publication_cleanup") == {"removed": None, "unlink_failed": "unconfirmed",
                                                  "lock_busy": "lock_unavailable"}[outcome]
    assert descriptor.exists() is (outcome != "removed")
    assert token.exists() is (outcome != "removed")


@pytest.mark.parametrize("pending", [False, True], ids=["already-receipted", "unconsumed-panic"])
def test_local_forward_recovery_belongs_only_to_scope_preparation(monkeypatch, tmp_path, pending):
    from ouroboros import delegate_recovery, installation_stop, process_scope, server_boot, server_entrypoint
    from supervisor import worker_chat_lane

    calls = []
    monkeypatch.setattr(process_scope, "initialize_installation_scope", lambda root: calls.append(("scope", root)))
    monkeypatch.setattr(installation_stop, "installation_panic", lambda _root, *, strict: pending)
    monkeypatch.setattr(remote_stops, "close_forwards", lambda root: calls.append(("forwards", root)) or {})
    monkeypatch.setattr(remote_stops, "cancel_open_model_operations",
                        lambda root, **kw: calls.append(("operations", root, kw["panic_identity"])))

    def unreadable(root):
        calls.append(("receive", root))
        raise PermissionError(13, "fixture: the receipt cannot be read", str(root / "active.json"))

    monkeypatch.setattr(delegate_recovery, "receive_restart_return", unreadable)
    with pytest.raises(server_entrypoint.ServerAdmissionRefused, match="requires this data root's admission"):
        server_boot.prepare_process_scope(tmp_path)
    assert calls == [], "an unadmitted boot neither cleans up nor takes a receipt"

    monkeypatch.setattr(server_entrypoint, "pin_work_root_basis", lambda _root: None)
    assert server_entrypoint.admit_data_root(tmp_path, wait_sec=0)
    for _ in range(2):  # re-entry cannot retry the receipt or Panic's local duties in this process
        with pytest.raises(server_entrypoint.ServerAdmissionRefused, match="Restart return.*active[.]json"):
            server_boot.prepare_process_scope(tmp_path)
    assert calls == [("scope", tmp_path)] + ([("forwards", tmp_path)] if pending else []) + [("receive", tmp_path)]

    calls.clear()
    monkeypatch.setattr(threading, "Thread", lambda *, target, name, daemon: SimpleNamespace(start=target))
    worker_chat_lane._remote_after_panic(tmp_path, {"id": "panic"})
    assert calls == [("operations", tmp_path, {"id": "panic"})]


def test_held_queue_and_later_panic_receipt_share_one_model_cancel_attempt(tmp_path, monkeypatch):
    panic, sent = {"id": "panic-positive"}, []
    monkeypatch.setattr(remote_stops, "remote_configured", lambda root: True)
    monkeypatch.setattr(remote_stops, "_BOOT_MODEL_CANCELS", set())
    monkeypatch.setattr(remote_stops, "_open_remote_operations", lambda root: [("operation", "old", {"store": "known"})])
    monkeypatch.setattr(remote_stops, "_best_effort_stop", lambda kind, ident, ref, **kw: sent.append(ident) or "refused")
    assert not remote_stops.cancel_open_model_operations(tmp_path, panic_identity=panic, active=lambda: False)
    assert remote_stops.cancel_open_model_operations(tmp_path, panic_identity=panic) == {"old": "refused"}
    assert remote_stops.cancel_open_model_operations(tmp_path, panic_identity=panic) == {}
    assert sent == ["old"], "a refusal neither settled the operation nor scheduled another attempt"


def test_panic_asks_the_forwards_stop_beside_the_census_and_never_joins_its_remote_attempt():
    """Static, no Panic runs: the remote request is the one attempt Panic never joins, and the forwards' stop is the
    attempt right after the census request, before the request join."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(server_control.execute_panic_stop)))
    attempts = sorted((node.lineno, ast.unparse(node.value)) for node in ast.walk(tree)
                      if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                      and ast.unparse(node.value.func) == "attempt")
    join = next(node.lineno for node in ast.walk(tree)
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "request_deadline")
    census = next(index for index, (_line, call) in enumerate(attempts) if call.startswith("attempt('scope-census'"))
    request, settle = [call for _line, call in attempts if call.startswith("attempt('remote-engines'")]
    assert request.endswith("join_request=False)")
    assert settle.endswith("settle=True), loads='ouroboros.remote_stops', settle=True)")
    assert attempts[census + 1][1] == settle and attempts[census + 1][0] < join
    assert any(isinstance(node, ast.If) and ast.unparse(node.test) == "not settle and join_request"
               and "request_threads.append(thread)" in ast.unparse(node) for node in ast.walk(tree))


def test_an_accepted_panic_in_this_process_stops_every_renewal_before_its_flag_lands(monkeypatch, tmp_path):
    assert not remote_deadline._panicked(tmp_path) and not remote_deadline._stopped({}, tmp_path)
    monkeypatch.setattr(server_control, "_restart_stop_requested", True)  # what Panic's ingress and executor set first
    assert remote_deadline._panicked(tmp_path) and not (tmp_path / "state" / "panic_stop.flag").exists()
    assert remote_deadline._stopped({}, tmp_path)  # the barrier every renewal PATCH and remote POST reads
    assert remote_deadline.renew_due(tmp_path, gateway_for=lambda _record: pytest.fail("no engine is asked")) == {}


@pytest.mark.parametrize("case,panicked", [("received", False), ("unreceived", True), ("unreadable_input", OSError),
                                           ("unreadable_receipt", True), ("none", False)])
def test_the_remote_barrier_reads_panic_as_every_gate_does(tmp_path, case, panicked):
    """#5015 O2: renewals and tunnels read Panic by ``installation_panic(strict=True)``: an input its receipt names
    (received, even one boot could not empty) is none, so remote work goes on with the start that received it; an
    unreceived input or an unreadable receipt is Panic (fail closed); an input that cannot be read raises its own
    error, as upstream ``panic_input`` does, so the remote paths keep their typed no-send refusals
    (``remote_permission_unwritten``, ``remote_start_control_unreadable``) and no renewal is made."""
    import json

    from ouroboros.installation_stop import PANIC_RECEIPT, panic_input, write_panic_input

    state = tmp_path / "state"
    state.mkdir()
    if case == "unreadable_input":
        (state / "panic_stop.flag").mkdir()
    elif case != "none":
        write_panic_input(tmp_path)
    if case == "received":
        (state / "state.json").write_text(json.dumps({PANIC_RECEIPT: panic_input(tmp_path)}), encoding="utf-8")
    elif case == "unreadable_receipt":
        (state / "state.json").write_text("{not json", encoding="utf-8")
    if panicked is OSError:  # a directory at the input's name: IsADirectoryError on POSIX, PermissionError on Windows
        with pytest.raises(OSError):
            remote_deadline._panicked(tmp_path)
        with pytest.raises(OSError):
            remote_deadline._stopped({}, tmp_path)
    else:
        assert remote_deadline._panicked(tmp_path) is panicked and remote_deadline._stopped({}, tmp_path) is panicked


def test_only_panic_doors_latch_the_in_process_termination_a_renewal_reads():
    """An ordinary Restart never sets it: only Panic's ingress, its successor stop and its executor do."""
    setters = {node.name for node in ast.walk(ast.parse(inspect.getsource(server_control)))
               if isinstance(node, ast.FunctionDef) and any(
                   isinstance(sub, ast.Assign) and getattr(sub.value, "value", None) is True
                   and any(getattr(target, "id", "") == "_restart_stop_requested" for target in sub.targets)
                   for sub in ast.walk(node))}
    assert setters == {"request", "stop_restart_successor", "execute_panic_stop"}
