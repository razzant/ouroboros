"""The next generation and connected computers (revision 12): one check where a generation ends
(``server_restart._stop_owned_daemon_for_new_pin`` → ``remote_engines.before_next_generation``), for landed HEAD or bound adoption; a pending switch owns its handoff after checkout. The marker ``ouroboros/remote_capability.json`` says which remote
bindings a body reads; a tree without it reads none. Only bindings in use that the next body does not read are
reported, and running remote sessions are stopped only when it does not manage them."""

from __future__ import annotations

import re
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest

from ouroboros import remote_deadline, remote_engines, remote_placement as placement
from tests._remote_engine_stand import choose_room_model

pytest_plugins = ("tests._remote_engine_stand",)

REPO = pathlib.Path(__file__).resolve().parents[1]
ROLLBACK_BASE = "b2dde760"
PR_COMMIT = "f835352c"
REMOTE = "claudexor@vps::codex=gpt-6"
FALLBACKS = "openrouter::anthropic/claude-opus-5.5,claudexor::codex=gpt-6-mini"
FULL = json.dumps({"reads": list(remote_engines.BINDING_KINDS)}).encode()
# A remote session's binding as a start records it (``remote_engines.remote_ref``): every field its engine is known by.
REF = {"kind": "remote", "connection": "vps", "ssh_host": "ops@build-box", "engine_home": "/srv/engine",
       "store": "store-1", "principal": "SHA256:test-host-key/1000", "remote_root": "/srv/copies"}
# That engine's row and trust as the owner saved them when Build's own model was chosen there (``choose_room_model``).
TRUSTED = {remote_engines.ENGINE_CONNECTIONS_KEY: [{"name": "vps", "label": "Build box", "ssh_host": REF["ssh_host"],
                                                    "engine_home": REF["engine_home"],
                                                    "remote_root": REF["remote_root"], "trusted": True}],
           remote_engines.TRUST_KEY: json.dumps({"vps": {"store": REF["store"], "principal": REF["principal"]}})}


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def world(tmp_path, monkeypatch):
    from ouroboros import config, projects_registry as registry

    data = tmp_path / "data"
    registry.create_project(data, "p1", name="Build")
    # Build's own model on vps, chosen through the room's door while vps was saved and trusted; the settings below
    # name no connection.
    choose_room_model(monkeypatch, tmp_path / "room-choice", data, "p1", REMOTE, **TRUSTED)
    registry.create_project(data, "p2", name="Docs")
    settings = {"OUROBOROS_MODEL": REMOTE, "OUROBOROS_MODEL_FALLBACKS": FALLBACKS,
                placement.NEW_SESSIONS_KEY: "vps",
                placement.COMPUTERS_KEY: '{"builder": "vps", "docs": "local"}'}
    monkeypatch.setattr(config, "load_settings", lambda *a, **k: dict(settings))
    monkeypatch.setattr(config, "DATA_DIR", data)
    folder = tmp_path / "permissions"
    monkeypatch.setattr(remote_deadline, "_dir", lambda root=None: folder)
    for invocation, run, policy, until, ref in (("inv-live", "run-1", "stop", None, REF),
                                                ("inv-finish", "run-2", "finish_until", 2_000_000_100.0, REF),
                                                # an older record naming its connection alone: history, never acted on
                                                ("inv-legacy", "run-3", "stop", None, {"kind": "remote",
                                                                                       "connection": "vps"})):
        remote_deadline._write({"invocation_id": invocation, "run_id": run, "connection": "vps",
                                "engine_ref": dict(ref), "policy": policy,
                                "finish_until": until, "grace": 5.0, "state": "confirmed", "boundary": "cgroup",
                                "confirmed": {"at": "x", "local": 2_000_000_000.0, "margin": 0.0, "grace": 5.0,
                                             "revision": 1}})
    events = []
    monkeypatch.setattr("supervisor.state.load_state", lambda: {"owner_chat_id": 7})
    monkeypatch.setattr("supervisor.message_bus.send_with_budget",
                        lambda chat, text, **kw: events.append(("main", text, kw.get("system_type"))) or True)

    class Engine:
        engine_ref = dict(REF)

        def cancel_run(self, run_id, reason=""):
            events.append(("cancel", run_id))
            return {"accepted": True, "status": "accepted"}  # the engine's own yes: only this is a stop accepted

        def close(self):
            pass

    monkeypatch.setattr(remote_engines, "bound_gateway", lambda ref, **kw: Engine())
    monkeypatch.setattr(remote_engines, "_HANDLED", set())
    return {"data": data, "settings": settings, "events": events, "tmp": tmp_path}


def _tree(tmp_path, marker: bytes | None, name="t"):
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "ouroboros").mkdir()
    (repo / "ouroboros" / "x.py").write_text("x = 1\n")
    if marker is not None:
        (repo / remote_engines.CAPABILITY_MARKER).write_bytes(marker)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "tree")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_this_body_declares_every_binding_kind_it_reads():
    marker = (REPO / remote_engines.CAPABILITY_MARKER).read_bytes()
    assert remote_engines.capability_kinds(marker) == frozenset(remote_engines.BINDING_KINDS)
    # No marker, a removed one or an unreadable one: compatibility is not guaranteed (never "reads nothing").
    assert remote_engines.capability_kinds(None) is None and remote_engines.capability_kinds(b"{") is None


def test_the_report_names_only_the_bindings_in_use_that_the_next_body_does_not_read(world):
    report = remote_engines.downgrade_report()
    text = " ".join(report["lines"])
    assert set(report["kinds"]) == set(remote_engines.BINDING_KINDS)
    assert "its next turn may be refused, or goes to its fallback models from Settings" in text  # every outcome
    assert f"follow Main's model ({REMOTE})" in text
    assert "Settings: vps" in text and "agents: builder" in text and "Main chat" not in text and "rooms:" not in text
    # The finish time asked is the owner's choice, not an end: counted, and only the engines' promised end is a time.
    assert re.search(r"stop them by \w{3} \d{1,2} \d{2}:\d{2} \(UTC[+-]\d{2}:\d{2}\) at the latest; 1 of them were allowed to finish "
                     r"on their own\.", text) and remote_engines._clock(2_000_000_100.0) not in text
    assert report["guaranteed"] is False and "or still runs on vps if that version reads such a route" in text
    partial = remote_engines.downgrade_report(frozenset(remote_engines.BINDING_KINDS) - {"placement_agent"})
    assert partial["kinds"] == ["placement_agent"] and len(partial["lines"]) == 1
    world["settings"]["OUROBOROS_MODEL_FALLBACKS"] = ""
    reads_all_but_main = frozenset(remote_engines.BINDING_KINDS) - {"remote_main"}
    said = " ".join(remote_engines.downgrade_report(reads_all_but_main)["lines"])
    assert "its next turn is refused (no fallback models are set)" in said and "still runs" not in said


@pytest.mark.parametrize("main", ["openrouter::anthropic/claude-opus-5.5", "claudexor::codex=gpt-6"])
def test_a_room_on_a_computer_follows_main_on_a_key_or_this_macs_subscription(world, main):
    world["settings"]["OUROBOROS_MODEL"] = main
    reads = frozenset(remote_engines.BINDING_KINDS) - {"remote_room_model"}
    assert f"follow Main's model ({main})" in " ".join(remote_engines.downgrade_report(reads)["lines"])


def test_the_downgrade_reports_remote_ordinary_choices_under_rules(world):
    from ouroboros.composer_cognition import update_project_model_choice

    for project_id in ("p1", "p2"):
        update_project_model_choice(world["data"], project_id, {"kind": "rules"})
    supported = frozenset(remote_engines.BINDING_KINDS)
    rooms = [{"id": "p1", "name": "Build", "model": REMOTE}]
    current = remote_engines.downgrade_report(supported)
    assert current["rooms"] == rooms and current["lines"] == []
    old = remote_engines.downgrade_report(supported - {"remote_room_model"})
    assert old["rooms"] == rooms and old["kinds"] == ["remote_room_model"]
    assert "ordinary route" in old["lines"][0] and "(Build) will follow Main's model" in old["lines"][0]
    unknown = remote_engines.downgrade_report(None)
    assert any("(Build) may follow Main's model" in line for line in unknown["lines"])


def test_the_next_body_is_resolved_like_the_engine_pin(world, monkeypatch):
    """Restore, vcs_rollback and Replace to an older tree record a switch intent; adopt_commit binds a candidate;
    Update, vcs_pull_ff, vcs_revert and Restart leave the landed checkout (its committed HEAD, never the working
    copy). A tree without the marker is read by what it holds (before remote engines: nothing); a removed candidate
    marker or an unreadable one is no guarantee (``None``)."""
    from ouroboros import body_adoption, config, store_switch

    old, old_sha = _tree(world["tmp"], None, "old")
    new, new_sha = _tree(world["tmp"], FULL, "new")
    full = frozenset(remote_engines.BINDING_KINDS)
    monkeypatch.setattr(config, "REPO_DIR", new)
    monkeypatch.setattr(body_adoption, "candidate_file_state", lambda *_: ("none", None))
    monkeypatch.setattr(store_switch, "read_switch_intent", lambda root: {"target_sha": old_sha})
    assert remote_engines.next_generation_kinds() == (new_sha, full), "an intent is not the landed body"
    monkeypatch.setattr(config, "REPO_DIR", old)
    for state, raw, expected in (("changed", FULL, full), ("unknown", None, None)):  # unknown: removed or unread
        monkeypatch.setattr(body_adoption, "candidate_file_state", lambda root, rel, s=state, r=raw: (s, r))
        assert remote_engines.next_generation_kinds() == ("adoption", expected)
    monkeypatch.setattr(config, "REPO_DIR", new)
    monkeypatch.setattr(body_adoption, "candidate_file_state", lambda root, rel: ("untouched", None))
    assert remote_engines.next_generation_kinds() == ("adoption", full)  # HEAD's marker: the candidate derives from it
    monkeypatch.setattr(body_adoption, "candidate_file_state", lambda root, rel: ("none", None))
    assert remote_engines.next_generation_kinds() == (new_sha, full)
    (new / remote_engines.CAPABILITY_MARKER).write_text("{}")  # an uncommitted working-copy edit is not the answer
    assert remote_engines.next_generation_kinds() == (new_sha, full)
    monkeypatch.setattr(config, "REPO_DIR", old)
    assert remote_engines.next_generation_kinds() == (old_sha, frozenset())  # a body before remote engines


def test_an_adoption_candidate_is_told_apart_untouched_changed_or_unknown(tmp_path, monkeypatch):
    from ouroboros import body_adoption, body_switch

    handoff = {"phase": "authorized", "restart_bound": True, "cand": "c", "repo_dir": str(tmp_path),
               "switch": [{"path": remote_engines.CAPABILITY_MARKER}]}
    directory = body_adoption.helper_dir(tmp_path)
    directory.mkdir(parents=True)
    body_switch.write_handoff(str(directory), handoff)
    monkeypatch.setattr(body_adoption, "_candidate_bytes", lambda row, rel: None)  # removed, or git did not answer
    assert body_adoption.candidate_file_state(tmp_path, remote_engines.CAPABILITY_MARKER) == ("unknown", None)
    monkeypatch.setattr(body_adoption, "_candidate_bytes", lambda row, rel: FULL)
    assert body_adoption.candidate_file_state(tmp_path, remote_engines.CAPABILITY_MARKER) == ("changed", FULL)
    handoff["switch"] = [{"path": "ouroboros/other.py"}]
    body_switch.write_handoff(str(directory), handoff)
    assert body_adoption.candidate_file_state(tmp_path, remote_engines.CAPABILITY_MARKER) == ("untouched", None)
    handoff["phase"] = "switched"
    body_switch.write_handoff(str(directory), handoff)
    assert body_adoption.candidate_file_state(tmp_path, remote_engines.CAPABILITY_MARKER) == ("none", None)


@pytest.mark.parametrize("broken", ["marker", "malformed", "route"])
def test_only_a_proven_absent_marker_allows_the_route_probe(world, monkeypatch, broken):
    from ouroboros import store_switch

    marker, route = remote_engines.CAPABILITY_MARKER, "ouroboros/remote_engines.py"
    repo, _ = _tree(world["tmp"], {"marker": FULL, "malformed": b"{", "route": None}[broken], "unread")
    (repo / route).write_bytes(b"# route reader")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "reader")
    sha = _git(repo, "rev-parse", "HEAD")
    if broken != "malformed":
        oid = _git(repo, "rev-parse", f"{sha}:{route if broken == 'route' else marker}")
        (repo / ".git" / "objects" / oid[:2] / oid[2:]).rename(repo / ".git" / "missing")
    probes = []
    read = store_switch.target_file_bytes

    def observe(repo, sha, path):
        probes.append(path)
        return read(repo, sha, path)

    monkeypatch.setattr(store_switch, "target_file_bytes", observe)
    assert remote_engines.target_kinds(repo, sha) is None
    assert probes == ([marker, route] if broken == "route" else [marker])
    assert remote_engines.downgrade_report(None)["guaranteed"] is False


def test_a_mac_without_a_local_claudexor_still_runs_the_check(world, monkeypatch):
    """Every requested restart's teardown runs it before it looks at the owned engine at all, so a Mac where no
    local Claudexor is provisioned (the early return in ``_stop_owned_daemon_for_new_pin``) is covered."""
    from ouroboros import claudexor_daemon, server_restart, store_switch

    calls = []
    monkeypatch.setattr(remote_engines, "next_generation_kinds", lambda: ("checkout", None))
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda: calls.append("engine") or False)
    monkeypatch.setattr(store_switch, "read_switch_intent", lambda *_: {"target_sha": "a" * 40})
    server_restart._stop_owned_daemon_for_new_pin()
    assert not world["events"] and calls == ["engine"]
    calls.clear()
    monkeypatch.setattr(store_switch, "read_switch_intent", lambda *_: None)
    server_restart._stop_owned_daemon_for_new_pin()
    kinds = [event[0] for event in world["events"]]
    assert kinds[:2] == ["cancel", "cancel"] and "main" in kinds and calls == ["engine"]
    text = next(event[1] for event in world["events"] if event[0] == "main")
    assert "vps: stop accepted" in text and "allowed to finish on their own." in text
    server_restart._stop_owned_daemon_for_new_pin()  # the same next body is said once
    assert [event[0] for event in world["events"]].count("main") == 1


@pytest.mark.parametrize("target", ["compatible", "legacy", "panic"])
def test_restart_reads_remote_capabilities_after_stop(world, monkeypatch, target):
    """Exercise both Git admissions without starting a child. Panic can arrive between HEAD and its marker."""
    from ouroboros import claudexor_daemon, config, server_control, server_restart, store_switch
    from ouroboros.tools import shell_process
    from supervisor import git_ops

    repo, sha, marker = world["tmp"], "a" * 40, remote_engines.CAPABILITY_MARKER
    reads = []

    def head(argv, **kwargs):
        with shell_process.tracked_start():
            reads.append(argv[-1])
            if target == "panic":
                monkeypatch.setattr(server_control, "_restart_stop_requested", True)
            return 0, sha, ""

    def files(directory, commit, paths):
        with shell_process.tracked_start():
            reads.append((directory, commit, tuple(paths)))
            return {marker: FULL if target == "compatible" else b'{"reads":[]}'}

    def close():
        with pytest.raises(shell_process.CommandAdmissionClosed), shell_process.tracked_start():
            pytest.fail("the tunnel stop inherited Git admission")
        world["events"].append(("close",))
        return {}

    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda: False)
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", head)
    monkeypatch.setattr(store_switch, "read_target_files", files)
    monkeypatch.setattr(remote_engines, "_close_tunnels", close)
    monkeypatch.setattr(shell_process, "stop_begun", lambda: True)
    assert store_switch.rev_parse(repo, "HEAD") == ""
    server_restart._stop_owned_daemon_for_new_pin()
    assert store_switch.rev_parse(repo, "HEAD") == ""
    assert reads == ["HEAD^{commit}"] + ([] if target == "panic" else [(repo, sha, (marker,))])
    if target == "legacy":
        assert [event[0] for event in world["events"]] == ["cancel", "cancel", "close", "main"]
        assert "does not read" in world["events"][-1][1]
    else:
        assert world["events"] == []
        assert remote_deadline.read("inv-live").get("owed_stop") is not True


def test_a_target_that_reads_every_binding_has_no_report_and_no_stop(world, monkeypatch):
    assert remote_engines.downgrade_report(frozenset(remote_engines.BINDING_KINDS))["lines"] == []
    monkeypatch.setattr(remote_engines, "downgrade_report", lambda *a, **kw: pytest.fail("unneeded Project scan"))
    for split in (b'{"reads": %s, "note": "split modules"}' % json.dumps(list(remote_engines.BINDING_KINDS)).encode(),
                  FULL):
        assert remote_engines.before_next_generation("update", remote_engines.capability_kinds(split)) is None
    assert world["events"] == []
    assert remote_deadline.read("inv-live").get("owed_stop") is not True


def test_the_stop_is_bounded_and_an_unanswered_one_names_its_deadline(world, monkeypatch):
    import threading

    release = threading.Event()

    class Hanging:
        engine_ref = dict(REF)

        def cancel_run(self, run_id, reason=""):
            release.wait(30)  # an engine that does not answer within the budget

        def close(self):
            pass

    monkeypatch.setattr(remote_engines, "bound_gateway", lambda ref, **kw: Hanging())
    started = time.monotonic()
    report = remote_engines.before_next_generation("x", None)
    assert time.monotonic() - started < remote_engines.STOP_BUDGET_SEC + 3
    assert {item["stop"] for item in report["stops"] if item["run_id"] != "run-3"} == {"unconfirmed"}
    assert re.search(r"stop not confirmed, its deadline stops it by \w{3} \d{1,2} \d{2}:\d{2} \(UTC[+-]\d{2}:\d{2}\)", world["events"][-1][1])
    assert remote_deadline.read("inv-live")["owed_stop"] is True
    release.set()
    for thread in [t for t in threading.enumerate() if t.name == "remote-stop-next-gen"]:
        thread.join(5)


def test_an_old_record_without_its_whole_binding_is_named_never_stopped_through_todays_connection(world):
    """Only a record that proves its engine, store and run is stopped there, through an engine proving the same; an
    older one naming its connection alone stays history (said, not sent), and one run id on two engines keeps two
    outcomes."""
    other = {**REF, "store": "store-2"}  # the same name and address, another store: another engine
    remote_deadline._write({"invocation_id": "inv-elsewhere", "run_id": "run-1", "connection": "vps",
                            "engine_ref": other, "policy": "stop", "grace": 5.0, "state": "confirmed",
                            "boundary": "cgroup",
                            "confirmed": {"at": "x", "local": 2_000_000_000.0, "margin": 0.0, "grace": 5.0,
                                         "revision": 1}})
    report = remote_engines.before_next_generation("x", None)
    legacy = [item for item in report["stops"] if item["run_id"] == "run-3"]
    assert [(item["stop"], item["code"]) for item in legacy] == [("not_sent", "remote_engine_unproven")]
    assert ("cancel", "run-3") not in world["events"] and [e for e in world["events"] if e == ("cancel", "run-1")] == [
        ("cancel", "run-1")], "run-1 is stopped on its own engine only"
    run_one = sorted(item["stop"] for item in report["stops"] if item["run_id"] == "run-1")
    assert run_one == ["accepted", "unconfirmed"], "each session keeps its own outcome"
    assert "no stop sent, its record does not prove its engine and store" in world["events"][-1][1]
    assert remote_deadline.read("inv-legacy")["owed_stop"] and remote_deadline.read("inv-legacy")["run_id"] == "run-3"


@pytest.mark.parametrize("exit_path", ["direct", "deferred", "boot"])
@pytest.mark.parametrize("checkout", ["refused", "wrong_head", "accepted"])
def test_remote_handoff_waits_for_actual_checkout(exit_path, checkout, tmp_path, monkeypatch):
    from ouroboros import store_switch
    from supervisor import update_merge
    from tests._workspace_git import stub_switch_target

    root = tmp_path / "data"
    target, head = "a" * 40, "b" * 40
    events = []
    monkeypatch.setattr(update_merge._g, "REPO_DIR", tmp_path, raising=False)
    monkeypatch.setattr(update_merge._g, "DRIVE_ROOT", root, raising=False)
    stub_switch_target(monkeypatch, {"ouroboros/dialogue_store.py": b"# no shared threads"} if exit_path != "direct" else {})
    monkeypatch.setattr(store_switch, "_hand_off_stores", lambda *_: "")
    monkeypatch.setattr(store_switch, "_preflight", lambda *_: "")
    monkeypatch.setattr(store_switch, "_write_receipt", lambda *_: None)
    monkeypatch.setattr(store_switch, "_progress", lambda *_a, **_kw: None)
    monkeypatch.setattr("ouroboros.dialogue_import.expand_for_older_body", lambda *_: {})
    monkeypatch.setattr("ouroboros.deployment_policy.body_replacement_refusal", lambda: "")
    monkeypatch.setattr(store_switch, "rev_parse", lambda repo, ref: head if ref == "HEAD" else ref)

    def prepare(data, repo, sha, door):
        assert (pathlib.Path(data), repo, sha, door) == (root, tmp_path, target, "boot_smoke_rollback")
        assert head != target
        events.append("bind")
        return lambda: events.append(("acted", head))

    def reset(*_):
        nonlocal head
        assert events == ["bind"]
        events.append("checkout")
        if checkout == "accepted":
            head = target
        return checkout != "refused", checkout

    monkeypatch.setattr(store_switch, "_prepare_remote_switch", prepare)
    monkeypatch.setattr(update_merge, "rollback_managed_update_on_boot", reset)
    ok, _, facts = update_merge._boot_smoke_rollback({"pre_update_sha": target}, "smoke")
    if exit_path != "direct":
        assert ok and facts["rollback_deferred"] and not events
        if exit_path == "boot":
            result = store_switch.resume_pending_switch(root, repo_dir=tmp_path, owner=reset)
        else:
            result = store_switch.run_switch_seam(root, repo_dir=tmp_path, owner=reset)
        assert result["status"] == ("switched" if checkout == "accepted" else "switch_failed")
    assert events == ["bind", "checkout"] + ([ ("acted", target) ] if checkout == "accepted" else [])


def test_the_legacy_handoff_captures_the_live_custody_before_tree_move(tmp_path, monkeypatch):
    from ouroboros import store_switch

    from ouroboros import config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    records = [{"invocation_id": "recorded-before-retirement"}]
    calls = []
    monkeypatch.setattr(remote_engines, "target_kinds", lambda *_: frozenset())
    monkeypatch.setattr(remote_deadline, "current_sessions", lambda root, **kw: records if kw == {"read_only": True} else pytest.fail("not a snapshot"))
    monkeypatch.setattr(remote_engines, "downgrade_report", lambda *_a, **_kw: {"lines": []})
    monkeypatch.setattr(remote_engines, "before_next_generation", lambda *a, **kw: calls.append((a, kw)))
    pending = store_switch._prepare_remote_switch(tmp_path, tmp_path, "a" * 40, "ui_rollback")
    assert pending is not None and not calls
    monkeypatch.setattr(remote_deadline, "current_sessions", lambda *_: pytest.fail("store was retired"))
    monkeypatch.setattr(remote_engines, "before_next_generation", lambda *_a, **_kw: pytest.fail("late lookup"))
    pending()
    assert calls == [(("a" * 40, frozenset()), {"door": "ui_rollback", "drive_root": tmp_path, "session_records": records, "prepared_report": {"lines": []}})]


def test_a_tree_without_a_marker_is_read_by_what_it_holds_one_projection(world):
    """A body before remote engines reads none (a guaranteed "refused or fallback"); one with the remote engines
    contribution but no marker serves Main's and a room's engine route itself, so no refusal is made up for it."""
    plain, plain_sha = _tree(world["tmp"], None, "plain")
    assert remote_engines.target_kinds(plain, plain_sha) == frozenset()
    proto, proto_sha = _tree(world["tmp"], None, "proto")
    (proto / "ouroboros" / "remote_engines.py").write_text("# the contribution's reader\n")
    _git(proto, "add", "-A")
    _git(proto, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "proto")
    proto_sha = _git(proto, "rev-parse", "HEAD")
    kinds = remote_engines.target_kinds(proto, proto_sha)
    assert kinds == frozenset({"remote_main", "remote_room_model"})
    text = " ".join(remote_engines.downgrade_report(kinds)["lines"])
    assert "Main runs on" not in text and "may" not in text
    assert remote_engines.target_kinds(plain, "0" * 40) is None  # an unresolvable target is unread


def test_returning_to_the_pr_commit_keeps_mains_engine_route_and_names_the_rest(world):
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{PR_COMMIT}^{{commit}}"],
                      capture_output=True).returncode != 0:
        pytest.skip(f"{PR_COMMIT} is not in this checkout's history")
    kinds = remote_engines.target_kinds(REPO, _git(REPO, "rev-parse", PR_COMMIT))
    assert kinds == frozenset({"remote_main", "remote_room_model"})  # it parses claudexor@<name>:: itself
    report = remote_engines.before_next_generation(PR_COMMIT, kinds, door="ui_rollback")
    lines = " ".join(report["lines"])
    assert "remote_main" not in report["kinds"] and "agents: builder" in lines
    assert "does not read" in world["events"][-1][1]


def test_vcs_rollback_shows_the_report_before_and_after_confirmation(world):
    from types import SimpleNamespace

    from ouroboros.tools import git_rollback

    repo, sha = _tree(world["tmp"], None, "rb")
    queued = []
    ctx = SimpleNamespace(serving_repo_dir=str(repo), repo_dir=str(repo), task_id="t",
                          event_queue=SimpleNamespace(put_nowait=queued.append))
    assert "Main runs on vps" in git_rollback._rollback_to_target(ctx, sha, confirm=False)
    done = git_rollback._rollback_to_target(ctx, sha, confirm=True)
    assert queued and "also said in Main before the code changes" in done
    full, full_sha = _tree(world["tmp"], FULL, "full")
    ctx.serving_repo_dir = ctx.repo_dir = str(full)
    assert "Connected computers" not in git_rollback._rollback_to_target(ctx, full_sha, confirm=False)


_OLD_SENDS = r'''
import json, socket, sys
attempts = []
def refuse(*args, **kwargs):
    attempts.append(repr(args[:2])[:200])
    raise OSError("recording transport")
socket.create_connection = refuse
socket.socket.connect = lambda self, address: refuse(address)
from ouroboros.llm_routing import resolve_target
settings = json.load(open(sys.argv[1]))
out = {}
for model in [settings["OUROBOROS_MODEL"], *settings["OUROBOROS_MODEL_FALLBACKS"].split(",")]:
    try:
        out[model] = resolve_target(model, settings)["provider"]
    except Exception as exc:
        out[model] = "refused:" + (getattr(exc, "code", "") or type(exc).__name__)
out["attempts"] = attempts
print(json.dumps(out))
'''


def test_the_body_before_sends_only_along_the_routes_the_report_names(world, tmp_path):
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{ROLLBACK_BASE}^{{commit}}"],
                      capture_output=True).returncode != 0:
        pytest.skip(f"{ROLLBACK_BASE} is not in this checkout's history")
    old = tmp_path / "old-body"
    old.mkdir()
    archive = subprocess.run(["git", "-C", str(REPO), "archive", ROLLBACK_BASE, "ouroboros"], capture_output=True,
                             check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(old)], input=archive, check=True)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({**world["settings"], "OPENROUTER_API_KEY": "sk-test"}), encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONPATH=str(old), OUROBOROS_DATA_DIR=str(tmp_path / "old-data"))
    result = subprocess.run([sys.executable, "-c", _OLD_SENDS, str(path)], capture_output=True, text=True, env=env,
                            cwd=str(old), timeout=180)
    assert result.returncode == 0, result.stderr[-2000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out[REMOTE] == "refused:connection_unavailable"
    kinds = remote_engines.target_kinds(REPO, _git(REPO, "rev-parse", ROLLBACK_BASE))
    named = " ".join(remote_engines.downgrade_report(kinds)["lines"])
    sendable = [model for model in FALLBACKS.split(",") if not out[model].startswith("refused")]
    assert sendable and all(model in named for model in sendable)
    assert out["attempts"] == []


def test_remote_sessions_are_asked_to_stop_before_this_installations_tunnels_close(world, monkeypatch):
    events = world["events"]
    monkeypatch.setattr(remote_engines, "engine_connection_rows", lambda settings=None: [{"name": "vps"}])
    monkeypatch.setattr(remote_engines, "retire", lambda name, reason="": events.append(("retire", name)) or True)
    report = remote_engines.before_next_generation("old", None)
    kinds = [event[0] for event in events]
    assert kinds.index("retire") > max(index for index, kind in enumerate(kinds) if kind == "cancel")
    assert report["closed"] == ["vps"] and "local tunnels stopped for vps" in events[-1][1]


def test_an_idle_tunnel_closes_when_the_next_body_does_not_manage_remote_work(world, monkeypatch):
    """A return to a body without remote engines while nothing is in use and nothing runs there: every tunnel of this
    installation still closes by its own custody, an unconfirmed close is said as that, and nothing is opened, no
    engine asked. A body that manages remote sessions keeps them, and one where none of ours ran says nothing."""
    events = world["events"]
    monkeypatch.setattr(remote_engines, "downgrade_report", lambda kinds=None, *a, **k: {
        "lines": [], "kinds": [], "guaranteed": kinds is not None, "sessions": []})
    monkeypatch.setattr(remote_engines, "engine_connection_rows",
                        lambda settings=None: [{"name": "vps"}, {"name": "lab"}, {"name": "spare"}])
    outcomes = {"vps": True, "lab": None, "spare": False}
    monkeypatch.setattr(remote_engines, "retire",
                        lambda name, reason="": events.append(("retire", name, reason)) or outcomes[name])
    for opener in ("stop_remote_sessions", "bound_gateway", "gateway", "tunnel"):
        monkeypatch.setattr(remote_engines, opener,
                            lambda *a, _name=opener, **k: pytest.fail(f"an idle close reached {_name}"))
    full = frozenset(remote_engines.BINDING_KINDS)
    assert remote_engines.before_next_generation("same", full) is None
    assert not [event for event in events if event[0] == "retire"], "a body that manages them keeps them"
    report = remote_engines.before_next_generation("plain", frozenset(), door="ui_rollback")
    assert [event[1:] for event in events if event[0] == "retire"] == [
        ("vps", "next_generation"), ("lab", "next_generation"), ("spare", "next_generation")]
    assert report["stops"] == [] and report["unconfirmed_tunnels"] == ["lab"]
    assert events[-1][0] == "main"
    text = events[-1][1]
    assert text.startswith("The next body (ui_rollback, plain) does not manage remote engines.")
    assert "local tunnels stopped for vps" in text
    assert "the tunnel to lab is not confirmed closed and may still be open" in text and "spare" not in text
    events.clear()
    outcomes.update(vps=False, lab=False)
    assert remote_engines.before_next_generation("quiet", None) is None, "none of ours ran: nothing to say"
    assert [event[1] for event in events if event[0] == "retire"] == ["vps", "lab", "spare"]
    assert not [event for event in events if event[0] == "main"]


def test_only_the_engines_own_yes_is_a_stop_accepted_and_the_stop_kept_here_rides_beside_it(world, monkeypatch):
    """Two engines numbered a run the same and each session keeps its own engine's verdict: only ``accepted: true``
    is a stop accepted, an empty or negative answer accepted nothing (its own deadline still bounds it), and the stop
    this Mac kept (``stopIntent``) is said beside the verdict, never in its place."""
    remote_deadline._write({"invocation_id": "inv-elsewhere", "run_id": "run-1", "connection": "vps",
                            "engine_ref": {**REF, "store": "store-2"}, "policy": "stop", "grace": 5.0,
                            "state": "confirmed", "boundary": "cgroup",
                            "confirmed": {"at": "x", "local": 2_000_000_000.0, "margin": 0.0, "grace": 5.0,
                                         "revision": 1}})
    receipts = {("store-1", "run-1"): {"accepted": True, "status": "accepted", "stopIntent": "recorded"},
                ("store-1", "run-2"): {"accepted": False, "status": "rejected", "stopIntent": "recorded"},
                ("store-2", "run-1"): {"stopIntent": "no_permission"}}  # an empty verdict

    class Receipts:
        def __init__(self, ref):
            self.engine_ref = dict(ref)

        def cancel_run(self, run_id, reason=""):
            return receipts[(self.engine_ref["store"], run_id)]

        def close(self):
            pass

    monkeypatch.setattr(remote_engines, "bound_gateway", lambda ref, **kw: Receipts(ref))
    said = sorted((item["run_id"], item["stop"], item.get("code", ""), item.get("stop_intent", ""), item["by"])
                  for item in remote_engines.stop_remote_sessions() if item["run_id"] != "run-3")
    assert said == [("run-1", "accepted", "", "recorded", 2_000_000_005.0),
                    ("run-1", "unconfirmed", "cancel_not_accepted", "no_permission", 2_000_000_005.0),
                    ("run-2", "unconfirmed", "cancel_not_accepted", "recorded", 2_000_000_005.0)]


_PR_SENDS = r'''
import json, socket, sys
attempts = []
def refuse(*args, **kwargs):
    attempts.append(repr(args[:2])[:200])
    raise OSError("recording transport")
socket.create_connection = refuse
socket.socket.connect = lambda self, address: refuse(address)
from ouroboros.llm_routing import resolve_target
settings = json.load(open(sys.argv[1]))
try:
    target = resolve_target(settings["OUROBOROS_MODEL"], settings)
    out = {"main": {"provider": target.get("provider"), "connection": target.get("connection", "")}}
except Exception as exc:
    out = {"main": "refused:" + (getattr(exc, "code", "") or type(exc).__name__)}
out["attempts"] = attempts
print(json.dumps(out))
'''


def test_returning_to_the_pr_commit_sends_main_only_along_an_outcome_the_report_names(world, tmp_path):
    """f835352c reads claudexor@<name>:: routes itself: with the connection saved and no fallbacks, Main resolves to
    that same engine, which the no-guarantee report names among its outcomes."""
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{PR_COMMIT}^{{commit}}"],
                      capture_output=True).returncode != 0:
        pytest.skip(f"{PR_COMMIT} is not in this checkout's history")
    old = tmp_path / "pr-body"
    old.mkdir()
    archive = subprocess.run(["git", "-C", str(REPO), "archive", PR_COMMIT, "ouroboros"], capture_output=True,
                             check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(old)], input=archive, check=True)
    world["settings"]["OUROBOROS_MODEL_FALLBACKS"] = ""
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({**world["settings"], "OUROBOROS_ENGINE_CONNECTIONS": [
        {"name": "vps", "ssh_host": "build.invalid"}]}), encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONPATH=str(old), OUROBOROS_DATA_DIR=str(tmp_path / "pr-data"))
    result = subprocess.run([sys.executable, "-c", _PR_SENDS, str(path)], capture_output=True, text=True, env=env,
                            cwd=str(old), timeout=180)
    assert result.returncode == 0, result.stderr[-2000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    kinds = remote_engines.target_kinds(REPO, _git(REPO, "rev-parse", PR_COMMIT))
    named = " ".join(remote_engines.downgrade_report(kinds)["lines"])
    assert out["main"] == {"provider": "claudexor", "connection": "vps"}
    # One projection: the PR body serves Main's engine route itself, so the report invents no refusal for it.
    assert "Main runs on" not in named and out["attempts"] == []


_PR_REACHES = r'''
import json, sys
from ouroboros import remote_engines
remote_engines._ssh_executable = lambda: sys.argv[2]
from ouroboros.llm_claudexor import metadata_gateway
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_models import claudexor_engine
settings = json.load(open(sys.argv[1]))
main = settings["OUROBOROS_MODEL"]
target = resolve_target(main, settings)
engine = claudexor_engine(main)
client = metadata_gateway(engine=engine)  # the engine Main's route selects in that body
try:
    sources = client.list_model_sources()
finally:
    client.close()
    remote_engines.retire(engine)
print(json.dumps({"connection": target.get("connection"), "engine": engine,
                  "sources": [row.get("id") for row in sources.get("sources") or []]}))
'''


@pytest.mark.usefixtures("world")
def test_returning_to_the_pr_commit_reaches_build_box_for_main_with_no_fallbacks(host, tmp_path, world):
    """Positive case (Astra): Remote off, build-box reachable, no fallbacks. The PR body selects build-box from
    Main's route and its request reaches that engine (recorded by the stand), an outcome the report names."""
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{PR_COMMIT}^{{commit}}"],
                      capture_output=True).returncode != 0:
        pytest.skip(f"{PR_COMMIT} is not in this checkout's history")
    pr = tmp_path / "pr-reach"
    pr.mkdir()
    archive = subprocess.run(["git", "-C", str(REPO), "archive", PR_COMMIT, "ouroboros", "supervisor"],
                             capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(pr)], input=archive, check=True)
    main = "claudexor@vps::codex=gpt-6-remote"
    settings = {"OUROBOROS_MODEL": main, "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_REMOTE_EXECUTION": "",
                "OUROBOROS_ENGINE_CONNECTIONS": [{k: v for k, v in host.rows[0].items() if k != "trusted"}]}
    world["settings"].update(OUROBOROS_MODEL=main, OUROBOROS_MODEL_FALLBACKS="")
    path = tmp_path / "pr-settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONPATH=str(pr), OUROBOROS_DATA_DIR=str(tmp_path / "pr-data"),
               OUROBOROS_ENGINE_CONNECTIONS=json.dumps(settings["OUROBOROS_ENGINE_CONNECTIONS"]))
    before = len(host.state["calls"])
    result = subprocess.run([sys.executable, "-c", _PR_REACHES, str(path), str(tmp_path / "bin" / "ssh")],
                            capture_output=True, text=True, env=env, cwd=str(pr), timeout=180)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    reached = [call["path"] for call in host.state["calls"][before:]]
    assert out["connection"] == "vps" and out["engine"] == "vps" and out["sources"] == ["codex"]
    assert "/v2/handshake" in reached and "/v2/model-sources" in reached  # it was sent, and to build-box
    kinds = remote_engines.target_kinds(REPO, _git(REPO, "rev-parse", PR_COMMIT))
    named = " ".join(remote_engines.downgrade_report(kinds)["lines"])
    assert "Main runs on" not in named  # what the report says is what that body did



_PR_MAIN_TURN = r'''
import json, sys
from ouroboros import remote_engines
remote_engines._ssh_executable = lambda: sys.argv[2]
from ouroboros.llm_claudexor import chat_claudexor
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_models import claudexor_engine
settings = json.load(open(sys.argv[1]))
main = settings["OUROBOROS_MODEL"]
target = resolve_target(main, settings)  # Main's own route, as that body resolves it for a turn
try:
    chat_claudexor(target, [{"role": "user", "content": "Reply with one word."}], None, max_tokens=64,
                   model_role="main")
    outcome = "answered"
except Exception as exc:
    outcome = f"{type(exc).__name__}:{getattr(exc, 'code', '')}"
finally:
    remote_engines.retire(claudexor_engine(main))
print(json.dumps({"connection": target.get("connection"), "outcome": outcome}))
'''


@pytest.mark.usefixtures("world")
def test_returning_to_the_pr_commit_sends_mains_model_request_to_build_box(host, tmp_path, world):
    """Positive case (Astra), the model request itself: Remote off, build-box reachable, no fallbacks. The PR body's
    own Main turn (``llm_claudexor.chat_claudexor`` on Main's route) uploads its request and creates the model operation
    on build-box, where the stand records both; the report names that outcome."""
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{PR_COMMIT}^{{commit}}"],
                      capture_output=True).returncode != 0:
        pytest.skip(f"{PR_COMMIT} is not in this checkout's history")
    pr = tmp_path / "pr-turn"
    pr.mkdir()
    archive = subprocess.run(["git", "-C", str(REPO), "archive", PR_COMMIT, "ouroboros", "supervisor", "prompts"],
                             capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(pr)], input=archive, check=True)
    main = "claudexor@vps::codex=gpt-6-remote"
    rows = [{k: v for k, v in host.rows[0].items() if k != "trusted"}]
    settings = {"OUROBOROS_MODEL": main, "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_REMOTE_EXECUTION": "",
                "OUROBOROS_ENGINE_CONNECTIONS": rows}
    world["settings"].update(OUROBOROS_MODEL=main, OUROBOROS_MODEL_FALLBACKS="")
    data = tmp_path / "pr-turn-data"
    data.mkdir()
    (data / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    path = tmp_path / "pr-turn-settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONPATH=str(pr), OUROBOROS_DATA_DIR=str(data), OUROBOROS_MODEL=main,
               OUROBOROS_ENGINE_CONNECTIONS=json.dumps(rows))
    before = len(host.state["calls"])
    result = subprocess.run([sys.executable, "-c", _PR_MAIN_TURN, str(path), str(tmp_path / "bin" / "ssh")],
                            capture_output=True, text=True, env=env, cwd=str(pr), timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    sent = [call for call in host.state["calls"][before:] if call["method"] == "POST"]
    paths = [call["path"] for call in sent]
    assert out["connection"] == "vps"
    assert "/v2/model-operations" in paths, (paths, out)  # the model request was sent, and to build-box
    uploaded = b"".join(item.get("bytes") or b"" for item in host.state.get("uploads", {}).values())
    assert b"gpt-6-remote" in uploaded and b"Reply with one word." in uploaded, "Main's own request, its model and words"
    kinds = remote_engines.target_kinds(REPO, _git(REPO, "rev-parse", PR_COMMIT))
    named = " ".join(remote_engines.downgrade_report(kinds)["lines"])
    assert "Main runs on" not in named  # what the report says is what that body did
