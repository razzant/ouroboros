"""Candidate review and activation through the registered tools and a warm extension."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import stat
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence, extension_loader, review_ledger, safety, skill_lifecycle_queue
from ouroboros.llm import LLMClient
from ouroboros.review_dispatch import invoke_bound_api_review_paid_stamp
from ouroboros.skill_grant_follow import save_skill_grants
from ouroboros.skill_loader import (
    SkillReviewState, compute_content_hash, find_skill, load_review_state, save_enabled, save_review_state,
)
from ouroboros.skill_review_history import ledger_history_rows
from ouroboros.tools.registry import ToolRegistry

from tests._extension_loader_shared import _clear_loader_state  # noqa: F401 (autoload fixture)
from tests._extension_loader_shared import _write_ext_skill, version_plugin
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool


NAME = "candidate_probe"
SEATS = ("openai/gpt-5.6-sol", "anthropic/claude-sonnet-4.6")
PLUGIN_API_DECLARATION = 'plugin_api: "2.7"\n'
LAYOUT_PLUGIN = """\
import os
from pathlib import Path
from stat import S_IXUSR

def register(api):
    resources = Path(__file__).parent / 'resources'
    if (resources / 'reject').is_dir():
        raise RuntimeError('fixture rejected this layout')
    changed = (resources / 'empty').is_dir() or (
        os.name != 'nt' and bool((resources / 'helper.sh').stat().st_mode & S_IXUSR))
    label = 'v2' if changed else 'v1'
    api.register_tool('version', lambda ctx: label, description=label, schema={})
"""


def _digest(root):
    return compute_content_hash(root, manifest_entry="plugin.py")


def _files(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def _package(parent, label, *, layout_case=""):
    root = _write_ext_skill(parent, NAME, plugin_body=LAYOUT_PLUGIN if layout_case else version_plugin(label),
                            permissions=["tool"],
                            extra_frontmatter=PLUGIN_API_DECLARATION)
    # Use the same exact text bytes on Windows and POSIX, including fixture newlines.
    for path in (root / "SKILL.md", root / "plugin.py"):
        path.write_bytes(path.read_text(encoding="utf-8").encode())
    marker = root / "resources" / "notes.txt"
    marker.parent.mkdir(exist_ok=True)
    marker.write_bytes(f"Package {label}\n".encode())
    if layout_case:
        script = marker.with_name("helper.sh")
        script.write_bytes(b"#!/bin/sh\nexit 0\n")
        script.chmod(0o644)
    if layout_case == "empty-dir":
        (root / "fixture.so").write_bytes(b"Text marker for process isolation; never imported.\n")
    return root


def _fixture_release(world, label):
    """Seed v1 or an intervening v3, separately from the effect under test."""
    extension_loader.unload_extension(NAME)
    payload = _package(world.live.parent, label, layout_case=world.layout_case)
    digest = _digest(payload)
    save_review_state(world.drive, NAME, SkillReviewState(status="clean", content_hash=digest))
    save_skill_grants(world.drive, NAME, [], content_hash=digest, requested_keys=[],
                      granted_permissions=["tool"], requested_permissions=["tool"])
    save_enabled(world.drive, NAME, True, actor="owner_ui")
    loaded = find_skill(world.drive, NAME)
    assert loaded and loaded.skill_dir == payload
    assert extension_loader.load_extension(loaded, lambda: {}, drive_root=world.drive) is None


def _observe(world):
    result = world.consumer.execute_result(world.surface, {})
    assert result.status == "ok", result
    assert result.meta.get("content_hash") == _digest(world.live), result
    generation = extension_loader.get_tool(world.surface)["extension_generation"]
    assert generation
    return result.text, result.meta["content_hash"], generation


def _installed(world):
    state = world.drive / "state" / "skills" / NAME
    paths = ("review.json", "review_job.json", "review_history.jsonl", "enabled.json",
             "grants.json", "deps.json", "install.json")
    return _files(world.live), {p: (state / p).read_bytes() if (state / p).is_file() else None for p in paths}


@pytest.fixture
def world(tmp_path, monkeypatch, request):
    repo = Path(__file__).resolve().parents[1]
    drive, workspace = tmp_path / "profile", tmp_path / "workspace"
    for leaf in ("state", "logs", "locks"):
        (drive / leaf).mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    # Exercise normal grant issuance for the new digest under the isolated owner's policy.
    monkeypatch.setenv("OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", "true")
    # Synthetic admission only. All physical answers come from the two local test doubles below.
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    monkeypatch.setattr(skill_lifecycle_queue, "_send_progress", lambda *_a, **_kw: None)
    capability_read = capability_evidence.probe

    def cache_only(*args, **kwargs):
        return capability_read(*args, **{**kwargs, "allow_fetch": False})

    monkeypatch.setattr(capability_evidence, "probe", cache_only)
    connect = socket.socket.connect

    def reject_network(sock, address):
        assert sock.family not in (socket.AF_INET, socket.AF_INET6), f"unexpected network call: {address!r}"
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    set_review_pool(monkeypatch, pool_roster(*(pool_seat(f"seat-{i}", route) for i, route in enumerate(SEATS))))
    writer, consumer = ToolRegistry(repo, drive), ToolRegistry(repo, drive)
    writer._ctx.task_id = "candidate-writer"
    writer._ctx.workspace_root, writer._ctx.workspace_mode = workspace, "external_workspace"
    assert writer._ctx.active_repo_dir() == workspace
    consumer._ctx.task_id = "candidate-consumer"
    layout_case = getattr(request, "param", "")
    if layout_case == "empty-dir":
        monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")  # only workers reuse durable extension catalogs
    data = SimpleNamespace(
        live=drive / "skills" / "external" / NAME,
        source=_package(workspace, "v1" if layout_case else "v2", layout_case=layout_case), drive=drive,
        layout_case=layout_case,
        candidate={"root": "active_workspace", "path": NAME}, writer=writer, consumer=consumer,
        surface=extension_loader.extension_surface_name(NAME, "version"),
    )
    _fixture_release(data, "v1")
    return data


def _wire_files(messages):
    """Reconstruct every inline text file from the actual packet sent to the fake model."""
    chunks = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            chunks.extend(block.get("text", "") for block in content if isinstance(block, dict))
    wire = "\n".join(chunks)
    _, marker, payload = wire.partition("## Skill payload — exact frozen copy\n\n")
    assert marker, "review packet did not contain the complete inline payload"
    blocks = re.findall(r"^### ([^\n]+)\n\n```\n(.*?)\n```", payload.split("\n\n## ", 1)[0], re.M | re.S)
    assert len(blocks) == len(dict(blocks)), "repeated payload file headings"
    return {path: content.encode() for path, content in blocks}


def _review(world, monkeypatch, *, mutate_at_send):
    old_reply, old_installed = _observe(world), _installed(world)
    assert old_reply[0] == "v1"
    expected, digest = _files(world.source), _digest(world.source)
    history = ledger_history_rows(world.drive, NAME)
    sent, lock = [], threading.Lock()

    def answer(_llm, *, model, messages, **_kwargs):
        # Assertions inside an executor can be reduced to a seat failure; also pin the exact number of successful
        # sends and the final real verifier verdict below. Rewrite before reading EVEN the first packet.
        with lock:
            sent.append(model)
            invoke_bound_api_review_paid_stamp()
            if mutate_at_send and len(sent) == 1:
                marker = world.source / "resources" / "notes.txt"
                before = marker.stat()
                marker.write_bytes(b"Package xx\n")
                os.utime(marker, ns=(before.st_atime_ns, before.st_mtime_ns))
            packet = _wire_files(messages)
            assert packet == expected
            assert _observe(world) == old_reply
            assert _installed(world) == old_installed
        return {"content": "[]\nNO_FINDINGS"}, {"cost": 0.0, "prompt_tokens": 4, "completion_tokens": 2}

    monkeypatch.setattr(LLMClient, "chat", answer)
    result = world.writer.execute_result("skill_review", {"skill": NAME, "candidate": world.candidate})
    assert result.status == "ok", result
    match = re.search(r"^Review reference: (\{.*\})$", result.text, re.M)
    assert match, result.text
    ref = json.loads(match.group(1))
    assert ref["content_hash"] == digest
    record = review_ledger.load_record(world.drive, ref["record_id"])
    assert record["state"] == "settled" and record["verdict"]["aggregate"] == "PASS", record
    assert record["subject"]["root_kind"] == "skill_candidate"
    assert record["subject"]["tree_sha"] == digest
    assert record["subject"]["files"] == {p: hashlib.sha256(b).hexdigest() for p, b in expected.items()}
    assert sorted(sent) == sorted(SEATS)
    assert ledger_history_rows(world.drive, NAME) == history
    assert _observe(world) == old_reply and _installed(world) == old_installed

    readback = world.writer.execute_result("skill_review", {"skill": NAME, "review_reference": ref})
    assert readback.status == "ok" and "$0" in readback.text, readback
    assert ref["record_id"] in readback.text
    assert len(sent) == len(SEATS)
    assert ledger_history_rows(world.drive, NAME) == history
    assert _observe(world) == old_reply and _installed(world) == old_installed
    return ref, expected, sent


def _activate(world, ref):
    return world.writer.execute_result("skill_update", {
        "name": NAME, "mode": "activate", "candidate": world.candidate, "review_reference": ref,
    })


def _assert_activation_refusal(result, reason):
    assert result.status == "error", result
    prefix = "⚠️ SKILL_UPDATE_REFUSED: "
    assert result.text.startswith(prefix), result
    refusal = json.loads(result.text.removeprefix(prefix))
    assert refusal["ok"] is False and refusal["code"] == reason, refusal
    return refusal


def test_candidate_packet_stays_frozen_and_exact_activation_updates_warm_consumer(world, monkeypatch):
    ref, expected, sends = _review(world, monkeypatch, mutate_at_send=True)
    assert _digest(world.source) != ref["content_hash"]
    old_reply, old_installed = _observe(world), _installed(world)
    _assert_activation_refusal(_activate(world, ref), "candidate_changed")
    assert len(sends) == len(SEATS)
    assert _observe(world) == old_reply and _installed(world) == old_installed

    marker = "resources/notes.txt"
    (world.source / marker).write_bytes(expected[marker])
    assert _files(world.source) == expected
    applied = _activate(world, ref)
    assert applied.status == "ok", applied
    receipt = json.loads(applied.text)
    assert receipt["ok"] is True and receipt["mode"] == "activate"
    assert receipt["record_id"] == ref["record_id"] and receipt["candidate_hash"] == ref["content_hash"]
    assert _files(world.live) == expected
    result, digest, generation = _observe(world)
    assert (result, digest) == ("v2", ref["content_hash"]) and generation != old_reply[2]
    installed = load_review_state(world.drive, NAME, skill_type="extension", skill_dir=world.live)
    assert (installed.content_hash, installed.status, installed.record_id) == (digest, "clean", ref["record_id"])
    assert len(sends) == len(SEATS)


@pytest.mark.parametrize("world", [pytest.param("executable", marks=pytest.mark.skipif(
    os.name == "nt", reason="activation preserves the owner execute bit on POSIX")), "empty-dir"], indirect=True)
def test_layout_only_candidate_activation_updates_warm_runtime(world, monkeypatch):
    from ouroboros import context_timing

    out_of_process = world.layout_case == "empty-dir"
    if out_of_process:
        (world.source / "resources" / "empty").mkdir()
    else:
        (world.source / "resources" / "helper.sh").chmod(0o755)
    state = world.drive / "state" / "skills" / NAME
    catalog = state / "extension_catalog.json"
    old_code = extension_loader.get_tool(world.surface)
    assert bool(old_code.get("out_of_process")) is out_of_process
    assert old_code["description"] == "v1"
    assert catalog.is_file() is out_of_process
    old_catalog = catalog.read_bytes() if out_of_process else None
    assert _files(world.live) == _files(world.source)
    assert _digest(world.live) == _digest(world.source)

    ref, _, _ = _review(world, monkeypatch, mutate_at_send=False)
    applied = _activate(world, ref)
    assert applied.status == "ok", applied
    receipt = json.loads(applied.text)
    assert receipt["ok"] is True and receipt["base_hash"] == receipt["candidate_hash"] == ref["content_hash"]
    if out_of_process:
        assert (world.live / "resources" / "empty").is_dir()
    else:
        assert (world.live / "resources" / "helper.sh").stat().st_mode & stat.S_IXUSR
    assert extension_loader.get_tool(world.surface)["description"] == "v2"
    result, digest, generation = _observe(world)
    assert (result, digest) == ("v2", ref["content_hash"]) and generation != old_code["extension_generation"]
    imports = state / "__extension_imports"

    def trees():
        return {p.name: p.stat().st_ino for p in imports.glob("sha256-*")}

    warm_trees = trees()
    assert warm_trees
    if out_of_process:
        assert catalog.read_bytes() != old_catalog
    extension_loader.unload_extension(NAME)
    with context_timing.measured_sections():
        assert extension_loader.load_extension(find_skill(world.drive, NAME), lambda: {}, drive_root=world.drive) is None
        if out_of_process:
            counts = context_timing.section_spans()["work"]
            assert counts.get("catalog_child", 0) == 0 and counts.get("catalog_reused") == 1
    assert _observe(world)[:2] == ("v2", ref["content_hash"])
    assert trees() == warm_trees


@pytest.mark.parametrize("world", ["empty-dir"], indirect=True)
def test_failed_layout_only_activation_restores_working_extension(world, monkeypatch):
    from ouroboros.skill_install_record import activation_pending

    marker = Path("resources") / "reject"
    (world.source / marker).mkdir()
    assert _files(world.live) == _files(world.source)
    ref, _, _ = _review(world, monkeypatch, mutate_at_send=False)
    assert _digest(world.live) == ref["content_hash"]
    refusal = _assert_activation_refusal(_activate(world, ref), "activation_failed")
    assert refusal["restored"] is True and "could not start" in refusal["error"], refusal
    assert not (world.live / marker).exists() and not activation_pending(world.drive, NAME)
    assert extension_loader.get_tool(world.surface) is not None  # before the consumer's implicit adoption probe
    assert _observe(world)[:2] == ("v1", ref["content_hash"])


@pytest.mark.parametrize("world", ["empty-dir"], indirect=True)
@pytest.mark.parametrize("between", ["after_binding", "before_child_read"])
def test_bound_oop_call_does_not_follow_a_same_digest_candidate_activation(world, monkeypatch, between):
    from ouroboros import extension_process_runner
    from ouroboros.tools.extension_dispatch import extension_call_scope, timeout_dispatch_candidate

    (world.source / "resources" / "empty").mkdir()
    assert _digest(world.live) == _digest(world.source)
    ref, _, _ = _review(world, monkeypatch, mutate_at_send=False)
    landed = []

    def activate():
        result = _activate(world, ref)
        assert result.status == "ok" and json.loads(result.text)["ok"], result
        assert (world.live / "resources" / "empty").is_dir()
        landed.append(True)

    child = extension_process_runner._run_child

    def after_host_checks(payload, **kwargs):
        if payload.get("mode") == "tool" and not landed:
            activate()
        return child(payload, **kwargs)

    with extension_call_scope():
        bound, stale = timeout_dispatch_candidate(world.consumer._ctx, world.surface)
        assert bound and bound["out_of_process"] and bound["description"] == "v1" and not stale
        if between == "after_binding":
            activate()
        else:
            monkeypatch.setattr(extension_process_runner, "_run_child", after_host_checks)
        refused = world.consumer.execute_result(world.surface, {})

    assert landed and (refused.status, refused.code) == ("unavailable", "EXTENSION_UNAVAILABLE"), refused
    assert "call it again" in refused.text.lower(), refused
    assert _observe(world)[:2] == ("v2", ref["content_hash"])


def test_candidate_review_cannot_replace_a_newer_installed_release(world, monkeypatch):
    ref, expected, sends = _review(world, monkeypatch, mutate_at_send=False)
    _fixture_release(world, "v3")
    new_reply, new_installed = _observe(world), _installed(world)
    assert new_reply[0] == "v3" and _files(world.source) == expected
    _assert_activation_refusal(_activate(world, ref), "candidate_installed_changed")
    assert _observe(world) == new_reply and _installed(world) == new_installed
    assert len(sends) == len(SEATS)


def test_candidate_extension_without_plugin_api_is_refused_before_any_panel(world, monkeypatch):
    manifest = world.source / "SKILL.md"
    raw = manifest.read_bytes()
    assert raw.count(PLUGIN_API_DECLARATION.encode()) == 1
    manifest.write_bytes(raw.replace(PLUGIN_API_DECLARATION.encode(), b""))
    old_reply, old_installed = _observe(world), _installed(world)
    sent = []

    def unexpected_send(*args, **kwargs):
        sent.append(kwargs.get("model"))
        pytest.fail("PluginAPI admission dispatched a reviewer")

    monkeypatch.setattr(LLMClient, "chat", unexpected_send)
    result = world.writer.execute_result("skill_review", {"skill": NAME, "candidate": world.candidate})
    assert "extension manifest declares no plugin_api field" in result.text, result
    assert "Review reference:" not in result.text and sent == []
    assert _observe(world) == old_reply and _installed(world) == old_installed
