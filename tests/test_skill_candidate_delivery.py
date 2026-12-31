"""Registered candidate review through the real preparation, ledger and activation."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import pytest

from ouroboros import claudexor_daemon, review_ledger
from ouroboros.gateways import claudexor
from ouroboros.skill_grant_follow import installation_token
from ouroboros.skill_loader import compute_content_hash
from ouroboros.tools.registry import ToolRegistry
from tests._review_session_route_shared import FakeGateway, _terminal_detail
from tests._socket_seal import block_network_except_socketpair
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool


def _files(root):
    assert root.is_dir(), root
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    unexpected = []

    def guard(sock, *args, **_kwargs):
        unexpected.append(args[:1])
        raise AssertionError("fixture must stay offline")

    block_network_except_socketpair(monkeypatch, guard)
    yield
    assert not unexpected


@pytest.mark.parametrize("access", ["readonly", "workspace_write"])
def test_session_retrieves_frozen_candidate_and_reuse_binds_installation(tmp_path, monkeypatch, access):
    repo = Path(__file__).resolve().parents[1]
    drive, workspace = tmp_path / "data", tmp_path / "workspace"
    installed = drive / "skills" / "external" / "weather"
    stage = workspace / "replacement"
    for root, version in ((installed, "1.0"), (stage, "2.0")):
        (root / "resources").mkdir(parents=True)
        (root / "SKILL.md").write_bytes((f"---\nname: Weather\ndescription: Forecast fixture\nversion: '{version}'\n"
                                         "type: instruction\n---\n\nDescribe the weather.\n").encode())
        (root / "resources" / "notes.txt").write_bytes(f"Weather {version}\n".encode())
    # Cross the ordinary session inline ceiling so a reviewer must retrieve the package.
    (stage / "resources" / "reference.txt").write_bytes(b"Frozen forecast reference\n" * 18_000)
    (stage / "resources" / "table.bin").write_bytes(b"\x00\xffforecast\r\n")
    marker = stage / "resources" / "notes.txt"
    empty = stage / "resources" / "empty"
    empty.mkdir()
    marker.chmod(0o755)
    frozen, live = _files(stage), _files(installed)
    digest, base_digest = compute_content_hash(stage), compute_content_hash(installed)
    hashes = {path: hashlib.sha256(data).hexdigest() for path, data in frozen.items()}

    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path.resolve()))
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    set_review_pool(monkeypatch, pool_roster(pool_seat(
        "fixture-session", "fake-review=fake-small", kind="agent_session", access=access)))
    FakeGateway.reset()
    FakeGateway.detail = _terminal_detail('{"findings": []}', conformance="passed")
    sends = []

    class FixtureGateway(FakeGateway):
        def __init__(self):
            super().__init__()
            self.engine_version = "3.22.0"

        def start_run(self, request, *, idempotency_key=""):
            marker.write_bytes(b"Changed after the review source was frozen\n")
            empty.rmdir()
            marker.chmod(0o644)
            # Read the locations the physical request gave the session, while both trees still exist.
            shown = Path(re.search(r"^- frozen copy: (.+)$", request["prompt"], re.M).group(1))
            checking = (request.get("execution") or {}).get("workspaceRoot")
            for root in (shown, Path(checking)) if checking else (shown,):
                assert (root / "resources" / "empty").is_dir()
                if os.name != "nt":
                    assert (root / "resources" / "notes.txt").stat().st_mode & 0o100
            sends.append((request, idempotency_key, shown, _files(shown),
                          _files(Path(checking)) if checking else None, _files(installed)))
            self.run_dir = tmp_path / f"engine-run-{len(sends)}"
            return {"runId": self.run_dir.name, "runDir": str(self.run_dir)}

    monkeypatch.setattr(claudexor, "ClaudexorGateway", FixtureGateway)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", FixtureGateway)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", FixtureGateway)
    registry = ToolRegistry(repo, drive)
    registry._ctx.task_id = "staged-delivery"
    registry._ctx.workspace_root, registry._ctx.workspace_mode = workspace, "external_workspace"

    def review(token):
        result = registry.execute_result("skill_review", {
            "skill": "weather", "candidate": {"root": "active_workspace", "path": "replacement"},
        })
        match = re.search(r"^Review reference: (\{.*\})$", result.text, re.M)
        assert result.status == "ok" and match, result.text
        ref = json.loads(match.group(1))
        row = review_ledger.load_record(drive, ref["record_id"])
        assert row["state"] == "settled" and row["verdict"]["aggregate"] == "PASS", row
        subject = row["subject"]
        assert (row["surface"], subject["root_kind"]) == ("skill", "skill_candidate")
        assert ref["content_hash"] == subject["tree_sha"] == digest
        assert subject["base"] == base_digest and subject["candidate"]["installation"] == token
        assert subject["files"] == hashes
        assert _files(installed) == live
        return ref

    token = installation_token(drive, "weather", installed)
    first = review(token)
    assert len(sends) == 1 and _files(stage) != frozen
    marker.write_bytes(frozen["resources/notes.txt"])
    marker.chmod(0o755)
    empty.mkdir()
    assert review(token) == first and len(sends) == 1  # fresh, identical call, not reference readback

    # Change folder identity only: keep the original directory alive to rule out inode recycling.
    old = tmp_path / "displaced"
    installed.rename(old)
    shutil.copytree(old, installed)
    new_token = installation_token(drive, "weather", installed)
    assert token and new_token and token != new_token and compute_content_hash(installed) == base_digest
    assert review(new_token)["record_id"] != first["record_id"]
    assert len(sends) == 2 and len({key for _, key, *_ in sends}) == 2

    for request, key, shown, snapshot, checking_bytes, observed_live in sends:
        assert key and request["access"] == access
        assert shown.is_relative_to(drive.resolve()) and shown not in (installed.resolve(), stage.resolve())
        assert f"Read its files at the absolute folder {shown}," in request["prompt"]
        match = re.search(r"^## Candidate layout\n.*?\n```json\n([^\n]+)\n```", request["prompt"], re.M | re.S)
        assert match is not None
        assert json.loads(match.group(1)) == {"owner_executable_files": [] if os.name == "nt" else ["resources/notes.txt"],
                                               "empty_directories": ["resources/empty"]}
        assert "Frozen forecast reference\n" * 2 not in request["prompt"]
        for path, sha in hashes.items():
            assert f"- {path}: {len(frozen[path]):,} bytes, sha256 {sha}" in request["prompt"]
        assert snapshot == frozen and observed_live == live
        if access == "workspace_write":
            assert request["mode"] == "agent" and checking_bytes == frozen
            check_root = Path(request["execution"]["workspaceRoot"])
            assert check_root not in (shown, stage.resolve(), installed.resolve())
        else:
            assert request["mode"] == "ask" and "execution" not in request


@pytest.mark.parametrize(("kind", "large", "literal_backslash", "eligible"), [
    ("session", False, False, True),
    ("session", True, False, False),
    ("native", True, False, True),
    pytest.param("native", True, True, False, marks=pytest.mark.skipif(os.name == "nt", reason="POSIX filename")),
    pytest.param("native", False, True, True, marks=pytest.mark.skipif(os.name == "nt", reason="POSIX filename")),
])
def test_candidate_activation_requires_delivered_or_addressable_payload(tmp_path, monkeypatch, kind, large,
                                                                  literal_backslash, eligible):
    from ouroboros import execution_domain, launch_roots, remote_engines, safety
    from ouroboros.llm import LLMClient
    from ouroboros.review_dispatch import invoke_bound_api_review_paid_stamp
    from ouroboros.review_native_episode import inspection_registry
    from ouroboros.tool_access import folderless_scratch_dir
    from ouroboros.tools import review_helpers, review_skill

    repo, drive, workspace = Path(__file__).resolve().parents[1], tmp_path / "data", tmp_path / "workspace"
    installed = drive / "skills" / "external" / "weather"
    stage = workspace / "replacement"
    for root, version in ((installed, "1.0"), (stage, "2.0")):
        (root / "resources" / "section").mkdir(parents=True)
        (root / "SKILL.md").write_text(f"---\nname: Weather\ndescription: Forecast fixture\nversion: '{version}'\n"
                                       "type: instruction\n---\n\nDescribe the weather.\n", encoding="utf-8")
    path = r"resources/section\reference.txt" if literal_backslash else "resources/section/reference.txt"
    resource = "Forecast text with a distinct marker.\n" * (18_000 if large else 2)
    if literal_backslash:
        (stage / "resources/section/reference.txt").write_text("Neighbour, not the reviewed file.\n", encoding="utf-8")
    (stage / path).write_bytes(resource.encode("utf-8"))
    frozen, live = _files(stage), _files(installed)
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path.resolve()))
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")
    monkeypatch.setattr(safety, "check_safety", lambda *a, **k: (True, ""))
    seat, prompts = "fixture-independent", []
    if kind == "session":
        entry = pool_seat(seat, "fake-review=fake-small", kind="agent_session", access="readonly")
        entry["route"]["engine"] = "review-lab"
        FakeGateway.reset()

        class RemoteGateway(FakeGateway):
            def start_run(self, request, *, idempotency_key=""):
                assert request["mode"] == "ask" and "execution" not in request
                prompts.append(request["prompt"])
                self.run_dir = tmp_path / "engine-run-remote"
                return {"runId": self.run_dir.name, "runDir": str(self.run_dir)}

        def gateway(record, root, engine, custody_root):
            assert record is None and engine == "review-lab"
            return {}, RemoteGateway()

        monkeypatch.setattr(execution_domain, "seat_gateway", gateway)
        monkeypatch.setattr(remote_engines, "engine_connection", lambda engine: {"name": engine})
    else:
        entry = pool_seat(seat, "openai/gpt-5.6-sol", delivery="native")
        # Fix only the initial layout hint. The real native episode can page the source with its tools.
        original_measure = review_skill._seat_first_send

        def measure(delivery, **kwargs):
            measured, _ = original_measure(delivery, **kwargs)
            return measured, 500_000

        def answer(_llm, *, messages, **_kwargs):
            invoke_bound_api_review_paid_stamp()
            blocks = [row.get("content") for row in messages]
            prompts.append("\n".join(block if isinstance(block, str) else "\n".join(
                item.get("text", "") for item in block or []) for block in blocks))
            return {"content": "[]\nNO_FINDINGS"}, {"cost": 0.0, "prompt_tokens": 4, "completion_tokens": 2}

        monkeypatch.setattr(review_skill, "_seat_first_send", measure)
        monkeypatch.setattr(LLMClient, "_read_openrouter_catalogue", classmethod(lambda _cls: None))
        monkeypatch.setattr(LLMClient, "chat", answer)
    set_review_pool(monkeypatch, pool_roster(entry))
    registry = ToolRegistry(repo, drive)
    registry._ctx.task_id = "payload-eligibility"
    registry._ctx.workspace_root, registry._ctx.workspace_mode = workspace, "external_workspace"
    selector = {"root": "active_workspace", "path": "replacement"}
    result = registry.execute_result("skill_review", {"skill": "weather", "candidate": selector})
    match = re.search(r"^Review reference: (\{.*\})$", result.text, re.M)
    assert result.status == "ok" and match, result.text
    ref = json.loads(match.group(1))
    record = review_ledger.load_record(drive, ref["record_id"])
    assert record["state"] == "settled" and record["verdict"]["aggregate"] == "PASS"
    assert record["panel"]["main_self_review"] is False and record["rows"][0]["seat_id"] == seat
    assert record["rows"][0]["coverage"] != "complete" or not large
    facts = record["brief"]["skill"]["delivery"]["seats"][seat]
    assert facts["form"] == ("sources" if large else "inline")
    assert len(prompts) == 1 and path in prompts[0]
    assert (resource[:70] in prompts[0]) is not large
    if kind == "native" and large:
        package = tmp_path / "site-packages" / launch_roots.PACKAGE_FOLDER
        (package / "ouroboros").mkdir(parents=True)
        (package / "ouroboros" / "launch_roots.py").write_text("# installed by a wheel\n", encoding="utf-8")
        # A checkout, then an installed package whose files only govern the reader, then one that is its subject
        # (deep self-review): the reader opens the folder it was handed, never a scratch of its own.
        for governance, subject, name, line in (
                (None, record["subject"]["checkout"], path,
                 "Neighbour, not the reviewed file." if literal_backslash else resource.splitlines()[0]),
                (package, record["subject"]["checkout"], path,
                 "Neighbour, not the reviewed file." if literal_backslash else resource.splitlines()[0]),
                (package, package, "ouroboros/launch_roots.py", "# installed by a wheel")):
            with monkeypatch.context() as program:
                if governance:
                    program.setattr(launch_roots, "__file__", str(governance / "ouroboros" / "launch_roots.py"))
                    program.setattr(review_helpers, "REPO_ROOT", governance)
                reader, ctx, _ = inspection_registry(subject, drive, "reader-probe")
                assert folderless_scratch_dir(ctx, create=False) is None
                observed = reader.execute_result("read_file", {"root": "active_workspace", "path": name, "max_lines": 1})
                assert observed.status == "ok" and line in observed.text, observed.text
    assert _files(installed) == live

    opened = registry.execute_result("skill_review", {"skill": "weather", "review_reference": ref})
    read = json.loads(opened.text.split("\n", 1)[1])
    assert read["aggregate"] == "PASS" and read["quorum"] == record["verdict"]["quorum"]
    activated = registry.execute_result("skill_update", {"name": "weather", "mode": "activate",
                                                          "candidate": selector, "review_reference": ref})
    if eligible:
        assert activated.status == "ok", activated.text
        assert _files(installed) == frozen
    else:
        assert activated.status == "error" and "candidate_review_payload_unavailable" in activated.text
        assert _files(installed) == live
        assert read["candidate_review_evidence"]["code"] == "candidate_review_payload_unavailable"
    if large:
        assert facts["retrieval_available"] is eligible
    if literal_backslash:
        assert ("read_file cannot open this exact payload path" in prompts[0]) is large
    assert review_ledger.load_record(drive, ref["record_id"])["verdict"] == record["verdict"]
    assert len(prompts) == 1
