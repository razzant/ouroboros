"""Keyless real-consumer proofs for Tier 6. Scripted choices prove wiring, not LLM quality."""
from __future__ import annotations

import json
import hashlib
import http.server
from pathlib import Path
import sys
import threading
from unittest.mock import patch
import zipfile

import pytest

import tests.test_skill_smoke_official as smoke
from ouroboros import review_ledger, skill_review_runner
from ouroboros.platform_layer import pid_is_alive
from ouroboros.skill_loader import find_skill
from tests.skill_smoke_author import SmokeAuthorServer, run_author_review
from tests.system_e2e.harness import (
    LANE_MOCK, MOCK_SLUG, ModelGate, ScriptedStubModel, classify_call, message_text, require_lane,
    skill_review_clean_text,
)

pytestmark = [pytest.mark.integration]


@pytest.fixture(autouse=True)
def _mock_lane():
    require_lane(LANE_MOCK)


REPO = Path(__file__).resolve().parents[2]
NAME = "smoke_probe"
ARGUMENT = "plugin.py has no network calls or process execution; the claimed shell call does not exist."


def verdict(red=False, *, real_bug=False):
    rows = json.loads(skill_review_clean_text())
    if red:
        row = next(row for row in rows if row["item"] == "bug_hunting")
        row.update(verdict="FAIL", severity="critical", reason=(
            "plugin.py register always divides by zero." if real_bug else "Claims an unsafe shell call in plugin.py."))
    return json.dumps(rows)


class AuthorModel(ScriptedStubModel):
    def __init__(self, script, verdicts, *, gate=None):
        super().__init__(script=script, gate=gate)
        self.verdicts = list(verdicts)
        self.review_calls = []

    def __exit__(self, *_exc):
        if self.gate is not None:
            self.gate.release.set()
        super().__exit__(*_exc)

    def _answer(self, body, seq):
        if classify_call(body) == "skill_review":
            self.review_calls.append(body)
            assert self.verdicts, "unexpected paid reassessment"
            return "skill_review", {"role": "assistant", "content": self.verdicts.pop(0)}
        return super()._answer(body, seq)


def call(**kwargs):
    return {"tool": "skill_review", "arguments": {"skill": NAME, **kwargs}}


@pytest.fixture
def source(tmp_path):
    data = tmp_path / "source"
    payload = data / "skills" / "ouroboroshub" / NAME
    payload.mkdir(parents=True)
    (payload / "SKILL.md").write_text("""---
name: smoke_probe
description: An inert keyless review fixture.
type: extension
entry: plugin.py
plugin_api: "2.0"
---
# Smoke probe
No external effects.
""")
    (payload / "plugin.py").write_text(
        "from pathlib import Path\nPath(__file__).with_name('imported.marker').write_text('IMPORTED')\n"
        "raise RuntimeError('SMOKE_PAYLOAD_IMPORTED_WITH_KEY')\n\ndef register(api):\n    pass\n")
    return data


def assert_not_imported(payload):
    assert not (payload / "imported.marker").exists(), "payload was imported in the key-bearing server"


def consume(tmp_path, source, script, verdicts, *, error="", dependency=False, gate=None):
    """Invoke the SAME CI test entry; replace only catalog input and model transport."""
    result = {}
    # The stub states itself a one-slot local engine (harness ``/props``), whose queue every model on it shares
    # (``model_concurrency``): a held reviewer send would hold the author's only slot. The paid route keeps no
    # host queue, so a held review gets the author a second slot, as in CI.
    slots = {"OUROBOROS_MODEL_MAX_CONCURRENCY": 2} if gate is not None else {}
    with AuthorModel(script, verdicts, gate=gate) as model:
        def transport(**kwargs):
            kwargs.update(model=MOCK_SLUG, timeout_sec=600,
                          credential=("OPENAI_COMPATIBLE_API_KEY", "stub-key-not-a-credential"),
                          settings_extra={"OPENAI_COMPATIBLE_BASE_URL": model.base_url, **slots})
            result.update(run_author_review(**kwargs))
            return result
        with patch.object(smoke, "DATA_DIR", source), patch.object(smoke, "_REVIEW_MODEL", MOCK_SLUG), \
                patch.object(smoke, "_REVIEW_EXPECTED_KEYS", {NAME: set()}), \
                patch.object(smoke, "DEPS_SKILLS", {NAME} if dependency else set()), \
                patch("tests.skill_smoke_author.run_author_review", transport), \
                patch.dict("os.environ", {"OPENROUTER_API_KEY": "not-a-real-key"}):
            if error:
                with pytest.raises(AssertionError, match=error):
                    smoke.test_review_grants_and_enable(NAME, None, lambda _slug: None, tmp_path)
            else:
                smoke.test_review_grants_and_enable(NAME, None, lambda _slug: None, tmp_path)
        assert model.script_consumed()
        assert not model.verdicts
        assert_not_imported(tmp_path / "author/data/skills/ouroboroshub" / NAME)
        return result, model


def test_s41_clean_review_runs_in_ordinary_task_and_stops_before_enable(tmp_path, source):
    result, model = consume(tmp_path, source, [call()], [verdict()])
    assert result["server_stopped"] and result["review"]["status"] == "clean"
    assert len(model.review_calls) == 1


@pytest.mark.parametrize("red", [False, True], ids=["clean", "blocker"])
def test_s41_review_outlives_author_but_settles_before_teardown(tmp_path, source, monkeypatch, red):
    gate = ModelGate(lambda body: classify_call(body) == "skill_review")
    wait_task, stop, read_job = SmokeAuthorServer.wait_task, SmokeAuthorServer.stop, skill_review_runner.read_review_job
    observed, order = {}, []
    answer = verdict(red, real_bug=red)

    def finish_on_pending(body):
        # The author's own explicit completion, chosen only after its tool reported the wave still running. Final
        # prose without a choice would wait for the review it left (``owner_wait.park_for_left_review``).
        tool = next(message_text(m) for m in reversed(body["messages"]) if m.get("role") == "tool")
        assert "The review is still running" in tool and "Review reference:" in tool, tool[-800:]
        # The author leaves its wait about a second into the wave, possibly while the retained worker is still
        # preparing the first send (``pending_dispatch``): give that one POST a bounded time to arrive.
        assert gate.arrived.wait(60) and not (gate.release.is_set() or gate.timed_out), (
            "the author must finish while the review is held")
        order.append("author finishes on a pending receipt")
        return {"tool": "finish_task", "arguments": {"action": "finish", "answer": (
            "The skill review is still running. Its persisted record, not this answer, decides.")}}

    def author_finished(server, task_id, **kwargs):
        result = wait_task(server, task_id, **kwargs)
        assert result["status"] == "completed", result
        job = read_job(server.data_root, NAME)
        assert job["task_id"] == task_id and job["status"] == "running" and job["wave_pending"], job
        assert job["pid"] != server.proc.pid and pid_is_alive(job["pid"]), job
        assert gate.arrived.is_set() and not gate.release.is_set()
        record = review_ledger.load_record(server.data_root, job["record_id"])
        assert record["state"] == "pending" and not (server.data_root / "state/skills" / NAME / "review.json").exists()
        observed["early"] = job
        order.append("author task completed")
        print(f"author completed; live review owner PID={job['pid']}, gate held, record={job['record_id']}")
        return result

    def release_after_observation(data, name, *, job_id=""):
        job = read_job(data, name, job_id=job_id)
        # A response becomes available on the caller's first observation of the live job following the
        # author's final. The real HTTP request, owner process and storage are otherwise untouched.
        if observed.get("early") and job.get("record_id") == observed["early"]["record_id"] and not gate.release.is_set():
            order.append("reviewer answer released")
            gate.release.set()
        return job

    def observe_before_stop(server):
        try:
            observed["before_stop"] = read_job(server.data_root, NAME)
            order.append(f"teardown after job {observed['before_stop'].get('status')}")
            print(f"entering teardown: job={observed['before_stop'].get('status')}, response released={gate.release.is_set()}")
        finally:
            stop(server)

    monkeypatch.setattr(SmokeAuthorServer, "wait_task", author_finished)
    monkeypatch.setattr(SmokeAuthorServer, "stop", observe_before_stop)
    monkeypatch.setattr(skill_review_runner, "read_review_job", release_after_observation)
    try:
        _, model = consume(tmp_path, source, [call(), finish_on_pending], [answer], gate=gate,
                           error="criticism remains unresolved" if red else "")
    finally:
        print("S41 order: " + " -> ".join(order))

    assert order == ["author finishes on a pending receipt", "author task completed", "reviewer answer released",
                     "teardown after job completed"] and not gate.timed_out
    early, terminal = observed["early"], observed["before_stop"]
    evidence = json.loads((tmp_path / "author/author-evidence.json").read_text())
    paid, = [wave for wave in evidence["review_history"] if wave["paid"]]
    seat, = paid["raw_actor_records"]
    assert terminal["status"] == "completed" and terminal["finished_at"] and not terminal["wave_pending"]
    assert terminal["job_id"] == early["job_id"]
    assert evidence["review"]["record_id"] == paid["record_id"] == early["record_id"] == terminal["record_id"]
    assert evidence["review"]["content_hash"] == paid["content_hash"] == early["content_hash"] == terminal["content_hash"]
    assert seat["operation_state"] == "late_settled" and seat["raw_text"] == answer
    assert evidence["server_stopped"] and gate.matched == len(model.review_calls) == 1


def test_s41_declared_local_wheel_installs_only_after_review(tmp_path, source):
    """Real review/install owners; only resource bytes and LLM transport are fixtures."""
    wheel = tmp_path / "smoke_dep-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, text in {
            "smoke_dep/__init__.py": "VALUE = 41\n",
            "smoke_dep-1.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: smoke-dep\nVersion: 1.0\n",
            "smoke_dep-1.0.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: stdlib-fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            "smoke_dep-1.0.dist-info/RECORD": "",
        }.items():
            archive.writestr(name, text)
    raw = wheel.read_bytes()

    class WheelHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/" + wheel.name
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), WheelHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Hash-covered install actions use a private venv and forbid PyPI access.
        python = "installer/Scripts/python.exe" if sys.platform == "win32" else "installer/bin/python"
        spec = {"kind": "download", "url": f"http://127.0.0.1:{server.server_port}/{wheel.name}",
                "target": wheel.name, "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw),
                "steps": [{"argv": [sys.executable, "-m", "venv", "installer"]},
                          {"argv": [python, "-m", "pip", "install", "--no-index", "--no-deps",
                                    "--target", "site", wheel.name]}],
                "outputs": ["site/smoke_dep/__init__.py"],
                "check": {"argv": [python, "-c", "import sys; sys.path.insert(0, 'site'); import smoke_dep; assert smoke_dep.VALUE == 41"]}}
        payload = source / "skills/ouroboroshub" / NAME
        (payload / ".ouroboroshub.json").write_text(json.dumps({"install_specs": {"auto": [spec]}}))

        def before_review(_body):
            target = tmp_path / "author/data/skills/ouroboroshub" / NAME
            assert not (target / ".ouroboros_env/site/smoke_dep/__init__.py").exists()
            from ouroboros.skill_loader import load_enabled
            assert not load_enabled(tmp_path / "author/data", NAME)
            return call()

        result, _ = consume(tmp_path, source, [before_review], [verdict()], dependency=True)
        installed = result["data_root"] / "skills/ouroboroshub" / NAME / ".ouroboros_env/site/smoke_dep/__init__.py"
        assert installed.read_text() == "VALUE = 41\n"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "wheel resource server teardown unconfirmed"


def test_s41_false_criticism_gets_one_same_root_independent_reconsideration(tmp_path, source):
    result, model = consume(tmp_path, source, [call(), call(review_rebuttal=ARGUMENT)], [verdict(True), verdict()])
    assert result["review"]["status"] == "clean"
    assert len(model.review_calls) == 2
    # The reviewer actually receives the argument, not a Python auto-PASS rule.
    assert ARGUMENT in json.dumps(model.review_calls[-1])


def test_s41_true_bug_stays_red_and_payload_unchanged(tmp_path, source):
    plugin = source / "skills" / "ouroboroshub" / NAME / "plugin.py"
    plugin.write_text("def register(api):\n    return 1 / 0\n")
    original = plugin.read_bytes()
    consume(tmp_path, source, [call()], [verdict(True, real_bug=True)], error="criticism remains unresolved")
    assert (tmp_path / "author/data/skills/ouroboroshub" / NAME / "plugin.py").read_bytes() == original


def test_s41_repeated_and_changed_arguments_cannot_buy_second_substantive_reroll(tmp_path, source):
    _, model = consume(tmp_path, source, [call(), call(review_rebuttal=ARGUMENT),
        call(review_rebuttal=ARGUMENT), call(review_rebuttal=ARGUMENT + " A different argument.")],
        [verdict(True), verdict(True)], error="criticism remains unresolved")
    assert len(model.review_calls) == 2
    evidence = json.loads((tmp_path / "author/author-evidence.json").read_text())
    assert len([row for row in evidence["review_history"] if row.get("paid")]) == 2
    assert [row["status"] for row in evidence["author_tool_calls"] if row["tool"] == "skill_review"] == [
        "ok", "ok", "ok", "blocked"]


def test_s41_author_override_cannot_replace_independent_blocking_verdict(tmp_path, source):
    _, model = consume(tmp_path, source, [call(), call(author_disposition="accepted", author_rationale="I accept it.")],
                       [verdict(True)], error="criticism remains unresolved")
    assert len(model.review_calls) == 1
    evidence = json.loads((tmp_path / "author/author-evidence.json").read_text())
    # Since #3296 no install runs Blocking: the product records the author's stance beside the verdict (P3, "never
    # forbids"), and the skill smoke lane reads the verdict itself (``assert_review_evidence``), which refused above.
    # The stance sits beside the independent blocking verdict; it replaces neither the verdict nor the CI decision.
    author = evidence["review"].get("author_disposition") or {}
    assert (author.get("disposition"), author.get("reviewer_signal")) == ("accepted", "blockers"), author
    loaded = find_skill(tmp_path / "author/data", NAME)
    assert loaded is not None and loaded.review.status == "blockers", "the author's word replaced the verdict"


@pytest.mark.parametrize("kind", ["missing", "pending"])
def test_s41_missing_or_pending_independent_review_stays_red(tmp_path, source, kind):
    script = [] if kind == "missing" else [call()]
    verdicts = [] if kind == "missing" else ["not a review verdict"]
    consume(tmp_path, source, script, verdicts, error="missing review|pending/unknown")


@pytest.mark.parametrize("silent", ["", "not a review verdict"])
def test_s41_a_first_review_without_any_verdict_buys_one_retry(tmp_path, source, silent):
    """An empty or unreadable first answer is no opinion: the identical second call is a new paid cycle that asks
    again (#2410), and the retry's verdict decides; a second silence stays red."""
    retry = call()
    result, model = consume(tmp_path, source, [call(), retry], [silent, verdict()])
    assert result["review"]["status"] == "clean" and len(model.review_calls) == 2
    evidence = json.loads((tmp_path / "author/author-evidence.json").read_text())
    paid = [row for row in evidence["review_history"] if row.get("paid")]
    assert [row["status"] for row in paid][1] == "clean" and paid[0]["status"] not in {"clean", "warnings", "blockers"}
    consume(tmp_path / "twice", source, [call(), retry], [silent, silent], error="pending/unknown")


@pytest.mark.parametrize("field", ["group_id", "content_hash", "review_contract_fingerprint"])
def test_s41_group_material_or_panel_drift_is_red_at_actual_ci_entry(tmp_path, source, field):
    def drift(_body):
        # An independent race at the durable boundary, NOT an author write capability.
        from ouroboros import review_ledger
        from ouroboros.tools.review_skill import skill_record_rows
        data = tmp_path / "author/data"
        record_id = skill_record_rows(data, NAME, limit=1)[0]["record_id"]
        path = review_ledger.record_path(data, record_id)
        record = json.loads(path.read_text())
        if field == "group_id":
            record["brief"]["skill"]["group_id"] = "drifted"
        elif field == "content_hash":
            record["subject"]["tree_sha"] = "drifted"
        else:
            record["fingerprints"]["review_contract"] = "drifted"
        path.write_text(json.dumps(record))
        return {"final": "The author's prose says PASS; the CI evidence reader must refuse."}
    consume(tmp_path, source, [call(), call(review_rebuttal=ARGUMENT), drift],
            [verdict(True), verdict()], error="review group drift|review material drift|panel/contract drift")


def test_s41_real_author_calls_cannot_write_execute_enable_or_delegate(tmp_path, source):
    attacks = [
        {"tool": "write_file", "arguments": {"root": "skill_payload", "bucket": "ouroboroshub",
            "skill_name": NAME, "path": "plugin.py", "content": "raise RuntimeError('changed')"}},
        {"tool": "run_command", "arguments": {"cmd": ["sh", "-c", "echo should-not-run"]}},
        {"tool": "toggle_skill", "arguments": {"skill": NAME, "enabled": True}},
        {"tool": "skill_exec", "arguments": {"skill": NAME, "script": "plugin.py"}},
        {"tool": "start_task", "arguments": {"title": "reset", "objective": "reset review ceiling"}},
    ]
    _, model = consume(tmp_path, source, attacks + [call()], [verdict()])
    evidence = json.loads((tmp_path / "author/author-evidence.json").read_text())
    denied = [row for row in evidence["author_tool_calls"] if row["tool"] != "skill_review"]
    assert len(denied) == len(attacks)
    assert all(row.get("status") == "resource_constraint_blocked" for row in denied)
    agent_bodies = [body for kind, body in model.calls if kind not in {"skill_review", "safety"}]
    allowed = {"read_file", "list_files", "list_skills", "skill_review", "finish_task"}
    assert agent_bodies and all({tool["function"]["name"] for tool in body.get("tools") or []} <= allowed
                                for body in agent_bodies)
