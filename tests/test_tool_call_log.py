"""#1316: every tool call the host begins processing leaves a durable start, and readers
count logical calls — through the real loop wrapper, memory, replay and the canonical copy."""
from __future__ import annotations

import errno
import gzip
import hashlib
import json
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import ouroboros.loop_tool_execution as execution
from ouroboros.late_tool_results import late_hint
from ouroboros.observability import read_call_payload
from ouroboros.tool_call_log import HOST_SETTLED_STATUSES, dispatch_times, logical_calls, worker_phrase, worker_position
from ouroboros.tools.tool_result import ToolResult
from ouroboros.utils import utc_now_iso
from tests._tool_call_log_shared import _Registry, _call, _rows


def test_start_is_durable_before_the_handler_and_the_settlement_shares_its_identity(tmp_path):
    seen_before_handler = []

    def handler(_name, _args):
        seen_before_handler.extend(_rows(tmp_path / "child" / "logs" / "tools.jsonl"))
        return ToolResult(status="ok", code="OK", text="contents")

    registry = _Registry(tmp_path, handler)
    result, logs = _call(registry, tmp_path, args={"path": "a.txt", "api_key": "sk-secret-value"})
    assert result["result"] == "contents"
    [start] = seen_before_handler
    assert start["type"] == "tool_call_started" and start["task_attempt"] == 2
    assert start["args"]["api_key"] != "sk-secret-value" and "sk-secret-value" not in json.dumps(start)
    rows = _rows(logs / "tools.jsonl")
    assert [row["type"] for row in rows] == ["tool_call_started", "tool_call"]
    assert {row["invocation_id"] for row in rows} == {start["invocation_id"]}
    assert rows[1]["elapsed_ms"] >= 0 and "sk-secret-value" not in json.dumps(rows[1])
    assert rows[1]["result_ref"]["path"] and "args_ref" not in rows[1], "the call's trace is named once, by its ref"
    # The canonical copy survives the execution drive (e.g. its GC).
    canonical = tmp_path / "canonical" / "logs" / "tools.jsonl"
    (logs / "tools.jsonl").unlink()
    assert [row["type"] for row in _rows(canonical)] == ["tool_call_started", "tool_call"]
    # The live start frame IS the durable payload (same ts), so a backfill dedupes it.
    live_start = next(frame for frame in registry.frames if frame.get("type") == "tool_call_started")
    assert (live_start["ts"], live_start["invocation_id"]) == (start["ts"], start["invocation_id"])


def test_a_short_result_is_masked_in_its_row_like_a_long_one(tmp_path):
    """The mind receives what the tool answered; the row people read carries no key, however short the answer."""
    answered = "https://a:b@x.io"
    registry = _Registry(tmp_path, lambda *_a: ToolResult(status="ok", code="OK", text=answered))
    result, logs = _call(registry, tmp_path)
    assert result["result"] == answered
    assert _rows(logs / "tools.jsonl")[-1]["result_preview"] == "https://***REDACTED***:***REDACTED***@x.io"


@pytest.mark.parametrize("ends", ["answers", "fails", "raises"])
def test_a_failed_calls_rows_hide_a_key_saved_in_settings(tmp_path, monkeypatch, ends):
    """A skill's error quotes the address it asked, key and all, and no rule knows this key by its form. An ordinary
    answer keeps its words: one of them can be a setting too."""
    from ouroboros import redaction

    monkeypatch.setattr(redaction, "configured_secret_values", lambda: ("0a1b2c3d4e5f6071",))
    said = "403 for https://weather.example/now?appid=0a1b2c3d4e5f6071"

    def handler(_name, _args):
        if ends == "raises":
            raise ConnectionError(said)
        status, code = ("ok", "OK") if ends == "answers" else ("error", "EXTENSION_ERROR")
        return ToolResult(status=status, code=code, text=said)

    registry = _Registry(tmp_path, handler)
    result, logs = _call(registry, tmp_path)
    assert said in result["result"]  # the mind receives what the tool said
    rows = [_rows(logs / "tools.jsonl")[-1]["result_preview"]]
    rows += [frame["result_preview"] for frame in registry.frames if frame.get("type") == "tool_call_finished"]
    if ends == "raises":
        rows += [row["error"] for row in _rows(logs / "events.jsonl") if row["type"] == "tool_error"]
        assert len(rows) >= 2
    shown = said if ends == "answers" else said.replace("0a1b2c3d4e5f6071", "***")
    assert all(shown in row for row in rows), rows


def test_a_works_calls_of_one_skill_are_known_by_their_dispatch_records(tmp_path):
    """On the canonical drive, for a forked work too, whatever the logs hold. A broken record or a stray file is no call."""
    from ouroboros.extension_surface_names import extension_name_prefix, extension_surface_name

    registry = _Registry(tmp_path, lambda *_a: ToolResult(status="ok", code="OK", text="queued"))
    registry._ctx.budget_drive_root = str(tmp_path / "canonical")
    for name in (extension_surface_name("bridge", "send"), extension_surface_name("bridge-2", "send"), "read_file"):
        _call(registry, tmp_path, name=name)

    for name, body in (("tool_dispatch_1.json", b"{torn"), ("tool_dispatch_2.json", b"[]"), ("tool_dispatch_3.tmp", b"")):
        (tmp_path / "canonical/observability/calls/task-1" / name).write_bytes(body)

    def times(task_id, skill):
        return list(dispatch_times(tmp_path / "canonical", task_id, extension_name_prefix(skill)))

    [when] = times("task-1", "bridge")
    assert when[:10] <= utc_now_iso()[:10] and "T" in when
    assert times("task-1", "brid") == times("_task-1", "bridge") == times("never-ran", "bridge") == [], (
        "another skill; another work that shares the folder's name; no folder")


@pytest.mark.parametrize("lost_body", [False, True])
def test_dispatch_rechecks_the_persisted_body_before_running_the_tool(tmp_path, monkeypatch, lost_body):
    from ouroboros import evidence_packs as packs, observability as obs, task_source_store as tss
    from tests._source_store_helpers import delete_source

    canonical = tmp_path / "canonical"
    opened, at_handler = [], []
    read_container = obs.container_blob_bytes

    def observe(root, ref, **kwargs):
        opened.append(root)
        if lost_body:
            assert delete_source(root, "task-1", obs.call_body_name(ref["sha256"], ref["kind"]),
                                 container_path=tss.call_container_path(root, "task-1"))
        return read_container(root, ref, **kwargs)

    monkeypatch.setattr(obs, "container_blob_bytes", observe)
    if not lost_body:
        monkeypatch.setattr(packs, "read_loose_gzip", lambda path, *_: pytest.fail(f"opened legacy gzip {path}"))

    def handler(_name, _args):
        [dispatch] = _rows(tmp_path / "child" / "logs" / "tools.jsonl")
        at_handler.append((list(opened), dispatch))
        return ToolResult(status="ok", code="OK", text="contents")

    result, _ = _call(_Registry(tmp_path, handler), tmp_path)
    [(before, dispatch)] = at_handler
    assert result["result"] == "contents" and before == [canonical.resolve()]
    if lost_body:
        assert dispatch["args_source_status"].startswith("unavailable:") and "args_source_ref" not in dispatch
    else:
        assert dispatch["args_source_status"] == "ready" and dispatch["args_source_ref"]["call_id"] == (
            f"tool_dispatch_{dispatch['invocation_id']}")


@pytest.mark.parametrize("placement", ["container", "loose", "legacy", "bool-zero", "float-zero", "text-zero"])
def test_dispatch_wait_is_selected_from_the_persisted_manifest(tmp_path, monkeypatch, placement):
    from ouroboros import evidence_packs as packs, observability as obs, store, task_source_store as tss

    canonical = (tmp_path / "canonical").resolve()
    container = tss.call_container_path(canonical, "task-1")
    obs.write_blob_bytes(canonical, b'{"earlier":"call"}', task_id="task-1")
    real_write, real_read, put_sources = obs.persist_call, obs.read_call_payload, tss.put_sources
    real_lock, loose_read = tss._db_lock, packs.read_loose_gzip
    waits, loose_opens, at_handler = [], [], []
    wait_for_container = placement == "container"

    def refuse_dispatch_write(*args, **kwargs):
        if kwargs.get("container_path") == container:
            raise tss.ContainerLockBusy(errno.EAGAIN, "fixture container refused the dispatch write")
        return put_sources(*args, **kwargs)

    def persist(root, **kwargs):
        if kwargs["call_type"] != "tool_dispatch":
            return real_write(root, **kwargs)
        with monkeypatch.context() as patch:
            if placement == "loose":
                patch.setattr(tss, "put_sources", refuse_dispatch_write)
                patch.setattr(obs, "_REFUSED_CONTAINERS", set())
            saved = real_write(root, **kwargs)
        path = pathlib.Path(saved["manifest_ref"]["path"])
        manifest = json.loads(path.read_bytes())
        ref = manifest["full_payload_ref"]
        assert type(ref["compressed_size"]) is int
        if placement == "loose":
            assert ref["compressed_size"] == pathlib.Path(ref["path"]).stat().st_size > 0
        else:
            assert ref["compressed_size"] == 0
        if placement not in ("loose", "container"):
            # The same historical address remains readable when placement metadata is absent or isn't an int.
            loose = pathlib.Path(ref["path"])
            raw = obs.container_blob_bytes(root, ref)
            assert raw is not None
            loose.parent.mkdir(parents=True, exist_ok=True)
            loose.write_bytes(gzip.compress(raw))
            if placement == "legacy":
                del ref["compressed_size"]
            else:
                ref["compressed_size"] = {"bool-zero": False, "float-zero": 0.0, "text-zero": "0"}[placement]
            path.write_text(json.dumps(manifest), encoding="utf-8")
        # The writer's acknowledgement carries neither proof of the bytes nor authority to choose a read policy.
        return False

    def read_with_contender(root, *, task_id, call_id, **kwargs):
        if not call_id.startswith("tool_dispatch_"):
            return real_read(root, task_id=task_id, call_id=call_id, **kwargs)
        held, release = threading.Event(), threading.Event()

        def hold():
            with real_lock(container):
                held.set()
                assert release.wait(10), "dispatch read did not let the fixture release its lock"

        def observe_lock(path, *, timeout_sec):
            if path == container:
                waits.append(timeout_sec)
                if wait_for_container:
                    assert 0 < timeout_sec <= 5
                    release.set()
                else:
                    assert timeout_sec == 0
            return real_lock(path, timeout_sec=timeout_sec)

        def open_loose(path, *args, **opts):
            loose_opens.append(path)
            assert not release.is_set()
            return loose_read(path, *args, **opts)

        with ThreadPoolExecutor(max_workers=1) as executor:
            holder = executor.submit(hold)
            try:
                assert held.wait(10)
                with monkeypatch.context() as patch, store.acquisition_budget(5):
                    patch.setattr(tss, "_db_lock", observe_lock)
                    patch.setattr(packs, "read_loose_gzip", open_loose)
                    patch.setattr(packs, "_shared_whole", lambda *a, **kw: pytest.fail("probed shared placement"))
                    value = real_read(root, task_id=task_id, call_id=call_id, **kwargs)
                assert release.is_set() == wait_for_container
                return value
            finally:
                release.set()
                holder.result(timeout=10)

    def handler(_name, _args):
        [dispatch] = _rows(tmp_path / "child" / "logs" / "tools.jsonl")
        at_handler.append(dispatch)
        return ToolResult(status="ok", code="OK", text="contents")

    monkeypatch.setattr(obs, "persist_call", persist)
    monkeypatch.setattr(obs, "read_call_payload", read_with_contender)
    result, _ = _call(_Registry(tmp_path, handler), tmp_path, timeout=20)
    [dispatch] = at_handler
    assert result["result"] == "contents" and dispatch["args_source_status"] == "ready"
    assert len(waits) == 1
    receipt = dispatch["args_source_ref"]
    assert receipt["call_id"] == f"tool_dispatch_{dispatch['invocation_id']}"
    path = obs.call_manifest_path(canonical, "task-1", receipt["call_id"])
    assert pathlib.Path(receipt["path"]) == path and hashlib.sha256(path.read_bytes()).hexdigest() == receipt["sha256"]
    manifest, payload, _ = real_read(canonical, task_id="task-1", call_id=receipt["call_id"])
    assert payload["invocation_id"] == dispatch["invocation_id"] and payload["arguments"] == {"path": "a.txt"}
    assert loose_opens == ([] if wait_for_container else [pathlib.Path(manifest["full_payload_ref"]["path"])])


@pytest.mark.parametrize(("fault", "status"), [
    ("no-manifest", "FileNotFoundError"),
    ("damaged-loose", "EvidenceCorrupt"),
    ("stale-manifest", "ValueError"),
    ("stale-body", "ValueError"),
])
def test_dispatch_does_not_publish_unverified_source_or_veto_the_tool(tmp_path, monkeypatch, fault, status):
    from ouroboros import observability as obs, task_source_store as tss

    real_write = obs.persist_call

    def refuse(*args, **kwargs):
        raise tss.ContainerLockBusy(errno.EAGAIN, "fixture container write refused")

    def persist(root, **kwargs):
        if kwargs["call_type"] != "tool_dispatch":
            return real_write(root, **kwargs)
        if fault == "no-manifest":
            return False
        if fault == "stale-body":
            kwargs["payload"] = {**kwargs["payload"], "invocation_id": "older-invocation"}
        with monkeypatch.context() as patch:
            if fault == "damaged-loose":
                patch.setattr(tss, "put_sources", refuse)
                patch.setattr(obs, "_REFUSED_CONTAINERS", set())
            saved = real_write(root, **kwargs)
        path = pathlib.Path(saved["manifest_ref"]["path"])
        if fault == "stale-manifest":
            manifest = json.loads(path.read_bytes())
            path.write_text(json.dumps({**manifest, "call_id": "tool_dispatch_older"}), encoding="utf-8")
        elif fault == "damaged-loose":
            ref = json.loads(path.read_bytes())["full_payload_ref"]
            assert ref["compressed_size"] > 0
            loose = pathlib.Path(ref["path"])
            raw = gzip.decompress(loose.read_bytes())
            damaged = raw.replace(b'a.txt', b'b.txt')
            assert damaged != raw and len(damaged) == len(raw)
            loose.write_bytes(gzip.compress(damaged))
        return saved

    at_handler = []

    def handler(_name, _args):
        [dispatch] = _rows(tmp_path / "child" / "logs" / "tools.jsonl")
        at_handler.append(dispatch)
        return ToolResult(status="ok", code="OK", text="contents")

    monkeypatch.setattr(obs, "persist_call", persist)
    result, _ = _call(_Registry(tmp_path, handler), tmp_path)
    [dispatch] = at_handler
    assert result["result"] == "contents"
    assert dispatch["args_source_status"] == f"unavailable:{status}" and "args_source_ref" not in dispatch


def test_repeated_provider_ids_are_distinct_invocations(tmp_path):
    registry = _Registry(tmp_path, lambda *_: ToolResult(status="ok", code="OK", text="x"))
    _call(registry, tmp_path, call_id="call_0")
    registry._ctx._current_llm_call_meta = {"execution_id": "exec", "round_id": "exec:round:2", "llm_call_id": "llm-2"}
    _, logs = _call(registry, tmp_path, call_id="call_0")
    calls = logical_calls(_rows(logs / "tools.jsonl"))
    assert len(calls) == 2 and [call["state"] for call in calls] == ["settled", "settled"]
    assert [call["settled"]["round_id"] for call in calls] == ["exec:round:1", "exec:round:2"]


def test_a_body_that_starts_after_the_round_moved_keeps_its_frozen_correlation(tmp_path):
    registry = _Registry(tmp_path, lambda *_: ToolResult(status="ok", code="OK", text="x"))
    invocation = execution.new_invocation("call_0", registry._ctx._current_llm_call_meta, 2)
    registry._ctx._current_llm_call_meta = {"execution_id": "exec", "round_id": "exec:round:9", "llm_call_id": "llm-9"}
    logs = tmp_path / "logs"
    logs.mkdir()
    row = execution._execute_single_tool(
        registry, {"id": "call_0", "function": {"name": "read_file", "arguments": "{}"}}, logs, "task-1", invocation)
    [settled] = _rows(logs / "tools.jsonl")
    assert settled["round_id"] == row["round_id"] == "exec:round:1" and settled["llm_call_id"] == "llm-1"


@pytest.mark.parametrize("settle_first", [False, True])
def test_wait_end_and_settlement_are_independent_facts_in_either_order(settle_first):
    start = {"type": "tool_call_started", "invocation_id": "i", "tool": "run_command", "args": {"cmd": "x"}}
    settled = {"type": "tool_call", "invocation_id": "i", "tool": "run_command", "result_preview": "done"}
    waited = {"type": "tool_call_timeout", "invocation_id": "i", "tool": "run_command"}
    rows = [start, settled, waited] if settle_first else [start, waited, settled]
    [call] = logical_calls(rows)
    assert call["state"] == "settled" and call["wait_ended"] is waited and call["settled"] is settled
    assert logical_calls([start, waited])[0]["state"] == "wait_ended"
    assert logical_calls([start])[0]["state"] == "unknown"
    legacy = [{"type": "tool_call", "tool": "a"}, {"type": "tool_call", "tool": "a"}]
    assert [call["state"] for call in logical_calls(legacy)] == ["legacy", "legacy"]


def test_timeout_then_late_settlement_keeps_both_rows(tmp_path):
    release = threading.Event()

    def handler(_name, _args):
        release.wait(timeout=10)
        return ToolResult(status="ok", code="OK", text="late")

    registry = _Registry(tmp_path, handler)
    result, logs = _call(registry, tmp_path, timeout=1)
    assert result["tool_result"].code == "TOOL_TIMEOUT"
    assert [row["type"] for row in _rows(logs / "tools.jsonl")] == ["tool_call_started", "tool_call_timeout"]
    waited = _rows(logs / "tools.jsonl")[1]  # names where the abandoned worker stands (P1)
    own, waits = waited["worker_at"].split(" <- ")
    assert own.endswith("test_tool_call_log.py:handler") and waits.endswith(" in wait")
    assert "worker_stack" not in waited  # the live row stays compact; the record keeps the whole stack
    assert f"Its worker was at {waited['worker_at']}." in result["result"]  # the model reads the same fact
    _manifest, record, _ref = read_call_payload(tmp_path / "child", task_id="task-1", call_id=waited["result_ref"]["call_id"])
    assert record["worker_at"] == waited["worker_at"] and record["worker_stack"][-1] == waits
    # One text for the answer, the wait-end row and its record: the shared sentence, what was seen, the possibility.
    text = result["result"]
    assert record["result"] == waited["result_preview"] == result["tool_result"].text == text
    assert text.startswith(execution.tool_timeout_text("read_file", 1) + " Its worker was at ")
    assert (hint := late_hint(None, waited)) and text.endswith(hint)
    release.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len(_rows(logs / "tools.jsonl")) < 3:
        time.sleep(0.05)
    rows = _rows(logs / "tools.jsonl")
    [call] = logical_calls(rows)
    assert call["state"] == "settled" and call["settled"]["result_preview"] == "late"
    assert "worker_at" not in call["settled"] and "worker_stack" not in call["settled"]
    assert call["wait_ended"]["waited_ms"] >= 900 and call["settled"]["elapsed_ms"] >= call["wait_ended"]["waited_ms"]
    live_timeout = next(frame for frame in registry.frames if frame.get("type") == "tool_call_timeout")
    assert live_timeout["ts"] == call["wait_ended"]["ts"]


def test_early_exits_after_the_start_still_settle(tmp_path):
    from ouroboros.usage_accounting import UsageAccountingError

    registry = _Registry(tmp_path, lambda *_: ToolResult(status="ok", code="OK", text="x"))
    logs = tmp_path / "child" / "logs"
    logs.mkdir(parents=True)
    bad = {"id": "c", "function": {"name": "read_file", "arguments": "{not json"}}
    assert execution._execute_with_timeout(registry, bad, logs, 5, "task-1")["is_error"] is True

    def raising(_name, _args):
        raise UsageAccountingError("ledger unavailable")

    registry.handler = raising
    with pytest.raises(UsageAccountingError):
        _call(registry, tmp_path)
    calls = logical_calls(_rows(logs / "tools.jsonl"))
    assert [call["state"] for call in calls] == ["settled", "settled"]
    assert calls[1]["settled"]["status"] == "host_error" and calls[1]["settled"]["is_error"] is True
    assert "control_reason" not in calls[1]["settled"]  # no control ended it: the host's own failure
    assert calls[0]["settled"]["tool_result_code"] == "TOOL_ARG_ERROR"  # the handler-less refusal is typed too


@pytest.mark.parametrize("control", ["owner_pause", "owner_pause_before_review_launch", "cancelled", "deadline",
                                     "finalize_requested", "owner_model", "the call's end"])
def test_a_control_that_ends_the_call_settles_as_interrupted_with_its_reason(tmp_path, control):
    """Pause, Stop, Wrap up, a deadline, a route change or a live call's end is no host failure (audit 08-11.11
    item 6): the one settlement is ``interrupted`` and names the control. No handler result exists, so the row
    invents no code."""
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import ModelWaitInterrupted

    def ended_by_control(_name, _args):
        raise ModelWaitInterrupted(control) if control == "owner_pause" else PhysicalDispatchInterrupted(control)

    registry = _Registry(tmp_path, ended_by_control)
    with pytest.raises((ModelWaitInterrupted, PhysicalDispatchInterrupted)):
        _call(registry, tmp_path)
    [call] = logical_calls(_rows(tmp_path / "child" / "logs" / "tools.jsonl"))
    row = call["settled"]
    assert call["state"] == "settled" and (row["status"], row["control_reason"]) == ("interrupted", control)
    assert row["is_error"] is True and "tool_result_code" not in row
    assert row["result_preview"].endswith(f"interrupted: {control}")


@pytest.mark.parametrize("raised, word", [
    ("_PhysicalSendNotStarted", "owner_pause_authority_unreadable"),      # usage_accounting: an unreadable Pause fence
    ("_PhysicalSendNotStarted", "model_sleep_authority_unreadable"),      # owner_pause._validate_launch, wrapped
    ("_PhysicalSendNotStarted", "owner_launch_authority_unavailable"),    # a launch lock lost for a physical reason
    ("ModelWaitInterrupted", "owner_launch_authority_unavailable:permission"),  # the loop's form, word and cause
])
def test_a_word_for_the_hosts_own_failure_settles_as_host_error(tmp_path, raised, word):
    """The interruption types also carry words that name no control of the work, only the host's own failure (Carbon
    on #3211). The row says ``host_error`` and carries no ``control_reason``; the word stays in its preview and on the
    re-raised exception, which the loop still routes to its technical rails, and replay counts the call as an error."""
    from ouroboros import llm_attempt
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.tool_call_log import replay_evidence

    kind = ModelWaitInterrupted if raised == "ModelWaitInterrupted" else getattr(llm_attempt, raised)

    def ended(_name, _args):
        raise kind(word)

    with pytest.raises(kind) as error:
        _call(_Registry(tmp_path, ended), tmp_path)
    assert error.value.control_reason == word
    [call] = logical_calls(_rows(tmp_path / "child" / "logs" / "tools.jsonl"))
    row = call["settled"]
    assert (row["status"], row.get("control_reason"), row["is_error"]) == ("host_error", None, True)
    assert row["result_preview"].endswith(word) and "tool_result_code" not in row
    [settled] = [item for item in replay_evidence(tmp_path / "child", "task-1")["observations"] if item["fact"] == "settled"]
    assert (settled["status"], settled["hostError"]) == ("error", True)


@pytest.mark.parametrize("fenced, scope, reason", [(True, "pausing", "pausing"), (False, "global", "spend_limit_global"),
                                                     (False, "root", "spend_limit_root")])
def test_a_pause_fence_and_a_spend_limit_interrupt_the_call_with_their_own_word(tmp_path, fenced, scope, reason):
    """A tool whose own model send meets the fence of a pause being written was ended by that pause: the
    row says ``interrupted`` and ``pausing``, the fence's own word. The owner's spend rail refusing that send
    (#3215) is no host failure either: ``interrupted``, naming the rail and its scope. Any other accounting
    failure stays the host's own row (``test_early_exits_after_the_start_still_settle``)."""
    from ouroboros.usage_accounting import BudgetExceeded, DispatchFenced

    def ended(_name, _args):
        if fenced:
            raise DispatchFenced("model dispatch fenced: task t is entering an exact pause", limit_scope=scope)
        raise BudgetExceeded("known spend reached the limit", limit_scope=scope)

    with pytest.raises(BudgetExceeded):
        _call(_Registry(tmp_path, ended), tmp_path)
    [call] = logical_calls(_rows(tmp_path / "child" / "logs" / "tools.jsonl"))
    row = call["settled"]
    assert (row["status"], row.get("control_reason"), row["is_error"]) == ("interrupted", reason, True)
    assert "tool_result_code" not in row
    assert row["result_preview"].startswith("DispatchFenced: " if fenced else "BudgetExceeded: ")


@pytest.mark.parametrize("name", ["BillingAuthorityUnavailable", "ControlAuthorityUnavailable"])
def test_an_unreadable_money_or_control_authority_stays_the_hosts_failure(tmp_path, name):
    """Negative control for #3215: only the spend rail's own refusal (``BudgetExceeded``) names a control; an
    accounting authority that could not be read is the host's failure, with no ``control_reason``."""
    from ouroboros import usage_ledger

    def raising(_name, _args):
        raise getattr(usage_ledger, name)("authority unavailable")

    with pytest.raises(getattr(usage_ledger, name)):
        _call(_Registry(tmp_path, raising), tmp_path)
    [call] = logical_calls(_rows(tmp_path / "child" / "logs" / "tools.jsonl"))
    assert (call["settled"]["status"], call["settled"].get("control_reason")) == ("host_error", None)


def test_host_error_producer_reaches_memory_as_failure(tmp_path, monkeypatch):
    from ouroboros.memory import Memory
    from ouroboros.usage_accounting import UsageAccountingError

    def raising(*_):
        raise UsageAccountingError("ledger unavailable")

    published = threading.Event()
    publish = execution._publish_settlement

    def observed(*args):
        publish(*args)
        published.set()

    monkeypatch.setattr(execution, "_publish_settlement", observed)
    registry = _Registry(tmp_path, raising)
    with pytest.raises(UsageAccountingError):
        _call(registry, tmp_path)
    assert published.wait(5), "a raised Future can wake its caller before its settlement callback finishes"
    rows = _rows(tmp_path / "canonical/logs/tools.jsonl")
    assert rows[-1]["status"] == "host_error" and rows[-1]["is_error"] is True
    assert not rows[-1]["result_preview"].startswith("⚠️")
    assert Memory(tmp_path).summarize_tools(rows) == "· read_file path=a.txt"


@pytest.mark.parametrize("status,code,preview,mark", [
    ("ok", "OK", "⚠️ quoted warning from a successful read", "✓"),
    ("error", "TOOL_ERROR", "ordinary error text", "·"),
    ("blocked", "ACCESS_BLOCKED", "ordinary refusal text", "·"),
])
def test_handler_settlement_producer_reaches_memory(tmp_path, status, code, preview, mark):
    from ouroboros.memory import Memory

    registry = _Registry(tmp_path, lambda *_: ToolResult(status=status, code=code, text=preview))
    _call(registry, tmp_path)
    rows = _rows(tmp_path / "canonical/logs/tools.jsonl")
    assert rows[-1]["status"] == status
    assert Memory(tmp_path).summarize_tools(rows) == f"{mark} read_file path=a.txt"


@pytest.mark.parametrize("facts,preview,mark", [
    ({"status": "host_error"}, "ordinary exception text", "·"),
    ({"status": "ok"}, "⚠️ quoted warning", "✓"),
    # A typed ok answer that names another outcome keeps its bucket, never a success mark.
    ({"status": "inspection_required", "is_error": False}, "⚠️ INTEGRATE_DELEGATED_INSPECT_CAPTURE: …", "inspection_required"),
    ({}, "legacy success", "✓"),
    ({}, " ⚠️ legacy failure", "·"),
])
def test_memory_settlement_truth_precedes_preview(tmp_path, facts, preview, mark):
    from ouroboros.memory import Memory

    row = {"type": "tool_call", "tool": "read_file", "result_preview": preview, **facts}
    assert Memory(tmp_path).summarize_tools([row]) == f"{mark} read_file"


@pytest.mark.parametrize("kind,note", [
    ("tool_call_started", "started; no outcome recorded"),
    ("tool_call_timeout", "wait ended; no result recorded"),
])
def test_memory_unsettled_typed_error_is_not_operation_failure(tmp_path, kind, note):
    from ouroboros.memory import Memory

    row = {"type": kind, "invocation_id": "i", "tool": "read_file",
           "status": "timeout", "is_error": True, "result_preview": "⚠️ wait ended"}
    summary = Memory(tmp_path).summarize_tools([row])
    assert summary.endswith(f"read_file ({note})") and not summary.startswith("✓")


def test_a_failed_start_append_is_disclosed_and_never_vetoes_execution(tmp_path, monkeypatch):
    import ouroboros.tool_call_log as tool_call_log

    real = tool_call_log.append_jsonl
    ran = []

    def flaky(path, payload, **kwargs):
        if payload.get("type") == "tool_call_started" and "canonical" not in str(path):
            return False
        return real(path, payload, **kwargs)

    monkeypatch.setattr(tool_call_log, "append_jsonl", flaky)
    registry = _Registry(tmp_path, lambda *_: ran.append(1) or ToolResult(status="ok", code="OK", text="x"))
    _, logs = _call(registry, tmp_path)
    assert ran == [1]
    [settled] = _rows(logs / "tools.jsonl")
    assert settled["start_log"] == {"task_log": False, "canonical": True}
    canonical = _rows(tmp_path / "canonical" / "logs" / "tools.jsonl")
    assert [row["type"] for row in canonical] == ["tool_call_started", "tool_call"]


def test_memory_and_replay_count_logical_calls_and_never_revive_an_unfinished_start(tmp_path):
    from ouroboros.gateway.task_events import _event_from_log_entry
    from ouroboros.memory import Memory

    logs = tmp_path / "logs"
    logs.mkdir()
    rows = []
    for index in range(12):
        rows.append({"type": "tool_call_started", "task_id": "t", "invocation_id": f"i{index}", "tool": "read_file",
                     "args": {"path": f"f{index}"}})
        rows.append({"type": "tool_call", "task_id": "t", "invocation_id": f"i{index}", "tool": "read_file",
                     "args": {"path": f"f{index}"}, "result_preview": "ok"})
    rows.append({"type": "tool_call_started", "task_id": "t", "invocation_id": "dead", "tool": "run_command",
                 "args": {"cmd": "make"}})
    (logs / "tools.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    memory = Memory(drive_root=tmp_path)
    shown, coverage = memory.read_task_recent("tools.jsonl", "t", 5)
    assert len(logical_calls(shown)) == 5 and coverage["quota_met"] is True
    summary = memory.summarize_tools(shown)
    assert summary.splitlines()[-1] == "? run_command cmd=make (started; no outcome recorded)"
    assert len(summary.splitlines()) == 5
    types = [_event_from_log_entry("tools", n, row, tmp_path)["type"] for n, row in enumerate(rows[-3:])]
    assert types == ["tool_call_started", "tool_call", "tool_call_started"]


def _log_row(kind, inv=None, **extra):
    return {"type": kind, "task_id": "t", "tool": "read_file", "args": {"path": inv or "legacy"},
            **({"invocation_id": inv} if inv else {}), **extra}


def test_memory_counts_calls_in_one_unit_orphans_pairs_both_orders_and_legacy_rows(tmp_path):
    from ouroboros.memory import Memory

    rows = [_log_row("tool_call", "orphan", result_preview="ok"),  # its start was lost / lies outside the window
            _log_row("tool_call_started", "pair"), _log_row("tool_call", "pair", result_preview="ok"),
            _log_row("tool_call_started", "late"), _log_row("tool_call_timeout", "late"),
            _log_row("tool_call", "late", result_preview="ok"),
            _log_row("tool_call_started", "early"), _log_row("tool_call", "early", result_preview="ok"),
            _log_row("tool_call_timeout", "early"),
            _log_row("tool_call_timeout", "waited"),  # an orphan wait end
            _log_row("tool_call", result_preview="ok"), _log_row("tool_call", result_preview="ok")]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tools.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    memory = Memory(drive_root=tmp_path)
    shown, coverage = memory.read_task_recent("tools.jsonl", "t", 20)
    assert (coverage["shown"], coverage["matched"], coverage["quota_met"]) == (7, 7, False) and shown == rows
    calls = logical_calls(shown)
    assert [c["state"] for c in calls] == ["orphan", "settled", "settled", "settled", "wait_ended", "legacy", "legacy"]
    assert all(c["wait_ended"]["type"] == "tool_call_timeout" and c["settled"]["type"] == "tool_call" for c in calls[2:4])
    shown, coverage = memory.read_task_recent("tools.jsonl", "t", 3)
    assert (coverage["shown"], coverage["matched"], coverage["quota_met"]) == (3, 7, True) and shown == rows[-3:]


def test_the_recent_tools_header_counts_calls_not_rows(tmp_path):
    from ouroboros.memory import Memory

    rows = [row for i in range(30) for row in (_log_row("tool_call_started", f"i{i}"),
                                                 _log_row("tool_call", f"i{i}", result_preview="ok"))]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tools.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    [tools] = [s for s in Memory(drive_root=tmp_path).recent_activity_sections("t") if s.startswith("## Recent tools")]
    assert "newest 20 of 30 matching calls in the window (10 rendered; of the 10 before them only: a commit call that did not end well, a refused review, a commit kept with a test warning)" in tools.splitlines()[0]
    assert tools.count("✓ read_file path=") == 10


@pytest.mark.parametrize("stub", sorted(HOST_SETTLED_STATUSES))  # a new host status reaches both readers or fails here
@pytest.mark.parametrize("real_first", [True, False])
def test_a_duplicate_host_error_settlement_never_hides_the_real_one(real_first, stub):
    real, host = _log_row("tool_call", "i", status="ok"), _log_row("tool_call", "i", status=stub)
    rows = [_log_row("tool_call_started", "i"), *([real, host] if real_first else [host, real])]
    [call] = logical_calls(rows)
    assert call["state"] == "settled" and call["settled"] is real
    # The benchmark trace converter reads the same journal by the same rule.
    from devtools.benchmarks.terminal_bench.atif import _tool_call_steps

    [step] = _tool_call_steps(rows)
    assert step["status"] == "ok"


@pytest.mark.parametrize("real_first", [True, False])
def test_replay_names_the_provisional_host_error_its_real_settlement_superseded(real_first):
    """A reopened card retires a frozen host error with the real settlement that superseded it, as the live card did;
    a call whose only settlement is the host error keeps it, and a clean call carries no such fact."""
    from types import SimpleNamespace

    from ouroboros.tool_call_log import replay_evidence

    def settled(rows):
        memory = SimpleNamespace(read_task_recent=lambda *_a, **_kw: (rows, {}))
        return [o for o in replay_evidence(None, "t", memory=memory)["observations"] if o["fact"] == "settled"]

    start = _log_row("tool_call_started", "i")
    real, host = _log_row("tool_call", "i", status="ok"), _log_row("tool_call", "i", status="host_error", is_error=True)
    [retired] = settled([start, *([real, host] if real_first else [host, real])])
    assert (retired["status"], retired["hostError"], retired.get("hadHostError")) == ("ok", False, True)
    [kept] = settled([start, host])
    assert (kept["status"], kept["hostError"], "hadHostError" in kept) == ("error", True, False)
    [clean] = settled([start, real])
    assert "hadHostError" not in clean


@pytest.mark.parametrize("exc", [RuntimeError("live emit failed"), SystemExit(3)])
def test_a_failure_after_the_real_settlement_writes_no_second_settlement(tmp_path, monkeypatch, exc):
    def failing_emit(*_args, **_kwargs):
        raise exc

    monkeypatch.setattr(execution, "_emit_finished", failing_emit)
    registry = _Registry(tmp_path, lambda *_: ToolResult(status="ok", code="OK", text="x"))
    with pytest.raises(type(exc)):
        _call(registry, tmp_path)
    rows = _rows(tmp_path / "child" / "logs" / "tools.jsonl")
    assert [(row["type"], row.get("status")) for row in rows] == [("tool_call_started", None), ("tool_call", "ok")]


def test_a_failure_after_the_wait_ended_leaves_the_settlement_to_the_worker(tmp_path, monkeypatch):
    from ouroboros import budget_pause

    release = threading.Event()
    real_owner = budget_pause._tool_owner_release
    def failing_owner(row):
        finish = real_owner(row)
        def failing_release():
            finish()
            raise RuntimeError("custody release failed")
        return failing_release

    monkeypatch.setattr(budget_pause, "_tool_owner_release", failing_owner)
    registry = _Registry(tmp_path, lambda *_: release.wait(timeout=10) and ToolResult(status="ok", code="OK", text="late"))
    try:
        with pytest.raises(RuntimeError):
            _call(registry, tmp_path, timeout=1)
    finally:
        release.set()
    logs = tmp_path / "child" / "logs" / "tools.jsonl"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not any(row.get("status") == "ok" for row in _rows(logs)):
        time.sleep(0.05)
    assert [(row["type"], row.get("status")) for row in _rows(logs)] == [
        ("tool_call_started", None), ("tool_call_timeout", None), ("tool_call", "ok")]


def test_a_failed_start_append_is_disclosed_on_the_wait_end_host_error_and_refusal_rows(tmp_path, monkeypatch):
    import ouroboros.tool_call_log as tool_call_log
    from ouroboros.usage_accounting import UsageAccountingError

    real = tool_call_log.append_jsonl
    monkeypatch.setattr(tool_call_log, "append_jsonl", lambda path, payload, **kw: (
        False if payload.get("type") == "tool_call_started" else real(path, payload, **kw)))
    missed = {"task_log": False, "canonical": False}
    release = threading.Event()
    registry = _Registry(tmp_path, lambda *_: release.wait(timeout=10) and ToolResult(status="ok", code="OK", text="x"))
    _, logs = _call(registry, tmp_path, timeout=1)
    release.set()
    [waited] = [row for row in _rows(logs / "tools.jsonl") if row["type"] == "tool_call_timeout"]
    assert waited["start_log"] == missed
    live = [frame for frame in registry.frames if frame.get("type") in {"tool_call_started", "tool_call_timeout"}]
    assert [frame["start_log"] for frame in live] == [missed, missed]

    def raising(_name, _args):
        raise UsageAccountingError("ledger unavailable")

    registry.handler = raising
    with pytest.raises(UsageAccountingError):
        _call(registry, tmp_path)
    host = [row for row in _rows(logs / "tools.jsonl") if row.get("status") == "host_error"]
    assert [row["start_log"] for row in host] == [missed]

    invocation = execution.new_invocation("c", {}, 2)
    invocation["start_log"] = missed
    registry._ctx.browser_state = object()
    tc = {"id": "c", "function": {"name": "browse_page", "arguments": "{}"}}
    refused = execution._execute_browser_tool_bound(registry, tc, logs, "task-1", object(), invocation)
    [refusal] = [row for row in _rows(logs / "tools.jsonl") if row.get("status") == "refused"]
    assert refused["is_error"] is True and refusal["start_log"] == missed


def test_editbench_counts_each_logical_call_once(tmp_path):
    from devtools.benchmarks.editbench.run_editbench import _mine_metrics

    rows = [_log_row("tool_call_started", "ok"), _log_row("tool_call", "ok", is_error=False),
            _log_row("tool_call_started", "unknown"),
            _log_row("tool_call_started", "waited"), _log_row("tool_call_timeout", "waited"),
            _log_row("tool_call_started", "late"), _log_row("tool_call_timeout", "late"),
            _log_row("tool_call", "late", is_error=False),
            {**_log_row("tool_call"), "ts": "t0", "is_error": True}]  # a legacy row
    for logs in (tmp_path / "logs", tmp_path / "task" / "logs"):  # the canonical mirror repeats every row
        logs.mkdir(parents=True)
        (logs / "tools.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    metrics = _mine_metrics(tmp_path, "t")
    # ok + unknown + waited + late + legacy; the two waits ended and the legacy row erred.
    assert metrics["tool_calls"] == {"read_file": 5} and metrics["tool_errors"] == {"read_file": 3}


def test_completion_receipts_replay_host_facts_without_hiding_errors(tmp_path):
    from ouroboros.tool_call_log import replay_evidence

    rows = [
        _log_row("tool_call_started", "completed", tool="finish_task", completion_control=True),
        _log_row("tool_call", "completed", tool="finish_task", completion_control=True, is_error=False),
        _log_row("tool_call", "failed", tool="presence_finish", completion_control=True, is_error=True),
        _log_row("tool_call", "review", tool="task_acceptance_review", is_error=False),
    ]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tools.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    evidence = replay_evidence(tmp_path, "t")
    assert [(row["receipt"], row["status"]) for row in evidence["observations"]] == [
        (True, "unknown"), (True, "ok"), (True, "error"), (False, "ok")]


def test_a_replayed_call_safety_held_settles_as_held_as_its_live_row_does(tmp_path):
    """A call Safety returned or could not read took no effect but is no error: replay settles it as held, like the
    live step row, so a reloaded block counts no error for it; a real failure still replays as one."""
    from ouroboros.tool_call_log import replay_evidence

    rows = [_log_row("tool_call", "returned", tool="run_command", is_error=True, status="safety_returned",
                     result_preview="Returned before the command ran."),
            _log_row("tool_call", "unread", tool="run_command", is_error=True, status="safety_unavailable"),
            _log_row("tool_call", "failed", tool="run_command", is_error=True, status="non_zero_exit")]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tools.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    evidence = replay_evidence(tmp_path, "t")["observations"]
    assert [row["status"] for row in evidence] == ["held", "held", "error"]
    assert [(row["key"], row["diagnostic"]["status"]) for row in evidence[:2]] == [
        ("tool:t:returned", "safety_returned"), ("tool:t:unread", "safety_unavailable")]
    assert evidence[0]["diagnostic"]["result_preview"] == "Returned before the command ran."


def test_a_replayed_call_the_host_refused_a_further_step_settles_as_held_as_its_live_row_does(tmp_path):
    """Replay holds only a non-error Stop; independent errors with the same refusal retain their error count.
    The same refusal code without the host's mark (a Pause refusal) also keeps its previous classification."""
    from ouroboros.tool_call_log import replay_evidence

    refused = {"refused_step": True, "control_reason": "cancelled"}
    rows = [_log_row("tool_call", "refused", tool="ext_stopper_send", is_error=True, status="blocked",
                     tool_result_code="OWNER_OPERATION_REFUSED", tool_result_meta=refused),
            _log_row("tool_call", "paused", tool="ext_stopper_send", is_error=True, status="blocked",
                     tool_result_code="OWNER_OPERATION_REFUSED", tool_result_meta={})]
    for status, code in [("error", "EXTENSION_ERROR"), ("timeout", "EXTENSION_TIMEOUT"),
                         ("error", "TOOL_REPORTED_FAILURE")]:
        result = ToolResult(status=status, code=code, text="independent failure", meta=refused)
        rows.append(_log_row("tool_call", code, tool="ext_stopper_send", is_error=True,
                             **execution._typed_result_metadata("ext_stopper_send", result.text, True, result)))
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tools.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert [row["status"] for row in replay_evidence(tmp_path, "t")["observations"]] == [
        "held", "error", "error", "error", "error"]


def test_a_replayed_refused_call_carries_the_live_frames_own_refusal_projection(tmp_path):
    """Reload draws the row the live ``tool_call_finished`` frame drew (``_emit_finished``): the
    host's typed mark with its recorded reason — nothing else from the meta — and the stored
    preview's head+tail at the live frame's own 500 bound, for a plain Stop and for an independent
    error beside the refusal. A settled call without the mark projects neither field."""
    from ouroboros.tool_call_log import replay_evidence
    from ouroboros.utils import truncate_for_log

    refused = {"refused_step": True, "control_reason": "cancelled", "artifact_registered": True}
    stored = "part one sent.\n\n" + "r" * 1984  # the writer's sanitized 2000-char preview
    result = ToolResult(status="error", code="EXTENSION_ERROR", text="independent failure", meta=refused)
    rows = [_log_row("tool_call", "stopped", tool="ext_stopper_send", is_error=True, status="blocked",
                     tool_result_code="OWNER_OPERATION_REFUSED", tool_result_meta=refused, result_preview=stored),
            _log_row("tool_call", "failed", tool="ext_stopper_send", is_error=True, result_preview=stored,
                     **execution._typed_result_metadata("ext_stopper_send", result.text, True, result)),
            _log_row("tool_call", "plain", tool="ext_stopper_send", is_error=False, result_preview=stored)]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tools.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    stopped, failed, plain = replay_evidence(tmp_path, "t")["observations"]
    assert stopped["status"] == "held" and failed["status"] == "error" and plain["status"] == "ok"
    assert (stopped["recorded_status"], failed["recorded_status"]) == (rows[0]["status"], rows[1]["status"])
    for observation in (stopped, failed):
        # exactly the live frame's two-key projection; the rest of the producer meta stays in the row
        assert observation["tool_result_meta"] == {"refused_step": True, "control_reason": "cancelled"}
        assert observation["result_preview"] == truncate_for_log(stored, 500)
        assert len(observation["result_preview"]) < len(stored) and "..." in observation["result_preview"]
    assert "tool_result_meta" not in plain and "result_preview" not in plain


def test_a_replayed_call_a_control_ended_settles_as_interrupted_as_its_live_row_does(tmp_path):
    """#3211: a call Pause, Stop or the spend rail ended replays as ``interrupted``, like the live step
    row, so a reloaded block counts no error for it; ``hostError`` still means the host's own failure only."""
    from ouroboros.tool_call_log import replay_evidence

    rows = [_log_row("tool_call", "paused", tool="run_command", is_error=True, status="interrupted",
                     control_reason="owner_pause"),
            _log_row("tool_call", "host", tool="run_command", is_error=True, status="host_error")]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tools.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert [(row["status"], row["hostError"]) for row in replay_evidence(tmp_path, "t")["observations"]] == [
        ("interrupted", False), ("error", True)]


def test_replay_carries_the_recorded_entry_phase_with_its_settlement():
    from types import SimpleNamespace
    from ouroboros.tool_call_log import replay_evidence

    rows = [_log_row("tool_call_started", "first"),
            _log_row("tool_call", "first", is_error=True, status="host_error", invocation_not_started=True),
            _log_row("tool_call", "second", is_error=True, status="host_error"),
            _log_row("tool_call", is_error=True)]
    memory = SimpleNamespace(read_task_recent=lambda *args, **kwargs: (rows, {}))
    evidence = replay_evidence(None, "t", memory=memory)
    assert [(row["fact"], row["status"], row.get("notStarted")) for row in evidence["observations"]] == [
        ("started", "unknown", None), ("settled", "error", True), ("settled", "error", None)]
    assert (evidence["legacy"]["calls"], evidence["legacy"]["errors"]) == (1, 1)


def test_settled_diagnostics_belong_to_the_recorded_invocation(tmp_path):
    from ouroboros.tool_call_log import replay_evidence
    from ouroboros.utils import truncate_for_log

    long_preview = "begin" + "x" * 700 + "end"
    rows = [_log_row("tool_call_started", "command", tool="run_command"),
            _log_row("tool_call", "command", tool="run_command", status="host_error", is_error=True),
            _log_row("tool_call", "command", tool="run_command", status="non_zero_exit", is_error=True,
                     exit_code=7, args={"cmd": ["make", "report"], "other": "unrelated"}, result_preview=long_preview),
            _log_row("tool_call_started", "pause", tool="run_command", args={"cmd": ["make", "docs"]}),
            {k: v for k, v in _log_row("tool_call", "pause", tool="run_command", status="interrupted",
                                       is_error=True, control_reason="owner_pause").items() if k != "args"},
            _log_row("tool_call", "git", status="git_error", is_error=False, result_preview="Git refused the read"),
            _log_row("tool_call", "review", status="review_blocked", is_error=False),
            _log_row("tool_call", "plain", status="ok", is_error=False, result_preview="GIT_ERROR in quoted text"),
            _log_row("tool_call", "launch", status="error", is_error=True, tool_result_meta={"control_reason": "cancelled"}),
            _log_row("tool_call", status="non_zero_exit", is_error=True)]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tools.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    evidence = replay_evidence(tmp_path, "t")
    settled = {r["key"]: r for r in evidence["observations"] if r["fact"] == "settled"}
    command = settled["tool:t:command"]
    assert command["status"] == "error" and not command["hostError"]
    assert command["diagnostic"] == {"status": "non_zero_exit", "args": {"cmd": "make report"}, "exit_code": 7,
                                     "result_preview": truncate_for_log(long_preview, 500)}
    assert settled["tool:t:pause"]["diagnostic"] == {"status": "interrupted", "control_reason": "owner_pause",
                                                     "args": {"cmd": "make docs"}}
    for name, status in [("git", "git_error"), ("review", "review_blocked")]:
        assert settled[f"tool:t:{name}"]["status"] == settled[f"tool:t:{name}"]["diagnostic"]["status"] == status
    assert "diagnostic" not in settled["tool:t:plain"] and "diagnostic" not in settled["tool:t:launch"]
    assert evidence["legacy"]["calls"] == evidence["legacy"]["errors"] == 1


def test_replayed_observations_keep_each_rows_own_host_time_and_invent_none(tmp_path):
    """The evidence row stands at its call's first observation, so replay carries every
    observation's own recorded ``ts`` (started, wait end, settlement) and never builds one."""
    from ouroboros.tool_call_log import replay_evidence

    rows = [
        _log_row("tool_call_started", "timed", ts="2026-10-13T01:00:05+00:00"),
        _log_row("tool_call_timeout", "timed", ts="2026-10-13T01:00:20+00:00"),
        _log_row("tool_call", "timed", ts="2026-10-13T01:01:30+00:00", is_error=False),
        # A call whose rows carry no usable time: absent stays absent, whatever the type of the value.
        _log_row("tool_call_started", "bare"),
        _log_row("tool_call", "bare", ts="", is_error=False),
        _log_row("tool_call_started", "odd", ts=12345),
        _log_row("tool_call", "odd", ts=None, is_error=False),
        # A settled verdict keeps its time through the same single path.
        _log_row("tool_call_started", "check", ts="2026-10-13T01:02:00+00:00"),
        {**_log_row("tool_call", "check", ts="2026-10-13T01:02:09+00:00", is_error=False),
         "tool_result_meta": {"verification": {"status": "fail"}}},
        # A pre-identity row is a separate legacy count, never an observation with a time.
        {**_log_row("tool_call"), "ts": "2026-10-13T00:00:00+00:00"},
    ]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tools.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    evidence = replay_evidence(tmp_path, "t")
    seen = {(o["key"].rsplit(":", 1)[1], o["fact"]): o.get("ts", "<absent>") for o in evidence["observations"]}
    assert seen == {
        ("timed", "started"): "2026-10-13T01:00:05+00:00",
        ("timed", "wait_ended"): "2026-10-13T01:00:20+00:00",
        ("timed", "settled"): "2026-10-13T01:01:30+00:00",
        ("bare", "started"): "<absent>", ("bare", "settled"): "<absent>",
        ("odd", "started"): "<absent>", ("odd", "settled"): "<absent>",
        ("check", "started"): "2026-10-13T01:02:00+00:00", ("check", "settled"): "2026-10-13T01:02:09+00:00",
    }
    assert evidence["legacy"]["calls"] == 1
    check = next(o for o in evidence["observations"] if o["key"].endswith(":check") and o["fact"] == "settled")
    assert check["verification"] == {"status": "fail"}


def test_a_worker_position_states_only_what_it_saw(monkeypatch):
    """An unreadable stack is unknown, never "settled"; a call that exited never shows the stack its thread
    serves next; a call without a worker says so; no invocation record says nothing (BIBLE P1)."""
    from ouroboros import server_liveness

    live = {"_worker_thread": threading.get_ident()}
    monkeypatch.setattr(server_liveness, "_loop_thread_stack", lambda *_a, **_k: [])
    unknown = worker_position(live)
    assert unknown == {"worker_at": "unknown (its stack could not be read)"}
    assert worker_phrase(unknown) == " Its worker stood: unknown (its stack could not be read)."
    monkeypatch.setattr(server_liveness, "_loop_thread_stack", lambda *_a, **_k: ["ouroboros/next.py:1 in other"])
    assert worker_position(live)["worker_stack"] == ["ouroboros/next.py:1 in other"]
    assert worker_phrase(worker_position(live)).startswith(" Its worker was at ")
    settled = worker_position({**live, "_worker_done": True})
    assert settled == {"worker_at": "settled as its wait ended"}
    assert worker_phrase(settled) == " Its worker stood: settled as its wait ended."
    assert worker_position({}) == {"worker_started": False} and worker_position(None) == {}
    # A snapshot as the wait ended, never a verdict that the call will not run.
    assert worker_phrase(worker_position({})) == " The call had not reached a worker when the wait ended."


def test_the_timeout_and_hint_sentences_are_hardcoded_independent_of_the_constants():
    """The protected statements in plain words, independent of the product constants: advice that only
    says to retry fails here — unknown outcome, check-before-repeat, the plain-read exemption, the hint."""
    assert execution.tool_timeout_text("probe", 5) == (
        "⚠️ TOOL_TIMEOUT (probe): no answer within 5s, so control is returned to you. "
        "The call's outcome is unknown: an effect may already have happened, or may happen later. "
        "Before repeating a call that changes something, check what the original did (a plain read needs no check).")
    assert late_hint(None, {"invocation_id": "a" * 32}) == (
        " If its result is saved, a later turn of this work may be given an address to read it.")
    assert late_hint(None, {}) == ""
