"""Unconfirmed stop stays an error in teardown, the author's disclosure, the delivery evidence and UI events."""
from __future__ import annotations

import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import loop_budget, loop_forced_finalization
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.service_stop import finalization_evidence


@pytest.mark.parametrize("live", [False, True])
def test_pending_stop_reaches_evidence_and_checkpoint_then_success_is_fresh(tmp_path, monkeypatch, live):
    from ouroboros.loop_delivery import delivery_evidence_fingerprint
    from ouroboros.tools import services

    tool_ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path, task_id="task")
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="task", tools=SimpleNamespace(_ctx=tool_ctx),
                          drive_logs=tmp_path / "logs", event_queue=queue.Queue() if live else None, llm_trace={})
    owed = [{"pid": 41000 + index, "birth": "Mon Nov 2 12:00:00 2026", "reason": "signal_denied"} for index in range(25)]
    pending = {"service_id": "task:svc", "name": "svc", "task_id": "task",
               "lifecycle": "cleanup_pending", "state": "exited", "stop_failed": True,
               "cleanup_dispatched": False, "stop_error": "unreadable /proc " + "x" * 2200,
               "process_cleanup": {"exit_confirmed": False, "census_failed": False, "survivors": [],
                                   "unverified": owed, "ended": [40999], "reach": ["group"]}}
    stopped = {"service_id": "task:svc", "name": "svc", "task_id": "task",
               "lifecycle": "stopped", "state": "stopped", "cleanup_dispatched": True}
    kept = {"service_id": "task:kept", "name": "kept", "lifecycle": "kept", "state": "running"}
    results = iter([[pending, kept], [dict(pending, uptime_sec=100), kept], [stopped]])
    monkeypatch.setattr(services, "stop_task_services", lambda _ctx: next(results))

    assert loop_budget._finalize_task_services(ctx) is True
    evidence = finalization_evidence(ctx.llm_trace)
    assert [event["kind"] for event in evidence] == ["service_finalization_error", "services_kept"]
    [row] = evidence[0]["services"]
    assert row["lifecycle"] == "cleanup_pending" and row["state"] == "exited"
    assert row["stop_failed"] is True and row["cleanup_dispatched"] is False
    assert len(row["stop_error"]) == 2000
    assert "OMISSION NOTE" in row["stop_error"]
    assert f"original length {len(pending['stop_error'])}" in row["stop_error"]
    assert row["process_cleanup"]["unverified"] == owed, "every owed identity, past the first twenty, by pid and birth"
    assert row["process_cleanup"]["exit_confirmed"] is False and "ended" not in row["process_cleanup"]
    before = delivery_evidence_fingerprint(tool_ctx, ctx.llm_trace)
    assert loop_budget._finalize_task_services(ctx) is False
    assert delivery_evidence_fingerprint(tool_ctx, ctx.llm_trace) == before
    assert loop_budget._finalize_task_services(ctx) is True
    assert delivery_evidence_fingerprint(tool_ctx, ctx.llm_trace) != before
    evidence = finalization_evidence(ctx.llm_trace)
    assert [event["kind"] for event in evidence] == ["service_finalization_error", "services_kept", "services_stopped"]
    assert evidence[-1]["services"][0]["cleanup_dispatched"] is True
    if live:
        events = []
        while not ctx.event_queue.empty():
            events.append(ctx.event_queue.get_nowait()["data"])
    else:
        events = [json.loads(line) for line in (ctx.drive_logs / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["checkpoint_kind"] for event in events] == [event["kind"] for event in evidence]


def test_wrapper_corrects_legacy_stopped_label_on_failed_executor_stop(tmp_path, monkeypatch):
    from ouroboros.tools import services

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "data", task_id="task")
    monkeypatch.setattr(services, "_SERVICES", {})
    monkeypatch.setattr(services, "executor_stop_task_services", lambda _ctx: [
        {"service_id": "task:svc", "lifecycle": "stopped", "state": "exited",
         "stop_failed": True, "cleanup_dispatched": False, "stop_error": "surviving members: 43"}])
    [pending] = services.stop_task_services(ctx)
    assert pending["lifecycle"] == "cleanup_pending"
    assert pending["state"] == "exited" and pending["stop_error"] == "surviving members: 43"


def _ordinary_completion(tmp_path, monkeypatch, rows, answer):
    """Run the real ordinary rail: teardown holds the first answer before its result review
    and shows the author its evidence; the author selects again and that answer is reviewed at
    delivery and delivered. Returns the author's view and its own registry."""
    import ouroboros.loop as loop
    from ouroboros.tools import services
    from tests.test_delivery_forced_finalization import _forced_test_context, _select_completion

    _loop, registry, ctx, trace = _forced_test_context(tmp_path)
    registry._ctx.is_direct_chat = False
    results = iter([rows])
    monkeypatch.setattr(services, "stop_task_services", lambda _ctx: next(results, []))
    reviewed = []
    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery",
                        lambda _ctx, content, _trace, _hold: reviewed.append(content) or False)
    monkeypatch.setattr(loop, "_compute_subagent_handoff", lambda *_a, **_k: None)
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_a, **_k: False)

    held = loop._no_tool_final_answer("The service is stopped.", ctx, trace, registry,
                                      queue.Queue(), set(), lambda _text: None)
    assert held is None and not reviewed and registry._ctx._delivery_control_required is True
    shown = [dict(message) for message in ctx.messages]
    _select_completion(registry, ctx, trace, answer=answer)
    text, _usage, _trace = loop._no_tool_final_answer(answer, ctx, trace, registry, queue.Queue(), set(),
                                                      lambda _text: None, explicit_candidate=True)
    assert text == answer  # Evidence for the author, not a finality veto.
    assert reviewed == [answer]
    return shown, registry


def test_ordinary_completion_shows_pending_cleanup_to_the_author_without_veto(tmp_path, monkeypatch):
    pending = {"service_id": "parent1:svc", "name": "svc", "task_id": "parent1", "lifecycle": "cleanup_pending",
               "state": "exited", "stop_failed": True, "cleanup_dispatched": False,
               "stop_error": "surviving process group members: 43"}
    messages, _registry = _ordinary_completion(
        tmp_path, monkeypatch, [pending], "Service cleanup is unconfirmed: process 43 survived the stop.")
    shown = str(messages)
    assert "[SERVICE_FINALIZATION_EVIDENCE]" in shown
    assert "cleanup_pending" in shown and "surviving process group members: 43" in shown
    [row], _size = _author_evidence(messages)
    assert row["kind"] == "service_finalization_error"
    assert row["services"][0]["lifecycle"] == "cleanup_pending"
    assert row["services"][0]["stop_error"] == "surviving process group members: 43"


def test_the_service_projection_appears_only_when_teardown_recorded_and_keeps_private_paths_out(tmp_path):
    projection = loop_forced_finalization._service_finalization_projection
    assert projection(finalization_evidence({"tool_calls": []}), drive_root=tmp_path, task_id="task") == []
    trace = {"tool_calls": [], "verification_events": [{"kind": "services_stopped", "services": [
        {"service_id": "task:svc", "lifecycle": "stopped", "state": "stopped", "pid": 7, "log_path": "/private",
         "artifact_outputs": "report.html is missing: " + "x" * 9000}]}]}
    shown = projection(finalization_evidence(trace), drive_root=tmp_path, task_id="task")
    # Source-complete task facts; the existing context fitting layer owns the bound.
    [row] = shown
    assert row["services"][0]["artifact_outputs"] == trace["verification_events"][0]["services"][0]["artifact_outputs"]
    rendered = json.dumps(shown)
    assert "report.html is missing" in rendered and "log_path" not in rendered


def test_named_and_automatic_launch_facts_reach_the_final_subject_once(tmp_path, monkeypatch):
    """A named Stop and the teardown of the next launch of the same name reach the final
    subject with the facts the tool result and the card show: one row per real launch, its
    declared file version openable, the journal only its state, and no second row for the
    launch the automatic teardown already recorded. Reading the trace starts nothing."""
    from ouroboros.loop_delivery import delivery_evidence_fingerprint
    from ouroboros.tools import services

    tool_ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path, task_id="task")
    trace = {"tool_calls": [], "verification_events": []}
    tool_ctx._execution_trace = trace
    turn = SimpleNamespace(drive_root=tmp_path, task_id="task", tools=SimpleNamespace(_ctx=tool_ctx),
                          drive_logs=tmp_path / "logs", event_queue=None, llm_trace=trace)

    def launch(launch_id, marker, journal):
        """One real launch's stop payload: a declared output and its log finalization."""
        return {
            "service_id": "task:demo", "name": "demo", "task_id": "task",
            "launch_id": launch_id, "state": "exited", "returncode": 0,
            "outputs": ["report.txt"],
            "_output_facts": [{"name": "report.txt", "state": "saved", "files": [
                {"name": "report.txt", "path": f"service-output-{marker}.txt", "sha256": marker * 64,
                 "size": 5, "download_url": f"/api/tasks/task/artifacts/service-output-{marker}.txt"}]}],
            "log_finalization": journal,
        }

    # The explicit Stop: the tool handler's own publication step, then the next launch is live.
    named = launch("launch-a", "a", {"full_log_ref": {"kind": "txt", "sha256": "f" * 64, "size": 9}})
    services.publish_stop(tool_ctx, named, confirmed=True)
    automatic = launch("launch-b", "b", {"retained_live_log_path": str(tmp_path / "services/task/demo.log")})
    monkeypatch.setattr(services, "_SERVICES", {"task:demo": SimpleNamespace(task_id="task", keep_alive=False)})
    monkeypatch.setattr(services, "executor_stop_task_services", lambda _ctx: [])
    monkeypatch.setattr(services, "_stop_service_launch",
                        lambda _ctx, _name: services.ServiceStop(automatic, services.STOP_CONFIRMED))
    assert loop_budget._finalize_task_services(turn) is True  # the real automatic teardown

    evidence = finalization_evidence(trace)
    assert [row["kind"] for row in evidence] == ["service_stop", "services_stopped"]
    [named_event, automatic_event] = [event for event in trace["verification_events"]
                                     if event["kind"] == "service_stop"]
    [named_stop], [teardown] = [row["services"] for row in evidence]
    assert named_stop["service_stop"] == named_event["service_stop"] == named["service_stop"]
    assert teardown["service_stop"] == automatic_event["service_stop"]
    assert named_stop["service_stop"]["process"] == {"state": "stopped", "returncode": 0}
    assert named_stop["service_stop"]["journal"] == {"state": "saved"}
    assert teardown["service_stop"]["journal"] == {"state": "retained"}
    # The permitted file stays a file; the private journal is only its state, and the old
    # teardown row keeps its own complete log_finalization (the private path included).
    for facts in (named_stop["service_stop"], teardown["service_stop"]):
        [output] = facts["outputs"]
        assert output["state"] == "saved" and output["name"] == "report.txt"
        [file] = output["files"]
        assert file["download_url"].startswith("/api/tasks/task/artifacts/service-output-")
        assert "demo.log" not in json.dumps(facts)
    assert teardown["log_finalization"] == automatic["log_finalization"]
    assert (named_stop["service_stop"]["outputs"][0]["files"][0]["download_url"]
            != teardown["service_stop"]["outputs"][0]["files"][0]["download_url"])  # both versions openable

    # The final subject names each real launch once, whatever the Stop that produced it.
    rows = loop_forced_finalization._service_finalization_projection(finalization_evidence(trace), drive_root=tmp_path, task_id="task")
    assert [service["service_stop"]["launch_id"] for row in rows for service in row["services"]] == [
        "launch-a", "launch-b"]
    shown = loop_forced_finalization._service_finalization_text(finalization_evidence(trace), drive_root=tmp_path, task_id="task")
    for marker in ("launch-a", "launch-b", "service-output-a.txt", "service-output-b.txt"):
        assert marker in shown

    # The author's real disclosure shows the same rows, and the delivery evidence identity
    # changes with a fact even when the tool text would not.
    author = SimpleNamespace(messages=[], forced_service_evidence_fingerprint="",
                            drive_root=tmp_path, task_id="task")
    loop_forced_finalization._disclose_service_finalization(author, trace)
    [message] = [item for item in author.messages if "[SERVICE_FINALIZATION_EVIDENCE]" in str(item.get("content"))]
    assert "launch-a" in str(message["content"]) and "launch-b" in str(message["content"])
    fingerprint = delivery_evidence_fingerprint(tool_ctx, trace)
    changed = json.loads(json.dumps(trace))
    changed["verification_events"][0]["service_stop"]["journal"]["state"] = "unknown"
    assert delivery_evidence_fingerprint(tool_ctx, changed) != fingerprint
    assert finalization_evidence(trace) == evidence  # reading decided nothing


def test_only_a_host_attested_section_is_a_closure_edge():
    from ouroboros.review_source_closure import source_carrier

    for provenance, carrier in (("host_attested", "metadata"), ("agent_supplied", ""), (None, "")):
        evidence = {"service_finalization": [], "__provenance__": {"service_finalization": provenance}}
        assert source_carrier(evidence, "service_finalization", "evidence") == carrier


def test_service_disclosure_carries_and_fingerprints_full_projection():
    ctx = SimpleNamespace(messages=[], forced_service_evidence_fingerprint="")
    service = {"service_id": "task:svc", "lifecycle": "cleanup_pending",
               "artifact_outputs": "x" * 10000 + "a"}
    trace = {"verification_events": [{"kind": "service_finalization_error", "services": [service]}]}
    preview = loop_forced_finalization._service_finalization_text(finalization_evidence(trace))
    loop_forced_finalization._disclose_service_finalization(ctx, trace)
    first_fingerprint = ctx.forced_service_evidence_fingerprint
    service["artifact_outputs"] = "x" * 10000 + "b"
    assert loop_forced_finalization._service_finalization_text(finalization_evidence(trace)) != preview
    loop_forced_finalization._disclose_service_finalization(ctx, trace)
    assert ctx.forced_service_evidence_fingerprint != first_fingerprint
    assert str(ctx.messages).count("[SERVICE_FINALIZATION_EVIDENCE]") == 2


def test_cleanup_failure_after_long_successes_reaches_the_author_with_every_row(tmp_path):
    stopped = {"kind": "services_stopped", "services": [
        {"service_id": f"task:success-{i}", "lifecycle": "stopped", "artifact_outputs": "x" * 1000}
        for i in range(12)]}
    pending = {"kind": "service_finalization_error", "services": [
        {"service_id": "task:late-failure", "lifecycle": "cleanup_pending", "stop_failed": True,
         "cleanup_dispatched": False, "stop_error": "surviving members: 43"}]}
    trace = {"tool_calls": [], "verification_events": [stopped, pending]}
    ctx = SimpleNamespace(messages=[], forced_service_evidence_fingerprint="", drive_root=tmp_path, task_id="task")
    loop_forced_finalization._disclose_service_finalization(ctx, trace)
    assert "task:late-failure" in str(ctx.messages) and "surviving members: 43" in str(ctx.messages)
    rows = loop_forced_finalization._service_finalization_projection(finalization_evidence(trace), drive_root=tmp_path, task_id="task")
    assert len(rows[0]["services"]) == 12
    assert rows[-1]["kind"] == pending["kind"]
    assert rows[-1]["services"] == pending["services"]


def _finalized_log(drive_root, name, text):
    """Real local log finalization: masked tail, masked full gzip blob, live log removed."""
    from ouroboros.tools import services

    log = drive_root / "services" / "parent1" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text, encoding="utf-8")
    return services._finalize_service_log_for_drive(drive_root, SimpleNamespace(secret_values=(), log_path=log))


def _chatty_rows(drive_root, monkeypatch, count=12):
    """Many services whose 80k display tails are windows of longer retained logs,
    plus both capture gaps and a Docker row whose log exists only in the container."""
    from ouroboros.tools import services

    def refuse_blob(*_args, **_kwargs):
        raise OSError("blob store full")

    rows = [{"service_id": f"parent1:svc{i}", "name": f"svc{i}", "task_id": "parent1", "lifecycle": "stopped",
             "log_finalization": _finalized_log(drive_root, f"svc{i}", f"HEAD-{i}\n" + "x" * 90_000 + f"\nLAST-{i}\n")}
            for i in range(count)]
    with monkeypatch.context() as patch:
        patch.setattr(services, "_MAX_SERVICE_LOG_BLOB_BYTES", 1000)
        oversized = _finalized_log(drive_root, "oversized", "OVERSIZED-HEAD\n" + "y" * 4000 + "\nOVERSIZED-LAST\n")
    with monkeypatch.context() as patch:
        patch.setattr(services, "write_blob", refuse_blob)
        failed = _finalized_log(drive_root, "failed", "FAILED-HEAD\n" + "z" * 4000 + "\nFAILED-LAST\n")
    return rows + [
        {"service_id": "parent1:oversized", "name": "oversized", "task_id": "parent1", "lifecycle": "stopped",
         "log_finalization": oversized},
        {"service_id": "parent1:failed", "name": "failed", "task_id": "parent1", "lifecycle": "stopped",
         "log_finalization": failed},
        {"service_id": "parent1:docker", "name": "docker", "task_id": "parent1", "lifecycle": "stopped",
         "state": "stopped", "cleanup_dispatched": True, "executor": {"type": "docker_exec"},
         "backend_log_path": "/tmp/ouroboros-service-docker.log"},
    ]


def _author_evidence(messages):
    """The projection and its size inside the author's disclosure, merged or not."""
    texts = []
    for message in messages:
        content = message.get("content")
        for part in content if isinstance(content, list) else [content]:
            texts.append(part.get("text", "") if isinstance(part, dict) else str(part or ""))
    [text] = [text for text in texts if "[SERVICE_FINALIZATION_EVIDENCE]" in text]
    start = text.index("honestly:\n", text.index("[SERVICE_FINALIZATION_EVIDENCE]")) + len("honestly:\n")
    return json.JSONDecoder().raw_decode(text[start:])


def _assert_retained_tails_by_ref(read, rows, size):
    """Each compact row is complete through ``read`` (the consumer's read_file),
    the source is byte-identical to the retained blob, and every gap keeps its tail."""
    shown = {service["service_id"]: service for row in rows for service in row["services"]}
    assert set(shown) == {f"parent1:svc{i}" for i in range(12)} | {"parent1:oversized", "parent1:failed", "parent1:docker"}
    for i in range(12):
        log = shown[f"parent1:svc{i}"]["log_finalization"]
        assert "tail" not in log and log["tail_chars"] == 80_000 and log["deleted_live_log"] is True
        source = log["source_ref"]
        assert source["kind"] == "task_source" and source["read"]["tool"] == "read_file"
        assert (source["sha256"], source["size"]) == (log["full_log_ref"]["sha256"], log["full_log_ref"]["size"])
        # Readable by the actual reader, including the head that the 80k tail never held.
        text = read(source["read"]["arguments"])
        assert "lines 1–3 of 3" in text and f"HEAD-{i}" in text and f"LAST-{i}" in text
    oversized, failed = shown["parent1:oversized"]["log_finalization"], shown["parent1:failed"]["log_finalization"]
    assert "OVERSIZED-LAST" in oversized["tail"] and "blob cap" in oversized["full_log_omitted"]
    assert oversized["retained_live_log_path"] and not oversized["full_log_ref"] and "source_ref" not in oversized
    assert (
        "FAILED-LAST" in failed["tail"]
        and failed["errors"] == ["capture: OSError"]
        and "blob store full" not in json.dumps(failed)
        and "source_ref" not in failed
    )
    assert "log_finalization" not in shown["parent1:docker"]  # an in-container path is no retained source
    assert "ouroboros-service-docker.log" not in json.dumps(rows)
    assert size < 40_000  # twelve 80k tails would be 960k


def _tool_reader(registry):
    return lambda arguments: registry.execute("read_file", arguments)


def test_many_chatty_services_reach_the_ordinary_author_by_readable_ref(tmp_path, monkeypatch):
    rows = _chatty_rows(tmp_path, monkeypatch)
    assert sum(len(row.get("log_finalization", {}).get("tail", "")) for row in rows) > 12 * 80_000
    messages, registry = _ordinary_completion(tmp_path, monkeypatch, rows,
                                              "Twelve previews stopped; two logs have gaps.")
    _assert_retained_tails_by_ref(_tool_reader(registry), *_author_evidence(messages))


def test_many_chatty_services_reach_the_forced_author_by_readable_ref(tmp_path, monkeypatch):
    from ouroboros.tools import services
    from tests.test_delivery_forced_finalization import _forced_test_context

    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    rows = _chatty_rows(tmp_path, monkeypatch)
    monkeypatch.setattr(services, "stop_task_services", lambda _ctx: rows)
    sent = []
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda _llm, messages, *_a, **_k: (
        sent.append([dict(message) for message in messages])
        or ({"role": "assistant", "content": "Twelve previews stopped; two logs have gaps."}, 0.0)))
    text, _usage, returned = loop._forced_final_answer(ctx, prompt="finalize", fallback_text="fallback",
                                                       reason_code="deadline_local")
    assert text == "Twelve previews stopped; two logs have gaps."
    _assert_retained_tails_by_ref(_tool_reader(registry), *_author_evidence(sent[0]))
    # Raw teardown evidence keeps every tail; only the shown projection is compact.
    raw = returned["verification_events"][0]["services"]
    assert all(len(row["log_finalization"]["tail"]) == 80_000 for row in raw[:12])
    # The returned trace projects the same compact, readable rows to any later reader.
    shown = loop_forced_finalization._service_finalization_projection(finalization_evidence(returned), drive_root=tmp_path, task_id="parent1")
    _assert_retained_tails_by_ref(_tool_reader(registry), shown, len(json.dumps(shown)))


def test_display_drops_a_tail_only_for_a_readable_source_and_identity_sees_hidden_changes(tmp_path):
    import copy
    import pathlib

    log = _finalized_log(tmp_path, "svc", "HEAD\n" + "x" * 90_000 + "\nLAST\n")
    trace = {"verification_events": [{"kind": "services_stopped", "services": [
        {"service_id": "parent1:svc", "lifecycle": "stopped", "log_finalization": log}]}]}
    changed = copy.deepcopy(trace)
    changed_log = changed["verification_events"][0]["services"][0]["log_finalization"]
    changed_log["tail"] = changed_log["tail"][:-len("late line")] + "late line"  # same size, hidden by display
    display = loop_forced_finalization._service_finalization_text
    store = {"drive_root": tmp_path, "task_id": "parent1"}
    assert display(finalization_evidence(trace), **store) == display(finalization_evidence(changed), **store)
    assert finalization_evidence(trace) != finalization_evidence(changed)
    ctx = SimpleNamespace(messages=[], forced_service_evidence_fingerprint="", **store)
    loop_forced_finalization._disclose_service_finalization(ctx, trace)
    loop_forced_finalization._disclose_service_finalization(ctx, changed)
    assert str(ctx.messages).count("[SERVICE_FINALIZATION_EVIDENCE]") == 2
    # Without a task store no reader exists for the copy: the tail stays.
    [row] = json.loads(display(finalization_evidence(trace)))
    assert row["services"][0]["log_finalization"] == log
    pathlib.Path(log["full_log_ref"]["path"]).unlink()  # an unreadable blob is no retained source
    [row] = json.loads(display(finalization_evidence(trace), **store))
    shown = row["services"][0]["log_finalization"]
    assert shown["tail"] == log["tail"] and "source_ref" not in shown
    assert shown["full_log_ref"] == {"kind": "txt", "sha256": log["full_log_ref"]["sha256"], "encoding": "gzip",
                                     "size": log["full_log_ref"]["size"], "availability": "unavailable",
                                     "reason": "FileNotFoundError"}


def test_a_log_whose_place_cannot_be_learned_now_keeps_its_tail_and_address(tmp_path, monkeypatch):
    """A retained log whose bytes cannot be located now (``EvidenceUnavailable``: the packs catalog cannot
    answer) is neither missing nor unreadable: the display keeps the row as it is, tail and the complete log's
    address included, so a later display makes it readable; a gone blob keeps its own marked gap (the test
    above). The read names the task."""
    from ouroboros import evidence_packs

    log = _finalized_log(tmp_path, "svc", "HEAD\n" + "x" * 90_000 + "\nLAST\n")
    trace = {"verification_events": [{"kind": "services_stopped", "services": [
        {"service_id": "parent1:svc", "lifecycle": "stopped", "log_finalization": log}]}]}
    display, store = loop_forced_finalization._service_finalization_text, {"drive_root": tmp_path, "task_id": "parent1"}
    real, tasks = evidence_packs.blob_bytes, []

    def unlocatable(root, ref, **kwargs):
        tasks.append(kwargs.get("task_id"))
        if ref.get("sha256") == log["full_log_ref"]["sha256"]:
            raise evidence_packs.EvidenceUnavailable(
                "evidence_unavailable: the packs catalog cannot answer now", reason="busy")
        return real(root, ref, **kwargs)

    with monkeypatch.context() as busy:
        busy.setattr(evidence_packs, "blob_bytes", unlocatable)
        [row] = json.loads(display(finalization_evidence(trace), **store))
    assert row["services"][0]["log_finalization"] == log and tasks == ["parent1"], tasks
    [row] = json.loads(display(finalization_evidence(trace), **store))
    shown = row["services"][0]["log_finalization"]
    assert "tail" not in shown and shown["source_ref"]["sha256"] == log["full_log_ref"]["sha256"]


def test_a_retried_stop_shows_one_current_outcome_and_the_trace_keeps_the_rest():
    """One launch, one current outcome in the reader: a pending Stop the retry
    confirmed is replaced by the confirmation, an older teardown row cannot
    hide that later confirmation, and the trace keeps every observation."""

    def stop_facts(launch_id, confirmed):
        return {"launch_id": launch_id, "name": "demo",
                "process": {"state": "stopped" if confirmed else "unconfirmed", "returncode": 0},
                "journal": {"state": "saved"}, "outputs": []}

    # stop_service published the unconfirmed stop; the retry confirmed the same launch.
    trace = {"tool_calls": [], "verification_events": [
        {"kind": "service_stop", "service_stop": stop_facts("launch-a", confirmed=False)},
        {"kind": "service_stop", "service_stop": stop_facts("launch-a", confirmed=True)},
    ]}
    evidence = finalization_evidence(trace)
    assert [row["kind"] for row in evidence] == ["service_stop"]
    assert evidence[0]["services"][0]["service_stop"]["process"] == {"state": "stopped", "returncode": 0}
    assert len(trace["verification_events"]) == 2  # the pending observation stays in the trace

    # An older aggregate cannot hide a later confirmation of the launch it carried.
    trace = {"tool_calls": [], "verification_events": [
        {"kind": "services_stopped", "services": [
            {"service_id": "task:demo", "lifecycle": "stopped",
             "service_stop": stop_facts("launch-b", confirmed=False)}]},
        {"kind": "service_stop", "service_stop": stop_facts("launch-b", confirmed=True)},
    ]}
    evidence = finalization_evidence(trace)
    assert [row["kind"] for row in evidence] == ["service_stop"]
    assert evidence[0]["services"][0]["service_stop"]["journal"] == {"state": "saved"}
