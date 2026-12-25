"""Both early refusal sites retain the ordinary fitter's numeric evidence."""
import json
import math
from types import SimpleNamespace

import pytest

from ouroboros import context_fit as fit
from ouroboros.contracts.realtime import RouteFacts
from tests._context_start_testing import build_minimum_view, refused_call_window_line as _refused_call_window_line


@pytest.mark.parametrize(("ratio", "shape"), [(1.0, "fixed"), (1.333, "memory")])
def test_both_raise_sites_name_their_measured_input_reserve_window_and_deficit(tmp_path, monkeypatch, shape, ratio):
    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path, monkeypatch, shape, ratio=ratio)
    error = raised.value
    assert str(error).startswith("Core, assignment" if shape == "fixed" else "Protected owner words")
    assert error.physical
    # A fixed part that alone overflows renders no memory: the refusal says memory was not measured, never a measured 0.
    assert error.memory_measured is (shape == "memory")
    assert error.fixed_input_tokens > 0 and (error.memory_view_tokens > 0) is (shape == "memory")
    assert error.estimated_input_tokens == error.fixed_input_tokens + error.memory_view_tokens
    assert error.estimated_input_tokens == math.ceil(error.raw_input_tokens * ratio)
    assert error.response_reserve_tokens == 10_000 and error.window_tokens == 92_000
    assert error.deficit_tokens == error.estimated_input_tokens + 10_000 - 92_000 > 0
    memory = error.memory_view_tokens if error.memory_measured else "not measured"
    for label, value in (("fixed input", error.fixed_input_tokens), ("memory view", memory),
                         ("reply/working reserve", 10_000), ("window", 92_000), ("deficit", error.deficit_tokens)):
        assert f"{label}={value}" in str(error)


@pytest.mark.parametrize("shape", ["fixed", "memory"])
def test_the_refusal_a_person_reads_says_need_limit_and_next_step_without_internal_words(tmp_path, monkeypatch, shape):
    """The terminal text of a start the window cannot hold: what the start needs against the route's limit (the
    comparison the fitter refused on: input plus the reply's room), the step that changes it, then the measured
    parts. The exception keeps its own labelled message for records; a person is never shown it."""
    from ouroboros.agent_dispatch import _context_capacity_terminal

    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path, monkeypatch, shape)
    error = raised.value
    text, usage, _trace = _context_capacity_terminal(error)
    assert "Ollama" not in text and "OLLAMA_CONTEXT_LENGTH" not in text
    threshold = error.estimated_input_tokens + error.response_reserve_tokens
    assert threshold > error.window_tokens, "the refusal's own comparison"
    assert "send the request again" in text
    if shape == "memory":
        assert error.retry_limit_tokens is not None and error.retry_limit_tokens >= threshold
        assert f"total window of about {error.retry_limit_tokens:,} tokens" in text
        assert f"{error.window_tokens:,}-token context window" in text
    else:
        assert f"needs at least {threshold:,} tokens" in text and f"{error.window_tokens:,}-token context window" in text
        assert "set Context window" not in text
        # A room's own model outlives the default: the room's control is named first.
        assert text.index("model button under the message box") < text.index("default for chats that follow Main")
    # No promise the host cannot keep: Continue keeps the work's recorded model, and Nano was already tried.
    assert "Continue" not in text and "Context mode" not in text
    assert str(error) not in text and "=" not in text and "cannot fit" not in text
    measured = text.split("Measured", 1)[1]
    for part in (error.estimated_input_tokens, error.fixed_input_tokens, error.memory_view_tokens,
                 error.response_reserve_tokens, error.window_tokens):
        assert f"{part:,}" in measured
    # The room the fitter also wanted is no threshold: named only when it was counted, never added to the need.
    assert ("further room the start wanted" in measured) is bool(error.work_room_tokens)
    assert usage["reason_code"] == "context_capacity" and usage["execution_status"] == "infra_failed"


def test_a_hopeless_nano_frame_skips_the_memory_render(tmp_path, monkeypatch):
    """A cold Nano frame whose fixed part alone overflows is refused without drawing memory; a frame whose memory
    overflows draws it, and so does a frame with held heads (their rescue renders)."""
    from ouroboros import held_notes, memory_floor

    calls = []
    real = memory_floor.render_view_for_mode
    monkeypatch.setattr(memory_floor, "render_view_for_mode", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    counts = {}
    for name, shape, held in (("fixed", "fixed", ()), ("memory", "memory", ()),
                              ("held", "fixed", (held_notes.HeldNoteSection("held_topic", "## Held note\n\nkept", topic="topic"),))):
        calls.clear()
        with pytest.raises(fit.MinimumViewUnfit) as raised:
            build_minimum_view(tmp_path / name, monkeypatch, shape, held=held)
        counts[name] = (len(calls), raised.value.memory_measured)
    assert counts["fixed"] == (0, False)
    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path / "parts", monkeypatch, "memory")
    names = [name for name, _size in raised.value.parts]
    sizes = [size for _name, size in raised.value.parts]
    assert {"system prompt", "constitution", "other host sections", "room"} <= set(names) and sizes == sorted(sizes, reverse=True)
    assert counts["memory"][0] >= 1 and counts["memory"][1] is True
    assert counts["held"][0] >= 1 and counts["held"][1] is True


@pytest.mark.parametrize("shape", ["fixed", "memory"])
def test_the_pooled_refusal_says_at_least_when_memory_was_not_measured(tmp_path, monkeypatch, shape):
    from ouroboros.agent_dispatch import _context_capacity_terminal

    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path, monkeypatch, shape)
    text = _context_capacity_terminal(raised.value)[0]
    assert ("needs at least" in text and "memory not measured" in text) is (shape == "fixed")
    assert ("further memory" in text) is (shape == "memory")


def test_an_unmeasured_refusal_never_prints_its_memory_as_a_number(tmp_path, monkeypatch):
    """The exception's own message (logged) names an unpriced memory as not measured, never as 0; a measured refusal
    still prints its number."""
    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path / "fixed", monkeypatch, "fixed")
    assert raised.value.memory_measured is False
    assert "memory view=0" not in str(raised.value) and "memory view=not measured" in str(raised.value)
    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path / "memory", monkeypatch, "memory")
    assert raised.value.memory_measured is True
    assert f"memory view={raised.value.memory_view_tokens}," in str(raised.value)


def test_an_unmeasured_lower_bound_just_over_the_limit_reads_above_the_limit():
    """A lower bound one token over the limit is never rounded down to the limit itself."""
    from ouroboros.agent_dispatch import _context_capacity_terminal

    unfit = fit.MinimumViewUnfit("Core, resident tools and reserve cannot fit before memory", fixed_tokens=70_001,
                                 memory_tokens=0, reserve_tokens=10_000, window_tokens=80_000, ratio=1.0,
                                 memory_measured=False)
    text = _context_capacity_terminal(unfit)[0]
    need = text.split("needs at least ", 1)[1].split(" tokens", 1)[0]
    assert int(need.replace(",", "")) > unfit.window_tokens


def test_a_work_room_only_shortfall_starts_with_the_existing_notice(tmp_path, monkeypatch):
    plan = build_minimum_view(tmp_path, monkeypatch, "work_room")
    shown = plan.projection(plan.initial_mode)
    margin = 92_000 - 10_000 - shown.calibrated_tokens
    assert 0 <= margin < 92_000 // 8, f'physical margin={margin}; requested work room={92_000 // 8}'
    assert 'Start room is smaller than requested' in shown.system_content_json


def _drive_refused_start(tmp_path, monkeypatch, refusal, **turn):
    """A pooled helper (or the ``turn`` fields' own start) refused where its context is built: its stored result and the
    frames it emits. No model round may run."""
    from ouroboros import agent as agent_module
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.subagent_runtime import select_subagent_snapshot
    from ouroboros.task_results import load_task_result
    from tests.test_available_subagents_runtime import _api_row, _settings

    repo, drive = tmp_path / "repo", tmp_path / "drive"
    repo.mkdir()
    drive.mkdir()
    row = _api_row()
    snapshot = select_subagent_snapshot(_settings(row), subagent_id=row["subagent_id"])[0]
    monkeypatch.setattr("ouroboros.provider_models.model_has_credentials", lambda _model: True)
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(OuroborosAgent, "_run_delegate_preflight", lambda self, _logs, _task, dispatch: (dispatch, False))

    def refused(**_kwargs):
        raise refusal

    monkeypatch.setattr(agent_module, "build_llm_messages", refused)
    monkeypatch.setattr(agent_module, "run_llm_loop", lambda **_kw: pytest.fail("no model round may run"))
    agent = OuroborosAgent(Env(repo_dir=repo, drive_root=drive))
    helper = {"delegation_role": "subagent", "configured_subagent": snapshot, "task_constraint": {},
              "parent_task_id": "root", "root_task_id": "root"}
    events = agent._handle_task_scoped({"id": "helper", "type": "task", "chat_id": 1, "text": "Collect the figures",
                                        "drive_root": str(drive), "budget_drive_root": str(drive), **(turn or helper)})
    return load_task_result(drive, "helper"), events


def _drive_refused_child_start(tmp_path, monkeypatch, refusal):
    return _drive_refused_start(tmp_path, monkeypatch, refusal)[0]


@pytest.mark.parametrize("executor", ["worker", "inline_degraded", ""])  # "": a row older than the carrier facts
def test_a_text_turns_refused_start_is_the_same_named_outcome_on_every_carrier(tmp_path, monkeypatch, executor):
    """#3206: a text turn a thread of the server carries (``inline_degraded``) ends as a worker's does. Its row says the
    phrase with the next step, its Details the measured parts, the model and the window; its attempt is kept."""
    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path / "fit", monkeypatch, "memory", window_source=("user_setting", ""))
    error = raised.value
    result, events = _drive_refused_start(tmp_path, monkeypatch, error, _is_direct_chat=True, _attempt=3, metadata={
        "_execution_owner": {"kind": "direct", "lane": "conversation", "executor": executor}})
    assert result["status"] == "failed" and result["reason_code"] == "context_capacity" and result["task_attempt"] == 3
    [row] = [event for event in events if event["type"] == "send_message"]
    notice = row["progress_meta"]["notice"]
    # One translated line, not a Python error: all the carriers retain the same typed host phrase.
    assert row["text"] == notice["template"].format(**notice["values"]) and "\n" not in row["text"]
    assert row["text"].startswith("This work did not fit") and notice["step"] == "retry_main_window"
    assert notice["code"] == "context_capacity" and result["result"].endswith(notice["details"])
    for fact in (f"{error.estimated_input_tokens:,}", "Model: synthetic. ", "own request was not sent", "92,000"):
        assert fact in notice["details"], fact


def test_a_call_on_the_agent_reports_its_own_refused_start(tmp_path, monkeypatch):
    """The neighbour: a live call's refusal still leaves the agent, whose carrier closes the hub and words it."""
    from unittest.mock import MagicMock
    from ouroboros.agent import OuroborosAgent

    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path / "fit", monkeypatch, "memory")
    monkeypatch.setattr(OuroborosAgent, "_realtime_turn", MagicMock(), raising=False)
    with pytest.raises(fit.MinimumViewUnfit):
        _drive_refused_start(tmp_path, monkeypatch, raised.value, _is_direct_chat=True, metadata={
            "_execution_owner": {"kind": "direct", "lane": "conversation", "executor": "inline_call"}})


def test_an_input_limit_is_named_in_its_own_unit():
    """#3276: the refused start's input against the input limit, never the frame's total (the limit plus the reserve)."""
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from ouroboros.context_view_facts import refusal_route
    from ouroboros.context_window import WindowLimit, WindowRecord

    def notice(kind, limit, reserve=24_576):
        record = WindowRecord("r", **{kind: WindowLimit(limit, kind, "provider_metadata", "2026-11-29T00:00")}, reserve=reserve)
        unfit = fit.MinimumViewUnfit("Core, assignment, resident control tools and work room cannot fit",
                                     fixed_tokens=260_000, memory_tokens=40_000, reserve_tokens=reserve,
                                     window_tokens=record.total_equivalent, ratio=1.0)
        return _context_capacity_terminal(refusal_route(unfit, {"model": "m"}, record))[1]["host_notice_row"]

    for kind, limit, reserve in (("input", 272_000, 24_576), ("total", 272_000, 24_576), ("total", 4_096, 8_192)):
        row = notice(kind, limit, reserve)
        short, record, fields = row["text"], row["record"], row["notice"]
        estimate = 300_000 if kind == "input" else 300_000 + reserve
        label = "input limit" if kind == "input" else "context window"
        details = fields["details"]
        assert fields["values"] == {"limit": f"{limit:,}", "estimate": f"{estimate:,}"}
        assert f"{limit:,}-token {label}" in short and f"was estimated at {estimate:,}" in short
        record_opening = record.split("\n\n", 1)[0]
        assert record_opening.startswith(f"⚠️ {short}")
        assert ("input tokens" in short) is (kind == "input")
        assert ("reserve for reply and work" in short) is (kind == "total")
        assert "No reliable retry size is known." in short and "No reliable retry size is known." in record_opening
        assert "needs about" not in short + record and "Estimated retry size" not in details
        measured = f"reserve for the reply and the work {reserve:,} · {'input ' if kind == 'input' else ''}limit {limit:,}"
        for body in (record, details):
            assert "Measured, in tokens: input 300,000" in body and measured in body
            assert f"window {limit:,} {kind}:" in body
        if kind == "input":
            assert all(total not in short + record + details for total in ("296,576", "324,576"))


@pytest.mark.parametrize("contents", ['{"token_density": ["not a witness table"]}', '{"token_density": '],
                         ids=["wrong_shape", "truncated_json"])
def test_bad_density_evidence_does_not_replace_the_measured_refusal(tmp_path, monkeypatch, contents):
    from ouroboros import capability_evidence as ce
    from ouroboros.agent_dispatch import _context_capacity_terminal

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    path = ce._store_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path, monkeypatch, "memory")
    error = raised.value
    assert error.memory_measured and error.deficit_tokens > 0 and error.retry_limit_tokens is None
    text, usage, _trace = _context_capacity_terminal(error)
    assert usage["reason_code"] == "context_capacity" and "No reliable retry size is known." in text
    assert f"Measured, in tokens: input {error.estimated_input_tokens:,}" in text


@pytest.mark.parametrize("route_kind, source, maximum, expected", [
    ("builtin", "local_health", 0, "raise Context length in Settings › Models › Local model and restart the model"),
    ("builtin", "user_setting", 0, ""),  # the loaded model's buffer did not refuse the start
    ("cloud", "provider_metadata", 0, ""),
    ("ollama", "server_metadata", 4_096, ""),  # an early bound has no advice trial, but /show already names the maximum
])
def test_start_refusal_without_estimate_gives_local_recovery_only_for_an_adjustable_buffer(route_kind, source, maximum, expected):
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from ouroboros.context_view_facts import refusal_route
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.host_notice import notice_line

    unfit = fit.MinimumViewUnfit("Core, resident tools and reserve cannot fit before memory", fixed_tokens=8_000,
                                 memory_tokens=0, reserve_tokens=2_000, window_tokens=4_096, ratio=1.0,
                                 memory_measured=False)
    route = {"model": "example", "use_local": route_kind == "builtin"}
    load = None
    if route_kind == "ollama":
        from ouroboros.llm_ollama import _model_record

        shown = {"model_info": {"general.architecture": "qwen35", "qwen35.context_length": maximum},
                 "capabilities": ["completion"]}
        route["_resolved_target"] = {"resolved_model": "example",
                                     "ollama_record": _model_record(shown, "sha256:d", "0.40.16", "example")}
        load = 0
    record = WindowRecord("r", total=WindowLimit(4_096, "total", source), reserve=2_000, load=load)
    text, usage, _ = _context_capacity_terminal(refusal_route(unfit, route, record))
    row = usage["host_notice_row"]
    line = notice_line(row, "en")
    assert "Choose a model with a larger window" in line and "Settings › Models › Main" not in line
    assert "Context length" not in line and "OLLAMA_CONTEXT_LENGTH" not in line
    for body in (text, row["notice"]["details"]):
        assert "Measured, in tokens:" in body and "was not sent" in body
        assert "Settings › Models › Main" not in body and "OLLAMA_CONTEXT_LENGTH" not in body
        if expected:
            assert expected in body
        else:
            assert "Context length" not in body


@pytest.mark.parametrize("route_kind, model, show_fields", [
    pytest.param("builtin", "local-model", None, id="builtin-tied"),
    pytest.param("server", "example", None, id="own-server"),
    pytest.param("cloud", "example:cloud", {}, id="ollama-cloud"),
    pytest.param("cloud", "example:120b-cloud", {}, id="ollama-cloud-tag"),
    pytest.param("cloud", "example:cloud", None, id="ollama-cloud-without-show"),
    pytest.param("cloud", "example", {"remote_host": "https://ollama.com:443"}, id="ollama-proxy-host"),
    pytest.param("cloud", "example", {"remote_model": "example:120b"}, id="ollama-proxy-model"),
    pytest.param("local", "example:4b", {"model_info": {"general.architecture": "qwen35", "qwen35.context_length": 131_072},
                                        "capabilities": ["completion"]}, id="ollama-local"),
    pytest.param("unknown", "example", {}, id="ollama-auto"),
    pytest.param("unknown", "example", {"remote_model": True}, id="ollama-unproven-proxy"),
    pytest.param("unknown", "example", None, id="ollama-without-show"),
])
def test_start_notice_does_not_offer_a_one_setting_fix_for_the_wrong_window(route_kind, model, show_fields):
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from ouroboros.context_view_facts import refusal_route
    from ouroboros.context_window import WindowLimit, WindowRecord

    if route_kind == "builtin":
        route = {"model": model, "use_local": True}
        record = WindowRecord("r", total=WindowLimit(4_096, "total", "local_health"), reserve=2_000,
                              declared=(WindowLimit(4_096, "total", "user_setting"),))
    elif route_kind == "server":  # llama.cpp or vLLM: its list states the window it was started with
        route = {"model": f"openai-compatible::{model}", "provider": "openai-compatible"}
        record = WindowRecord("r", total=WindowLimit(4_096, "total", "server_metadata"), reserve=2_000)
    else:
        from ouroboros.llm_ollama import _model_record

        # /show can publish only a maximum. In that case the actual parser sets local_model=False too.
        shown = None if show_fields is None else {"model_info": {"qwen35.context_length": 131_072}, **show_fields}
        ollama = _model_record(shown, "sha256:d", "0.40.16", model)
        if shown is not None:
            assert ollama["local_model"] is (route_kind == "local")
        else:
            assert "local_model" not in ollama
        target = {"resolved_model": model, "ollama_record": ollama}
        route = {"model": f"openai-compatible::{model}", "provider": "openai-compatible", "_resolved_target": target}
        # A bound window is not locality evidence; even a cloud tag can have a previously measured runner limit.
        record = WindowRecord("r", total=WindowLimit(4_096, "total", "server_metadata"), reserve=2_000, load=0)
    unfit = fit.MinimumViewUnfit("Start cannot fit", fixed_tokens=8_000, memory_tokens=0, reserve_tokens=2_000,
                                 window_tokens=record.total_equivalent, ratio=1.0, memory_measured=False)
    text, usage, _ = _context_capacity_terminal(refusal_route(unfit, route, record))
    row = usage["host_notice_row"]
    visible, details = row["text"], row["notice"]["details"]
    assert row["notice"]["step"] == "larger_window"
    if route_kind == "builtin":
        assert "Context window and the built-in model's Context length both limit" in visible
        assert "Raising only one won't help." in visible and "restart the model" not in details
    elif route_kind == "server":
        assert "That window is the server's own: a larger context is given where the server is started." in visible
        assert "Main's setting" not in visible
    elif route_kind == "cloud":
        assert "Main's setting does not enlarge the provider's window." in visible
        assert all(word not in text + details for word in ("reload", "restart", "OLLAMA_CONTEXT_LENGTH", "/api/ps"))
    else:
        assert "reload the model and use more memory" in visible
        for body in (text, details):
            assert "if this model runs locally and supports a larger window" in body
            assert "raise OLLAMA_CONTEXT_LENGTH" in body and "restart Ollama and reload the model" in body
            assert "/api/ps" in body and "start a new turn" in body


@pytest.mark.parametrize("input_tokens,expected_kind,available,charged", [
    (12_000, "input", 12_000, 0), (16_000, "total", 13_000, 1_000),
])
def test_cold_book_refusal_names_its_admitted_limit(input_tokens, expected_kind, available, charged):
    from dataclasses import replace
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from ouroboros.context_view_facts import refusal_route
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.memory_floor import NO_VIEW

    rec = WindowRecord("r", input=WindowLimit(input_tokens, "input", "user_setting", "2026-10-05"),
                       total=WindowLimit(14_000, "total", "provider_metadata", "2026-11-01"),
                       reserve=5_000, floor=1_000)

    def fit_book(book, cold):
        core = SimpleNamespace(required_book_tokens=lambda: book, opening_program_address="")
        return fit._final_view(NO_VIEW, None, core, "low", None, fixed=100, ratio=1.0,
            window=rec.total_equivalent, reserve=rec.reserve, output_reserve=8_000, window_record=rec,
            start_room=False, require_admission=True, work=lambda: 0, optional_map=lambda: None, cold_return=cold)

    fit_book(available, True)
    with pytest.raises(fit.MinimumViewUnfit) as cold:
        fit_book(available + 1, True)
    with pytest.raises(fit.MinimumViewUnfit) as fresh:
        fit_book(available + 1, False)
    for error in (cold.value, fresh.value):
        refusal_route(error, {"model": "m"}, replace(rec, reserve=error.response_reserve_tokens))
    assert fresh.value.window["kind"] == "total" and fresh.value.book_bound is None
    expected = rec.input if expected_kind == "input" else rec.total
    assert cold.value.book_bound == (available, expected, charged)
    window = cold.value.window
    assert (window["tokens"], window["kind"], window["source"], window["observed_at"], window["basis"]) == (
        expected.tokens, expected_kind, expected.source, expected.observed_at, expected.basis)
    row = _context_capacity_terminal(cold.value)[1]["host_notice_row"]
    assert row["notice"]["values"]["book"] == f"{available + 1:,}"
    assert row["notice"]["values"]["room"] == f"{available:,}" and expected.observed_at in row["notice"]["details"]
    assert ("input limit" if expected_kind == "input" else "14,000-token context window") in row["text"]
    assert f"reserve charged {charged:,}" in row["notice"]["details"]


def test_cold_book_without_a_sourced_limit_reports_only_available_input():
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from ouroboros.context_view_facts import refusal_route
    from ouroboros.context_window import WindowRecord

    unfit = fit.MinimumViewUnfit("book", fixed_tokens=130, memory_tokens=0, reserve_tokens=20,
                                 window_tokens=120, ratio=1, required_book_tokens=130, book_bound=(100, None, 20))
    refusal_route(unfit, {"model": "m"}, WindowRecord("r"))
    row = _context_capacity_terminal(unfit)[1]["host_notice_row"]
    assert unfit.window["tokens"] is None and unfit.window["source"] == unfit.window["kind"] == "unknown"
    assert row["notice"]["values"] == {"book": "130", "room": "100"}
    assert "100 tokens available for input" in row["text"] and "window unknown" in row["notice"]["details"]


def test_the_owners_line_is_one_template_per_form_and_only_its_numbers_vary():
    """The owner's row translates by its template (``host_notice.phrase``): "about" and "at least" are the template's
    words and the numbers its only values; its step says what to do, and its Details hold what the line and the step
    do not, never the line again (#3206)."""
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from ouroboros.host_notice import STEPS, notice_line

    def row(fixed_tokens, memory_tokens=40_000, **kwargs):
        unfit = fit.MinimumViewUnfit("Core, assignment, resident control tools and work room cannot fit",
                                     fixed_tokens=fixed_tokens, memory_tokens=memory_tokens, reserve_tokens=24_576,
                                     window_tokens=272_000, ratio=1.0, **kwargs)
        return _context_capacity_terminal(unfit)[1]["host_notice_row"]

    small, large = row(260_000), row(300_000)
    bound, book = row(260_000, 0, memory_measured=False), row(260_000, required_book_tokens=30_000)
    assert small["notice"]["template"] == large["notice"]["template"] and small["notice"]["values"] != large["notice"]["values"]
    assert "was estimated at {estimate}" in small["notice"]["template"] and "at least {need}" in bound["notice"]["template"]
    # A required handbook's line says what the book takes and calls its number the least, never enough (25.12.2026).
    assert "handbook it requires (about {book} tokens), needs at least {need} tokens" in book["notice"]["template"]
    assert book["notice"]["values"] == {"book": "30,000", "need": "324,576", "limit": "272,000"}
    assert "can need more" in book["notice"]["details"] and "reads only the chapters it needs" in STEPS["required_book"]
    assert [said["notice"]["step"] for said in (small, bound, book)] == ["larger_window", "larger_window", "required_book"]
    for said in (small, large, bound, book):
        notice = said["notice"]
        assert said["text"] == notice["template"].format(**notice["values"])
        assert all(value.replace(",", "").isdigit() for value in notice["values"].values()), notice["values"]
        line = notice_line({"role": "system", "text": said["text"], "notice": notice}, "")
        assert line == f"{said['text']} {STEPS[notice['step']]}"
        assert "too small to start this work" not in notice["details"] and STEPS[notice["step"]] not in notice["details"]
        assert notice["details"].count("Measured, in tokens: ") == 1 and said["record"].startswith(f"⚠️ {said['text']}")


def test_a_child_whose_start_cannot_fit_ends_as_context_capacity_and_its_parent_is_told(tmp_path, monkeypatch):
    """A child whose window cannot hold its start (its held heads included) ends with the named outcome
    ``context_capacity``, never ``task_exception``, and the parent's ``[SUBTASK_OUTCOME]`` carries it. A nanny takes
    the same branch of ``_handle_task_scoped`` (every pooled start); its leaf, started before its own context, keeps
    its custody, so it is not driven here (that path reaches an engine)."""
    from ouroboros.tools.control_task_results import _subtask_outcome_summary

    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path, monkeypatch, "fixed")
    result = _drive_refused_child_start(tmp_path, monkeypatch, raised.value)
    assert result["reason_code"] == "context_capacity" != "task_exception"
    outcome = json.loads(_subtask_outcome_summary(result, task_id="helper"))
    assert "context_capacity" in json.dumps(outcome["outcome_axes"])


def test_a_child_on_an_ollama_that_cannot_keep_history_ends_with_its_own_upgrade_sentence(tmp_path, monkeypatch):
    """The same branch ends a start on a server that would silently truncate: the named outcome keeps the server's own
    sentence and no loop evidence, never ``task_exception``."""
    from ouroboros.llm_ollama import OllamaUpgradeRequired

    sentence = "Ollama 0.12.5 can silently truncate history. Upgrade to 0.12.6 or later."
    result = _drive_refused_child_start(tmp_path, monkeypatch, OllamaUpgradeRequired(sentence))
    assert result["reason_code"] == "ollama_guard_unavailable" != "task_exception"
    assert result["result"] == sentence
    assert result["outcome_axes"]["execution"]["status"] == "infra_failed"
    assert result["loop_outcome"]["usage"]["total_rounds"] is None  # no loop ran: its evidence is absent, never a zero


def test_the_fits_refusal_names_the_window_in_effect_with_its_own_source_and_date(tmp_path, monkeypatch):
    """Both directions on the fit's raise site: the refusal carries the window projection of the route it refused on;
    a call whose catalogue declares that number credits the catalogue, and one whose catalogue declares none names the
    window's own source and date, never "not recorded"."""
    with pytest.raises(fit.MinimumViewUnfit) as raised:
        build_minimum_view(tmp_path, monkeypatch, "fixed", window_source=("refusal", "2026-11-25T10:02:00+00:00"))
    unfit = raised.value
    assert (unfit.window["tokens"], unfit.window["source"], unfit.window["observed_at"]) == (
        92_000, "refusal", "2026-11-25T10:02:00+00:00")
    custom = _refused_call_window_line(unfit, RouteFacts(None, None, 10_000, "estimator", "No published window", "2026-10-21"))
    assert "source: refusal" in custom and "2026-11-25 10:02" in custom and "declares no window" in custom
    assert "not recorded" not in custom and "No published window" not in custom
    shipped = _refused_call_window_line(unfit, RouteFacts(92_000, None, 10_000, "estimator", "the engine's catalogue",
                                                          "2026-11-26"))
    assert shipped == ("Window: 92,000 estimated tokens (characters / 4); source: the engine's catalogue; "
                       "observed: 2026-11-26.")
