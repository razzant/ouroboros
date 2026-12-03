"""Both early refusal sites retain the ordinary fitter's numeric evidence."""
from dataclasses import asdict
import json
import math
from types import SimpleNamespace

import pytest

from ouroboros import context_fit as fit, memory_view
from ouroboros.contracts.realtime import RouteFacts
from tests import _memory_view_synthetic as syn


FACTS = RouteFacts(conversation_window_tokens=92_000, working_reserve_tokens=10_000,
                   source="synthetic retention measurement")


def build_minimum_view(root, monkeypatch, shape, *, ratio=1.0, task=None, held=(), window_source=None):
    """Real common fit over synthetic protected words; no provider or owner data. ``held``: held-note heads.
    ``window_source``: ``(source, ts)`` the route's window evidence names instead of the catalogue's."""
    words = {**syn.spoken(1, "human", 340_000 if shape == "memory" else 100),
             "owner_side": True, "immune": True}
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=[words]))
    core = fit.ContextCore(base_prompt="SYSTEM", bible_md="BIBLE", body_map="# Architecture",
        development_md="# Development",
        semi_stable_text="IDENTITY " + "x" * {"fixed": 400_000, "work_room": 300_000}.get(shape, 0),
        dynamic_text="", user_content_json=json.dumps("Open the call."), dynamic_sections=tuple(held),
        memory_view_json=memory_view.snapshot_json(snapshot), section_root=str(root))
    monkeypatch.setattr(fit, "main_output_reserve_tokens", lambda **_kw: 16_384)
    monkeypatch.setattr(fit, "_route_calibration_ratio", lambda *_a, **_kw: ratio)
    evidence = SimpleNamespace(route_fp="synthetic-account", status="confirmed", stale=False,
                               window_tokens=92_000, route_facts=asdict(FACTS), source=FACTS.source)
    if window_source is not None:
        evidence.source, evidence.ts = window_source
    return fit.build_context_fit_plan(SimpleNamespace(drive_root=root), core,
        task or {"id": "minimum-view", "_is_direct_chat": True}, preferred_mode="nano", tool_schemas=[],
        route_resolver=lambda *_a, **_kw: ({"provider": "synthetic", "model": "synthetic"}, evidence))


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
    # Measured: about, rounded up. A frame refused before memory was priced knows a lower bound: at least, exactly.
    needs = f"about {math.ceil(threshold / 1000) * 1000:,}" if shape == "memory" else f"at least {threshold:,}"
    assert f"needs {needs} tokens" in text and f"the model's limit here is {error.window_tokens:,}" in text
    assert "larger window" in text and "send the request again" in text and "Context Length" in text
    # A room's own model outlives the default: the room's control is named first, the default as what it is.
    assert text.index("model button under the message box") < text.index("default for chats that follow Main")
    # A window is a role's setting; a chat with its own model has none, so the correction names Main's alone.
    assert "If this chat follows Main and the model's real limit is higher, set Main's window" in text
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
    assert ("needs about" in text) is (shape == "memory") and ("further memory" in text) is (shape == "memory")


def test_an_unmeasured_refusal_never_prints_its_memory_as_a_number(tmp_path, monkeypatch):
    """The exception's own message (logged, and stored as a counterfactual arm) names an unpriced memory as not
    measured, never as 0; a measured refusal still prints its number."""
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
    need = text.split("the start needs at least ", 1)[1].split(" tokens", 1)[0]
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
        build_minimum_view(tmp_path / "fit", monkeypatch, "memory")
    error = raised.value
    result, events = _drive_refused_start(tmp_path, monkeypatch, error, _is_direct_chat=True, _attempt=3, metadata={
        "_execution_owner": {"kind": "direct", "lane": "conversation", "executor": executor}})
    assert result["status"] == "failed" and result["reason_code"] == "context_capacity" and result["task_attempt"] == 3
    [row] = [event for event in events if event["type"] == "send_message"]
    notice = row["progress_meta"]["notice"]
    # One line, never an error: the start's need against the window as its template says it, then a larger window.
    assert row["text"] == notice["template"].format(**notice["values"]) and "\n" not in row["text"]
    assert row["text"].startswith("This work's start needs about ") and notice["step"] == "larger_window"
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

    row = notice("input", 272_000)
    capped = row["record"]
    assert "needs about 300,000 tokens of input" in row["text"] and "input limit here is 272,000" in row["text"]
    assert "296,576" not in capped and "324,576" not in capped
    assert "needs about 300,000 tokens of input, and the model's input limit here is 272,000." in capped
    assert "reserve for the reply and the work 24,576 · input limit 272,000" in capped and "window 272,000 input" in capped
    total = notice("total", 272_000)["record"]
    assert "needs about 325,000 tokens (its input plus" in total and "the model's limit here is 272,000." in total
    assert "input limit" not in total
    tiny = notice("total", 4096, reserve=8192)
    assert "needs about 309,000 tokens" in tiny["text"] and "context window here is 4,096" in tiny["text"]
    assert "the model's limit here is 4,096." in tiny["record"]
    assert "reserve for the reply and the work 8,192 · limit 4,096" in tiny["notice"]["details"]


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
    assert "about {need}" in small["notice"]["template"] and "at least {need}" in bound["notice"]["template"]
    assert "with the development handbook it requires" in book["notice"]["template"]
    assert [said["notice"]["step"] for said in (small, bound, book)] == ["larger_window", "larger_window", "required_book"]
    for said in (small, large, bound, book):
        notice = said["notice"]
        assert said["text"] == notice["template"].format(**notice["values"])
        assert all(value.replace(",", "").isdigit() for value in notice["values"].values()), notice["values"]
        line = notice_line({"role": "system", "text": said["text"], "notice": notice}, "")
        assert line == f"{said['text']} {STEPS[notice['step']]}"
        assert "too small to start this work" not in notice["details"] and STEPS[notice["step"]] not in notice["details"]
        assert notice["details"].count("Measured, in tokens: ") == 1 and said["record"].startswith("⚠️ This model's")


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


def _refused_call_window_line(unfit, facts):
    """The Window line of the Details a call refused at preparation shows (``realtime_setup.preparation_refusal_notice``)."""
    from ouroboros.realtime_setup import preparation_refusal_notice

    turn = SimpleNamespace(engine="Voice", native_model="voice-1", spec=SimpleNamespace(model="voice-1"),
                           catalog_model=SimpleNamespace(facts=facts))
    details = preparation_refusal_notice(turn, unfit)["notice"]["details"]
    return next(line for line in details.splitlines() if line.startswith("Window"))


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
