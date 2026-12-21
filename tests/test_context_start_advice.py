"""A measured start refusal names a size its own start holds at, its first request admitted (#5226).

The issue's own row: a fixed Nano capture on a provider route whose fresh witness prices sizes near its own
at 0.8. A provider input ceiling is diagnosis, not an edit to a role's total-window setting.
The ordinary text path: the repository's books, core and tool catalog on an OpenAI route, with
the Main loop's own first request asked of the loop's own admission, including the clock and reply allowance. The
built-in lane's exact-count cases live with its local wire and tokenizer tests."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, context_fit as fit, usage_accounting as ua
from ouroboros.agent_dispatch import _context_capacity_terminal
from ouroboros.density_identity import route_scope, target_scope
from ouroboros.model_slots import MODEL_CONTEXT_WINDOWS_KEY, normalize_model_role_options
from ouroboros.response_limits import apply_context_role_window
from tests import _memory_scale_fixture as scale
from tests._context_start_testing import witness as _witness
from tests._main_loop import main_loop as main_loop
from tests._ollama import install_http as install_http


def _rounded(tokens):
    return -(-tokens // 1000) * 1000


def _main_window(route, evidence, window):
    settings, _ = normalize_model_role_options(MODEL_CONTEXT_WINDOWS_KEY, {"main": window})
    return apply_context_role_window(evidence, route, {"OUROBOROS_MODEL": route["model"], MODEL_CONTEXT_WINDOWS_KEY: settings})


def _files(root):
    return sorted((str(path.relative_to(root)), path.stat().st_size, path.stat().st_mtime_ns)
                  for path in root.rglob("*") if path.is_file())


def _watched(monkeypatch, root, counted=()):
    """Each advice's (before, after): the server counts asked and every file under ``root``. A trial asks nothing and
    writes nothing, so the two are equal."""
    from ouroboros import context_start_advice

    effects, advise = [], context_start_advice.advise

    def watched(*args, **kwargs):
        before = len(counted), _files(root)
        advise(*args, **kwargs)
        effects.append((before, (len(counted), _files(root))))
    monkeypatch.setattr(context_start_advice, "advise", watched)
    return effects


@pytest.fixture
def issue_row(tmp_path, monkeypatch):
    """``start(window)``: fit the same captured request at ``window``; ``kind``: the limit the route declares;
    ``advised=False``: the fitter names nothing. ``start.store``: the route's evidence file; ``start.effects``: what
    each advice changed (``_watched``)."""
    from ouroboros import context_input_selection, context_start_advice
    from tests import _memory_view_synthetic as syn

    effects = _watched(monkeypatch, tmp_path)
    monkeypatch.setattr(fit, "main_output_reserve_tokens", lambda **_kw: 16_384)
    whole, retained = [], []
    root = tmp_path / "evidence"
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: root)
    path = ce._store_path(root)
    path.parent.mkdir(parents=True)
    target = {"provider": "gemini_live", "base_url": "wss://speech.example.invalid/v1", "resolved_model": "gemini_live"}
    tokenizer = target_scope(target)
    pairs = [_witness(0.8, 40_000, hours=5, fp="gemini_live-route"),
             _witness(0.95, 400_000, hours=1, fp="gemini_live-route")]
    path.write_text(json.dumps({"token_density": {tokenizer: {"pairs": pairs}}}), encoding="utf-8")
    # Pin the captured inputs, not their price: at 0.8 the fixed frame (with either assignment form) fits
    # in 19,956 input tokens; protected owner words put it past that edge. At cold density it exceeds 25,000.
    # The test of a real Main capture below still reads the running checkout's books and catalog.
    env = SimpleNamespace(drive_root=tmp_path)
    task = {"id": "start", "type": "task", "chat_id": 1, "text": "Continue in this room.", "_is_direct_chat": True}
    core = dataclasses.replace(_small_core(owner_chars=4_800, fixed=syn.prose(90_800)),
                               user_content_json=json.dumps(task["text"]))
    schemas = scale.tools()
    route = {"provider": "gemini_live", "model": "gemini_live", "model_role": "main", "_resolved_target": target}
    advise, pointer = context_start_advice.advise, context_input_selection.task_input_pointer

    def save_pointer(*args):
        found = pointer(*args)
        retained.append(found)
        return found

    def advise_full(*args, whole_refusal, **kwargs):
        whole.append(whole_refusal)
        return advise(*args, whole_refusal=whole_refusal, **kwargs)

    monkeypatch.setattr(context_input_selection, "task_input_pointer", save_pointer)

    def start(window, *, advised=True, kind="total", manual=False, catalogue_ceiling=0):
        original = 29_956 if kind == "total" else 19_956
        observed = ce.CapabilityEvidence(original if manual or kind == "input" else window,
            "confirmed", ce.SOURCE_PROVIDER_METADATA, "gemini_live-route", window_kind=kind,
            route_facts={"basis": "provider", "working_reserve_tokens": 10_000})
        if catalogue_ceiling:
            observed.server_window = {"tokens": catalogue_ceiling, "source": ce.SOURCE_PROVIDER_METADATA, "kind": "total"}

        with monkeypatch.context() as patch:
            patch.setattr(context_start_advice, "advise", advise_full if advised else lambda *_a, **_kw: None)
            return fit.build_context_fit_plan(env, core, task, preferred_mode="nano", tool_schemas=schemas,
                route_resolver=lambda *_a, **_kw: (route, _main_window(route, observed, window) if manual else observed))
    start.store, start.effects, start.whole, start.retained = path, effects, whole, retained
    return start


def _refused(start, window, **options):
    with pytest.raises(fit.MinimumViewUnfit) as raised:
        start(window, **options)
    return raised.value


def _named(unfit):
    text, usage, _ = _context_capacity_terminal(unfit)
    row = usage["host_notice_row"]
    displayed = row["notice"]["values"]["need"]
    assert displayed in row["text"] and displayed in text
    return int(displayed.replace(",", ""))


@pytest.mark.parametrize(("manual", "catalogue_ceiling"), [(False, 0), (True, 80_000), (True, 30_000)],
                         ids=["provider-catalogue", "main-setting", "main-below-provider-cap"])
def test_the_issue_rows_refusal_names_a_window_its_own_start_holds_at(issue_row, manual, catalogue_ceiling):
    """At 29,956 the start is refused with its memory measured at the witness's 0.8. The refusal's measure rounded up
    (what the notice named before) is refused again: past the witness's band the core is priced at another density
    and then needs its work room too. The notice names the size the start was walked at; the limit changed once to
    it, on the same inputs, the start holds. One limit binds, so no second figure is printed."""
    from ouroboros.host_notice import notice_line

    unfit = _refused(issue_row, 29_956, manual=manual, catalogue_ceiling=catalogue_ceiling)
    [whole], [pointer] = issue_row.whole, issue_row.retained
    assert pointer and "[Exact task input source]" in pointer and unfit.alternate_start_input
    for refusal in (whole, unfit):
        assert refusal.memory_measured and refusal.measurement_density == pytest.approx(0.8)
        assert refusal.fixed_input_tokens <= 19_956 < refusal.estimated_input_tokens
    base = _rounded(whole.estimated_input_tokens + whole.response_reserve_tokens)
    again = _refused(issue_row, base, advised=False)  # the regression: the number named before is refused
    assert again.measurement_density > unfit.measurement_density
    named = _named(unfit)
    assert named and named > base and named % 1000 == 0
    can_edit = manual and named <= catalogue_ceiling
    if manual and not can_edit:
        assert unfit.other_limit.tokens == catalogue_ceiling
    else:
        assert unfit.other_limit is None
    # Give the repriced core its wanted room and budget one ordinary increase, not the whole captured view.
    assert named <= _rounded(base + again.work_room_deficit_tokens + fit.reclaim_low_water_margin(None, base))
    assert [before == after for before, after in issue_row.effects] == [True]  # its trials wrote nothing
    assert issue_row(named, advised=False, manual=can_edit, catalogue_ceiling=catalogue_ceiling if can_edit else 0).initial_mode == "nano"
    text, usage, _ = _context_capacity_terminal(unfit)
    row = usage["host_notice_row"]
    visible = notice_line(row, "en")
    expected_step = "retry_main_window" if can_edit else "larger_window"
    assert row["notice"]["step"] == expected_step
    assert f"total window of about {named:,} tokens" in visible and "29,956-token context window" in visible
    assert "original input" in visible and "On the same route" in visible and "The server can count" in text
    assert ("set Context window" in visible) is can_edit
    assert ("Main's setting does not enlarge the provider's window" in visible) is not manual
    assert ("A different model may need a different size" in visible) is not can_edit
    assert "when started with a reference to the original input" in visible
    assert ("still leaves" in text) is (manual and not can_edit)
    assert "input limit" not in text
    print(f"#5226 row: refused at 29,956 (input {unfit.estimated_input_tokens:,} at density 0.8, reserve "
          f"{unfit.response_reserve_tokens:,}); its measure rounded up, {base:,}, is refused again (density "
          f"{again.measurement_density}, short {again.deficit_tokens:,}, with work room "
          f"{again.work_room_deficit_tokens:,}); named {named:,}, where the start holds")


def test_an_input_limit_is_diagnosis_not_a_number_for_the_window_setting(issue_row):
    """This route limits input; increasing the Main role's total Window does not establish a higher input limit."""
    window = 19_956  # the same input room as the context window 29,956 less its reserve
    unfit = _refused(issue_row, window, kind="input")
    assert unfit.memory_measured and unfit.window["kind"] == "input"
    assert unfit.retry_limit_tokens is None and unfit.other_limit is None
    from ouroboros.host_notice import notice_line
    row = _context_capacity_terminal(unfit)[1]["host_notice_row"]
    assert row["notice"]["values"] == {"estimate": f"{unfit.estimated_input_tokens:,}", "limit": f"{window:,}"}
    assert f"{window:,}-token input limit" in notice_line(row, "en")
    assert "Choose a model" in notice_line(row, "en") and row["notice"]["step"] == "larger_window"


def _store_refusal(issue_row, kind, limit):
    data = json.loads(issue_row.store.read_text(encoding="utf-8"))
    data["main_windows"] = {"gemini_live-route": {"sequence": 1, "observations": [
        {"refused": limit, "kind": kind, "ts": ce.utc_now_iso(), "sequence": 1, "basis": "provider_stated"}]}}
    issue_row.store.write_text(json.dumps(data), encoding="utf-8")


def test_a_recorded_total_refusal_is_not_named_again_as_a_second_limit(issue_row):
    _store_refusal(issue_row, "total", 29_956)
    unfit = _refused(issue_row, 50_000, manual=True)
    row = _context_capacity_terminal(unfit)[1]["host_notice_row"]
    assert unfit.memory_measured and unfit.window["source"] == "refusal"
    assert unfit.retry_limit_tokens is None and unfit.other_limit is None
    assert row["notice"]["step"] == "larger_window" and "29,956-token context window" in row["text"]
    assert "Main's setting does not enlarge the provider's window." in row["text"]
    assert "still leaves" not in row["text"] and "other" not in row["notice"]["values"]


def test_a_malformed_density_bucket_leaves_the_start_refusal_intact(issue_row, monkeypatch):
    monkeypatch.setattr(fit, "_route_calibration_ratio", lambda *_a, **_kw: 0.8)
    data = json.loads(issue_row.store.read_text(encoding="utf-8"))
    data["token_density"]["malformed"] = {"pairs": 1}
    issue_row.store.write_text(json.dumps(data), encoding="utf-8")
    refused = _refused(issue_row, 29_956)
    assert refused.physical and refused.memory_measured and refused.retry_limit_tokens is None
    assert len(issue_row.effects) == 1
    assert _context_capacity_terminal(refused)[1]["host_notice_row"]["notice"]["step"] == "larger_window"


def test_a_second_limit_that_binds_first_is_named_and_no_size_is_promised(issue_row):
    """Increasing a total can expose an independent input cap the Settings proposal cannot move."""
    initial, fixed_kind, fixed_limit = 29_956, "input", 25_000
    _store_refusal(issue_row, fixed_kind, fixed_limit)
    unfit = _refused(issue_row, initial)
    assert unfit.memory_measured and unfit.window["kind"] == "total" and unfit.retry_limit_tokens is None
    other = unfit.other_limit
    assert other is not None and (other.kind, other.tokens) == (fixed_kind, fixed_limit)
    text, usage, _ = _context_capacity_terminal(unfit)
    row = usage["host_notice_row"]
    notice = row["notice"]
    need = unfit.estimated_input_tokens + unfit.response_reserve_tokens
    assert notice["values"] == {"limit": f"{initial:,}", "estimate": f"{need:,}", "other": f"{fixed_limit:,}"}
    assert f"{initial:,}-token context window" in row["text"]
    remaining = f"A larger setting alone still leaves a {fixed_limit:,}-token input limit"
    assert remaining in text and remaining in row["text"]
    measured = f"Measured, in tokens: input {unfit.estimated_input_tokens:,}"
    assert measured in notice["details"] and measured in text
    assert f"reserve for the reply and the work {unfit.response_reserve_tokens:,}" in notice["details"]
    assert "needs about" not in row["text"] + text and "Estimated retry size" not in notice["details"]
    assert all(before == after for before, after in issue_row.effects)  # the refusal on record is read, not written


def _owner_words(core, chars):
    """``core`` whose memory is one room holding protected owner words of ``chars`` characters, in the real start's
    own work room."""
    from ouroboros.memory_view_job import canonical_view
    from tests import _memory_view_synthetic as syn

    levels = core.memory_view.spec.work_room_levels
    words = {**syn.spoken(1, "human", chars), "owner_side": True, "immune": True}
    snap = syn.snapshot(role="integrator", room_facts=syn.room("1", lane1=[words]))
    snap = dataclasses.replace(snap, spec=dataclasses.replace(snap.spec, work_room_levels=levels))
    return dataclasses.replace(core, memory_view=canonical_view(snap))


def _first_admissions(f, plan, *, requests=None):
    """The Main loop run on ``plan`` to its first send; each send's request as a client prepares it
    (``llm_attempt.bound_reply_allowance`` over the stamped candidate), asked of the loop's own admission as a ledger
    asks before the bytes: verdict, refusal, capacity, clock, density, reply allowance, mode, reserve and stated total. A request
    refused before the transport leaves no verdict. ``requests`` can retain the priced candidate for a comparison
    at another window without running the loop again."""
    from ouroboros.llm_attempt import _attempt_request, _physical_candidate, bound_reply_allowance, main_context_fit_refusal
    from ouroboros.send_clock import stamp_clock_note

    seen = []

    def answer(kwargs):
        target = {"provider": plan.provider, "usage_model": kwargs["model"]}
        payload = {key: kwargs[key] for key in ("messages", "tools", "model", "max_tokens")}
        stamped = stamp_clock_note(payload)
        request = _attempt_request(target, bound_reply_allowance(target, _physical_candidate(stamped)))
        admit = ua.current_physical_attempt_predicate()
        assert admit is not None, "the first send carries the loop's admission"
        physical = request.physical_context
        seen.append((admit(request) is not False, main_context_fit_refusal(request),
                     physical.capacity_total_tokens, stamped is not payload,
                     physical.measurement_density, request.max_completion_tokens, physical.rendered_mode,
                     physical.response_reserve_tokens, physical.window_record.total))
        if requests is not None:
            requests.append(request)
        return {"role": "assistant", "content": "done"}

    f.ctx.context_fit_plan, f.messages = plan, plan.messages_for(plan.initial_mode)
    f.ctx.task_model_override, f.ctx.task_use_local_override = plan.model, plan.provider == "local"
    ua.adopt_physical_attempt_capture(None)  # a fresh task: the fixture's attempt ids repeat
    f.run([answer], initial_effort=plan.start_reasoning_effort)
    return seen


def test_at_the_named_window_the_main_loops_own_first_request_is_admitted(main_loop, tmp_path, monkeypatch):
    """The ordinary text path: a start refused with its memory measured names a size; at that size the start holds and
    the loop's own first request (its live facts row and clock line beside the plan's rows, the real tool catalog)
    passes the loop's own admission against that very window. The owner words are sized so the measure rounded up
    leaves at most 40 tokens, the tightest rounding. The speculative fit may use an addressable section without
    writing it; the actual retry retains the exact source."""
    from ouroboros import config, section_floor
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context import _capture_context_core
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
    from ouroboros.section_floor import HostSection
    from tests._live_world import _own_installation

    f = main_loop
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    env, memory, _ = _own_installation(tmp_path / "world", books=True)
    monkeypatch.setattr(config, "DATA_DIR", env.drive_root)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(env.drive_root))
    task = {"id": "authored-main", "type": "task", "text": "Assignment"}
    real, schemas = _capture_context_core(env, memory, dict(task), None, None), f.registry.schemas()
    assert schemas and real.section_root and real.section_task_id == task["id"]
    # A genuine addressable section yields during the counterfactual walk. Dropping the task id would make the
    # file comparison vacuous: the live fitter would then have no place to retain anything.
    design = HostSection("design_bible", "## Design fixture\n" + "Examples. " * 50_000, "## Design fixture\nOutline.")
    real = dataclasses.replace(real, dynamic_sections=tuple(
        part for part in real.dynamic_sections if part.section_id != design.section_id) + (design,))
    addressed, predict = [], section_floor.predicted_section

    def predicted(part, **kwargs):
        if part.section_id == design.section_id:
            addressed.append((kwargs["root"], kwargs["task_id"]))
        return predict(part, **kwargs)

    monkeypatch.setattr(section_floor, "predicted_section", predicted)
    effects = _watched(monkeypatch, tmp_path)

    def start(core, window):  # an OpenAI route at the loop's own effort: the loop keeps this plan, never rebinds it
        route = {"provider": "openai", "model": "openai::test-model", "model_role": "main"}
        return fit.build_context_fit_plan(env, core, dict(task), preferred_mode="max", tool_schemas=schemas, tool_registry=f.registry,
            reasoning_effort="medium", route_resolver=lambda *_a, **_kw: (route, _main_window(
                route, ce.CapabilityEvidence(300_000, "confirmed", "metadata", "start-hosts"), window)))

    chars, window = 120_000, 20_000
    core = _owner_words(real, chars)
    for _ in range(4):  # from the core alone with its work room to the first window where memory is measured
        unfit = _refused(lambda size: start(core, size), window)
        if unfit.memory_measured:
            break
        window += max(unfit.deficit_tokens, unfit.work_room_deficit_tokens) + 1
    for _ in range(4):  # owner words whose measure ends just under a thousand
        slack = -(unfit.estimated_input_tokens + unfit.response_reserve_tokens) % 1000
        if 0 < slack <= 40:
            break
        chars += 4 * ((slack - 20) % 1000)
        core = _owner_words(real, chars)
        unfit = _refused(lambda size: start(core, size), window)
    assert unfit.memory_measured and 0 < slack <= 40, (window, chars, slack, unfit)
    named, base = _named(unfit), _rounded(unfit.estimated_input_tokens + unfit.response_reserve_tokens)
    assert named and named >= base, (named, base)
    assert set(addressed) == {(real.section_root, task["id"])}
    assert effects and all(before == after for before, after in effects)
    plan = start(core, named)
    [retained] = [row for row in plan.projection(plan.initial_mode).memory_facts["host_sections_addressed"]
                  if row["section_id"] == design.section_id]
    assert not retained.get("predicted")
    assert read_actor_source_bytes(real.section_root, task["id"], retained["source_ref"]) == design.full_text.encode("utf-8")
    sent = _first_admissions(f, plan)
    assert sent and sent[0][:4] == (True, None, named, True), (named, base, sent)
    rows = {row.get("_host_context_kind") for row in f.inputs[0]["messages"]} - {None}
    assert CONTEXT_FACTS_NAME in rows and f.inputs[0]["tools"], rows
    print(f"#5226 ordinary path: refused at {window:,} (input {unfit.estimated_input_tokens:,}, reserve "
          f"{unfit.response_reserve_tokens:,}, {slack} tokens under the thousand); named {named:,} (its measure "
          f"rounded up {base:,}); there the start is {plan.start} and the loop's first request, host rows "
          f"{sorted(rows)}, clock line {sent[0][3]}, {len(schemas)} tools, is admitted against {sent[0][2]:,}")


@pytest.mark.parametrize("edge", ["rounding", "first-send", "denser-witness"])
def test_a_notice_is_repriced_across_witness_bands(main_loop, tmp_path, monkeypatch, edge):
    """The advertised integer is the next window, not the previous projection's price.

    Candidate away from the issue's exact fixture, with independent checks of the band crossed by rounding,
    the start/first-send difference, and a denser newer witness entering at the larger raw input.
    """
    from ouroboros import context_start_advice
    from ouroboros.context_measurement import estimate_context_prompt_tokens
    from ouroboros.memory_view_job import canonical_view
    from tests import _memory_view_synthetic as syn

    model, fp, reserve = "openai::test-model", "startup-band", 10_000
    target = {"provider": "openai", "base_url": "https://text.example.invalid/v1", "resolved_model": "test-model"}
    tokenizer = target_scope(target)
    wrong = target_scope({**target, "provider": "openai-compatible", "base_url": "http://127.0.0.1:9999/v1"})
    root = tmp_path / "evidence"
    path = ce._store_path(root)
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: root)
    monkeypatch.setattr(fit, "main_output_reserve_tokens", lambda **_kw: 16_384)
    monkeypatch.setattr(main_loop.registry, "schemas", lambda *_a, **_kw: [])
    # The loop follows the chosen mode, not the plan's preference if it disagrees with Settings.
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "nano")
    env = SimpleNamespace(drive_root=tmp_path)
    task = {"id": "bands", "type": "task", "_is_direct_chat": True}
    dense = edge == "denser-witness"
    words = {**syn.spoken(1, "human", 10_000 if dense else 7_000), "owner_side": True, "immune": True}
    core = fit.ContextCore(base_prompt="SYSTEM", bible_md="BIBLE", body_map="# Architecture", development_md="",
        semi_stable_text=syn.prose(98_400 if dense else 90_000), dynamic_text="", user_content_json=json.dumps("Continue."),
        memory_view=canonical_view(syn.snapshot(room_facts=syn.room("1", lane1=[words]))))
    reads = []

    def start(window):
        def route(*_a, **_kw):
            reads.append(window)
            binding = {"model": model, "provider": "openai", "model_role": "main", "_resolved_target": target}
            return binding, _main_window(binding, ce.CapabilityEvidence(100_000, "confirmed", "provider_metadata", fp,
                route_facts={"working_reserve_tokens": reserve}), window)
        return fit.build_context_fit_plan(env, core, task, preferred_mode="nano", tool_schemas=[], reasoning_effort="medium",
                                          route_resolver=route)

    def witnesses(edge_input):
        pairs = [_witness(0.8, edge_input * 2, hours=5, fp=fp)]
        if dense:
            pairs.append(_witness(1.3, 208_000, hours=1, fp=fp))
        # Even an equal route hash and newer observation cannot lend a different tokenizer or a legacy row.
        foreign = [_witness(2.4, 120_000, hours=0, fp=fp)]
        path.write_text(json.dumps({"token_density": {
            tokenizer: {"pairs": pairs}, wrong: {"pairs": foreign}, model: {"pairs": foreign},
        }}), encoding="utf-8")

    initial = 29_956 if dense else 29_100
    witnesses(20_000)
    if not dense:
        # Pick the edge relative to the fixture's measured size (governance and notice overhead can move).
        with monkeypatch.context() as m:
            m.setattr(context_start_advice, "advise", lambda *_a, **_kw: None)
            old_measure = _refused(start, initial)
        need = old_measure.estimated_input_tokens + reserve
        rounded = _rounded(need)
        assert old_measure.memory_measured and initial < need < rounded
        witnesses(rounded - reserve - (edge == "rounding"))
    reads.clear()
    read_store = ce.main_density_witnesses
    with monkeypatch.context() as scoped:
        lookups = []
        advice = context_start_advice.advise

        def watch_advice(*args, **kwargs):
            with scoped.context() as trial:
                def witnesses(*args, **kwargs):
                    lookups.append(kwargs["tokenizer"])
                    return read_store(*args, **kwargs)
                trial.setattr(ce, "main_density_witnesses", witnesses)
                return advice(*args, **kwargs)

        scoped.setattr(context_start_advice, "advise", watch_advice)
        unfit = _refused(start, initial)
    assert lookups == [tokenizer]  # fitting all candidate bands never reopens the evidence store
    assert unfit.memory_measured and unfit.measurement_density == pytest.approx(0.8, abs=0.001)
    old = _rounded(unfit.estimated_input_tokens + reserve)
    named = _named(unfit)
    assert named > old
    with monkeypatch.context() as m:
        m.setattr(context_start_advice, "advise", lambda *_a, **_kw: None)
        if edge == "first-send":
            prior = start(old)
            assert prior.projection(prior.initial_mode).calibration_ratio == pytest.approx(0.8, abs=0.001)
            raw = estimate_context_prompt_tokens(prior.messages_for(prior.initial_mode), [], provider="openai",
                                                 reasoning_effort="medium")
            assert ce.resolve_main_token_density(root, fp, model, estimate_tokens=raw, view_kind="owner_turn",
                                                 tokenizer=tokenizer)[0] == 1.0
            assert raw > old - reserve
        else:
            again = _refused(start, old)
            assert again.measurement_density > unfit.measurement_density
    plan = start(named)
    assert reads == [initial, old, named]  # advice never calls the resolver again
    assert plan.initial_mode == "nano" and plan.window_record.total.tokens == named
    sent = _first_admissions(main_loop, plan)
    assert sent and sent[0][:4] == (True, None, named, True), sent
    assert sent[0][4] == pytest.approx(1.3 if dense else 1.0)
    assert 0 < sent[0][5] <= plan.output_reserve_tokens
    assert sent[0][6:8] == ("nano", reserve)
    assert (sent[0][8].kind, sent[0][8].tokens) == ("total", named)


def test_the_clock_cost_uses_the_density_of_the_unstamped_envelope():
    """At density 1.5 the unstamped request fits exactly; the clock crosses the band, not the density of this send."""
    from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS
    from ouroboros.context_measurement import _request_rows, estimate_context_prompt_tokens
    from ouroboros.context_start_advice import _first_request
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.llm_attempt import main_context_fit_refusal
    from ouroboros.send_clock import SendClockPolicy, main_send_scope, pending_clock_row_tokens, stamp_clock_note

    edge, total, reserve = 37_872, 65_000, NANO_MIN_HEADROOM_TOKENS
    record = WindowRecord("clock-edge", total=WindowLimit(total, "total", ce.SOURCE_PROVIDER_METADATA), reserve=reserve)
    trial = SimpleNamespace(route={"model": "fixture", "provider": "openai"}, window_record=record,
                            working_reserve=0, output_reserve=reserve, preferred_mode="nano")
    forms = SimpleNamespace(core=_small_core(), preferred="nano")
    fixed = [{"role": "user", "content": "A known host notice."}]
    system = [{"type": "text", "text": "x"}]

    def rows():
        return _request_rows(system, forms.core.user_content_json, forms.core.supplementary_messages_json) + fixed

    system[0]["text"] *= edge * 4 - estimate_context_prompt_tokens(rows(), chars=True) + 1
    assert estimate_context_prompt_tokens(rows()) == edge

    def density(size):
        return (1.5, "fresh_route_usage") if size <= edge else (1.0, "cold_estimate")

    def forecast(clock):
        return _first_request(trial, forms, ({"nano": (system, None, "")}, "nano"), lambda _: ([], []), {},
                              (0, 0), density, {edge, edge + 1}, (fixed, [], clock), None, 0)[0]

    with main_send_scope(SendClockPolicy()):
        stamped = stamp_clock_note({"messages": rows()})["messages"]
    wire_raw = estimate_context_prompt_tokens(stamped)
    assert wire_raw > edge
    physical = ua.PhysicalAttemptContext("owner_nano", "nano", density(edge)[1], record.route_fp, "1", None,
        total, False, False, response_reserve_tokens=reserve, window_record=record, measurement_density=density(edge)[0])
    request = ua.AttemptRequest("fixture", "openai", physical_context=physical, max_completion_tokens=reserve,
                                candidate_measurement_kind="canonical_json_v1", prompt_tokens_bounded_estimate=wire_raw)
    refused = main_context_fit_refusal(request)
    assert refused and forecast(pending_clock_row_tokens({}, task_type="task")) >= -refused["free_tokens"] > 0
    assert forecast(0) == 0


def _small_core(*, owner_chars=70_000, fixed=""):
    from ouroboros.memory_view_job import canonical_view
    from tests import _memory_view_synthetic as syn

    words = {**syn.spoken(1, "human", owner_chars), "owner_side": True, "immune": True}
    return fit.ContextCore(base_prompt="SYSTEM", bible_md="BIBLE", body_map="# Architecture", development_md="",
        semi_stable_text=fixed, dynamic_text="", user_content_json=json.dumps("Continue."),
        memory_view=canonical_view(syn.snapshot(room_facts=syn.room("1", lane1=[words]))))


@pytest.mark.parametrize(("source", "provider", "expected"), [
    (ce.SOURCE_OWNER_ACK, "openai-compatible", 393_216),
    (ce.SOURCE_OWNER_ACK, "local", 131_072),
    (ce.SOURCE_OWNER_ACK, "claudexor", 131_072),
    (ce.SOURCE_PROVIDER_METADATA, "openai-compatible", 131_072),
])
def test_the_start_advice_bounds_the_reply_where_the_send_does(source, provider, expected):
    from ouroboros.context_start_advice import _reply_ceiling
    from ouroboros.context_window import WindowLimit, WindowRecord

    at = ce.utc_now_iso()
    record = WindowRecord("route-a", total=WindowLimit(1_048_576, "total", ce.SOURCE_PROVIDER_METADATA, at),
                          output=WindowLimit(393_216, "output", source, at), reserve=65_536)
    assert _reply_ceiling(65_536, record, 0, provider=provider) == expected


@pytest.mark.parametrize("late_row", ["registry", "manifest", "reply", "recovery"])
def test_the_named_window_pays_for_the_known_first_request_row(main_loop, tmp_path, monkeypatch, late_row):
    """One captured Nano view, with no large optional section that could yield at retry. The advice without the row
    lets that view start but cannot admit the full first request, even with the reply allowance at its floor."""
    from ouroboros import capability_breakage as cb, config, dialogue_store, reply_source
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS, REPLY_CITATION_KIND
    from ouroboros.llm_attempt import main_context_fit_refusal
    from supervisor.message_ingress import _chat_record

    f = main_loop
    drive = f.ctx.drive_root
    monkeypatch.setattr(config, "DATA_DIR", drive)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "nano")
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    monkeypatch.setattr(f.registry, "schemas", lambda *_a, **_kw: [])
    omissions = []
    monkeypatch.setattr(f.registry, "capability_omissions", lambda: omissions)
    broken, reads = {}, []

    def read_facts(*_a, refresh_mcp=True, **_kw):
        reads.append(refresh_mcp)
        return cb.Observed(broken=broken.copy())

    monkeypatch.setattr(cb, "read_facts", read_facts)
    env, task = SimpleNamespace(drive_root=drive), {"id": "authored-main", "type": "task", "_is_direct_chat": True}
    core = _small_core(owner_chars=150_000)
    binding = {"model": "openai::test-model", "provider": "openai", "model_role": "main"}
    ev = ce.CapabilityEvidence(200_000, "confirmed", "provider_metadata", "late-row-route",
                               route_facts={"working_reserve_tokens": 10_000})

    def start(window):
        return fit.build_context_fit_plan(env, core, task, preferred_mode="nano", tool_schemas=[],
            reasoning_effort="medium", tool_registry=f.registry,
            route_resolver=lambda *_a, **_kw: (binding, _main_window(binding, ev, window)))

    initial = 30_000
    without_row = _refused(start, initial)
    underpriced = _named(without_row)
    baseline = start(underpriced)
    assert baseline.initial_mode == "nano"

    if late_row == "registry":
        kind = cb.START_KIND
        marker = ("MCP catalog failure: " + "The tool listing did not finish. " * 1_600).rstrip()
        omissions.append({"surface": "mcp", "reason": "catalog_provenance", "error": marker})
    elif late_row == "manifest":
        kind = cb.START_KIND
        marker = "last recorded failure of synthetic35"
        omissions.append({"surface": "mcp", "reason": "catalog_provenance", "servers": [{"id": "synthetic0"}],
                          "error": "A cached listing."})
        broken.update({f"mcp:synthetic{i}": f"last recorded failure of synthetic{i}: " + "Example. " * 23
                       for i in range(36)})
    elif late_row == "recovery":
        kind, marker = cb.CHANGE_KIND, "no longer reported broken"
        f.ctx.is_direct_chat, f.ctx.current_chat_id = True, 1
        told = drive / "state" / cb.MAIN_TOLD
        told.parent.mkdir(parents=True, exist_ok=True)
        told.write_text(json.dumps({"_schema_version": 1, "facts": {
            f"mcp:synthetic-{i:02d}-{'long-named-mcp-registration-' * 4}": "failed to list" for i in range(48)
        }}), encoding="utf-8")
        before = told.read_bytes()
    else:
        kind = REPLY_CITATION_KIND
        marker = ("The replied row's exact words. " * 1_600).rstrip()
        _, original = _chat_record("out", 1, 0, marker, drive_root=drive)
        dialogue_store.append(drive, "chat", original)
        f.ctx.task_metadata = {"origin_suppressed": True, "reply_reference": {"address": format_address(row_address(original))}}
        f.ctx.budget_drive_root, f.ctx.current_chat_id = drive, 1
        # The long source stays whole when there is no exact reader for its middle.
        monkeypatch.setattr(reply_source, "source_reader", lambda *_args: None)

    reads.clear()
    with_row = _refused(start, initial)
    assert with_row.memory_measured and without_row.memory_measured
    assert not hasattr(f.registry._ctx, cb._TOLD), "estimating a notice must not say it was sent"
    assert reads == [False]  # one adopted observation for both the start notice and the change row
    if late_row == "recovery":
        assert told.read_bytes() == before
    named = _named(with_row)
    assert named > underpriced
    plan = start(named)
    assert plan.initial_mode == "nano"
    assert all(marker not in fit.extract_plain_text_from_content(row["content"]) for row in plan.messages_for("nano"))
    requests = []
    sent = _first_admissions(f, plan, requests=requests)
    assert sent and sent[0][:4] == (True, None, named, True) and sent[0][6] == "nano", sent
    assert (sent[0][8].kind, sent[0][8].tokens) == ("total", named)
    [sent_row] = [row for row in f.inputs[0]["messages"] if row.get("_host_context_kind") == kind and marker in row["content"]]
    if late_row == "manifest":
        [merged] = [line for line in sent_row["content"].splitlines() if "last recorded failure of synthetic0" in line]
        assert "A cached listing.; broken: " in merged
        assert sum(row.get("_host_context_kind") == kind for row in f.inputs[0]["messages"]) == 1
    if late_row == "recovery":
        assert sent_row["content"].count(marker) == 48

    # Keep the clock-stamped candidate's estimated input. Change only the window and grant the most favourable
    # reply allowance permitted by this mode. No second mock send or estimate based on the length of the marker.
    observed = requests[0]
    physical = observed.physical_context
    record = baseline.window_record
    assert record.total.tokens == underpriced and record.reserve == physical.response_reserve_tokens
    smaller = dataclasses.replace(physical, window_record=record, capacity_total_tokens=record.admitted_equivalent)
    unfit = main_context_fit_refusal(dataclasses.replace(observed, physical_context=smaller,
        max_completion_tokens=min(observed.max_completion_tokens, NANO_MIN_HEADROOM_TOKENS)))
    assert unfit and unfit["free_tokens"] < 0, (underpriced, named, observed.prompt_tokens_bounded_estimate)


@pytest.mark.parametrize(("assignment", "can_retain"), [("Continue.", True), ("Continue with the original words. " * 400, True),
                                                       ("Continue.", False)], ids=["short", "long", "no_source"])
def test_retry_uses_whole_input_after_the_pointer_refusal(main_loop, tmp_path, monkeypatch, assignment, can_retain):
    """Actual owner-Nano retention succeeds and its smaller or larger pointer still does not fit. A fresh retry chooses
    its whole input, so the advice must price that input, and no forecast may create another pointer."""
    from ouroboros import context_input_selection

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "nano")
    monkeypatch.setattr(main_loop.registry, "schemas", lambda *_a, **_kw: [])
    seen, pointer = [], context_input_selection.task_input_pointer

    def retain(*args):
        saved = pointer(*args) if can_retain else None
        seen.append(saved)
        return saved

    monkeypatch.setattr(context_input_selection, "task_input_pointer", retain)
    env, core = SimpleNamespace(drive_root=tmp_path), dataclasses.replace(_small_core(owner_chars=150_000),
        user_content_json=json.dumps(assignment))
    binding = {"model": "openai::test-model", "provider": "openai", "model_role": "main"}
    ev = ce.CapabilityEvidence(30_000, "confirmed", "provider_metadata", "pointer-route")

    def start(window):
        return fit.build_context_fit_plan(env, core, {"id": "pointer", "_is_direct_chat": True}, preferred_mode="nano",
            tool_schemas=[], reasoning_effort="medium", route_resolver=lambda *_a, **_kw: (binding, _main_window(binding, ev, window)))

    unfit = _refused(start, 30_000)
    assert len(seen) == 1 and bool(seen[0]) == unfit.alternate_start_input == can_retain
    if can_retain:
        assert "[Exact task input source]" in seen[0]
    window = _named(unfit)
    plan = start(window)
    assert len(seen) == 1  # neither estimating nor applying the number needed a new source address
    assert plan.projection(plan.initial_mode).user_content_json is None
    admitted = _first_admissions(main_loop, plan)
    assert admitted and admitted[0][:3] == (True, None, window)
    assert any(row.get("content") == assignment for row in main_loop.inputs[0]["messages"])


def test_the_retry_reprices_the_restored_knowledge_index_at_the_same_density(main_loop, tmp_path, monkeypatch):
    """A first request misses with the outline, then again with the whole index restored at the larger window.

    Both are Nano with the same density. The next correction still gets an in-memory fit and the named window
    admits the loop's own first request with the whole index, instead of stopping on a supposedly repeated cause.
    """
    from ouroboros import context_start_advice
    from ouroboros.section_floor import HostSection

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "nano")
    monkeypatch.setattr(main_loop.registry, "capability_omissions", lambda: [
        {"surface": "mcp", "reason": "catalog_provenance", "error": "A long listing failure. " * 2_000}])
    monkeypatch.setattr(main_loop.registry, "schemas", lambda *_a, **_kw: [])
    env, task = SimpleNamespace(drive_root=tmp_path), {"id": "index-restored", "_is_direct_chat": True}
    core = _small_core(owner_chars=256_000, fixed="policy " * 5_800)
    whole = "Full knowledge (with every description). " * 600
    core = dataclasses.replace(core, dynamic_head_sections=(HostSection("knowledge_index", whole, "Knowledge outline."),),
                               section_root=str(tmp_path), section_task_id=task["id"])
    binding = {"model": "openai::test-model", "provider": "openai", "model_role": "main"}
    ev = ce.CapabilityEvidence(200_000, "confirmed", "provider_metadata", "index-route",
                               route_facts={"working_reserve_tokens": 10_000})
    found, price = [], context_start_advice._first_request

    def first_request(trial, forms, view, *args):
        contents, mode = view
        short, limiting = price(trial, forms, view, *args)
        found.append((mode, trial.ratio, whole in str(contents[mode][0]), short > 0))
        return short, limiting

    monkeypatch.setattr(context_start_advice, "_first_request", first_request)

    def start(window):
        return fit.build_context_fit_plan(env, core, task, preferred_mode="nano", tool_schemas=[],
            reasoning_effort="medium", tool_registry=main_loop.registry,
            route_resolver=lambda *_a, **_kw: (binding, _main_window(binding, ev, window)))

    unfit = _refused(start, 80_000)
    assert unfit.memory_measured
    named = _named(unfit)
    changed = [(mode, ratio) for mode, ratio, full, failed in found if full and failed]
    assert any(failed and not full and (mode, ratio) in changed for mode, ratio, full, failed in found), found
    plan = start(named)
    assert whole in str(plan.messages_for(plan.initial_mode))
    admitted = _first_admissions(main_loop, plan)
    assert admitted and admitted[0][:3] == (True, None, named)


@pytest.mark.parametrize(("role", "light", "maximum", "outcome"), [
    (16_000, 24_000, 65_536, "fits"), (24_000, 24_000, 131_072, "tool_band"),
    (0, 0, 65_536, "auto"), (0, 24_000, 65_536, "auto_with_shared_load"),
    (16_000, 0, 65_536, "past_refused_load"),
    (0, 0, 65_536, "changed_digest"), (0, 0, 65_536, "expired_show"),
    (16_000, 90_000, 65_536, "shared_load_clipped"),
    (0, 0, 24_000, "at_model_maximum"), (32_000, 0, 24_000, "manual_at_model_maximum"),
    (0, 0, 16_000, "below_load"), (0, 0, 0, "unknown"),
])
def test_native_ollama_window_retry_uses_model_maximum_and_the_other_roles(
        tmp_path, monkeypatch, install_http, role, light, maximum, outcome):
    """Settings changes only Main. The real native send shares one loaded buffer with Light and clamps to /show.

    MockTransport intercepts every request, including discovery and final admission. The last route takes no tools,
    so the first native packet has none although the start had a priced catalogue.
    """
    import httpx
    from ouroboros import config, context_start_advice
    from ouroboros.context_measurement import estimate_context_prompt_tokens
    from ouroboros.context_window import record_observation
    from ouroboros.host_notice import notice_line
    from ouroboros.llm_ollama_policy import native_target_key, record_window
    from ouroboros.tools.registry import ToolRegistry
    from tests._first_contact import _run
    from tests._ollama import OllamaHTTP, TARGET, completed, overflow_reply
    from tests._shared import saved_settings
    from tests.system_e2e.harness import keyless_settings

    model = TARGET["requested_model"]
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "nano")
    monkeypatch.setenv("MCP_ENABLED", "false")
    drive, task = tmp_path, {"id": "advised-native", "type": "task", "_is_direct_chat": True}
    dense = outcome == "tool_band"
    env, core = SimpleNamespace(drive_root=drive), _small_core(owner_chars=346_000 if dense else 85_000)
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=drive)
    registry._ctx.task_id, registry._ctx.task_metadata = task["id"], task
    schemas = [{"type": "function", "function": {"name": "read_file", "description": "One resident fixture tool"
        + (". " + "Grammar line. " * 1_600 if dense else ""),
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    monkeypatch.setattr(registry, "schemas", lambda *_a, **_kw: schemas)

    def answer(body):
        size = estimate_context_prompt_tokens(body["messages"], body.get("tools"))
        charged = -(-13 * size // 10) if dense and not body.get("tools") and 22_500 <= size <= 90_000 else size
        if charged + body.get("options", {}).get("num_predict", 0) > server.window:
            return overflow_reply(body, charged, server.window)
        return completed(prompt_eval_count=charged, message={"role": "assistant", "content": "Accepted the retry."})

    server = OllamaHTTP(answer, window=24_000)
    requests = []
    effects = _watched(monkeypatch, drive, requests)
    digest = "sha256:test-model"

    def transport(request):
        requests.append(request.url.path)
        if request.url.path == "/api/show":
            server.shows.append(json.loads(request.content))
            info = {"general.architecture": "qwen35", **({"qwen35.context_length": maximum} if maximum else {})}
            return httpx.Response(200, json={"model_info": info, "capabilities": ["completion"],
                                             "manifests": [{"digest": "sha256:selected", "selected": True}]})
        if request.url.path == "/api/ps" and digest != "sha256:test-model":
            return httpx.Response(200, json={"models": [{"name": "mock-model:latest", "digest": digest,
                                                         "context_length": server.window}]})
        return server(request)

    install_http(transport)
    settings = keyless_settings(SimpleNamespace(base_url=TARGET["base_url"]), OUROBOROS_CONTEXT_MODE="nano")
    settings.update(OUROBOROS_MODEL=model, OUROBOROS_MODEL_LIGHT=model,
                    OUROBOROS_MODEL_CONTEXT_WINDOWS={"main": role, "light": light})
    saved_settings(monkeypatch, drive, **settings)
    if dense:
        route, evidence = fit.resolve_context_fit_route(task, allow_fetch=True)
        tokenizer = route_scope(route, evidence)
        assert tokenizer.startswith("tokenizer-v1:ollama:")
        ce.record_token_density(drive, model, prompt_chars=45_000 * 4, prompt_tokens=58_500, route_fp=evidence.route_fp,
                                basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn", tokenizer=tokenizer)

    def start():
        return fit.build_context_fit_plan(env, core, task, preferred_mode="nano", reasoning_effort="medium",
            tool_schemas=schemas, tool_registry=registry, route_resolver=fit.resolve_context_fit_route)

    if outcome == "past_refused_load":
        # Pin the witnessed intent to precisely the first trial this fixture derives, rather than a magic size.
        with monkeypatch.context() as patch:
            patch.setattr(context_start_advice, "advise", lambda *_a, **_kw: None)
            declined = _refused(lambda _unused: start(), role)
        earlier_intent = _rounded(declined.estimated_input_tokens + declined.response_reserve_tokens)
        route, _ = fit.resolve_context_fit_route(task, allow_fetch=True)
        order = record_window(route["_resolved_target"], earlier_intent, requested=earlier_intent, root=drive)
        assert order is not None and earlier_intent < maximum
        record_observation(drive, route["window_observation_fp"], refused=earlier_intent - 2_000,
                           basis="provider_stated", read_sequence=order)
    if outcome in {"changed_digest", "expired_show"}:
        route, _ = fit.resolve_context_fit_route(task, allow_fetch=True)
        key = native_target_key(route["_resolved_target"])
        if outcome == "changed_digest":
            digest = "sha256:replacement"
        else:
            held = ce._read(drive)["native_protocols"][key]
            assert ce._store_evidence(drive, "native_protocols", key, {**held, "shown_at": "2000-01-01T00:00:00Z"})
        shows_before = len(server.shows)

    with pytest.raises(fit.MinimumViewUnfit) as raised:
        start()
    unfit = raised.value
    assert unfit.memory_measured and not server.posts
    assert effects and all(before == after for before, after in effects)
    if role or light:
        assert unfit.ollama_load == max(role, light)
        assert (unfit.window["source"], unfit.window["tokens"]) == ("user_setting", min(role or light, maximum))
    row = _context_capacity_terminal(unfit)[1]["host_notice_row"]
    visible = notice_line(row, "en")
    assert "reload the model and use more memory" in visible
    if outcome in {"at_model_maximum", "manual_at_model_maximum", "below_load", "unknown", "changed_digest", "expired_show"}:
        assert unfit.retry_limit_tokens is None and row["notice"]["step"] == "larger_window"
        assert ("reported maximum" in row["text"]) is outcome.endswith("at_model_maximum")
        assert "set Context window" not in visible
        if outcome in {"changed_digest", "expired_show"}:
            assert len(server.shows) == shows_before and unfit.ollama_maximum is None
        return

    window = _named(unfit)
    assert max(role, 24_000) < window <= maximum and row["notice"]["step"] == "retry_ollama_window"
    if outcome == "past_refused_load":
        assert window > earlier_intent and unfit.other_limit is None
    assert f"{window:,} tokens" in visible and "Settings › Models › Main" in visible
    if outcome == "auto":
        assert unfit.window["source"] == "server_metadata" and unfit.window["tokens"] == 24_000
    if dense:
        assert window > 113_000  # the tool-less wire reached the dense band; the larger catalogue-bearing view did not
    saved_settings(monkeypatch, None, OUROBOROS_MODEL_CONTEXT_WINDOWS={"main": window, "light": light})
    plan = start()
    registry._ctx.context_fit_plan = plan
    requested = max(window, light)
    record = plan.window_record
    assert plan.requested_load_window == record.load == requested
    assert record.next_load == min(requested, maximum) and record.load_cap.tokens == record.total.tokens == window
    result, _, _ = _run(SimpleNamespace(plan=plan, tools=registry, drive=drive, task=task))
    assert "Accepted the retry." in result and len(server.posts) == 1
    assert server.posts[0]["options"]["num_ctx"] == record.next_load and not server.posts[0].get("tools")


def test_a_shorter_opening_reply_can_cost_more_with_a_separate_serving_buffer(tmp_path, monkeypatch, main_loop):
    """The same built-in model has a small role Window and a larger serving buffer. Without an exact count,
    a source already present in memory (or shown with a reader) can leave more reply room than its full copy.
    The estimated role Window must pass the sender's admission in all three forms, not just the full copy.
    """
    import math

    from ouroboros import chat_references, context_start_advice
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload
    from ouroboros.context_measurement import _request_rows
    from ouroboros.context_window import WindowLimit, resolve_window
    from ouroboros.llm_attempt import main_context_fit_refusal
    from ouroboros.llm_helper_window import window_reply_candidate
    from ouroboros.reply_source import reply_source_text

    fp, model, initial, serving, ceiling, reserve = "split-role", "local-model", 90_000, 262_144, 65_536, 8_192
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    evidence_path = ce._store_path(tmp_path)
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = "tokenizer-v1:owned:split-buffer-fixture"
    evidence_path.write_text(json.dumps({"token_density": {tokenizer: {"pairs": [
        _witness(0.5, 560_000, hours=2, fp=fp), _witness(0.6, 370_000, hours=1, fp=fp),
    ]}}}), encoding="utf-8")
    route = {"model": model, "provider": "local", "use_local": True, "model_role": "main"}
    load = WindowLimit(serving, "total", ce.SOURCE_LOCAL_HEALTH, ce.utc_now_iso(), instance_id="fixture-runner")
    evidence = ce.CapabilityEvidence(serving, "confirmed", ce.SOURCE_LOCAL_HEALTH, fp, model=model, provider="local",
                                    ts=load.observed_at, server_window=dataclasses.asdict(load), density_scope=tokenizer)

    def role_window(tokens):
        return resolve_window(ce.with_role_window(evidence, tokens), reserve, bound=True,
                              observation_fp=fp, publish=False, snapshot={})

    state = SimpleNamespace(evidence=ce.with_role_window(evidence, initial), route=route, window_record=role_window(initial),
                            output_reserve=ceiling, working_reserve=0, bound=True, tool_frames=(), api_surface="chat",
                            window_basis="route", density_scope=tokenizer, cold_sample=None)
    env = SimpleNamespace(drive_root=tmp_path)
    core = _small_core()
    forms = SimpleNamespace(core=core, preferred="nano", effort="medium")
    system = [{"type": "text", "text": "a" * 684_000}]
    view = {"nano": (system, None, "")}, "nano"
    address = "row:1@2026-01-01T00:00:00.000000+00:00#0123456789ab"
    source = {"text": "b" * 200_000, "address": address, "source_available": True}
    monkeypatch.setattr(chat_references, "reply_target", lambda *_a, **_kw: source)
    main_loop.ctx.task_metadata = {"origin_suppressed": True, "reply_reference": {"address": address}}
    rows = _request_rows(system, core.user_content_json, core.supplementary_messages_json)
    opening_forms = [rows, *[[*rows, {"role": "user", "content": reply_source_text(source, reader=reader)}]
                            for reader in (("1", address), None)]]

    def requests(window):
        record = role_window(window)
        for messages in opening_forms:
            payload = {"messages": messages, "max_tokens": ceiling}
            raw = bounded_prompt_tokens_for_payload(payload, 0)
            ratio, basis = ce.resolve_main_token_density(tmp_path, fp, model, estimate_tokens=raw, view_kind="owner_turn",
                                                        tokenizer=tokenizer)
            physical = ua.PhysicalAttemptContext("owner_nano", "nano", basis, fp, "1", None, window, False, False,
                                                response_reserve_tokens=reserve, window_record=record, measurement_density=ratio)
            sized, _, charged, _ = window_reply_candidate(payload, "max_tokens", physical, serving, None, helper=False)
            yield ua.AttemptRequest(model, "local", max_completion_tokens=sized["max_tokens"], physical_context=physical,
                                    candidate_measurement_kind="canonical_json_v1", prompt_tokens_bounded_estimate=raw), charged

    whole = SimpleNamespace(physical=True, memory_measured=True, required_book_tokens=0, response_reserve_tokens=reserve,
                            estimated_input_tokens=math.ceil(bounded_prompt_tokens_for_payload({"messages": rows}, 0) * 0.6),
                            retry_limit_tokens=None, retry_window_setting="", other_limit=None)
    context_start_advice.advise(whole, state, forms, 171_000, "owner_turn", [], SimpleNamespace(references=None),
                               lambda *_a, **_kw: view, whole_refusal=whole, task={}, env=env,
                               registry=main_loop.registry, local_reply=lambda **_kw: ceiling)
    assert whole.retry_window_setting == "main_window" and initial < whole.retry_limit_tokens < serving
    trial = list(requests(whole.retry_limit_tokens))
    assert trial[0][1] < trial[2][1] and trial[0][0].max_completion_tokens > trial[2][0].max_completion_tokens
    assert all(main_context_fit_refusal(request) is None for request, _ in trial)
