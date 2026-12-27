"""Local Main's configured route owns witnesses stored as the wire model local-model."""
from contextlib import nullcontext
from dataclasses import replace
import json
import math
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, config, context, context_fit, context_measurement, loop
from ouroboros.context_budget import REFUSAL_PASSES
from ouroboros.context_fit import build_context_fit_plan
from ouroboros.density_identity import owned_scope, target_scope
from scripts.nano_reference_capacity import abracadabra
from tests._memory_view_context import world
from tests.test_context_comparable_density import _witness

MODEL = "local-fixture"
ASTRA = "claudexor::codex=gpt-6.2-astra"  # an engine model's name a local route carries (Astra r21)
OWNED = {"confirmed": True, "process_id": 7, "port": 1,
         "density_binding": {"host": "127.0.0.1", "pid": 7, "port": 1, "fingerprint": {"start_time": "fixture"}}}
LOCAL_TOKENIZER = owned_scope(OWNED)
REMOTE_TOKENIZER = target_scope({"provider": "openai", "resolved_model": MODEL, "base_url": "https://api.openai.com/v1"})


@pytest.fixture
def routes(monkeypatch, tmp_path):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    local = ce.route_fingerprint(provider="local", base_url="", model=MODEL)
    remote = ce.route_fingerprint(provider="openai", base_url="", model=MODEL)
    foreign = ce.route_fingerprint(provider="local", base_url="", model="different-model")
    return local, remote, foreign


@pytest.mark.parametrize("raw,expected", [(300_000, 1.4), (299_999, 1.0), (1_200_001, 1.0)])
def test_exact_local_route_crosses_storage_keys_but_respects_size(routes, monkeypatch, tmp_path, raw, expected):
    local, remote, foreign = routes
    monkeypatch.setattr(ce, "_read", lambda root: {"token_density": {
        "local-model": {"pairs": [_witness(600_000, 1.4, route=local), _witness(600_000, 2.0, route=foreign)]},
        MODEL: {"pairs": [_witness(600_000, 0.9, route=remote)]},
    }})
    ratio, basis = ce.resolve_main_token_density(tmp_path, local, MODEL, estimate_tokens=raw)
    assert ratio == expected
    assert basis == ("fresh_route_usage" if expected == 1.4 else "cold_estimate")


def test_foreign_local_model_and_stale_or_old_basis_witnesses_cannot_calibrate(routes, monkeypatch, tmp_path):
    local, _remote, foreign = routes
    monkeypatch.setattr(ce, "_read", lambda root: {"token_density": {
        "local-model": {"pairs": [_witness(600_000, 1.4, route=foreign),
                                  _witness(600_000, 1.4, route=local, observed="2000-01-01T00:00:00Z"),
                                  _witness(600_000, 1.4, route=local, basis="raw")]},
    }})
    assert ce.resolve_main_token_density(tmp_path, local, MODEL, estimate_tokens=600_000) == (1.0, "cold_estimate")


@pytest.mark.parametrize("mode", ["max", "low", "nano"])
def test_local_witness_reaches_startup_rebind_and_first_round(routes, monkeypatch, tmp_path, mode):
    local, remote, _foreign = routes
    for model, route, ratio in (("local-model", local, 1.4), (MODEL, remote, 0.9)):
        ce.record_token_density(tmp_path, model, prompt_chars=600_000 * 4,
                                prompt_tokens=int(600_000 * ratio), route_fp=route, basis=ce.MAIN_DENSITY_BASIS,
                                view_kind="owner_turn", tokenizer=LOCAL_TOKENIZER if route == local else REMOTE_TOKENIZER)
    env, memory, _rooms = world(tmp_path / "world")
    task = {"type": "task", "text": "word " * 480_000, "id": "local-density", "chat_id": 1}
    core = context._capture_context_core(env, memory, task, None, None)
    evidence = SimpleNamespace(route_fp=local, status="confirmed", stale=False, window_tokens=2_000_000,
                               source="published_server_arguments", source_id="local", density_scope=LOCAL_TOKENIZER)
    route = lambda *a, **kw: ({"model": MODEL, "provider": "local", "use_local": True}, evidence)
    monkeypatch.setattr(context, "_context_fit_route", route)
    plan = build_context_fit_plan(env, core, task, preferred_mode=mode, route_resolver=route, tool_schemas=[])
    assert plan.model == MODEL and plan.projection(mode).calibration_ratio == 1.4
    messages = plan.messages_for(mode)
    tools = SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, _accumulated_usage={}))
    # Start from a plan whose previous route used another density; rebind must look up local again.
    old = replace(plan, route_fp=remote, provider="openai")
    rebound, effective = loop._rebind_context_fit_plan(
        old, tools, messages, model=MODEL, use_local=True, tool_schemas=[], start_mode=mode)
    assert effective == mode and rebound.projection(mode).calibration_ratio == 1.4
    ctx = SimpleNamespace(context_fit_plan=rebound, active_context_mode=mode, active_model=MODEL,
                          messages=messages, tool_schemas=[], active_effort="", accumulated_usage={},
                          tools=tools, task_id="local-density", round_idx=1)
    measured = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    assert measured.measurement_basis == "fresh_route_usage" and measured.measurement_density == 1.4
    assert measured.anchor_input_tokens is None
    assert measured.estimated_input_tokens == math.ceil(measured.raw_input_tokens * 1.4)


def _instance(monkeypatch, measure, *, window=2_000_000):
    """The owned local server: ``measure(payload)`` is its exact count of a prepared candidate."""
    from ouroboros import local_model

    monkeypatch.setenv("LOCAL_MODEL_PORT", "1")
    evidence = {**OWNED, "context_window": window, "source": "published_server_arguments"}
    monkeypatch.setattr(local_model, "get_manager", lambda **_kw: SimpleNamespace(
        serving_context_evidence=lambda **_kw: evidence, measure_prepared_input=measure))


def _one_notice(monkeypatch):
    """Every copy in the one notice (``local_request_pages``): a test counting each request the instance counts, one
    per route's ask, where a cold estimate would let a paged copy through to its exact count and its one notice be
    counted after it (``test_local_request_pages``)."""
    from ouroboros import local_request_pages

    monkeypatch.setattr(local_request_pages, "pages_allowed", lambda _strict: False)


def _exact(tokens, window=2_000_000):
    from ouroboros.local_model_server import input_fingerprint

    def measure(payload, **_kw):
        return {"supported": True, "input_is_exact": True, "input_tokens": tokens(payload), "context_window": window,
                "process_id": 7, "native_input_sha256": input_fingerprint(payload), "output_limit_enforced": True,
                "reasoning_included_in_limit": True}
    return measure


def _start(env, core, task, route_fp, *, mode="nano", window=80_000, model=MODEL, provider="local", tools=(),
           effort=""):
    evidence = SimpleNamespace(route_fp=route_fp, status="confirmed", stale=False, window_tokens=window,
                               source="published_server_arguments", source_id="local", density_scope=LOCAL_TOKENIZER)

    def route(*_a, **_kw):
        return {"model": model, "provider": provider, "use_local": provider == "local",
                "density_scope": REMOTE_TOKENIZER}, evidence

    return lambda: build_context_fit_plan(env, core, task, preferred_mode=mode, route_resolver=route,
                                          tool_schemas=list(tools), reasoning_effort=effort)


def _cold_plan(tmp_path, route_fp, provider="local", *, metadata=None):
    env, memory, _rooms = world(tmp_path / "world")
    task = {"type": "task", "text": "Привет, мир. " * 2_000, "id": "cold-local", "chat_id": 1}
    if metadata is not None:
        task["metadata"] = metadata
    core = context._capture_context_core(env, memory, task, None, None)
    return _start(env, core, task, route_fp, provider=provider)


def _seeded(tmp_path, *, mark_lines=0, notes=0, work=2_000, shape=None):
    """A captured English start whose memory is mostly an active mark and the room's chronicle notes, gibberish
    that is two-thirds Cyrillic and JSON; the last line of each, whose presence shows the whole text was sent.
    ``shape(env, task)`` makes the task another kind of work before its capture (an own wake: ``_own_wake``)."""
    from ouroboros.chronicle_store import ChronicleStore

    env, memory, _rooms = world(tmp_path / "world")
    task = {"type": "task", "text": "Hello, world. " * work, "id": "cold-local", "chat_id": 1}
    context._capture_context_core(env, memory, task, None, None)  # the first capture activates the chronicle
    store, lines = ChronicleStore(memory.drive_root), []
    author = {"kind": "mind", "task_id": "fixture", "focus": {"role": "root", "task_id": "fixture"}}
    if mark_lines:
        target = store.write_note(room_id="1", task_id="fixture", text="Synthetic mark target.", author=author)
        mark = abracadabra("Nano mark", mark_lines)
        assert store.mark({"node_id": target.record["id"]}, mark, author, room_id="1", scope="global").ok
        lines.append(mark.splitlines()[-1])
    for i in range(notes):
        note = abracadabra(f"Nano chronicle {i:02d}", 30)
        assert store.write_note(room_id="1", task_id="fixture", text=note, author=author).ok
        lines.append(note.splitlines()[-1])
    if shape:
        shape(env, task)
    return env, context._capture_context_core(env, memory, task, None, None), task, lines


def _flat(messages):
    return "".join(row["content"] if isinstance(row["content"], str) else
                   "".join(part.get("text", "") for part in row["content"] if isinstance(part, dict))
                   for row in messages)


def _cyrillic_dense(counted):
    """A tokenizer that spends a token on two Cyrillic letters and on four other characters (chars/4 under-counts)."""
    def tokens(payload):
        counted.append(payload)
        text = _flat(payload["messages"])
        return (len(text) + sum("а" <= ch <= "я" or "А" <= ch <= "Я" or ch in "ёЁ" for ch in text)) // 4
    return tokens


def _uniform(counted, density=1.5):
    """A tokenizer at one density over the fit estimator's own characters."""
    def tokens(payload):
        counted.append(payload)
        chars = context.estimate_context_prompt_tokens(payload["messages"], payload.get("tools") or [],
                                                       provider="local", chars=True)
        return math.ceil(chars / 4 * density)
    return tokens


def _forms(text, *, preferred="nano"):
    """A fresh start's request forms (``context_fit.build_context_fit_plan``) with no memory view."""
    work = "work"

    def rows(_mode, texts):
        return [{"role": "system", "content": text + "".join(texts)}, {"role": "user", "content": work}]

    core = SimpleNamespace(memory_view=None, held_note_resume=None, user_content_json=json.dumps(work))
    return SimpleNamespace(core=core, preferred=preferred, effort="", rows=rows, schemas=lambda _mode: [])


def _start_witnesses(root):
    """Every density row other starts read (a cold count files none: council 04.12, only a send's own count)."""
    return [pair for entry in ce._read(root).get("token_density", {}).values() for pair in entry.get("pairs") or ()]


def test_a_cold_local_start_counts_its_request_once_and_plans_at_that_density(routes, monkeypatch, tmp_path):
    """chars/4 under-counts Cyrillic: the instance's exact count of the uncut request sizes the start, once, as its
    own fact: no row another start reads, the start's first round prices its send at the same density, and a second
    start before any send counts its own request (council 04.12, V1: the cost of a count per cold start)."""
    local, _remote, _foreign = routes
    counted = []

    def tokens(payload):
        counted.append(payload)
        return len("".join(row["content"] for row in payload["messages"])) // 2  # twice the estimator's chars/4

    _instance(monkeypatch, _exact(tokens))
    plan = _cold_plan(tmp_path, local)
    first = plan()
    route_fp, view_kind, _size, density, effort = first.cold_sample
    assert len(counted) == 1 and (route_fp, view_kind, effort) == (local, first.view_kind, first.start_reasoning_effort)
    assert not _start_witnesses(tmp_path)
    assert 1.8 < density < 2.2 and first.projection("nano").calibration_ratio == pytest.approx(density)
    second = plan()  # nothing filed before a send: the next start counts its own request
    assert len(counted) == 2 and second.projection("nano").calibration_ratio == pytest.approx(density)
    assert not _start_witnesses(tmp_path)
    ctx = SimpleNamespace(context_fit_plan=second, active_context_mode="nano", active_model=MODEL,
                          messages=second.messages_for("nano"), tool_schemas=[], active_effort="", accumulated_usage={},
                          tools=SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, _accumulated_usage={})),
                          task_id="cold-local", round_idx=1)
    measured = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    assert measured.measurement_basis == "fresh_route_usage" and measured.measurement_density == pytest.approx(density)


@pytest.mark.parametrize("case", ["matched", "different-artifact", "different-port", "changed-in-slot", "withdrawn", "unruled"])
def test_cold_nano_opening_count_respects_the_ruled_local_lead(routes, monkeypatch, tmp_path, case):
    from ouroboros import local_model, model_concurrency, route_choice, route_rules, routing_policy

    local, _remote, _foreign = routes
    selected = [MODEL, "approved/example", MODEL]
    route = {"model": MODEL, "use_local": True}
    recipient = {"local": routing_policy._sha(selected)}
    metadata = {} if case == "unruled" else {
        route_choice.LEAD_KEY: {"source": route_rules.SOURCE, **route},
        route_rules.APPROVAL_KEY: routing_policy._approval(route, recipient),
    }
    monkeypatch.setattr(routing_policy, "_settings", lambda _: {})
    monkeypatch.setattr(routing_policy, "_lead_grant", lambda *_: None if case == "withdrawn" else recipient)
    monkeypatch.setattr(model_concurrency, "_chosen_cap", lambda: 1)
    counts, slot_events = [], []
    exact = _exact(_uniform(counts))

    def measure(payload, *, expected_port):
        assert expected_port == 1 and slot_events == (["acquired"] if case == "unruled" else ["acquired", "guarded"])
        slot_events.append("counted")
        return exact(payload)

    _instance(monkeypatch, measure)
    manager = local_model.get_manager()
    other = [MODEL, "previous/example", MODEL]  # same display name, different launched artifact
    launch = {"selection": other if case in ("different-artifact", "unruled") else selected,
              "port": 2 if case == "different-port" else 1}

    def serving_artifact(*, for_routing=False):
        # Reply-limit lookup reads the ordinary launch before the routing guard runs.
        artifact = {"model_path": f"/synthetic/{launch['selection'][1]}/fixture.gguf", "port": launch["port"]}
        if for_routing:
            assert slot_events == ["acquired"]
            slot_events.append("guarded")
            artifact["selection"] = launch["selection"]
        return artifact

    manager.serving_artifact = serving_artifact
    monkeypatch.setattr(local_model, "get_manager", lambda **_: manager)

    def acquire(_model, queue):
        assert queue["base_url"] == "http://127.0.0.1:1/v1"
        slot_events.append("acquired")
        if case == "changed-in-slot":
            launch["selection"] = other
        return SimpleNamespace(close=lambda: slot_events.append("closed"))

    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", acquire)
    plan = _cold_plan(tmp_path, local, metadata=metadata)()
    counted = case in ("matched", "unruled")
    assert bool(plan.cold_sample) == counted
    assert len(counts) == int(counted)
    assert slot_events == ["acquired", *([] if case in ("withdrawn", "unruled") else ["guarded"]),
                           *(["counted"] if counted else []), "closed"]
    assert plan.projection("nano").calibration_ratio == pytest.approx(1.5 if counted else 1.0, abs=0.02)
    assert plan.model == MODEL and plan.provider == "local"


@pytest.mark.parametrize("provider,answer", [
    ("local", {"supported": False, "input_is_exact": False, "reason": "measurement_unavailable"}),
    ("openai", None),
])
def test_without_an_exact_local_count_the_start_stays_cold(routes, monkeypatch, tmp_path, provider, answer):
    local, remote, _foreign = routes
    asked = []

    def measure(payload, **_kw):
        asked.append(payload)
        assert answer is not None, "only a local route asks its instance"
        return answer

    _instance(monkeypatch, measure)
    plan = _cold_plan(tmp_path, local if provider == "local" else remote, provider)()
    assert plan.projection("nano").calibration_ratio == 1.0 and not _start_witnesses(tmp_path)
    assert len(asked) == (1 if provider == "local" else 0)


def test_an_uncut_request_over_the_window_is_still_counted(routes, monkeypatch, tmp_path):
    from ouroboros import context_measurement
    from ouroboros import usage_accounting as ua
    from ouroboros.context_budget import LocalContextTooLargeError
    from ouroboros.llm import LLMClient
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    local, _remote, _foreign = routes
    _instance(monkeypatch, _exact(lambda payload: 90_000, window=80_000), window=80_000)
    forms = _forms("Память " * 40_000)
    rows = forms.rows("nano", ("", ""))
    chars = context.estimate_context_prompt_tokens(rows, [], provider="local", chars=True)
    nano = PhysicalAttemptContext(profile="owner_nano", rendered_mode="nano", measurement_basis="cold_estimate",
        route_fp=local, round_id="r:1", target_total_tokens=85_000, capacity_total_tokens=80_000,
        context_target_miss=False, automatic_pass_used=False)
    with ua.bind_physical_attempt_context(nano):
        with pytest.raises(LocalContextTooLargeError):  # the same candidate a send would refuse before any dispatch
            LLMClient()._prepared_local_candidate(rows, [], 65_536, "auto", None, "")
        sample = context_measurement.cold_start_witness(tmp_path, local, MODEL, "owner_turn",
                                                        ({"provider": "local"}, forms, 80_000), (chars + 3) // 4)
    assert sample == (local, "owner_turn", (chars + 3) // 4, pytest.approx(90_000 / ((chars + 3) // 4)), forms.effort)
    assert sample == forms.cold_sample and not _start_witnesses(tmp_path)  # this start's, filed nowhere
    assert forms.cold_parts[-1]["work"] == rows[-1]["content"]


@pytest.mark.parametrize("memory", [{"mark_lines": 150}, {"mark_lines": 600}, {"notes": 20},
                                    {"mark_lines": 300, "notes": 10}], ids=["mark", "large-mark", "chronicle", "both"])
def test_a_cold_count_carries_the_marks_and_chronicle_the_start_sends(routes, monkeypatch, tmp_path, memory):
    """Memory mostly in an active mark and the chronicle is counted, not a one-letter marker in its place: the
    density then sizes what Nano sends (28.11: a mark-heavy start chose 75,701 Qwen tokens and was refused)."""
    local, _remote, _foreign = routes
    counted = []
    _instance(monkeypatch, _exact(_cyrillic_dense(counted)))
    env, core, task, lines = _seeded(tmp_path, **memory)
    plan = _start(env, core, task, local)()
    [payload] = counted
    assert all(line in _flat(payload["messages"]) for line in lines)
    sent = _cyrillic_dense([])({"messages": plan.messages_for("nano")})
    assert plan.projected_tokens_with_tools("nano", [], provider="local") >= sent * 0.97


@pytest.mark.parametrize("density", [1.5, 1.2], ids=["same-density", "other-density"])
def test_a_witness_too_small_for_what_the_start_sends_leaves_it_to_a_count(routes, monkeypatch, tmp_path, density):
    """The witness is looked up at the size the start consumes, with its memory: one comparable only with the
    request without memory neither spares the count nor stays the start's density."""
    local, _remote, _foreign = routes
    counted = []
    _instance(monkeypatch, _exact(_uniform(counted)))
    env, core, task, _lines = _seeded(tmp_path, mark_lines=600)
    rows, memory_chars = context_fit._whole_request(core, None, "nano")
    frame = context.estimate_context_prompt_tokens(rows, [], provider="local", chars=True) // 4
    assert frame * 2 < frame + memory_chars // 4  # comparable with the frame alone, not with what is sent
    ce.record_token_density(tmp_path, "local-model", prompt_chars=frame * 4, prompt_tokens=int(frame * density),
                            route_fp=local, basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn", tokenizer=LOCAL_TOKENIZER)
    plan = _start(env, core, task, local)()
    assert plan.view_kind == "owner_turn" and len(counted) == 1
    assert plan.projection("nano").calibration_ratio == pytest.approx(1.5, rel=0.01)
    assert _start(env, core, task, local)().projection("nano").calibration_ratio == pytest.approx(1.5, rel=0.01)
    assert len(counted) == 2  # the next start counts its own: the first one's count was never filed


def test_a_warm_route_is_neither_counted_again_nor_overwritten(routes, monkeypatch, tmp_path):
    local, _remote, _foreign = routes
    counted = []
    _instance(monkeypatch, _exact(_uniform(counted)))
    env, core, task, _lines = _seeded(tmp_path, mark_lines=300)
    rows, memory_chars = context_fit._whole_request(core, None, "nano")
    frame = context.estimate_context_prompt_tokens(rows, [], provider="local", chars=True) // 4
    assert memory_chars // 4 < frame  # the frame alone is within twice what is sent
    size = frame * 2 + memory_chars // 8  # comparable with what the start sends, not with the frame alone
    ce.record_token_density(tmp_path, "local-model", prompt_chars=size * 4, prompt_tokens=int(size * 1.6),
                            route_fp=local, basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn", tokenizer=LOCAL_TOKENIZER)
    before = ce._read(tmp_path)["token_density"]
    plan = _start(env, core, task, local)()
    assert not counted and plan.projection("nano").calibration_ratio == pytest.approx(1.6, rel=0.001)
    assert ce._read(tmp_path)["token_density"] == before


@pytest.mark.parametrize("mode", ["max", "low"])
@pytest.mark.parametrize("older", [False, True], ids=["cold", "older-smaller-witness"])
def test_a_max_or_low_start_counts_nothing_and_plans_as_the_development_branch_does(routes, monkeypatch, tmp_path,
                                                                                   older, mode):
    """r36b (four reviewers of four): the cold count is the owner's Nano mode's alone (owner 15.11 and 28.11: the exact
    price of the minimum Nano view on this computer). A Max or Low start asks its instance nothing and plans exactly
    as the development branch does, here on 80k, where a Max book does not fit: with its slot free it plans as with
    its slot busy, where no count could ever open (Max: the Nano the window leaves, a task-local one; Low: Low). Before,
    a Max start counted the lower frame it could send, and that count lowered a Low start to Nano here (1.498 where
    the development branch plans on 1.0). A smaller witness, too small to compare with what the start sends, changes
    nothing."""
    from ouroboros import model_concurrency

    local, _remote, _foreign = routes
    book = "## Fixture Max book\n\n" + "An unsendable chapter. " * 70_000
    sections = context_fit.reference_doc_sections

    def with_book(*, context_mode, **kwargs):  # #4430: keyword-only, the capture holds every source
        parts, development = sections(context_mode=context_mode, **kwargs)
        return ([*parts, book] if context_mode == "max" else parts), development

    monkeypatch.setattr(context_fit, "reference_doc_sections", with_book)
    counted, asked = [], []
    _instance(monkeypatch, _exact(_uniform(counted)))
    calibrate = context_fit._route_calibration_ratio

    def spy(root, route_fp, model, estimate_tokens, **kwargs):  # the size the start's density multiplies
        asked.append(estimate_tokens)
        return calibrate(root, route_fp, model, estimate_tokens, **kwargs)

    monkeypatch.setattr(context_fit, "_route_calibration_ratio", spy)
    env, core, task, _lines = _seeded(tmp_path)
    monkeypatch.setattr(model_concurrency, "_chosen_cap", lambda: 1)
    queue = model_concurrency.built_in_route()
    with model_concurrency.model_call_slot(queue["usage_model"], True, route=queue):  # no count can open: as there
        there = _start(env, core, task, local, mode=mode)()
    if older:  # under half of what the start sends: nothing its density can be compared with
        ce.record_token_density(tmp_path, "local-model", prompt_chars=(asked[0] // 2 - 1) * 4,
                                prompt_tokens=int((asked[0] // 2 - 1) * 1.5), route_fp=local,
                                basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn", tokenizer=LOCAL_TOKENIZER)
    plan = _start(env, core, task, local, mode=mode)()  # its slot free
    assert not counted and plan.cold_sample is None
    assert plan.initial_mode == there.initial_mode == {"max": "nano", "low": "low"}[mode]
    shown, as_there = plan.projection(plan.initial_mode), there.projection(there.initial_mode)
    assert shown.calibration_ratio == 1.0 and shown.estimated_tokens == as_there.estimated_tokens
    assert "An unsendable chapter" not in _flat(plan.messages_for(plan.initial_mode))


def _cyrillic_beside_tools(counted):
    """A tokenizer at the estimator's own density, its tool schemas included, that spends three more quarters of a
    token on every Cyrillic letter: a gibberish chronicle is dense, an English task and the tools beside it are not."""
    def tokens(payload):
        counted.append(payload)
        chars = context.estimate_context_prompt_tokens(payload["messages"], payload.get("tools") or [],
                                                       provider="local", chars=True)
        text = _flat(payload["messages"])
        return (chars + 3 * sum("а" <= ch <= "я" or "А" <= ch <= "Я" or ch in "ёЁ" for ch in text)) // 4
    return tokens


@pytest.mark.parametrize("mode", ["max", "low"])
def test_a_max_or_low_start_on_128k_stays_low_with_its_story_whether_or_not_a_count_could_open(routes, monkeypatch,
                                                                                              tmp_path, mode):
    """Neon r35 (finding 3): a cold sample is counted on a dense uncut request (a gibberish chronicle up to what the
    start can send) and was applied as a multiplier to a folded view of another make-up (an English task and the tool
    schemas). On a 128k window with a free slot the count's 1.54 lowered the start to Nano and folded its memory; by the
    code an inflated estimate could even raise ``MinimumViewUnfit`` with nothing sent. A Max or Low start takes no count
    (r36b, four reviewers of four): with its slot free it plans exactly as with its slot busy, where no count could
    ever open: Low at the cold estimate. This chronicle does not fit beside 49 definitions, so in a window this small they
    step aside for it (``start_frames``): each note keeps its opening at least, and each tool its name."""
    from ouroboros import model_concurrency
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolRegistry

    local, _remote, _foreign = routes
    env, core, task, _lines = _seeded(tmp_path, notes=60, work=12_000)
    registry = ToolRegistry(env.repo_dir, env.drive_root)
    tools, nano = (initial_tool_schemas(registry, context_mode=frame) for frame in (mode, "nano"))
    counted = []
    _instance(monkeypatch, _exact(_cyrillic_beside_tools(counted), window=128_000), window=128_000)
    evidence = SimpleNamespace(route_fp=local, status="confirmed", stale=False, window_tokens=128_000,
                               source="published_server_arguments", source_id="local")

    def start():
        return build_context_fit_plan(env, core, task, preferred_mode=mode, tool_schemas=tools, tool_registry=registry,
                                      route_resolver=lambda *_a, **_kw: ({"model": MODEL, "provider": "local",
                                                                          "use_local": True}, evidence))

    monkeypatch.setattr(model_concurrency, "_chosen_cap", lambda: 1)
    queue = model_concurrency.built_in_route()
    with model_concurrency.model_call_slot(queue["usage_model"], True, route=queue):  # no count can open: as there
        there = start()
    plan = start()  # its slot free
    names = plan.start_schema_names(plan.initial_mode)
    assert not counted and plan.cold_sample is None and not _start_witnesses(tmp_path)
    assert (plan.initial_mode, plan.tool_frame, len(names)) == ("low", "names", len(nano)) and len(tools) > 3 * len(nano)
    assert set(plan.projection("low").memory_facts["floor"]["steps"]) == {"F8"}  # the notes' openings, nothing below
    prompt = _flat(plan.messages_for("low"))
    assert all(schema["function"]["name"] in prompt for schema in tools if schema["function"]["name"] not in names)
    shown, as_there = plan.projection("low"), there.projection("low")
    assert names == there.start_schema_names("low") and shown.calibration_ratio == 1.0
    assert (shown.system_content_json, shown.user_content_json, shown.estimated_tokens) == (
        as_there.system_content_json, as_there.user_content_json, as_there.estimated_tokens)
    assert plan.projected_tokens_with_tools("low", tools, provider="local") <= plan.window_record.usable == 96_000


@pytest.mark.parametrize("configured", ["google/gemini-4-hydrogen", "claudexor::codex=gpt-6.2-astra"])
def test_a_local_starts_cold_count_files_no_density_under_the_configured_name(routes, monkeypatch, tmp_path,
                                                                                configured):
    """A local route keeps the configured cloud model's name; its start's count is its own, filed nowhere, so that
    model's Main and review densities stay what they were (a send's own count files there, as the development branch
    does)."""
    from ouroboros.provider_models import normalize_model_identity

    local, _remote, _foreign = routes
    counted = []
    _instance(monkeypatch, _exact(_uniform(counted)))
    env, core, task, _lines = _seeded(tmp_path)
    plan = _start(env, core, task, local, model=configured)()
    assert len(counted) == 1 and plan.projection("nano").calibration_ratio == pytest.approx(1.5, rel=0.01)
    assert not ce._read(tmp_path).get("token_density")
    assert ce.resolve_review_token_density(tmp_path, configured)[1] == "cold_conservative"
    engine = ce.route_fingerprint(provider="claudexor", base_url="", model=configured)
    assert ce.resolve_main_token_density(tmp_path, engine, normalize_model_identity(configured),
                                         view_kind="owner_turn")[1] == "cold_estimate"


def test_a_start_with_images_is_not_counted(routes, monkeypatch, tmp_path):
    """The server counts an image's placeholder, the estimator its bounded proxy: no witness pairs the two."""
    local, _remote, _foreign = routes
    asked = []
    _instance(monkeypatch, _exact(_uniform(asked)))
    env, core, task, _lines = _seeded(tmp_path)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    core = replace(core, user_content_json=json.dumps([{"type": "text", "text": json.loads(core.user_content_json)},
                                                       image]))
    plan = _start(env, core, task, local)()
    assert not asked and not _start_witnesses(tmp_path) and plan.projection("nano").calibration_ratio == 1.0


@pytest.mark.parametrize("chars,counts", [(4_000, 0), (24_000, 1)])
def test_a_request_too_small_to_be_recorded_is_never_counted(routes, monkeypatch, tmp_path, chars, counts):
    """``record_token_density`` keeps no witness under ``_TOKEN_DENSITY_MIN_CHARS``: every start would ask again."""
    local, _remote, _foreign = routes
    asked = []
    _instance(monkeypatch, _exact(_uniform(asked)))
    forms = _forms("x" * chars)
    sendable = context.estimate_context_prompt_tokens(forms.rows("nano", ("", "")), [], provider="local")
    sample = context_measurement.cold_start_witness(tmp_path, local, MODEL, "owner_turn",
                                                    ({"provider": "local"}, forms, 71_808), sendable)
    assert len(asked) == counts and (sample is not None) == bool(counts) and not _start_witnesses(tmp_path)


def test_a_cold_count_leaves_no_priced_helper_candidate(routes, monkeypatch, tmp_path):
    from ouroboros import llm_helper_window

    local, _remote, _foreign = routes
    counted = []
    _instance(monkeypatch, _exact(_uniform(counted)))
    env, core, task, _lines = _seeded(tmp_path)
    _start(env, core, task, local)()
    assert len(counted) == 1 and llm_helper_window._PRICED.get() == (None, None)


@pytest.mark.parametrize("busy", [True, False], ids=["slot-busy", "slot-free"])
def test_an_owner_chosen_slot_is_tried_once_and_never_shared_with_a_generation(routes, monkeypatch, tmp_path, busy):
    """With the owner's number of requests the count bypassed the queue and opened beside a generation, into the
    count's short timeout: now it takes a free slot for itself, and a busy one leaves the start cold at once."""
    from ouroboros import model_concurrency

    local, _remote, _foreign = routes
    monkeypatch.setattr(model_concurrency, "_chosen_cap", lambda: 1)
    counted = []
    _instance(monkeypatch, _exact(_uniform(counted)))
    env, core, task, _lines = _seeded(tmp_path)
    queue = model_concurrency.built_in_route()
    with model_concurrency.model_call_slot(queue["usage_model"], True, route=queue) if busy else nullcontext():
        plan = _start(env, core, task, local)()
    assert len(counted) == (0 if busy else 1)
    assert plan.projection("nano").calibration_ratio == (1.0 if busy else pytest.approx(1.5, rel=0.01))
    with model_concurrency.model_call_slot(queue["usage_model"], True, route=queue,
                                           deadline_ts=__import__("time").time() + 5):
        pass  # the count's slot was released


@pytest.mark.parametrize("cap", [0, -1])
def test_an_owner_limit_without_a_queue_is_never_counted_beside_a_generation(routes, monkeypatch, tmp_path, cap):
    """An owner's limit of zero or less has no queue: a count would open beside a generation and wait out its five
    seconds on the server's inner lock, so the start stays cold at once (Opus r1, C1)."""
    from ouroboros import model_concurrency

    local, _remote, _foreign = routes
    monkeypatch.setattr(model_concurrency, "_chosen_cap", lambda: cap)
    counted = []
    _instance(monkeypatch, _exact(_uniform(counted)))
    env, core, task, _lines = _seeded(tmp_path)
    plan = _start(env, core, task, local)()
    assert not counted and plan.projection("nano").calibration_ratio == 1.0


def test_legacy_model_labels_cannot_warm_either_side_even_with_the_same_route_fingerprint(routes, tmp_path):
    local, remote, _foreign = routes
    ce.record_token_density(tmp_path, MODEL, prompt_chars=80_000, prompt_tokens=42_000, route_fp=remote,
                            basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn")
    ce.record_token_density(tmp_path, MODEL, prompt_chars=80_000, prompt_tokens=19_000, route_fp=local,
                            basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn")
    original = ce._read(tmp_path)["token_density"][MODEL]
    for scope, route in ((LOCAL_TOKENIZER, local), (REMOTE_TOKENIZER, remote)):
        assert ce.resolve_review_token_density(tmp_path, MODEL, tokenizer=scope)[1] == "cold_conservative"
        assert ce.resolve_main_token_density(tmp_path, route, MODEL, tokenizer=scope, view_kind="owner_turn")[1] == "cold_estimate"
        ce.record_token_density(tmp_path, MODEL, prompt_chars=80_000, prompt_tokens=19_000, route_fp=route,
                                basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn", tokenizer=scope)
        assert ce.resolve_review_token_density(tmp_path, MODEL, tokenizer=scope)[1] == "measured"
    assert ce._read(tmp_path)["token_density"][MODEL] == original


def test_named_compatible_servers_never_share_density_even_with_the_same_wire_model(tmp_path):
    left = {"provider": "openai-compatible", "base_url": "http://localhost:11434/v1", "resolved_model": "same-name"}
    right = {**left, "base_url": "http://localhost:11435/v1"}
    a, b = target_scope(left), target_scope(right)
    assert a and b and a != b
    assert a == target_scope({**left, "api_key": "rotated", "connection": "another"})
    for url in (left["base_url"] + "?tenant=other", left["base_url"] + "#section",
                "http://fixture@localhost:11434/v1"):
        assert target_scope({**left, "base_url": url}) == ""
    for key, real in ((a, 42_000), (b, 42_000)):
        ce.record_token_density(tmp_path, "same-name", prompt_chars=80_000, prompt_tokens=real,
                                route_fp="identical-planned-hash", tokenizer=key, basis=ce.MAIN_DENSITY_BASIS,
                                view_kind="owner_turn")
    assert set(ce._read(tmp_path)["token_density"]) == {a, b}  # equal density must not trip another route's memo
    ce.record_token_density(tmp_path, "same-name", prompt_chars=80_000, prompt_tokens=52_000,
                            route_fp="identical-planned-hash", tokenizer=a, basis=ce.MAIN_DENSITY_BASIS,
                            view_kind="owner_turn")
    assert ce.resolve_main_token_density(tmp_path, "identical-planned-hash", "same-name", tokenizer=b,
                                        view_kind="owner_turn") == (2.1, "fresh_route_usage")
    native = {**left, "ollama_record": {"protocol": "ollama", "local_model": True,
                                        "selected": "manifest-a", "version": "0.12.6"}}
    reloaded = {**native, "ollama_record": {**native["ollama_record"], "selected": "manifest-b"}}
    assert target_scope(reloaded) not in ("", a, target_scope(native))


def test_claudexor_fallback_to_another_account_reads_only_the_same_served_tokenizer(tmp_path):
    target = {"provider": "claudexor", "source": "codex", "resolved_model": "gpt-fixture"}
    model = "claudexor::codex=gpt-fixture"
    engine = target_scope(target)
    assert engine == target_scope({**target, "credential_profile_id": "another-account"})
    assert engine != target_scope({**target, "connection": "another-engine"})
    assert engine != target_scope({**target, "resolved_model": "actual-fallback"})
    ce.record_token_density(tmp_path, model, prompt_chars=80_000, prompt_tokens=26_800,
                            route_fp="account-a", tokenizer=engine, basis=ce.MAIN_DENSITY_BASIS, view_kind="own_wake")
    ce.record_token_density(tmp_path, model, prompt_chars=80_000, prompt_tokens=40_000,
                            route_fp="account-b", tokenizer=LOCAL_TOKENIZER, basis=ce.MAIN_DENSITY_BASIS, view_kind="own_wake")
    assert ce.resolve_main_token_density(tmp_path, "account-b", model, tokenizer=engine,
                                         view_kind="own_wake") == (1.34, "fresh_model_usage")


@pytest.mark.parametrize("model", [MODEL, "anthropic/claude-opus-5.5"], ids=["cold", "cold-claude-name"])
def test_local_light_calls_size_by_the_family_estimate_as_the_development_branch_does(routes, monkeypatch, tmp_path,
                                                                                    model):
    """Consolidation and the fallback writer write no witness of their own: on a local route they size by the cold
    estimate of the family the route's model names, as the development branch does (1.0, 4 / 2.7 for a Claude name;
    council 04.12), and keep the byte bound a refusal leaves (Opus r1, K5)."""
    from ouroboros import consolidator
    from ouroboros import memory_fallback
    from ouroboros.capability_evidence import CapabilityEvidence

    local, _remote, _foreign = routes
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    _instance(monkeypatch, _exact(lambda payload: 0), window=80_000)
    evidence = CapabilityEvidence(4_000, "confirmed", "published_server_arguments", local, model=model, provider="local")
    monkeypatch.setattr(context_fit, "resolve_context_fit_route",
                        lambda task, *, allow_fetch: ({"model": model, "provider": "local"}, evidence))
    density, text = 4 / 2.7 if "claude" in model else 1.0, "Сводка хроники. " * 1_000
    _limit, measure = memory_fallback._light_fit({"model": model, "use_local": True, "model_account_override": None})
    raw = context.estimate_context_prompt_tokens([{"role": "user", "content": text}], None, provider="local",
                                                 reasoning_effort="low")
    assert measure(text) == math.ceil(raw * density)
    monkeypatch.setattr(consolidator, "_consolidation_route", lambda: (model, True))

    def chat(**_kwargs):
        raise AssertionError("a request over the window is refused before it is sent")

    _content, usage = consolidator._call_consolidation_llm(SimpleNamespace(chat=chat), text, "Probe")
    [fact] = usage["_consolidation_errors"]
    assert fact["kind"] == "context_overflow" and fact["measurement_density"] == pytest.approx(density)


def test_the_first_settled_send_files_the_density_the_next_start_reads(routes, tmp_path):
    """r4, under the council's V1 (04.12): a cold start's count is never filed, so nothing but a send's own count
    throttles a send's. The first settled send's witness is kept and sizes the next start (r4: a second Qwen start at
    the promised memory was refused before dispatch again, its sent 1.342 throttled as no drift from a filed cold
    1.316); a later send of no drift is throttled by the first send's row."""
    local, _remote, _foreign = routes

    def record(chars, tokens):
        ce.record_token_density(tmp_path, "local-model", prompt_chars=chars, prompt_tokens=tokens,
                                route_fp=local, basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn")

    def sources():
        return [pair["source"] for pair in _start_witnesses(tmp_path)]

    assert sources() == []  # the cold counts of starts before it (1.316 at 268 404 chars) filed nothing
    record(209_008, 70_105)  # 1.342
    assert sources() == ["dispatch_usage"]
    record(209_008, 70_160)  # a later send of no drift is throttled by the send
    assert sources() == ["dispatch_usage"]
    ratio, basis = ce.resolve_main_token_density(tmp_path, local, "local-model", estimate_tokens=52_252,
                                                 view_kind="owner_turn")
    assert basis == "fresh_route_usage" and ratio == pytest.approx(70_105 / 52_252)


def _dense_first(counted, first, later):
    """A tokenizer at ``first`` density over the estimator's characters for its first count, ``later`` after it."""
    def tokens(payload):
        counted.append(payload)
        chars = context.estimate_context_prompt_tokens(payload["messages"], payload.get("tools") or [],
                                                       provider="local", chars=True)
        return math.ceil(chars / 4 * (first if len(counted) == 1 else later))
    return tokens


def _accumulated(root, route_fp, density, size=71_808):
    """A settled own-wake send's density witness on ``route_fp`` at ``size`` estimator tokens: an own wake creates no
    cold sample (r20) and plans on what its route accumulated."""
    ce.record_token_density(root, "local-model", prompt_chars=size * 4, prompt_tokens=math.ceil(size * density),
                            route_fp=route_fp, basis=ce.MAIN_DENSITY_BASIS, view_kind="own_wake", tokenizer=LOCAL_TOKENIZER)


def _refused_by_its_estimate(monkeypatch, tmp_path, tools=(), shape=None):
    """A seeded owner-Nano start whose minimum view the fit refuses by its estimate (a mark of 1 800 gibberish lines),
    every refusal it raises, that view's estimator tokens (a probe's: its cold witness refuses even the pointer) and
    the usable input. ``shape``: ``_seeded``'s, the task as another kind of work; an own wake creates no cold sample,
    so the density its route accumulated refuses it, at the cold witness's 3.0 (``_accumulated``)."""
    from ouroboros import context_input_selection as selection

    refusals, rescue = [], selection.rescued_start
    monkeypatch.setattr(selection, "rescued_start", lambda *args, **kw: refusals.append(args[3]) or rescue(*args, **kw))
    env, core, task, _lines = _seeded(tmp_path, mark_lines=1_800, shape=shape)
    _instance(monkeypatch, _exact(_dense_first([], 3.0, 9.0)))
    route_fp = ce.route_fingerprint(provider="local", base_url="http://127.0.0.1:2/v1", model=MODEL)
    if shape:
        _accumulated(tmp_path, route_fp, 3.0)
    try:
        _start(env, core, task, route_fp, tools=tools)()
    except context_fit.MinimumViewUnfit:
        pass
    [unfit] = refusals
    assert unfit.memory_measured and unfit.deficit_tokens > 0
    return env, core, task, refusals, unfit.raw_input_tokens, unfit.window_tokens - unfit.response_reserve_tokens


def test_an_estimate_refusing_the_minimum_nano_view_by_a_little_leaves_it_to_one_exact_count(
        routes, monkeypatch, tmp_path):
    """Owner 15.11 and 28.11: the minimum Nano view is priced by an exact count on this computer. A cold witness denser
    than the folded view refuses it by about a hundred tokens; the instance counts that view once, it fits, and the work
    goes whole (r10: marked/gemma4 moved it to a source instead, its 15 096 tokens and the outline gone from the send)."""
    local, _remote, _foreign = routes
    env, core, task, refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    counted, density = [], (usable + 100) / view
    _instance(monkeypatch, _exact(_dense_first(counted, density, density * 0.98)))
    plan = _start(env, core, task, local)()
    assert 0 < refusals[-1].deficit_tokens <= 200  # the estimate refused it, by about a hundred tokens
    assert plan.projection("nano").user_content_json is None and len(counted) == 2
    assert json.loads(core.user_content_json) in _flat(counted[1]["messages"])  # the count saw the whole work
    assert "[Exact task input source]" not in _flat(plan.messages_for("nano"))


@pytest.mark.parametrize("role,switch,start", [("light", {}, "whole"),
                                               ("subagent:reader", {"enable_thinking": True}, "pointer"),
                                               ("main", {"enable_thinking": True}, "pointer")])
def test_a_local_start_is_counted_with_the_template_switch_of_the_work_it_sends(
        routes, monkeypatch, tmp_path, role, switch, start):
    """Astra r30: since the merge of #4711 both planning counts rendered Main's switch (``enable_thinking``) for every
    start, while a send without the switch hands its template ``{}`` (``llm_local``: a helper's then, a service call's
    now, ``work_of_the_mind``). On her test template, whose reasoning line adds 2 048 tokens, the planner counted 73 009
    where the send's own arguments give 70 963, and the work the development branch sends whole went out as its pointer
    (on the stock Gemma 4 template: 71 807 admitted where the sender's arguments give 71 809). Both counts take the
    role of the work sent."""
    from ouroboros.local_model_server import template_arguments

    _local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    counted, density = [], (usable + 100) / view
    under, asked = _dense_first(counted, density, density * 0.98), []

    def tokens(payload):  # the test template: the reasoning line costs 2 048 tokens
        asked.append(template_arguments(payload))
        return under(payload) + (2_048 if asked[-1].get("enable_thinking") else 0)

    _instance(monkeypatch, _exact(tokens))
    evidence = SimpleNamespace(route_fp=_local, status="confirmed", stale=False, window_tokens=80_000,
                               source="published_server_arguments", source_id="local")
    route = {"model": MODEL, "provider": "local", "use_local": True, "model_role": role}
    plan = build_context_fit_plan(env, core, task, preferred_mode="nano", route_resolver=lambda *_a, **_kw: (
        dict(route), evidence), tool_schemas=[], reasoning_effort="medium")
    assert len(asked) == 2 and all(arguments == switch for arguments in asked)  # the cold sample and the view
    shown = plan.projection("nano").user_content_json
    assert ("whole" if shown is None else "pointer" if "[Exact task input source]" in shown else "other") == start


@pytest.mark.parametrize("restored", [False, True], ids=["fresh", "restored"])
def test_a_fallback_rows_start_is_counted_with_its_sends_work_role_and_a_restored_one_not_at_all(
        routes, monkeypatch, tmp_path, restored):
    """Astra r31: a focus on a local ``fallback:0`` row whose work sends no reasoning switch (Consciousness then, a
    service role now: ``llm_local.work_of_the_mind``). The queue record holds its facts under
    ``metadata``, and the send resolves the fallback row's work role from that same object (``ToolContext.task_metadata``
    through ``send_processing_options``). r31 resolved the plan's role from the
    record's absent ``task_metadata`` (``main``): the count rendered Main's switch, 71 807 admitted where the send gives
    71 809 on the stock Gemma 4 template, and a later focus got the pointer where the target sends the whole task. Her
    focus was a restored one, whose route question carries the work's metadata (``owner_wait._continuation_fit_route``):
    since r36b a restored start asks no count at all and plans as the development branch does, while a fresh start
    answered on such a row is still counted as its send goes."""
    from ouroboros.context_fit import RouteQuestion
    from ouroboros.held_notes import restored_capture
    from ouroboros.llm_local import carry_template_effort, work_of_the_mind
    from ouroboros.local_model_server import template_arguments
    from ouroboros.model_slots import send_processing_options

    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    task = {**task, "metadata": {**(task.get("metadata") or {}), "model_role": "light"}}  # an ordinary record
    counted, density = [], (usable + 100) / view
    under, asked = _dense_first(counted, density, density * 0.98), []

    def tokens(payload):  # the test template: the reasoning line costs 2 048 tokens
        asked.append(template_arguments(payload))
        return under(payload) + (2_048 if asked[-1].get("enable_thinking") else 0)

    _instance(monkeypatch, _exact(tokens))
    evidence = SimpleNamespace(route_fp=local, status="confirmed", stale=False, window_tokens=80_000,
                               source="published_server_arguments", source_id="local")
    sent_metadata = dict(task["metadata"])  # the loop's ToolContext.task_metadata, a restored one's preview's copy
    route = {"model": MODEL, "provider": "local", "use_local": True, "model_role": "fallback:0"}
    if restored:  # as ``agent`` restores it: the continuation's mark on the capture, its route fields on the question
        core = replace(core, held_note_resume=restored_capture({"tool_schemas": []}))
    question = RouteQuestion(task, lambda _asked, **_kw: (dict(route), evidence), route_fields={
        "model_role": "fallback:0", "task_metadata": sent_metadata} if restored else None)
    plan = build_context_fit_plan(env, core, task, preferred_mode="nano", tool_schemas=[], reasoning_effort="medium",
                                  route_resolver=question)
    work = send_processing_options(sent_metadata, MODEL, True, "fallback:0")["work_role"]
    payload = {}
    carry_template_effort(payload, "medium", keeps_reasoning=work_of_the_mind(work))
    assert work == "light"
    assert asked == ([] if restored else [template_arguments(payload)] * 2)  # the cold sample and the view, or none
    assert (plan.cold_sample is None) == restored
    assert plan.projection("nano").user_content_json is None  # the whole task, as the development branch sends it


@pytest.mark.parametrize("saved", ["before_call_tool", "current", "ordinary_start", "no_notes_enabled",
                                   "no_notes_current", "empty_mark"])
def test_a_restored_start_takes_no_cold_count_and_the_next_focus_gets_its_whole_task(routes, monkeypatch, tmp_path,
                                                                                     saved):
    """r36b (four reviewers of four): a restored start sends its saved dialogue, which a fresh "system + user" sample
    cannot measure by construction, so it takes no cold count and plans as the development branch does; its first
    send files density. Three rounds running had found a count of what the restore did not send: the checkpoint's 12
    schemas where 13 go out (Astra r33: a focus saved before ``call_tool`` existed, #4818), 13 where a tool the focus
    had enabled makes 14 (Astra r34: 87 120 against 87 325 Gemma tokens), a fresh round in place of the saved dialogue
    (Neon r35, the next test). The product's own mark of a cold return decides (``ContextCore.held_note_resume``: held
    notes or none, whatever its tools, an empty mapping included); an ordinary start still counts its own request.
    Either way no row reaches the next focus, which plans as the development branch does (here, its slot busy:
    cold, the whole task)."""
    from ouroboros import model_concurrency
    from ouroboros.held_notes import restored_capture
    from ouroboros.tool_capabilities import TOOL_GATEWAY_NAME
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolRegistry

    local, _remote, _foreign = routes
    env, core, task, _lines = _seeded(tmp_path)
    fresh, registry = core, ToolRegistry(env.repo_dir, env.drive_root)
    current = initial_tool_schemas(registry, context_mode="nano")
    names = {schema["function"]["name"] for schema in current}
    assert TOOL_GATEWAY_NAME in names
    old = [schema for schema in current if schema["function"]["name"] != TOOL_GATEWAY_NAME]
    enabled = current + [next(schema for schema in registry.schemas() if schema["function"]["name"] not in names
                              and not schema["function"]["name"].startswith("mcp_"))]  # an ``enable_tools`` choice
    checkpoint = {"before_call_tool": old, "current": current, "no_notes_enabled": enabled,
                  "no_notes_current": current}.get(saved)
    if checkpoint is not None:  # as ``agent`` restores it: notes carry the saved set into the plan, none do not
        resume = restored_capture({"tool_schemas": checkpoint})
        core = replace(core, held_note_resume=resume if saved.startswith("no_notes") else
                       {**resume, "tool_schemas": checkpoint})
    elif saved == "empty_mark":
        core = replace(core, held_note_resume={})
    restored = saved != "ordinary_start"
    counted = []
    _instance(monkeypatch, _exact(lambda _payload: counted.append(1) or 30_000))
    evidence = SimpleNamespace(route_fp=local, status="confirmed", stale=False, window_tokens=80_000,
                               source="published_server_arguments", source_id="local")
    plan = build_context_fit_plan(env, core, task, preferred_mode="nano", tool_schemas=current,
                                  route_resolver=lambda *_a, **_kw: ({"model": MODEL, "provider": "local",
                                                                      "use_local": True}, evidence),
                                  tool_registry=registry)
    assert (bool(counted), plan.cold_sample is None) == (not restored, restored)
    assert (plan.projection("nano").calibration_ratio == 1.0) == restored  # a restore plans on its cold estimate
    assert not _start_witnesses(tmp_path)
    monkeypatch.setattr(model_concurrency, "_chosen_cap", lambda: 1)
    queue = model_concurrency.built_in_route()
    with model_concurrency.model_call_slot(queue["usage_model"], True, route=queue):  # the next focus, slot busy
        following = _start(env, fresh, dict(task, id="next-focus"), local)()
    assert following.projection("nano").calibration_ratio == 1.0 and following.cold_sample is None
    assert following.projection("nano").user_content_json is None


@pytest.mark.parametrize("marked", [True, False], ids=["marked-at-the-build", "adopted-by-the-restore"])
def test_a_restore_without_held_notes_counts_no_fresh_round_and_prices_its_saved_dialogue_as_the_development_branch(
        routes, monkeypatch, tmp_path, marked):
    """Neon r35: a multi-turn task restored without held notes on a cold local route. ``held_notes.restored_capture``
    hands the plan no saved dialogue beside no notes, so the cold sample counted a fresh "system + user" round that
    is never sent (147 518 Gemma tokens, 2.04 a token of estimate: a dense memory), and that density then priced the
    saved dialogue, mostly ASCII tool output: 52 353 estimated tokens read as 107 042 against a limit of 71 808, a
    false ``send_target_miss`` with nothing sent, where the dialogue counts 57 149 and the development branch sends it
    on its cold estimate. A restored start asks no count (r36b): the restore's rebind and its first round price the
    saved dialogue as the development branch does, on the cold estimate, and the round's fit says send. The same
    holds for a plan built without the continuation's mark, as a fresh start that took its count (a saved state that
    did not load at the build, ``agent._load_start_continuation``): the restore that adopts it drops that count
    (``context_fit.restored_start``, run by every carrier's ``owner_wait.rebind_restored_route`` before its rebinds)."""
    from ouroboros.held_notes import restored_capture

    local, _remote, _foreign = routes
    env, core, task, _lines = _seeded(tmp_path, mark_lines=600, notes=20)
    output = "def compute_metric(alpha, beta, gamma):\n    return (alpha + beta) * gamma + 123456\n" * 1_700
    saved = [{"role": "system", "content": "The saved view's place."},
             {"role": "user", "content": task["text"]},
             {"role": "assistant", "content": "Checking files.", "tool_calls": [
                 {"id": "tc1", "type": "function", "function": {"name": "repo_read", "arguments": '{"path":"a.py"}'}}]},
             {"role": "tool", "tool_call_id": "tc1", "content": output},
             {"role": "assistant", "content": "Waiting for my human's word."},
             {"role": "user", "content": "Please proceed with the ASCII result."}]
    if marked:  # as ``agent`` restores it: no notes, so no dialogue either
        core = replace(core, held_note_resume=restored_capture(
            {"messages": saved, "tool_schemas": [], "held_note_sections": []}))
        assert "messages" not in core.held_note_resume
    counted = []
    _instance(monkeypatch, _exact(_cyrillic_whole(counted), window=80_000), window=80_000)
    evidence = SimpleNamespace(route_fp=local, status="confirmed", stale=False, window_tokens=80_000,
                               source="published_server_arguments", source_id="local")

    def route(*_a, **_kw):
        return {"model": MODEL, "provider": "local", "use_local": True}, evidence

    monkeypatch.setattr(context, "_context_fit_route", route)
    plan = build_context_fit_plan(env, core, task, preferred_mode="nano", route_resolver=route, tool_schemas=[])
    assert (plan.cold_sample is None) == marked  # unmarked, the build is a fresh start's and takes its count
    plan = context_fit.restored_start(plan, None)  # the restore's first step, before its rebinds
    rows = [plan.messages_for("nano")[0], *saved[1:]]  # the restored loop's transcript under the plan's view
    tools = SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, _accumulated_usage={}))
    rebound, mode = loop._rebind_context_fit_plan(plan, tools, rows, model=MODEL, use_local=True, tool_schemas=[],
                                                  start_mode="nano")
    ctx = SimpleNamespace(context_fit_plan=rebound, active_context_mode=mode, active_model=MODEL, messages=rows,
                          tool_schemas=[], active_effort="", accumulated_usage={}, tools=tools, task_id=task["id"],
                          round_idx=1)
    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    measured = fit.measurement
    assert output in _flat(rows[3:4]) and measured.raw_input_tokens <= 71_808  # the saved dialogue, within the input
    # c700135f: one count of a 2-message round, 1.656 a token of estimate, send_target_miss, a predicted capacity miss
    assert ([len(payload["messages"]) for payload in counted], plan.cold_sample, rebound.cold_sample,
            rebound.projection(mode).calibration_ratio, measured.measurement_basis, measured.measurement_density,
            fit.action, fit.predicted_capacity_miss) == ([] if marked else [2], None, None, 1.0, "cold_estimate", 1.0,
                                                         "send", False)
    assert measured.estimated_input_tokens == measured.raw_input_tokens and not _start_witnesses(tmp_path)


def test_a_cold_start_sends_at_the_density_it_planned_with_no_row_before_its_send(routes, monkeypatch, tmp_path):
    """Council 04.12 (V1, Opus's condition 1, his ``test_zz_rebind_small``): the start's own count travels with its
    plan to its first send, so the round prices the request at the density the plan chose (1.4495 three times, as
    the shared row gave it), never the cold 1.0 the store holds before any send; nothing is filed before it."""
    local, _remote, _foreign = routes
    env, core, task, _lines = _seeded(tmp_path, mark_lines=0, work=12_000)
    _instance(monkeypatch, _exact(_uniform([], 1.45), window=80_000), window=80_000)
    plan = _start(env, core, task, local, effort="medium")()
    planned = plan.projection("nano").calibration_ratio
    assert plan.cold_sample == (local, "owner_turn", plan.cold_sample[2], pytest.approx(planned), "medium")
    seen, real = [], context_measurement.start_density

    def spy(*args, **kwargs):
        rows = len(_start_witnesses(tmp_path))
        seen.append((*real(*args, **kwargs), rows))
        return seen[-1][:2]

    monkeypatch.setattr(context_measurement, "start_density", spy)
    message, _passes, sent, call = _first_round(env, task, plan, monkeypatch)
    assert len(sent) == 1 and message["content"] == "Reply." and seen and seen[0][2] == 0
    assert all(density == pytest.approx(planned) and basis == "fresh_route_usage" for density, basis, _rows in seen)
    assert call.active_effort == "medium"  # the same request: its route, and the effort it was counted under


@pytest.mark.parametrize("move", ["same-route", "route-round-trip", "held-view-round-trip", "effort-rebind",
                                  "effort-only"])
def test_a_cold_count_prices_only_the_request_it_measured(routes, monkeypatch, tmp_path, move):
    """r36b (four reviewers of four; Neon r35 finding 2, Astra's probe): the private count belongs to the request it
    measured, a fresh Nano start's on one route at one reasoning effort. A rebind that leaves the route drops it, and
    a return does not bring it back, neither on the acting plan nor with the view the primary's first departure held
    (``primary_route_observation.held_primary_view``): the dialogue may have changed on the other route (a round trip
    with an image added was priced at round 0's 1.782). The effort is part of the sample, since the template renders
    its reasoning switch (Astra r14): a rebind at another effort drops it for good, and where only the effort changed
    and no rebind ran (a local request cannot lengthen, ``loop_routes.request_fit_current``; her probe: the send went
    from medium to none while the plan kept medium and the sample) the round's price refuses it. The ordinary case,
    the same route at the same effort, carries it through a rebind to its round."""
    local, _remote, _foreign = routes
    away_fp = ce.route_fingerprint(provider="openrouter", base_url="", model="openai/gpt-5")
    env, core, task, _lines = _seeded(tmp_path, mark_lines=0, work=12_000)
    _instance(monkeypatch, _exact(_uniform([], 1.45), window=80_000), window=80_000)
    plan = _start(env, core, task, local, effort="medium")()
    density = plan.cold_sample[3]
    evidence = {True: SimpleNamespace(route_fp=local, status="confirmed", stale=False, window_tokens=80_000,
                                      source="published_server_arguments", source_id="local",
                                      density_scope=LOCAL_TOKENIZER),
                False: SimpleNamespace(route_fp=away_fp, status="confirmed", stale=False, window_tokens=128_000,
                                       source="provider", source_id="openrouter")}
    monkeypatch.setattr(context, "_context_fit_route", lambda asked, **_kw: ({
        "model": asked["model"], "provider": "local" if asked["use_local_model"] else "openrouter",
        "use_local": asked["use_local_model"]}, evidence[asked["use_local_model"]]))
    owner = SimpleNamespace(task_metadata={}, _accumulated_usage={}, active_model=MODEL, active_use_local=True)
    if move == "held-view-round-trip":  # the task's primary: its first departure holds the view it showed there
        owner.primary_route = {"model": MODEL, "use_local": True, "role": "main"}
    tools, messages = SimpleNamespace(_ctx=owner), plan.messages_for("nano")

    def rebind(acting, *, away=False, effort="medium"):
        model = "openai/gpt-5" if away else MODEL
        rebound, _mode = loop._rebind_context_fit_plan(acting, tools, messages, model=model, use_local=not away,
                                                       tool_schemas=[], start_mode="nano", reasoning_effort=effort)
        owner.active_model, owner.active_use_local = model, not away  # the route acting from here
        return rebound

    def priced(acting, effort="medium"):  # its round's own price
        ctx = SimpleNamespace(context_fit_plan=acting, active_context_mode="nano", active_model=acting.model,
                              messages=messages, tool_schemas=[], active_effort=effort, accumulated_usage={},
                              tools=tools, task_id=task["id"], round_idx=1)
        measured = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
        return measured.measurement_basis, measured.measurement_density

    own, cold = ("fresh_route_usage", pytest.approx(density)), ("cold_estimate", 1.0)
    assert plan.projection("nano").calibration_ratio == pytest.approx(density) and density > 1.4
    if move == "same-route":
        kept = rebind(plan)
        assert kept.cold_sample == plan.cold_sample and priced(kept) == own
        assert kept.projection("nano").calibration_ratio == pytest.approx(density)
    elif move == "effort-only":
        assert plan.cold_sample[4:] == ("medium",) and priced(plan, "none") == cold and priced(plan) == own
    else:
        other = rebind(plan, effort="none") if move == "effort-rebind" else rebind(plan, away=True)
        if move == "held-view-round-trip":  # the view that left holds the count; the return still carries none
            assert owner._primary_view[1].cold_sample == plan.cold_sample
        back = rebind(other)
        assert other.cold_sample is None and back.cold_sample is None
        assert (back.route_fp, back.start_reasoning_effort) == (local, "medium")  # the first route and effort again
        assert back.projection("nano").calibration_ratio == 1.0 and priced(back) == cold


@pytest.mark.parametrize("model", [MODEL, "anthropic/claude-opus-5.5"], ids=["local-model", "claude-name"])
@pytest.mark.parametrize("busy", [True, False], ids=["slot-busy", "slot-free"])
def test_a_second_start_before_the_first_send_plans_as_the_development_branch_does_or_better(
        routes, monkeypatch, tmp_path, model, busy):
    """Astra's and Neon's tables (council 04.12): two ordinary local focuses, the second planned before the first
    sends. The first's count is its own, so the second reads nothing of it. With its slot busy it plans as the
    development branch does: on the cold estimate of the family its route's configured model names (4 / 2.7 for a
    Claude name: there the pointer 58 458 / 20 000 went out, a local-lane 1.0 sent nothing; 1.0 for a local name);
    with its slot free it counts its own request (Neon: one count, the same density as a shared row gave)."""
    from ouroboros import model_concurrency

    route_fp = ce.route_fingerprint(provider="local", base_url="", model=model)
    monkeypatch.setattr(model_concurrency, "_chosen_cap", lambda: 1)
    counted = []
    _instance(monkeypatch, _exact(_uniform(counted, 1.45), window=80_000), window=80_000)
    env, core, task, _lines = _seeded(tmp_path, mark_lines=220, work=12_000)
    first = _start(env, core, task, route_fp, model=model)()
    before = len(counted)  # its sample, and the minimum view's exact count where the estimate refuses it
    assert before >= 1 and first.cold_sample[3] == pytest.approx(1.45, rel=0.01)
    queue = model_concurrency.built_in_route()
    with model_concurrency.model_call_slot(queue["usage_model"], True, route=queue) if busy else nullcontext():
        second = _start(env, core, dict(task, id="second-focus"), route_fp, model=model)()
    assert not _start_witnesses(tmp_path) and (len(counted) == before) == busy
    family = 4 / 2.7 if "claude" in model else 1.0
    assert second.projection("nano").calibration_ratio == pytest.approx(family if busy else 1.45, rel=0.01)
    assert (second.cold_sample is None) == busy
    ctx = SimpleNamespace(context_fit_plan=second, active_context_mode="nano", active_model=model,
                          messages=second.messages_for("nano"), tool_schemas=[], active_effort="", accumulated_usage={},
                          tools=SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, _accumulated_usage={})),
                          task_id="second-focus", round_idx=1)
    measured = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement  # its send's own price
    assert busy is False or measured.measurement_density == pytest.approx(family)  # a free one's: its view's size


def _walks(monkeypatch):
    """Each fit walk's ``refuse_by_estimate``: False is the minimum view walked again for its exact count."""
    walked, walk = [], context_fit._view_projections

    def spy(*args, **kwargs):
        walked.append(kwargs.get("refuse_by_estimate", True))
        return walk(*args, **kwargs)

    monkeypatch.setattr(context_fit, "_view_projections", spy)
    return walked


@pytest.mark.parametrize("answer", ["over", "busy", "inexact"])
def test_a_minimum_view_its_count_does_not_admit_keeps_the_pointer_rescue(routes, monkeypatch, tmp_path, answer):
    """Counted over the usable input, a busy slot, a server that cannot count it exactly: the refusal stands and the
    exact input source replaces the work, as before; the view is never counted twice, and a busy slot walks no view
    for a count it cannot open (Opus r11, 7: the walk came before the slot)."""
    from ouroboros import model_concurrency

    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    counted, density = [], (usable + 100) / view
    measure = _exact(_dense_first(counted, density, density * (1.02 if answer == "over" else 0.98)))
    if answer == "busy":  # a generation holds the owner's one slot by the time the view is counted
        tried = model_concurrency._attempt_measurement_slot
        monkeypatch.setattr(model_concurrency, "_chosen_cap", lambda: 1)
        monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot",
                            lambda *args, **kw: None if counted else tried(*args, **kw))
    _instance(monkeypatch, measure if answer != "inexact" else
              lambda payload, **kw: {**measure(payload, **kw), "input_is_exact": len(counted) == 1})
    walks = _walks(monkeypatch)
    plan = _start(env, core, task, local)()
    assert plan.projection("nano").user_content_json.startswith('"[Exact task input source]')
    assert len(counted) == (1 if answer == "busy" else 2)
    assert walks.count(False) == (0 if answer == "busy" else 1)


@pytest.mark.parametrize("admitted", [True, False], ids=["counted-whole", "pointer"])
def test_the_rescue_walks_are_passes_of_their_own(routes, monkeypatch, tmp_path, admitted):
    """Neon r11 (2): each rescue walks the refused start again by design; outside ``another_pass`` that read as host
    work done again on the same input, and every later start's Health Invariants carried a false INFO: HOST WORK
    BEYOND ONE PASS."""
    from ouroboros import context_health
    from ouroboros.context_timing import measured_sections, section_spans
    from ouroboros.transcript_prefix import _running_code

    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    density = (usable + 100) / view
    _instance(monkeypatch, _exact(_dense_first([], density, density * (0.98 if admitted else 1.02))))
    with measured_sections():
        plan = _start(env, core, task, local)()
        work = section_spans().get("work") or {}
    assert (plan.projection("nano").user_content_json is None) == admitted
    assert context_health._host_work_line([{"type": "context_memory_view", "code": _running_code(), "work": work}]) == ""


def test_a_count_that_raises_leaves_the_refusal_standing(routes, monkeypatch, tmp_path):
    """Opus r11 (2): the cold witness takes its count's error as advice; the view's count does too, so the start keeps
    the exact input pointer instead of failing with the instance's error."""
    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    counted, density = [], (usable + 100) / view
    measure = _exact(_dense_first(counted, density, density * 0.98))

    def flaky(payload, **kw):
        if counted:  # the witness was counted; the instance's next answer fails
            raise OSError("binding read failed")
        return measure(payload, **kw)

    _instance(monkeypatch, flaky)
    plan = _start(env, core, task, local)()
    assert plan.projection("nano").user_content_json.startswith('"[Exact task input source]')


@pytest.mark.parametrize("mode", ["low", "max"])
def test_a_local_low_or_max_start_asks_no_count_at_all(routes, monkeypatch, tmp_path, mode):
    """Opus r11 (4): the exact count prices owner-Nano's minimum view alone; my human's Low or Max on a local route
    keeps its refusal as before, never a start counted and sent whole in their stead. r36b: it takes no cold count
    either, so the density that refuses it here is the one its route's own sends filed."""
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS

    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    counted, density = [], (usable + 100) / view
    sendable = 80_000 - MAIN_REPLY_RESERVE_TOKENS  # what a Low or Max start can send on 80k: the size it asks at
    ce.record_token_density(tmp_path, "local-model", prompt_chars=sendable * 4, route_fp=local,
                            prompt_tokens=math.ceil(sendable * density), basis=ce.MAIN_DENSITY_BASIS,
                            view_kind="owner_turn", tokenizer=LOCAL_TOKENIZER)
    _instance(monkeypatch, _exact(_dense_first(counted, density, density * 0.9)))
    walks = _walks(monkeypatch)
    with pytest.raises(context_fit.MinimumViewUnfit):
        _start(env, core, task, local, mode=mode)()
    assert not counted and False not in walks  # neither a cold count nor one of its refused view


def test_a_refusal_of_the_frame_alone_counts_the_view_with_its_memory(routes, monkeypatch, tmp_path):
    """Neon r11 (3): a cold witness denser than the folded view can put the frame alone (identity, the knowledge index,
    the work) over the window, a refusal that drew no memory; r11 then asked no count and moved the work to its source
    inside the 20 000 / 15 000 guarantee. That view is now counted with its memory drawn, never without it (Opus r11, 4:
    a start without memory), and when the count fits it goes whole, work and memory together."""
    from ouroboros import context_input_selection as selection

    local, _remote, _foreign = routes
    env, core, task, lines = _seeded(tmp_path, mark_lines=50, work=12_000)
    refusals, rescue = [], selection.rescued_start
    monkeypatch.setattr(selection, "rescued_start", lambda *args, **kw: refusals.append(args[3]) or rescue(*args, **kw))
    counted = []
    _instance(monkeypatch, _exact(_dense_first(counted, 2.0, 1.2)))
    plan = _start(env, core, task, local)()
    assert not refusals[-1].memory_measured  # the frame alone was over the window by the witness's density
    assert plan.projection("nano").user_content_json is None and len(counted) == 2
    for request in (_flat(counted[1]["messages"]), _flat(plan.messages_for("nano"))):  # counted and sent alike
        assert json.loads(core.user_content_json) in request and all(line in request for line in lines)


def test_the_view_is_counted_with_the_nano_schemas_it_is_sent_with(routes, monkeypatch, tmp_path):
    """Opus r11 (4): beside Nano's resident tools the view's count carries Nano's selection, never Max's full set."""
    from ouroboros.tool_policy import NANO_RESIDENT_SCHEMA_NAMES

    local, _remote, _foreign = routes

    def schema(name):
        return {"type": "function", "function": {"name": name, "description": f"The {name} fixture tool.",
                                                 "parameters": {"type": "object", "properties": {}}}}

    tools = [schema("read_file"), schema("fixture_extra_tool")]
    assert "read_file" in NANO_RESIDENT_SCHEMA_NAMES and "fixture_extra_tool" not in NANO_RESIDENT_SCHEMA_NAMES
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path, tools=tools)
    counted, density = [], (usable + 100) / view
    _instance(monkeypatch, _exact(_dense_first(counted, density, density * 0.98)))
    plan = _start(env, core, task, local, tools=tools)()
    assert plan.projection("nano").user_content_json is None and len(counted) == 2
    assert [tool["function"]["name"] for tool in counted[1]["tools"]] == ["read_file"]


def _counted_just_under(counted, witness, usable):
    """The cold witness at ``witness`` density over the estimator's characters; the planner's count of the refused view
    just under ``usable``; every later request at that view's own density, so its send, which adds the round's own
    lines (facts, notices, the clock line), is over ``usable``."""
    density = []

    def tokens(payload):
        counted.append(payload)
        chars = context.estimate_context_prompt_tokens(payload["messages"], payload.get("tools") or [],
                                                       provider="local", chars=True)
        if len(counted) == 2:
            density.append((usable - 20) / chars)
        return math.ceil(chars * density[0]) if density else math.ceil(chars / 4 * witness)
    return tokens


def _task_tools(env, task):
    """The task's tool registry bound to its context, as a worker binds it."""
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    registry = ToolRegistry(env.repo_dir, env.drive_root)
    registry.set_context(ToolContext(
        repo_dir=env.repo_dir, drive_root=env.drive_root, task_id=task["id"], current_chat_id=1,
        current_task_type="task", task_metadata=dict(task.get("metadata") or {}), is_direct_chat=False))
    return registry


def _served_task(env, task, monkeypatch, answer=None):
    """A stub local server that answers whatever reaches it and generates nothing, beside the task's tools: ``(its
    client, the registry, what was sent)``. ``answer(sent)``: the choice it returns to the request it has just
    received, the last of ``sent`` (a tool call, say); without one, "Reply."."""
    from ouroboros import context_health
    from ouroboros.llm import LLMClient

    sent, llm = [], LLMClient(api_key="unused")

    def create(**candidate):
        sent.append(candidate)
        reply = {"choices": [answer(sent) if answer else {"message": {"role": "assistant", "content": "Reply."}}],
                 "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
        return SimpleNamespace(model_dump=lambda: json.loads(json.dumps(reply)))

    completions = SimpleNamespace(create=create)
    client = SimpleNamespace(base_url="http://127.0.0.1:1/v1", chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(llm, "_get_local_client", lambda: client)  # the SDK names its server, as a live one does
    monkeypatch.setattr(context_health, "_stray_server_note", lambda *_args: "")
    return llm, _task_tools(env, task), sent


def _first_round(env, task, plan, monkeypatch):
    """The plan's first Main round as the capacity lane runs the product's own (``first_round``), sent at the effort
    its start was planned for, as a task's own first round is (``agent._prepare_task_context`` plans at the effort
    ``run_llm_loop`` then sends at; a count is its own request's alone, effort included): a stub server answers
    whatever reaches it and generates nothing. Returns its answer, the passes' checkpoints, what was sent and the
    round's context."""
    from ouroboros import agent_dispatch
    from scripts.nano_reference_capacity import first_round

    llm, registry, sent = _served_task(env, task, monkeypatch)
    monkeypatch.setattr(agent_dispatch, "_initial_effort_for", lambda *_args: plan.start_reasoning_effort)
    call, message, passes = first_round(llm, registry, registry._ctx, plan, [], task, env.drive_root)
    return message, passes, sent, call


@pytest.mark.parametrize(("tokenizer", "role"), [
    ("uniform", "main"), ("cyrillic", "main"), ("uniform", "lead"),
], ids=["uniform", "cyrillic", "room-lead"])
def test_the_local_limit_named_holds_at_both_tokenizers_without_a_new_count(routes, monkeypatch, tmp_path, tokenizer, role):
    """The original minimum count includes the memory the sample underprices. Changing just the limit to the number
    in the notice must admit the first actual request to the same stub server, without a recovery pass or pointer."""
    from ouroboros import context_start_advice, response_limits
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from ouroboros.host_notice import notice_line
    from tests._shared import saved_settings

    local, _, _ = routes
    def room_choice(_env, task):
        task["metadata"] = {"lead": {"source": "room", "model": MODEL, "use_local": True}}

    if role == "lead":
        saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL="openai::cloud-main", USE_LOCAL_MAIN=False,
                       OUROBOROS_MODEL_CONTEXT_WINDOWS={"main": 20_000})
    env, core, task, _ = _seeded(tmp_path, mark_lines=1_800, shape=room_choice if role == "lead" else None)
    counted, observed, route_reads = [], [], []
    count = _uniform(counted, 1.5) if tokenizer == "uniform" else _cyrillic_dense(counted)
    assert core.section_task_id == task["id"] and core.section_root

    def start(window):
        _instance(monkeypatch, _exact(count, window=window), window=window)
        evidence = ce.CapabilityEvidence(window, "confirmed", ce.SOURCE_LOCAL_HEALTH, local, model=MODEL, provider="local",
                                         ts=ce.utc_now_iso(), window_instance_id="7")

        def resolve(task, *, allow_fetch):
            route_reads.append(allow_fetch)
            if role == "lead":
                route, settings = context_fit._context_route(task)
                assert (route["model_role"], route["provider"], route["model"]) == ("lead", "local", MODEL)
                return route, response_limits.apply_context_role_window(evidence, route, settings)
            return {"model": MODEL, "provider": "local", "use_local": True}, evidence

        return build_context_fit_plan(env, core, task, preferred_mode="nano", tool_schemas=[], reasoning_effort="medium",
                                      route_resolver=resolve)

    def snapshot():
        return (len(counted), len(route_reads),
                sorted((p, p.stat().st_size, p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()))

    advise = context_start_advice.advise

    def watched(*args, **kwargs):
        before = snapshot()
        advise(*args, **kwargs)
        observed.append(before == snapshot())

    monkeypatch.setattr(context_start_advice, "advise", watched)
    with pytest.raises(context_fit.MinimumViewUnfit) as refused:
        start(20_000)
    unfit = refused.value
    assert unfit.memory_measured and unfit.response_reserve_tokens == 5_000
    text, usage, _ = _context_capacity_terminal(unfit)
    row = usage["host_notice_row"]
    displayed = row["notice"]["values"]["need"]
    assert displayed in text and displayed in row["text"]
    rendered = notice_line(row, "en")
    assert row["notice"]["step"] == "retry_local_context" and "Settings › Models › Local model" in rendered
    assert "Settings › Models › Main" not in rendered
    assert observed == [True] and len(counted) >= 2  # original sample and minimum; no extra count or write in the forecast
    named = int(displayed.replace(",", ""))
    plan = start(named)
    assert plan.window_record.total.tokens == named > 20_000 and plan.output_reserve_tokens > 5_000
    assert (plan.model, plan.provider, plan.model_role) == (MODEL, "local", role)
    before_send = len(counted)
    message, passes, sent, _ = _first_round(env, task, plan, monkeypatch)
    assert len(sent) == 1 and message["content"] == "Reply." and not passes
    prompt = _flat(sent[0]["messages"])
    assert "[CONTEXT_FACTS]" in prompt and "[Exact task input source]" not in prompt
    assert json.loads(core.user_content_json) in prompt
    assert any(payload["messages"] == sent[0]["messages"] for payload in counted[before_send:]), "counted the actual first input"


@pytest.mark.parametrize(("mode", "evidence", "small"), [
    pytest.param("low", "witnesses", False, id="low-witnesses"),
    pytest.param("low", "cold", False, id="low-cold"),
    pytest.param("nano", "no_exact_count", False, id="nano-no_exact_count"),
    pytest.param("nano", "no_exact_count", True, id="nano-small-refusal"),
])
def test_retry_of_main_role_does_not_resize_the_builtin_serving_buffer(routes, monkeypatch, tmp_path, mode, evidence, small):
    """An 80k Main role is independent of the loaded 262,144 buffer. An editable role window keeps its 65,536 output
    ceiling, including when a larger role window enters another density band. With no witnesses: diagnosis only.
    In Nano the sender can allocate a reply against the larger buffer even when the first request gets no exact count;
    the advised role window must still hold that request at admission. For a small protected input, one extra
    envelope at the refusal's Nano reserve was not enough to reach that first request's much larger reply."""
    from dataclasses import asdict
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from ouroboros.context_window import WindowLimit
    from ouroboros.response_limits import apply_context_role_window
    from tests import _memory_view_synthetic as syn
    from ouroboros.memory_view_job import canonical_view

    local, _, _ = routes
    env, core, task, _ = _seeded(tmp_path, mark_lines=0)
    initial, owner_chars, fixed_chars = (30_000, 24_000, 72_000) if small else (80_000, 86_000, 236_000)
    words = {**syn.spoken(1, "human", owner_chars), "owner_side": True, "immune": True}
    # Use only the relevant protected input, without _seeded's optional host sections or knowledge index.
    core = context_fit.ContextCore(base_prompt="SYSTEM", bible_md="BIBLE", body_map="# Architecture", development_md="",
        semi_stable_text="f" * fixed_chars, dynamic_text="", user_content_json=core.user_content_json,
        memory_view=canonical_view(syn.snapshot(room_facts=syn.room("1", lane1=[words]))))
    physical = 262_144
    measure = _exact(_uniform([], 1.0), window=physical) if mode == "low" else lambda *_a, **_kw: {"supported": False}
    _instance(monkeypatch, measure, window=physical)
    if mode == "nano":
        _one_notice(monkeypatch)  # this case is about the sender's estimated reply, not native paging
    limit = WindowLimit(physical, "total", ce.SOURCE_LOCAL_HEALTH, ce.utc_now_iso(), instance_id="7")
    observed = ce.CapabilityEvidence(physical, "confirmed", ce.SOURCE_LOCAL_HEALTH, local, model=MODEL,
        provider="local", ts=limit.observed_at, window_instance_id="7", server_window=asdict(limit),
        density_scope=LOCAL_TOKENIZER)
    if evidence != "cold":
        samples = ((22_000, 1.0), (45_000, 1.0)) if small else ((33_000, 1.5), (130_000, 1.0))
        for raw, ratio in samples:
            ce.record_token_density(tmp_path, "local-model", prompt_chars=raw * 4, prompt_tokens=int(raw * ratio),
                                    route_fp=local, basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn",
                                    tokenizer=LOCAL_TOKENIZER)
    route = {"provider": "local", "model": MODEL, "use_local": True, "model_role": "main"}

    def start(window):
        settings = {"OUROBOROS_MODEL": MODEL, "USE_LOCAL_MAIN": True, "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"main": window}}
        return build_context_fit_plan(env, core, task, preferred_mode=mode, tool_schemas=[], reasoning_effort="medium",
            route_resolver=lambda *_a, **_kw: (route, apply_context_role_window(observed, route, settings)))

    with pytest.raises(context_fit.MinimumViewUnfit) as raised:
        start(initial)
    unfit = raised.value
    assert unfit.memory_measured and unfit.window["source"] == ce.SOURCE_USER_SETTING
    if evidence == "cold":
        assert unfit.retry_limit_tokens is None
        return
    row = _context_capacity_terminal(unfit)[1]["host_notice_row"]
    assert row["notice"]["step"] == "retry_main_window"
    window = int(row["notice"]["values"]["need"].replace(",", ""))
    plan = start(window)
    assert (initial if small else 115_000) < window < physical and plan.window_record.total.tokens == window
    assert plan.output_reserve_tokens == 65_536 and plan.window_record.contradicted_by.tokens == physical
    message, passes, sent, _ = _first_round(env, task, plan, monkeypatch)
    assert message["content"] == "Reply." and len(sent) == 1 and not passes
    if mode == "nano":
        assert sent[0]["max_tokens"] == 65_536
        assert window >= unfit.estimated_input_tokens + sent[0]["max_tokens"]
    if small:
        assert unfit.alternate_start_input and unfit.response_reserve_tokens < sent[0]["max_tokens"]
        assert "[Exact task input source]" not in _flat(sent[0]["messages"])


INTERRUPTED = ('- Interrupted project work "Fixture work" (fixturework001) in "Fixture project", 1 minute ago: '
               "provider_unavailable; project room answer unknown; Continue open (provider_unavailable); "
               "get_task_result(task_id='fixturework001')")


def _own_wake(completed=0, binding="bound"):
    """``_seeded``'s task as an own-clock wake (Astra r17, her probe ``wake_source.py``): the previous work's text and
    an observation of one interrupted project work line and ``completed`` finished tasks, its source and forms bound
    by their producer (``consciousness_wake.bind_wake_observation``); ``binding``: ``unbound`` when the source could not
    be stored, ``missing`` when it was moved aside after binding."""
    from contextlib import nullcontext
    from unittest.mock import patch

    from ouroboros import chat_chain
    from ouroboros.consciousness_wake import WakeObservation, bind_wake_observation, wake_task_metadata

    def shape(env, task):
        events = (("interrupted_project_turn", None, INTERRUPTED),
                  *(("task_terminal", None, f"- Completed task small-{i}: synthetic.") for i in range(completed)))
        observation = WakeObservation(trigger="", outstanding=(), gaps=(), captured_at="2026-11-04T00:00:00+00:00",
                                      window={"lower": 0, "upper": 1, "basis": "fixture"}, events=events)
        work = task["text"]

        def render(text):
            return "[Wake-up · heartbeat] Previous work:\n" + work + "\n\n" + text

        task.update(metadata=wake_task_metadata("act", "heartbeat"), text=render(observation.full_text()))
        unstored = patch.object(chat_chain, "retain_memory_source", side_effect=OSError("fixture store unavailable"))
        with unstored if binding == "unbound" else nullcontext():
            bind_wake_observation(env.drive_root, task, observation, render)
        if binding == "missing":
            from tests._source_store_helpers import delete_retained_source

            source = task["metadata"]["wake_observation"]["source"]
            delete_retained_source(env.drive_root, task["id"], source)

    return shape


@pytest.mark.parametrize("completed,binding,start", [
    (None, None, "whole"), (0, "bound", "pointer"), (40, "bound", "projection"), (130, "missing", "pointer"),
    (0, "unbound", "pointer")], ids=["ordinary", "wake-pointer", "wake-projection", "wake-source-gone", "wake-unstored"])
def test_only_an_ordinary_local_nano_start_is_counted_an_own_wake_keeps_its_own_rescue(
        routes, monkeypatch, tmp_path, completed, binding, start):
    """Owner 02.12 (r19, Astra r17/r18 at the seam of the two rescues): an own-clock wake keeps #4662's deliveries as
    the development branch has them. Its local Nano start asks no exact count of its minimum view, so it holds no
    receipt and its refused whole input is rescued in #4662's order (the wake's projection where it fits, else the
    exact input pointer with the interruption line, else their count where the source does not verify), and its round
    never takes the send-time pointer. An ordinary start beside the same instance is counted once, goes whole and its
    refused first send goes out on the exact input pointer. r20: the wake's estimate is its route's accumulated
    density (it creates no cold sample), here the one the ordinary start's cold sample measures."""
    from ouroboros import context_measurement
    from ouroboros.context_input_selection import EXACT_VIEW_KEY

    local, _remote, _foreign = routes
    shape = None if completed is None else _own_wake(completed, binding)
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path, shape=shape)
    asked, count = [], context_measurement.exact_view_fits
    monkeypatch.setattr(context_measurement, "exact_view_fits", lambda *args, **kw: asked.append(1) or count(*args, **kw))
    witness = (usable + 100) / view
    if shape:  # its send counts a little under the density its route accumulated
        _accumulated(tmp_path, local, witness)
    tokens = _uniform([], witness * 0.98) if shape else _counted_just_under([], witness, usable)
    _instance(monkeypatch, _exact(tokens, window=80_000), window=80_000)
    plan = _start(env, core, task, local)()
    shown, wake = plan.projection("nano").user_content_json, (task.get("metadata") or {}).get("wake_observation") or {}
    form = ("whole" if shown is None else "projection" if json.loads(shown) == wake.get("projection_text")
            else "pointer" if json.loads(shown).startswith("[Exact task input source]") else "other")
    assert form == start and len(asked) == (completed is None)
    assert bool((plan.projection("nano").memory_facts or {}).get(EXACT_VIEW_KEY)) == (completed is None)
    if completed is not None:  # the line from the verified source, else their count
        note = INTERRUPTED if binding == "bound" else "named by this wake's observation: 1, each a line starting"
        assert json.loads(shown).count(note) == 1
    message, passes, sent, _call = _first_round(env, task, plan, monkeypatch)
    assert len(sent) == 1 and message["content"] == "Reply."
    assert ("task_input_by_source" in passes) == (completed is None)


def _cyrillic_whole(counted):
    """A tokenizer that spends a whole token on a Cyrillic letter (chars/4 prices it at a quarter) and a quarter on
    any other character: a gibberish memory is far denser than a long English input beside it."""
    def tokens(payload):
        counted.append(payload)
        text = _flat(payload["messages"])
        return (len(text) + 3 * sum("а" <= ch <= "я" or "А" <= ch <= "Я" or ch in "ёЁ" for ch in text)) // 4
    return tokens


@pytest.mark.parametrize("wake", [True, False], ids=["own-wake", "ordinary"])
def test_a_cold_own_wake_counts_no_sample_and_sends_its_whole_input_as_the_development_branch_does(
        routes, monkeypatch, tmp_path, wake):
    """Owner 02.12 (r20, Astra r19): a cold local start's count samples its story and room up to what it can send.
    That sample's density priced an own wake's request of another make-up (a long English input beside a dense
    memory), so its minimum view seemed unfit and the exact input pointer went out (Gemma 80 000: 52 628 tokens,
    reply 20 000) where the development branch sent the whole input after its passes (67 449, reply 8 192). An own
    wake now creates no sample and plans on what its route accumulated (here nothing: cold); an ordinary start beside
    the same instance is still counted, and its exact admission sends it whole with the reply its count left."""
    local, _remote, _foreign = routes
    env, core, task, _lines = _seeded(tmp_path, mark_lines=600, notes=20, work=10_000,
                                      shape=_own_wake() if wake else None)
    _instance(monkeypatch, _exact(_cyrillic_whole([]), window=80_000), window=80_000)
    plan = _start(env, core, task, local)()
    message, passes, sent, _call = _first_round(env, task, plan, monkeypatch)
    assert len(sent) == 1 and message["content"] == "Reply."
    assert json.loads(core.user_content_json) in _flat(sent[0]["messages"])  # the whole input, in the sent request
    assert not [kind for kind in passes if "by_source" in kind]
    assert (sent[0]["max_tokens"] == 8_192) == wake  # the reserve after the round's passes; else the count's room
    assert (plan.cold_sample is None) == wake  # an ordinary start's count is its own; a wake takes none
    assert {row["source"] for row in _start_witnesses(tmp_path)} <= {"dispatch_usage"}  # only a send files
    assert (plan.projection("nano").calibration_ratio == 1.0) == wake


@pytest.mark.parametrize("wake", [True, False], ids=["own-wake", "ordinary"])
def test_a_cold_own_wake_under_a_configured_claude_name_prices_its_start_as_the_development_branch_does(
        routes, monkeypatch, tmp_path, wake):
    """Owner 02.12 (r21, Astra r20): a local route carries the configured model's name (Main set to a Claude model,
    local Main on, an empty Consciousness slot following it). With nothing measured, the development branch prices an
    own wake by that name's family estimate (4 / 2.7), so the whole input does not fit, and the exact input pointer
    goes out with a 20 000 reply; r20 priced it at the lane's 1.0, planned the whole input and sent nothing (two
    attempts over the usable input). The start, the round and a rebind resolve an own wake's density under the
    configured name, its route's measurements first; an ordinary start takes its own cold count."""
    local = ce.route_fingerprint(provider="local", base_url="", model="anthropic/claude-opus-5.5")
    env, core, task, _lines = _seeded(tmp_path, mark_lines=220, work=12_000, shape=_own_wake() if wake else None)
    _instance(monkeypatch, _exact(_uniform([], 1.45), window=80_000), window=80_000)
    plan = _start(env, core, task, local, model="anthropic/claude-opus-5.5")()
    message, passes, sent, _call = _first_round(env, task, plan, monkeypatch)
    assert len(sent) == 1 and message["content"] == "Reply."
    if wake:  # the readable pointer with the reply #4662's round leaves it, as on the development branch
        assert "[Exact task input source]" in _flat(sent[0]["messages"]) and sent[0]["max_tokens"] == 20_000
    sample = plan.cold_sample
    density = sample and sample[3]
    assert (sample is None) == wake  # an ordinary start's cold count prices it; a wake's start takes none
    assert plan.projection("nano").calibration_ratio == pytest.approx(4 / 2.7 if wake else density)


@pytest.mark.parametrize("window,estimate,density", [(80_000, 45_000, 1.4895), (128_000, 64_965, 1.4689)],
                         ids=["same-window", "from-128k"])
def test_an_accepted_wakes_density_crosses_its_routes_new_spelling_as_on_the_development_branch(
        routes, monkeypatch, tmp_path, window, estimate, density):
    """Owner 02.12 (r22, Astra r21): an own wake reads and files its density as the development branch does. A settled
    own wake keeps its measured tokenizer even if the local route's label changes. Reuse follows the same live
    launch; the suffix is neither proof of that launch nor a way to identify a cloud tokenizer."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_anchor import record_input_anchor

    old, new = (ce.route_fingerprint(provider="local", base_url="", model=spelled) for spelled in (ASTRA + " (local)",
                                                                                                    ASTRA))
    env, core, task, _lines = _seeded(tmp_path, mark_lines=220, work=12_000, shape=_own_wake())
    _instance(monkeypatch, _exact(_uniform([], 1.45), window=80_000), window=80_000)
    prior = _start(env, core, task, old, model=ASTRA + " (local)", window=window)()  # the settled wake, before it
    record_input_anchor({"_last_round_cache_usage": {"prompt_tokens": round(estimate * density), "provider": "local"}},
                        prior, round_idx=1, estimate_tokens=estimate, candidate=SimpleNamespace(density_scope=LOCAL_TOKENIZER))
    plan = _start(env, core, task, new, model=ASTRA)()
    message, passes, sent, _call = _first_round(env, task, plan, monkeypatch)
    assert len(sent) == 1 and message["content"] == "Reply."
    # the development branch's delivery: the readable pointer and the reply its round leaves
    head = "[Exact task input source]\nThe complete original user input"
    row = next(row["content"] for row in sent[0]["messages"] if head in str(row["content"]))
    source = json.loads(row[row.index(head):].split("\n\n")[0].rsplit("\n", 1)[1])  # the wake's line follows
    assert read_actor_source_bytes(env.drive_root, task["id"], source) == core.user_content_json.encode()
    assert sent[0]["max_tokens"] == 20_000
    filed = {key for key, entry in ce._read(tmp_path)["token_density"].items()
             if any(pair.get("source") == "dispatch_usage" and pair.get("route_fp") == old for pair in entry["pairs"])}
    assert filed == {LOCAL_TOKENIZER} and plan.cold_sample is None
    accepted = round(estimate * density) / estimate  # the settled request's own density, before the update
    assert plan.projection("nano").calibration_ratio == pytest.approx(accepted)
    # The same alias and port are not evidence of the same tokenizer across a serving-process restart.
    restarted = owned_scope({**OWNED, "process_id": 8, "density_binding": {
        **OWNED["density_binding"], "pid": 8, "fingerprint": {"start_time": "next launch"}}})
    assert restarted and restarted != LOCAL_TOKENIZER
    assert ce.resolve_main_token_density(tmp_path, new, ASTRA, estimate_tokens=estimate,
        view_kind="own_wake", tokenizer=restarted) == (1.0, "cold_estimate")


GEMMA_RECEIPTS = ((45_634, 67_973), (49_083, 59_380))  # two accepted local own wakes (estimate, real) Astra replays


def _review_world(monkeypatch, tmp_path, model, start, *, local_seat=False):
    """A plan seat on the cloud (or ``local_seat``) with a 128 000 window, both settled-attempt density writers (under
    ``model``, or the ``name`` a send's route is configured under) and a controlled clock."""
    import socket
    from datetime import timedelta

    from ouroboros import context_anchor, reviewer_window
    from ouroboros.tools.plan_review_runtime import plan_slot_fit
    from tests.test_context_anchor import _plan

    clock = [start]
    monkeypatch.setattr(ce, "utc_now", lambda: clock[0])
    monkeypatch.setattr(ce, "utc_now_iso", lambda: clock[0].isoformat())
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(socket.socket, "connect", lambda *_args: pytest.fail("offline"))
    fps = {provider: ce.route_fingerprint(provider=provider, base_url="", model=model) for provider in ("openrouter",
                                                                                                         "local")}
    cloud = target_scope({"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "resolved_model": model})
    scopes = {"openrouter": cloud, "local": LOCAL_TOKENIZER}
    monkeypatch.setattr(reviewer_window, "reviewer_context_window", lambda _model, **binding:
        reviewer_window.SizedWindow(128_000, density_scope=LOCAL_TOKENIZER if binding.get("use_local") else cloud,
                                   use_local=binding.get("use_local")))

    def at(hours, minutes=0, seconds=0):
        clock[0] = start + timedelta(hours=hours, minutes=minutes, seconds=seconds)

    def settled(provider, view, estimate, real, name=model):  # the attempt's own witness, then its accepted
        route_fp = ce.route_fingerprint(provider=provider, base_url="", model=name)  # request's anchor, under ``name``
        physical = SimpleNamespace(view_kind=view, route_fp=route_fp, window_witness_bound=True,
                                   window_observation_fp=route_fp, first_contact_plan=None,
                                   response_reserve_tokens=8_192)
        request = SimpleNamespace(provider=provider, model="local-model" if provider == "local" else name,
                                  prompt_tokens_bounded_estimate=estimate, prompt_tokens_estimate=estimate,
                                  density_scope=scopes[provider],
                                  physical_context=physical, drive_root=str(tmp_path), max_completion_tokens=8_192)
        usage = {"prompt_tokens": real, "completion_tokens": 1, "provider": provider}
        if provider == "local":
            usage["_density_route_confirmed"] = True
        ce.observe_token_density(request, usage, drive_root_resolver=lambda _root: tmp_path)
        plan = replace(_plan(model=name, provider=provider, window=80_000 if provider == "local" else 128_000),
                       view_kind=view, route_fp=route_fp, window_witness_bound=True, density_scope=scopes[provider])
        context_anchor.record_input_anchor({"_last_round_cache_usage": usage}, plan, round_idx=1,
                                           estimate_tokens=estimate, candidate=request)

    def admitted(chars, use_local=local_seat):
        seat = SimpleNamespace(slot_id="packet", model=model, effort="high", use_local=use_local, retrieves=False)
        return bool(plan_slot_fit([seat], prompt_chars=chars, slot_prompt_chars={"packet": chars})[0])

    return SimpleNamespace(at=at, settled=settled, fps=fps, scopes=scopes, admitted=admitted,
        bucket=lambda provider: ce._read(tmp_path).get("token_density", {}).get(scopes[provider], {}))


@pytest.mark.parametrize("scenario", ["r22-wakes", "r23-equal", "r23-lower", "r23-return", "r24-cross"])
def test_128k_cloud_reviewer_stays_on_its_own_evidence_after_local_wakes(routes, monkeypatch, tmp_path, scenario):
    """#4912, five #4528 histories through both writers and real plan fit, including genuinely dense cloud counts."""
    from datetime import datetime, timezone

    model = "qwen/qwen3.5-9b" if scenario in ("r23-return", "r24-cross") else "google/gemini-4-hydrogen"
    world = _review_world(monkeypatch, tmp_path, model, datetime(2026, 8, 1, tzinfo=timezone.utc))

    def wakes(hours, count=5):  # local own wakes a minute apart, alternating her two receipts
        for minute in range(1, count + 1):
            world.at(hours, minute)
            world.settled("local", "own_wake", *GEMMA_RECEIPTS[(minute - 1) % 2])

    if scenario == "r22-wakes":  # there: a 60 000-token packet admitted at 61 381
        world.settled("openrouter", "own_wake", 50_000, 48_000)
        assert world.admitted(280_000)
        cloud_before = world.bucket("openrouter")
        wakes(0)
        assert world.bucket("openrouter") == cloud_before
        assert not world.admitted(280_000, use_local=True)
        chars, admitted, expected = 280_000, True, 0.96
    elif scenario in ("r23-equal", "r23-lower"):  # there: admitted at 61 381 once the first five receipts expired
        for receipt in range(5):
            world.at(7 * receipt)
            world.settled("openrouter", "own_wake", 50_000, 48_000)
        wakes(48)
        world.at(89 * 24)
        world.settled("openrouter", "own_wake", 50_000, 48_000 if scenario == "r23-equal" else 45_500)
        wakes(89 * 24)
        world.at(90 * 24 + 28, 0, 1)
        chars, admitted, expected = 280_000, True, 0.96 if scenario == "r23-equal" else 0.91
    elif scenario == "r23-return":  # there: a 70 000 estimate refused at 61 381 after the lighter receipt
        world.settled("openrouter", "own_wake", 48_779, 69_418)
        wakes(0, 4)
        world.at(0, 5)
        world.settled("openrouter", "own_wake", 48_779, 46_852)
        chars, admitted, expected = 280_000, False, 69_418 / 48_779
    else:  # r24-cross, there: refused at 56 798 while the denser owner turn lives, at 61 381 once it expired
        world.settled("openrouter", "owner_turn", 48_779, 78_520)
        world.at(88 * 24)
        world.settled("openrouter", "own_wake", 48_779, 69_418)
        wakes(88 * 24)
        for turn in range(4):
            world.at(89 * 24 + 7 * turn)
            world.settled("openrouter", "owner_turn", 48_779, 46_852)
        assert not world.admitted(280_000)
        world.at(90 * 24, 0, 1)
        chars, admitted, expected = 280_000, False, 69_418 / 48_779  # the other dense cloud view is still fresh
    ce._DENSITY_MEMO.clear()  # restart the worker's memo, not the verified serving launch
    assert world.admitted(chars) is admitted
    assert ce.resolve_review_token_density(tmp_path, model, tokenizer=world.scopes["openrouter"]) == pytest.approx(
        (expected * ce.MEASURED_DENSITY_SAFETY_FACTOR, "measured"))
    if scenario == "r22-wakes":
        world.at(90 * 24, 0, 1)
        assert not world.admitted(280_000)  # fresh local rows cannot replace the expired cloud row
        assert ce.resolve_review_token_density(tmp_path, model, tokenizer=LOCAL_TOKENIZER)[1] == "measured"


def test_each_tokenizer_retains_its_own_five_witnesses(routes, monkeypatch, tmp_path):
    """A write retains the five for its own tokenizer/view without changing another tokenizer's bucket."""
    import random
    from datetime import datetime, timezone

    model, rng, minutes = "google/gemini-4-hydrogen", random.Random(4528), 0
    world = _review_world(monkeypatch, tmp_path, model, datetime(2026, 8, 1, tzinfo=timezone.utc))

    def density(row):
        return ce._density_of(row["prompt_chars"], row["prompt_tokens"])

    def fresh(rows):
        return [row for row in rows if ce._age_seconds(row["observed_at"]) < ce._TOKEN_DENSITY_TTL_SEC]

    def kept(rows, view):  # the development branch's retention of the written view; the other views as stored
        mine = [row for row in rows if row["view_kind"] == view]
        order = sorted(range(len(mine)), key=lambda i: (*ce._density_recency_key(mine[i]), i), reverse=True)
        top = max(order, key=lambda i: density(mine[i]))
        return [row for row in rows if row["view_kind"] != view] + [mine[i] for i in [top, *[i for i in order
                                                                                             if i != top][:4]]]

    for _ in range(160):
        minutes += rng.choice((1, 60, 7 * 60, 24 * 60, 30 * 24 * 60, 91 * 24 * 60))  # some writes outlive the TTL
        world.at(0, minutes)
        provider, view = rng.choice((("local", "own_wake"), ("openrouter", "own_wake"), ("openrouter", "owner_turn")))
        before, estimate = world.bucket(provider).get("pairs", []), rng.randint(30_000, 90_000)
        other = "openrouter" if provider == "local" else "local"
        neighbor = world.bucket(other).get("pairs", [])
        world.settled(provider, view, estimate, int(estimate * rng.choice((0.9, 1.21, 1.4895, 1.6))))
        after = world.bucket(provider).get("pairs", [])
        assert fresh(world.bucket(other).get("pairs", [])) == fresh(neighbor)
        new = [row for row in after if row not in before]
        assert len(new) <= 1 and after == (kept(fresh(before) + new, view) if new else before)
        live = fresh(after)
        assert ce.resolve_review_token_density(tmp_path, model, tokenizer=world.scopes[provider]) == pytest.approx(
            (max(map(density, live)) * ce.MEASURED_DENSITY_SAFETY_FACTOR, "measured") if live
            else (ce.COLD_START_TOKEN_DENSITY, "cold_conservative"))


@pytest.mark.parametrize("answer", ["confirmed", "unobserved", "switched"])
def test_physical_settlement_and_anchor_share_the_serving_scope(tmp_path, monkeypatch, answer):
    from ouroboros import context_anchor, usage_accounting as ua
    from tests.test_context_anchor import _plan

    model = ASTRA
    tokenizer = target_scope({"provider": "claudexor", "source": "codex", "resolved_model": model.partition("=")[2]})
    fp = ce.route_fingerprint(provider="claudexor", model=model, options={"source_id": "codex",
        "credential_profile_id": "account-a", "account_fingerprint": "verified"})
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    request = ua.AttemptRequest(model=model, provider="claudexor", reservation_usd=0.0, density_scope=tokenizer,
                                drive_root=tmp_path, task_id="settled-density", prompt_tokens_bounded_estimate=40_000)
    counts = {"prompt_tokens": 50_000, "completion_tokens": 1, "provider": "claudexor"}
    proof = {"_density_route_confirmed": True} if answer == "confirmed" else (
        {"claudexor": {"served_other_model": True}} if answer == "switched" else {})
    ua.execute_physical_attempt(request, lambda: {"choices": [{"message": {"content": "OK"}}]},
                                extractor=lambda _reply: ({**counts, **proof}, 0.0, True))
    capture = ua.last_physical_attempt_capture()
    assert capture.state == "settled" and capture.density_scope == (tokenizer if answer == "confirmed" else "")
    logical = {"_last_round_cache_usage": counts, "_model_route": {"source": "codex", "model": model.partition("=")[2],
               "credentialProfileId": "account-a", "accountFingerprint": "verified"}}
    plan = replace(_plan(model=model, provider="claudexor", window=128_000), view_kind="owner_turn",
                   route_fp=fp, density_scope=tokenizer, account_pin="account-a")
    context_anchor.record_input_anchor(logical, plan, round_idx=1, estimate_tokens=40_000, candidate=capture)
    pairs = ce._read(tmp_path).get("token_density", {}).get(tokenizer, {}).get("pairs", [])
    assert {p["route_fp"] for p in pairs} == ({"", fp} if answer == "confirmed" else set())
    density = ce.resolve_main_token_density(tmp_path, fp, model, estimate_tokens=40_000,
                                             view_kind="owner_turn", tokenizer=tokenizer)
    assert density == ((1.25, "fresh_route_usage") if answer == "confirmed" else (1.0, "cold_estimate"))
    assert context_anchor.main_input_anchor(logical, replace(plan, density_scope="tokenizer-v1:owned:changed"))[0] is None


def _refused_child(monkeypatch, root, route_fp, mark_lines, notes, book):
    """A delegated child (``delegation_role``: subagent) on the built-in lane with an 80 000 window, its Low start
    planned on a lighter parent's turn on its route (0.75 per estimator token, as the development branch reads a
    child's density), its instance counting every request at 1.25, through its first round. ``book``: the task
    requires the development handbook. Returns what was sent, the captured core and plan, and the memory's last lines."""
    from ouroboros import config

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})

    def child(_env, task):
        task["delegation_role"] = "subagent"
        if book:
            task["task_contract"] = {"context_requires_development": True}

    env, core, task, lines = _seeded(root, mark_lines=mark_lines, notes=notes, shape=child)
    _instance(monkeypatch, _exact(_uniform([], 1.25), window=80_000), window=80_000)
    size = _start(env, core, task, route_fp, mode="low")().projection("low").estimated_tokens
    ce.record_token_density(root, "local-model", prompt_chars=size * 4, prompt_tokens=int(size * 0.75), route_fp=route_fp,
                            basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn", tokenizer=LOCAL_TOKENIZER)
    plan = _start(env, core, task, route_fp, mode="low")()
    _message, _passes, sent, _call = _first_round(env, task, plan, monkeypatch)
    return sent, core, plan, lines


@pytest.mark.parametrize("mark_lines,notes", [(240, 80), (300, 100)], ids=["mark-240", "mark-300"])
@pytest.mark.parametrize("book", [False, True], ids=["no-book", "required-book"])
def test_a_child_its_stub_instance_refused_sheds_in_that_counts_units(routes, monkeypatch, tmp_path,
                                                                      mark_lines, notes, book):
    """Astra r39's first child (240 and 300 lines of a mark after a lighter parent), on a stub instance that counts
    every request at 1.25 tokens per estimator token (``_uniform``) while the parent's density says 0.75: planned at the
    parent's density, its request is counted at 83 400 against 80 000 and refused before dispatch. The current recovery
    pass measures at that count over the same request's estimate (``refused_request_density``), so it sheds what the
    refusal asks in the count's own units and keeps more of the child's room than the same recovery measured at the
    parent's density, which sheds that excess 1.25 / 0.75 times over (here every chronicle note but one). On this stub
    the shed leaves the request under 80 000 - 20 000, so one send carries the child's whole input and its required
    handbook where the task requires one. That last part is the stub's: on the reference tokenizer a child whose task
    requires a handbook short enough to fit near 80 000 can end its recovery with nothing sent at these sizes (a known
    limit of #4528)."""
    from ouroboros import llm_attempt
    from ouroboros.context_layout import whole_development_book

    local, _remote, _foreign = routes
    original = llm_attempt.refused_candidate_facts
    with monkeypatch.context() as parent_units:  # the refusal without its count's pair: the parent's density measures
        parent_units.setattr(llm_attempt, "refused_candidate_facts", lambda *args, **kw: {
            key: value for key, value in original(*args, **kw).items() if key != "counted_input_estimate_tokens"})
        unpaired = _refused_child(monkeypatch, tmp_path / "unpaired", local, mark_lines, notes, book)
    sent, core, plan, lines = _refused_child(monkeypatch, tmp_path / "paired", local, mark_lines, notes, book)
    kept = []
    for requests in (sent, unpaired[0]):
        [request] = requests  # one send each, after one exact refusal and the recovery's passes
        body = _flat(request["messages"])
        assert json.loads(core.user_content_json) in body  # the child's whole input
        assert (str(whole_development_book(plan.core.development_md)) in body) == book == plan.core.development_required
        kept.append(sum(line in body for line in lines))
    assert kept[0] > kept[1]


CAPSULE = {"role": "assistant", "content": [{"type": "text", "text": "An earlier review's applied actor capsule."}]}


@pytest.mark.parametrize("own", [[], [CAPSULE]], ids=["no-own-rows", "review-capsule"])
def test_a_view_its_count_admitted_whose_send_is_refused_goes_out_with_the_exact_input_pointer(
        routes, monkeypatch, tmp_path, own):
    """Astra, Grok and Opus r11: the start's exact count leaves out the round's own lines, so a minimum view counted
    just under the usable input is refused by its first send, and the passes cannot fold it further: the start ended
    in ``context_overflow`` with nothing sent. Before r11 it went out on the exact input pointer (#1527); now the
    refused send delivers that pointer before the passes, and the start proceeds with its memory whole.

    r13: an assistant row the start's own request carries after the input (a review history's applied capsule, Astra 3
    and Opus C1 r12) is no reply that read it. The pointer goes out in the view the start walks for it, as the start's
    own pointer rescue sends it (Opus A1 r12: r12 kept the minimum view and its 8 192 reply ceiling), and its reply
    follows that view: what the window leaves beside the exact input."""
    from ouroboros.artifacts import read_actor_source_bytes

    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    core = replace(core, supplementary_messages_json=json.dumps(own, ensure_ascii=False, sort_keys=True))
    counted, counts = [], []
    tokens = _counted_just_under(counted, (usable + 100) / view, usable)
    measure = _exact(lambda payload: counts.append(tokens(payload)) or counts[-1], window=80_000)
    _instance(monkeypatch, measure, window=80_000)
    plan = _start(env, core, task, local)()
    assert plan.projection("nano").user_content_json is None and len(counted) == 2  # admitted whole by its count
    _route, view_kind, size, density, _effort = plan.cold_sample  # a send at that density warms the next start (V1)
    ce.record_token_density(tmp_path, "local-model", prompt_chars=size * 4, prompt_tokens=round(size * density),
                            route_fp=local, basis=ce.MAIN_DENSITY_BASIS, view_kind=view_kind, tokenizer=LOCAL_TOKENIZER)
    _instance(monkeypatch, _exact(lambda _payload: usable + 500, window=80_000), window=80_000)
    rescued = _start(env, core, task, local)().projection("nano")  # the same start, its count over: its own pointer
    assert rescued.user_content_json.startswith('"[Exact task input source]')
    _instance(monkeypatch, measure, window=80_000)
    message, passes, sent, call = _first_round(env, task, plan, monkeypatch)
    assert len(sent) == 1, passes  # 6254f653: nothing sent after four context_reclaim_emergency passes
    assert passes[0] == "task_input_by_source" and message["content"] == "Reply."  # it proceeds
    assert json.loads(core.user_content_json) in _flat(counted[2]["messages"])  # the whole input was refused
    request = _flat(sent[0]["messages"])
    assert json.loads(core.user_content_json) not in request and "[Exact task input source]" in request
    pointer = next(row["content"] for row in sent[0]["messages"] if "[Exact task input source]" in str(row["content"]))
    source = json.loads(pointer.rsplit("\n", 1)[1])
    assert read_actor_source_bytes(env.drive_root, task["id"], source) == core.user_content_json.encode()
    assert abracadabra("Nano mark", 1_800).splitlines()[-1] in request  # memory kept
    assert all(row["content"][0]["text"] in request for row in own)  # the start's own rows stay
    assert plan.projection("nano").memory_facts["exact_view_tokens"] == usable - 20  # the receipt names its count
    sent_view = call.context_fit_plan.projection("nano")  # r13: the view walked for the pointer, its system rows too
    assert (sent_view.system_content_json, sent_view.room_data, sent_view.user_content_json) == (
        rescued.system_content_json, rescued.room_data, rescued.user_content_json)
    assert call.messages[0] == call.context_fit_plan.messages_for("nano")[0]
    assert sent[0]["max_tokens"] == 80_000 - counts[-1] > 8_192  # the reply follows that view


def _unsent_round(env, task, plan, monkeypatch):
    """The plan's first round set up as ``first_round`` sets it up, not sent: its context."""
    monkeypatch.setattr(loop, "_call_round_model", lambda call: (None, 0.0, call.active_context_mode))
    return _first_round(env, task, plan, monkeypatch)[3]


@pytest.mark.parametrize("read", [True, False], ids=["read", "unread"])
def test_only_an_unread_start_input_is_replaced_by_its_pointer(routes, monkeypatch, tmp_path, read):
    """Astra 3 r12: whether the input was read is the read-reply receipt's (``transcript_prefix.note_prefix_answer``),
    an empty reply at its output limit included, which leaves no assistant row: after one, a later grown request had
    the pointer put in place of the task it had already read. The receipt's door moves the input inside the round's
    own recovery, before its passes: it opens none of them again (r38: only the loop's last rescue, which dials the
    round again, does)."""
    from ouroboros.context_input_selection import project_start_input
    from ouroboros.loop_model_call import _context_fit_round_id
    from ouroboros.transcript_prefix import note_prefix_answer

    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    _instance(monkeypatch, _exact(_counted_just_under([], (usable + 100) / view, usable), window=80_000), window=80_000)
    plan = _start(env, core, task, local)()
    call = _unsent_round(env, task, plan, monkeypatch)
    if read:  # an empty reply at its output limit: it read the input, and left no row
        note_prefix_answer(call.accumulated_usage, {"prompt_tokens": usable - 20, "completion_tokens": 8_192}, MODEL, True)
    assert not any(row["role"] == "assistant" for row in call.messages)
    done = loop._context_overflow_retries(call.tools._ctx)
    done.add(used := (_context_fit_round_id(call), MEMORY_PASSES[0]))
    assert project_start_input(call) is not read and done == {used}
    task_row = next(row for row in call.messages if row["role"] == "user")
    assert (task_row["content"] == json.loads(core.user_content_json)) is read


def _admitted_band_start(routes, monkeypatch, tmp_path):
    """A start whose minimum view its count admitted just under the usable input (``_counted_just_under``): its first
    send, with the round's own lines, is refused, and the exact input pointer goes out. ``(env, task, plan)``."""
    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    _instance(monkeypatch, _exact(_counted_just_under([], (usable + 100) / view, usable), window=80_000), window=80_000)
    plan = _start(env, core, task, local)()
    assert plan.projection("nano").user_content_json is None  # admitted whole by its count
    return env, task, plan


def test_the_pointer_retry_is_smaller_by_the_tokens_its_instance_counted(routes, monkeypatch, tmp_path):
    """Astra r13: the pointer's retry was compared with the refused send in bytes. Beside memory written in more bytes
    per token (Chinese note summaries) a pointer the instance counted at 63 510 < 72 028 tokens stood at 232 014 >
    223 559 bytes: refused, and the passes left the index's outline and an 8 192 reply. Where one instance counted
    both against one window, its tokens decide; bytes decide where nothing comparable was counted, and for every other
    pass."""
    from dataclasses import replace as changed

    from ouroboros import loop_model_call

    env, task, plan = _admitted_band_start(routes, monkeypatch, tmp_path)
    seen, build = [], loop_model_call._strict_context_shrink_predicate

    def recorded(failed, **options):
        predicate = build(failed, **options)
        return lambda request: seen.append((failed, options, request)) or predicate(request)

    monkeypatch.setattr(loop_model_call, "_strict_context_shrink_predicate", recorded)
    _message, passes, sent, _call = _first_round(env, task, plan, monkeypatch)
    assert len(sent) == 1 and passes[0] == "task_input_by_source"
    failed, options, request = seen[0]  # the pointer step's retry
    assert request.prompt_tokens_exact < failed.input_tokens  # the instance counted the pointer smaller
    assert failed.counting_instance == request.physical_context.dispatch_account == "local-instance:7"  # one instance
    larger = changed(request, candidate_context_size_bytes=failed.candidate_context_size_bytes + 1)
    moved = build(failed, **options)
    assert moved(larger)  # 149ecf9f: refused by its bytes
    assert not moved(changed(larger, context_window_tokens_exact=failed.context_window_tokens + 1))  # another window
    assert not moved(changed(larger, physical_context=changed(request.physical_context, route_fp="another")))
    # r15 (Astra r14): a server restarted on that port and window, another model in it; or no instance verified
    for account in ("local-instance:8", ""):  # 1774c1fb: compared in tokens, larger in bytes, admitted
        assert not moved(changed(larger, physical_context=changed(request.physical_context, dispatch_account=account)))
    assert not build(SimpleNamespace(**{**vars(failed), "counting_instance": None}), **options)(larger)
    assert not moved(changed(larger, prompt_tokens_exact=None))  # nothing counted
    assert not moved(changed(larger, prompt_tokens_exact=failed.input_tokens))  # not smaller in tokens either
    assert not build(failed)(changed(larger, max_completion_tokens=failed.max_completion_tokens))  # a pass: bytes


def test_a_pointer_walk_that_fails_sends_the_pointer_in_the_view_its_count_admitted(routes, monkeypatch, tmp_path,
                                                                                    caplog):
    """Opus N1 r13: a failure of the send-time pointer's own walk other than a refusal ended the round with nothing
    sent; the pointer now goes out in the view the start's count admitted (r12), and the failure is logged."""
    import logging

    from ouroboros import context_input_selection

    env, task, plan = _admitted_band_start(routes, monkeypatch, tmp_path)

    def broken(*_args, **_kwargs):
        raise OSError("a host section checkpoint could not be written")

    monkeypatch.setattr(context_input_selection, "start_view", broken)
    with caplog.at_level(logging.WARNING, logger=context_input_selection.log.name):
        message, passes, sent, call = _first_round(env, task, plan, monkeypatch)
    assert len(sent) == 1 and passes[0] == "task_input_by_source" and message["content"] == "Reply."
    assert "[Exact task input source]" in _flat(sent[0]["messages"]) and call.context_fit_plan is plan
    assert "pointer's walk failed" in caplog.text and "could not be written" in caplog.text


def _later_words(words, word=" detail"):
    """My human's later words, written before the start's first send: ``(the text the task's own queue holds, the
    row a request carries it in)``. ``_first_turn`` leaves the text in that queue and the round top drains it, the
    product's own way (``loop_round_limits._drain_incoming_messages``)."""
    text = "Owner-revision." + word * words + " End-revision."
    return text, "[Message from my human]: " + text


def _cyrillic_dearer(counted, density=1.0):
    """``_uniform`` with a further character's worth for each Cyrillic letter of the request's text: Russian words
    cost more than a count of a start with less of them can tell."""
    def tokens(payload):
        counted.append(payload)
        chars = context.estimate_context_prompt_tokens(payload["messages"], payload.get("tools") or [],
                                                       provider="local", chars=True)
        text = _flat(payload["messages"])
        return math.ceil((chars + sum("а" <= ch <= "я" or "А" <= ch <= "Я" or ch in "ёЁ" for ch in text)) / 4 * density)
    return tokens


def _count_planned_edge_start(routes, monkeypatch, tmp_path, tokenizer=_uniform, **memory):
    """A cold ordinary local owner-Nano start (``_seeded(**memory)``), planned as the agent plans a task, with the
    Nano schemas its turn sends (``_first_turn``), which its own count admitted whole near the window's edge, with no
    exact receipt: a probe plan at density 1.0 prices the request, so the tokenizer's density lands it about 3 000
    tokens under the usable input whatever the frame's size. ``(env, core, task, lines, plan, usable, counted,
    counts)``: every request the instance counts from here on, and its count."""
    from ouroboros.context_input_selection import EXACT_VIEW_KEY
    from ouroboros.tool_policy import initial_tool_schemas

    local, _remote, _foreign = routes
    env, core, task, lines = _seeded(tmp_path, **memory)
    tools = initial_tool_schemas(_task_tools(env, task), context_mode="nano")
    _instance(monkeypatch, _exact(tokenizer([], 1.0), window=80_000), window=80_000)
    probe = _start(env, core, task, local, tools=tools)()
    usable, request = probe.window_record.usable, probe.projected_tokens_with_tools("nano", tools, provider="local")
    counted, counts = [], []
    tokens = tokenizer(counted, (usable - 3_000) / request)
    _instance(monkeypatch, _exact(lambda payload: counts.append(tokens(payload)) or counts[-1], window=80_000),
              window=80_000)
    plan = _start(env, core, task, local, tools=tools)()
    assert plan.cold_sample and len(counted) == 1 and plan.projection("nano").user_content_json is None
    assert usable - 6_000 < plan.projected_tokens_with_tools("nano", tools, provider="local") <= usable  # near the edge
    assert EXACT_VIEW_KEY not in plan.projection("nano").memory_facts  # whole by its own count, no receipt
    return env, core, task, lines, plan, usable, counted, counts


MEMORY_PASSES = ["+".join(steps) for steps in REFUSAL_PASSES]  # each memory pass by its name, in the recovery's order


def _recovery_order(monkeypatch):
    """A refused send's recovery as it runs, in order: each memory pass applied, by its name, and each try of the
    exact input pointer as ``("pointer", its arm, whether the input moved)``: no arm is the receipt's, inside the
    round's own recovery and before the passes; ``{"last": True}`` the last rescue the loop tries where its round
    would otherwise end with nothing sent."""
    from ouroboros import context_input_selection as selection, loop_model_call

    order, apply, move = [], loop_model_call._apply_refusal_pass, selection.project_start_input

    def pointer(call, **arm):
        order.append(("pointer", arm, move(call, **arm)))
        return order[-1][2]

    monkeypatch.setattr(loop_model_call, "_apply_refusal_pass", lambda call, steps, *args, **kw: order.append(
        "+".join(steps)) or apply(call, steps, *args, **kw))
    monkeypatch.setattr(selection, "project_start_input", pointer)  # the round's own recovery reads it there
    monkeypatch.setattr(loop, "project_start_input", pointer)  # and the loop holds its own name for the last rescue
    return order


def _pointer_source(sent):
    """The source the sent request's exact input pointer names."""
    pointer = next(row["content"] for row in sent["messages"] if "[Exact task input source]" in str(row["content"]))
    return json.loads(pointer.rsplit("\n", 1)[1])


def _first_turn(env, task, plan, monkeypatch, *, said=None, switch=None, answer=None, rows=()):
    """The plan's first turn through the product's own loop (``loop.run_llm_loop``), as a worker runs a task in the
    owner's Nano mode whose start ``_count_planned_edge_start`` planned, at the effort it was planned for,
    on the stub server of ``_first_round``. ``said``: my human's later words, waiting in the task's own queue.
    ``switch``: another local model the round is switched to before its first send, by the product's one-shot switch
    (the task's own route stays its primary). ``answer``: ``_served_task``'s. ``rows``: host rows the start appends to
    its view. Returns the turn's answer, its usage, what was sent, the checkpoints and the task's context."""
    import queue

    llm, registry, sent = _served_task(env, task, monkeypatch, answer)
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "nano")
    ctx, messages, pending, events = registry._ctx, plan.messages_for(plan.initial_mode), queue.Queue(), queue.Queue()
    messages.extend(rows)
    ctx.context_fit_plan, ctx.active_context_mode, ctx.messages = plan, plan.initial_mode, messages
    ctx.task_model_override, ctx.task_use_local_override = plan.model, True
    if switch:
        ctx.active_model_override, ctx.active_use_local_override = switch, True
    if said:
        pending.put({"text": said, "source": "web", "client_message_id": "later-owner-words"})
    logs = env.drive_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    answer, usage, _trace = loop.run_llm_loop(
        messages, registry, llm, logs, lambda *_args, **_kwargs: None, pending, task_type="task", task_id=task["id"],
        event_queue=events, initial_effort=plan.start_reasoning_effort, drive_root=env.drive_root)
    kinds = []
    while not events.empty():  # each emitted event's data, or the event itself, as the lane's ``first_round`` reads them
        event = events.get_nowait()
        data = event.get("data") if isinstance(event, dict) and isinstance(event.get("data"), dict) else event
        kinds += [data["checkpoint_kind"]] if isinstance(data, dict) and data.get("checkpoint_kind") else []
    return answer, usage, sent, kinds, ctx


def _facts_rounds(request):
    """The ``[CONTEXT_FACTS]`` rows a request carries, each by its round and limit."""
    return [row["content"].split(" | ")[0] for row in request["messages"]
            if isinstance(row.get("content"), str) and row["content"].startswith("[CONTEXT_FACTS]")]


def _one_pointer_went(env, core, task, sent, said, ctx):
    """One request went, and it carries the task behind its exact input pointer in the view walked for that pointer
    (or that view as a later pass rendered it again, the send's mark kept): the task readable whole from its source,
    my human's later words whole in one row typed as theirs, no exact receipt invented, and one facts line, of the
    round that was refused (r38: the rescue redials in its own round; a new round had left that round's unsent line
    beside its own). Returns its text."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND
    from ouroboros.context_input_selection import EXACT_VIEW_KEY, SENT_POINTER_KEY

    [request] = sent
    text = _flat(request["messages"])
    assert json.loads(core.user_content_json) not in text and "[Exact task input source]" in text
    assert _facts_rounds(request) == ["[CONTEXT_FACTS] round 1 (no round limit)"]  # 54113fee: a second, of round 2
    assert read_actor_source_bytes(env.drive_root, task["id"], _pointer_source(request)) == core.user_content_json.encode()
    assert [row["content"] for row in request["messages"] if row["role"] == "user"].count(said) == 1  # whole, on the wire
    assert [row.get(HOST_CONTEXT_KIND_KEY) for row in ctx.messages if row.get("content") == said] == [OWNER_WORDS_KIND]
    view = ctx.context_fit_plan.projection("nano")  # the loop adopted the view the pointer walked
    assert view.user_content_json.startswith('"[Exact task input source]') and EXACT_VIEW_KEY not in view.memory_facts
    assert view.memory_facts.get(SENT_POINTER_KEY)  # the send's pointer, never a rescue its start chose
    return text


@pytest.mark.parametrize("later", [2_000, 0], ids=["later-words", "no-later-words"])
def test_a_start_planned_by_its_own_count_whose_send_is_refused_goes_out_with_the_exact_input_pointer(
        routes, monkeypatch, tmp_path, later):
    """Astra r35 (her probe ``full_loop.py``, ``structured``): a cold ordinary local owner-Nano start its own count
    admitted whole, near the window's edge, holds no exact receipt. My human wrote once more before its first send
    (the task's queue), the send's exact count refused the request for its size, and both doors of the send-time
    pointer asked for that receipt: the turn ended in ``context_overflow`` with nothing sent, the task and the new
    words unread, where the development branch's cruder estimate chose the pointer at the start (Gemma 80 000: 57 283
    in, reply 20 000). Such a start takes that pointer as its last rescue, where its round would otherwise end with
    nothing sent (r36c: the loop, after the passes, the configured routes and the renewal; r36a tried it as the
    recovery's last step, r36 before the memory passes, and moved a task they would have fitted whole): the passes run
    first, as on the development branch, and end here without a request that fits (a mark never folds), no route is
    configured, nothing renews; then the same round's redial (r38; r36c: a new round) carries the pointer in the view
    walked for it, its one send: the task readable whole from its source, my human's words whole in a row typed as
    theirs, memory kept, the reply following that view, and still no invented receipt. Without later words the same
    start's send fits and goes whole: nothing moves."""
    from ouroboros.context_input_selection import EXACT_VIEW_KEY

    env, core, task, lines, plan, usable, counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, mark_lines=1_650)
    text, said = _later_words(later) if later else (None, None)
    order = _recovery_order(monkeypatch)
    answer, usage, sent, passes, ctx = _first_turn(env, task, plan, monkeypatch, said=text)
    # c700135f with later words: nothing sent, the turn's error kind (shown on failure) ``context_overflow``
    assert len(sent) == 1 and answer == "Reply.", usage.get("_last_llm_error_kind")
    whole = json.loads(core.user_content_json)
    assert whole in _flat(counted[1]["messages"]) and all(line in _flat(sent[0]["messages"]) for line in lines)  # memory kept
    assert EXACT_VIEW_KEY not in ctx.context_fit_plan.projection("nano").memory_facts  # no receipt is invented
    if not later:
        assert counts[1] <= usable and len(counts) == 2 and "by_source" not in " ".join(passes)
        assert whole in _flat(sent[0]["messages"]) and order == []  # nothing refused, nothing recovered
        return
    # 1487b6e3: [("pointer", {}, True)], the pointer before any pass. The receipt's door stays shut, every memory pass
    # is applied and changes nothing the instance could count again, and only then, nothing sent and nothing left
    # to try, the last rescue moves the input and the round is dialled again
    assert order == [("pointer", {}, False), *MEMORY_PASSES, ("pointer", {"last": True}, True)]
    assert counts[1] > usable and len(counts) == 3  # refused for its size; the next request counted is the pointer's
    assert passes[-1] == "task_input_by_source" and passes.count("task_input_by_source") == 1
    _one_pointer_went(env, core, task, sent, said, ctx)
    assert sent[0]["max_tokens"] == 80_000 - counts[-1] > 8_192 and counts[-1] < counts[1]  # the reply follows that view


def _indexed(notes):
    """``_seeded``'s ``shape``: a knowledge index of ``notes`` notes with gibberish summaries (``_index_summaries``),
    whole in a start's view until a size refusal's memory pass outlines it: every note still named, its summary behind
    the index's reader."""
    def shape(env, _task):
        from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note

        for i, summary in enumerate(_index_summaries(notes)):
            address = resolve_knowledge_address(env.drive_root, f"fixture-note-{i:03d}", "global")
            assert write_knowledge_note(address, "Synthetic note body.", writer="turn", summary=summary).ok
    return shape


def _index_summaries(notes):
    return [abracadabra(f"Nano summary {i:03d}", 2).replace("\n", " ") for i in range(notes)]


@pytest.mark.parametrize("later,moved", [(2_500, False), (6_000, True)],
                         ids=["the-passes-fit", "the-passes-fall-short"])
def test_a_start_planned_by_its_own_count_takes_its_pointer_only_after_the_memory_passes(
        routes, monkeypatch, tmp_path, later, moved):
    """r36a (Neon's council cell, slot free, at home): a cold ordinary local owner-Nano start planned by its own
    count, its knowledge index whole, whose first send is refused for its size (here my human's later words). r36 moved
    its task behind the pointer before any memory pass (Neon's cell on that head: 57 955 in, reply 20 000) where the
    development branch and the head before it outline the index and send the task whole (67 871 / 67 986 in, reply
    8 192). The passes come first again. Where the outline makes the room, one send carries the whole task at the
    refused reply and no pointer. Where it does not, the round would end with nothing sent, and the loop moves the task
    behind its pointer and dials the round again (r36c; in its own round since r38), in the view walked for that
    pointer: the index whole again, as a start's own pointer rescue has it (r36a sent it in the view the passes left,
    no walk giving the summaries back). Here that view is over the window again beside my human's words, and the
    round's first pass, open again for the new view, outlines the index once more, which no pass could do while the
    pointer was the recovery's last step: every note named, the task readable whole from its source, my human's words
    whole."""
    env, core, task, lines, plan, usable, counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, mark_lines=1_200, shape=_indexed(120))
    summaries = _index_summaries(120)
    assert all(summary in _flat(plan.messages_for("nano")) for summary in summaries)  # the index whole at the start
    text, said = _later_words(later)
    order = _recovery_order(monkeypatch)
    answer, usage, sent, passes, ctx = _first_turn(env, task, plan, monkeypatch, said=text)
    assert len(sent) == 1 and answer == "Reply.", usage.get("_last_llm_error_kind")
    request, whole = _flat(sent[0]["messages"]), json.loads(core.user_content_json)
    assert counts[1] > usable and whole in _flat(counted[1]["messages"])  # the whole request, refused for its size
    assert "context_memory_coarsened" in passes and all(line in request for line in lines)  # the mark kept
    assert all(f"fixture-note-{i:03d}" in request for i in range(120))  # the index outlined: every note named,
    assert not any(summary in request for summary in summaries)  # no summary
    # Either way the request that went is a pass's retry: the refused reply, resent (b6d9b9b1 in the second case:
    # 13 035, the reply following the passes' view, the pointer being that recovery's own last step)
    assert sent[0]["max_tokens"] == 8_192
    if not moved:  # 1487b6e3: [("pointer", {}, True)], the task behind its pointer, the index whole
        assert order == [("pointer", {}, False), MEMORY_PASSES[0]] and len(counts) == 3 and counts[2] <= usable
        assert whole in request and "[Exact task input source]" not in request and "task_input_by_source" not in passes
        assert [row["content"] for row in sent[0]["messages"] if row["role"] == "user"].count(said) == 1
        return
    # the outline's retry refused too; nothing left to try, the last rescue; the round dialled again: the pointer's own
    # view refused whole (its receipt door shut as before), then the round's first pass once more
    assert order == [("pointer", {}, False), *MEMORY_PASSES, ("pointer", {"last": True}, True), ("pointer", {}, False),
                     MEMORY_PASSES[0]]
    assert len(counts) == 5 and min(counts[1:4]) > usable >= counts[4]
    walked = _flat(counted[3]["messages"])  # the pointer's own view as the redial first asked for it
    assert "[Exact task input source]" in walked and whole not in walked
    assert all(summary in walked for summary in summaries)  # the walk gave the summaries back (b6d9b9b1: none)
    assert passes.count("task_input_by_source") == 1
    _one_pointer_went(env, core, task, sent, said, ctx)  # that pass rendered the view again; the send's mark stays


def _landing_on_the_edge(monkeypatch, counted, counts, usable, lands):
    """The instance from here on: each request at the density of the start's own count, until the first one whose
    text ``lands`` names; that request and every later one at the density at which it counts two tokens under
    ``usable`` with one ``[CONTEXT_FACTS]`` row, its newest. An earlier row still beside that one, a round's unsent
    line, puts the same request over the window."""
    def chars(payload):
        return context.estimate_context_prompt_tokens(payload["messages"], payload.get("tools") or [],
                                                      provider="local", chars=True)

    density = [counts[0] / chars(counted[0])]

    def tokens(payload):
        counted.append(payload)
        rows = payload["messages"]
        if len(density) == 1 and lands(_flat(rows)):
            facts = [i for i, row in enumerate(rows) if str(row["content"]).startswith("[CONTEXT_FACTS]")]
            one = {**payload, "messages": [row for i, row in enumerate(rows) if i not in facts[:-1]]}
            density.append((usable - 2) / chars(one))
        counts.append(math.ceil(chars(payload) * density[-1]))
        return counts[-1]

    _instance(monkeypatch, _exact(tokens, window=80_000), window=80_000)


@pytest.mark.parametrize("edge", ["with-its-summaries", "outlined"])
def test_the_last_rescue_is_dialled_in_its_own_round_with_that_rounds_one_facts_line(routes, monkeypatch, tmp_path,
                                                                                      edge):
    """Astra r36 (Critical 2; her probe ``ordinary_edge.py`` at 13 030 and at 17 800 late words). The last rescue
    shared the renewal's ``continue``, which starts the next numbered round: the refused round's facts line, never
    sent, stayed in the transcript and the new round added its own. At the window's edge that stale line decided the
    turn. A pointer's view that fits with its index whole (the development branch: all 48 summaries, 71 567 in) was
    refused and went out outlined (67 151); and one that fits only outlined was refused as well, and the turn ended in
    ``context_overflow`` with nothing sent (71 918 against 71 808; 71 288 without the stale line; the development
    branch sends 71 623 / 8 192). The rescue is dialled again in its own round (``free_redial``, as a transport wait's
    redial is): the unsent line is replaced, as any redial of a round replaces it
    (``loop_messages._unsent_facts_row``), and the round's passes are open again for the new view. Here the instance
    prices the request the case names two tokens under the usable input with its one facts line
    (``_landing_on_the_edge``): the pointer's own view with every summary, which then goes out as walked; or that view
    as the round's first pass outlines it, which then goes out at all."""
    env, core, task, lines, plan, usable, counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, mark_lines=1_200, shape=_indexed(120))
    summaries, whole_index = _index_summaries(120), edge == "with-its-summaries"

    def lands(text):
        shown = [summary in text for summary in summaries]
        return "[Exact task input source]" in text and (all(shown) if whole_index else not any(shown))

    _landing_on_the_edge(monkeypatch, counted, counts, usable, lands)
    text, said = _later_words(6_000)
    order = _recovery_order(monkeypatch)
    answer, usage, sent, passes, ctx = _first_turn(env, task, plan, monkeypatch, said=text)
    # 54113fee, two facts lines in the pointer's request: [with-its-summaries] refused, then sent outlined;
    # [outlined] refused too, nothing sent, ``context_overflow``
    assert len(sent) == 1 and answer == "Reply.", usage.get("_last_llm_error_kind")
    request = _one_pointer_went(env, core, task, sent, said, ctx)  # one pointer, one facts line, the mark kept
    assert [summary in request for summary in summaries] == [whole_index] * 120
    assert all(f"fixture-note-{i:03d}" in request for i in range(120)) and all(line in request for line in lines)
    rescue = [("pointer", {}, False), *MEMORY_PASSES, ("pointer", {"last": True}, True)]
    assert order == rescue + ([] if whole_index else [("pointer", {}, False), MEMORY_PASSES[0]])
    assert usable - 2 <= counts[-1] <= usable < min(counts[1:-1])  # at the edge; every request before it over
    assert sent[0]["max_tokens"] == (80_000 - counts[-1] if whole_index else 8_192)  # its view's reply, or the retry's
    assert passes.count("task_input_by_source") == 1


@pytest.mark.parametrize("limit", [1, 2])
def test_the_last_rescue_spends_no_round_of_an_owners_round_limit(routes, monkeypatch, tmp_path, limit):
    """Astra r36 (Critical 2; her probe ``ordinary_range.py`` with ``cap=1`` and ``cap=2``). Under an owner's round
    limit (``OUROBOROS_MAX_ROUNDS``) the rescue's new round was a working round spent with nothing sent. At a limit of
    1 the pointer's first send was already the ``[ROUND_LIMIT]`` finalization: the model's ``read_file`` of the source
    was refused and the answer was the limit's own notice. At 2 the read ran, and the good answer after it was marked
    ``failed/round_limit``. The development branch, whose start chose the pointer, reads the source in round 1 at
    either limit and ends normally at 2. Dialled again in its own round, the pointer's send is that working round:
    the read is executed, and the answer is marked ``round_limit`` only where the development branch's is (at 1, where
    the request after the read is the limit's finalization)."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", str(limit))
    env, core, task, _lines, plan, usable, _counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, mark_lines=1_650)
    text, _said = _later_words(2_000)

    def answer(sent):  # the model reads the task from its source first, then answers by what the read returned
        if len(sent) == 1:
            read = _pointer_source(sent[0])["read"]
            call = {"id": "read-the-task", "type": "function", "function": {
                "name": read["tool"], "arguments": json.dumps({**read["arguments"], "max_chars": 600})}}
            return {"finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": None, "tool_calls": [call]}}
        results = [str(row.get("content")) for row in sent[-1]["messages"] if row["role"] == "tool"]
        read = any("Hello, world." in result for result in results)
        return {"message": {"role": "assistant", "content": "Read: the task." if read else "No tool result."}}

    said, usage, sent, passes, _ctx = _first_turn(env, task, plan, monkeypatch, said=text, answer=answer)
    # 54113fee at 1: one request, the limit's finalization, the read refused, "Task exceeded MAX_ROUNDS (1)"; at 2:
    # the second request the finalization, the answer ``failed/round_limit``
    assert len(sent) == 2 and said == "Read: the task.", (len(sent), said, usage.get("reason_code"))
    assert ["[ROUND_LIMIT]" in json.dumps(request["messages"]) for request in sent] == [False, limit == 1]
    assert _facts_rounds(sent[0]) == [f"[CONTEXT_FACTS] round 1 of {limit} max"]  # a working round, its one line
    assert (usage.get("reason_code") == "round_limit") is (limit == 1)  # as on the development branch
    assert passes.count("task_input_by_source") == 1 and counts[1] > usable >= counts[2]


@pytest.mark.parametrize("limit", [1, 2])
def test_a_host_cut_of_an_unread_start_spends_no_round_of_an_owners_round_limit(routes, monkeypatch, tmp_path, limit):
    """#5336 (12.12, the parent's control): a host row the product appends at a start (the capability notice) took
    that count-planned start past its server's exact count; the renewal cut that row alone, which the count admitted,
    and the cut went out as the next round: at a limit of 1 the limit's finalization. Nothing was sent or generated, so
    it goes out in this very round (``free_redial``), the round's latch spent on it: the task goes whole in round 1 at
    either limit, and a later failure of that round renews or points by nothing."""
    from ouroboros import context_renewal
    from ouroboros.capability_breakage import START_KIND
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_budget import bound_host_row

    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", str(limit))
    env, core, task, _lines, plan, usable, _counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, mark_lines=1_650)
    notice = bound_host_row(START_KIND, "[SYSTEM NOTICE]\n" + "\n".join(
        f"- fixture-capability-{i:04d}: this work's tools leave the fixture skill out" for i in range(300)))
    renewals, text, said = [], *_later_words(300)

    def renew(limit_ctx, tools, real=context_renewal.renew_after_refusal):  # its result, and the latch after it
        renewals.append((real(limit_ctx, tools), CONTEXT_REFUSAL_ROUND_KEY in limit_ctx.accumulated_usage))
        return renewals[-1][0]

    monkeypatch.setattr(context_renewal, "renew_after_refusal", renew)
    order = _recovery_order(monkeypatch)
    answer, usage, sent, passes, _ctx = _first_turn(env, task, plan, monkeypatch, said=text, rows=[notice])
    assert answer == "Reply." and len(sent) == 1 and renewals == [(True, False)], (renewals, usage.get("reason_code"))
    request = _flat(sent[0]["messages"])
    assert _facts_rounds(sent[0]) == [f"[CONTEXT_FACTS] round 1 of {limit} max"] and "[ROUND_LIMIT]" not in request
    assert json.loads(core.user_content_json) in request and said in request and "fixture-capability-" not in request
    assert order == [("pointer", {}, False), *MEMORY_PASSES] and "task_input_by_source" not in passes
    assert passes.count("context_view_renewed") == 1 and counts[-1] <= usable < counts[1]


@pytest.mark.parametrize("limit", [1, 2])
def test_a_host_cut_its_server_could_not_count_spends_no_round_of_an_owners_round_limit(routes, monkeypatch, tmp_path,
                                                                                         limit):
    """#5336 (o2 of revision 10): beside that notice my human wrote once more, in Russian, which the start's own count
    of fewer Cyrillic letters prices too low. Another task's generation held the server's one slot while the renewal
    judged the notice's cut, so only that estimate admitted it, and the cut waited for the next round: at a limit of 1
    the limit's finalization, refused as well, so nothing was sent; at 2 a working round spent before the pointer. It
    goes out in this very round, judged by its send's own count; refused there before sending, the round's last rescue
    still sends the pointer in that round, as where no cut went
    (``test_the_last_rescue_spends_no_round_of_an_owners_round_limit``)."""
    from ouroboros import context_renewal, model_concurrency
    from ouroboros.capability_breakage import START_KIND
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_budget import bound_host_row

    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", str(limit))
    env, core, task, _lines, plan, usable, _counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, tokenizer=_cyrillic_dearer, mark_lines=1_650)
    notice = bound_host_row(START_KIND, "[SYSTEM NOTICE]\n" + "\n".join(
        f"- fixture-capability-{i:04d}: this work's tools leave the fixture skill out" for i in range(300)))
    queue, renewals, (text, said) = model_concurrency.built_in_route(), [], _later_words(505, " подробно")

    def renew(limit_ctx, tools, real=context_renewal.renew_after_refusal):  # its result, the latch, its counts
        before = len(counts)
        with model_concurrency.model_call_slot(queue["usage_model"], True, route=queue):  # another task's generation
            renewed = real(limit_ctx, tools)
        renewals.append((renewed, CONTEXT_REFUSAL_ROUND_KEY in limit_ctx.accumulated_usage, len(counts) - before))
        return renewed

    def answer(sent):  # the model reads the task from its source first, then answers by what the read returned
        if len(sent) == 1:
            read = _pointer_source(sent[0])["read"]
            call = {"id": "read-the-task", "type": "function", "function": {
                "name": read["tool"], "arguments": json.dumps({**read["arguments"], "max_chars": 600})}}
            return {"finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": None, "tool_calls": [call]}}
        results = [str(row.get("content")) for row in sent[-1]["messages"] if row["role"] == "tool"]
        read = any("Hello, world." in result for result in results)
        return {"message": {"role": "assistant", "content": "Read: the task." if read else "No tool result."}}

    monkeypatch.setattr(context_renewal, "renew_after_refusal", renew)
    order = _recovery_order(monkeypatch)
    reply, usage, sent, passes, _ctx = _first_turn(env, task, plan, monkeypatch, said=text, answer=answer,
                                                   rows=[notice])
    # ca7acdd3: at 1 nothing sent, "Task exceeded MAX_ROUNDS (1)"; at 2 the cut refused in round 2, the pointer sent in
    # that round, the answer the limit's finalization
    assert len(sent) == 2 and reply == "Read: the task.", (len(sent), reply, usage.get("reason_code"), renewals)
    assert ["[ROUND_LIMIT]" in json.dumps(request["messages"]) for request in sent] == [False, limit == 1]
    assert _facts_rounds(sent[0]) == [f"[CONTEXT_FACTS] round 1 of {limit} max"]  # a working round, its one line
    assert (usage.get("reason_code") == "round_limit") is (limit == 1)  # as where no cut went
    assert renewals == [(True, False, 0), (False, True, 0)]  # the cut by that estimate alone; then none to cut
    request = _flat(sent[0]["messages"])
    assert said in request and "fixture-capability-" not in request
    assert json.loads(core.user_content_json) not in request  # behind its pointer
    assert order == [("pointer", {}, False), *MEMORY_PASSES, ("pointer", {}, False), ("pointer", {"last": True}, True)]
    assert passes.count("context_view_renewed") == 1 and passes.count("task_input_by_source") == 1
    assert [count > usable for count in counts] == [False, True, True, False, False]  # the view, then its cut, refused


@pytest.mark.parametrize("cut", ["counted-whole", "refused-by-its-send"])
@pytest.mark.parametrize("limit", [1, 2])
def test_a_host_cut_of_an_unread_start_goes_out_in_its_round_after_a_second_local_route_refused_too(
        routes, monkeypatch, tmp_path, limit, cut):
    """#5336 (the pair of revision 10): the two host cuts above with a second local route configured
    (``test_the_last_rescue_follows_configured_routes_that_sent_nothing``'s), whose own exact count refuses the round
    after the plan's route did, before sending too. That later refusal stood latest, so the renewal read no refusal of
    the plan's own route and the cut waited for the next round: at a limit of 1 the limit's finalization, refused as
    well, so nothing was sent; at 2 a working round went before it. The walk keeps the round's own refusal whole, so
    the cut still goes out in its round. ``counted-whole``: one request carries the task without the notice.
    ``refused-by-its-send``: the pointer's request is that round's first, its read runs there, and only at a limit of 1
    is the request after the read the limit's finalization."""
    from ouroboros import context_renewal, model_concurrency
    from ouroboros.capability_breakage import START_KIND
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_budget import bound_host_row

    refused = cut == "refused-by-its-send"
    for name, value in {"OUROBOROS_MAX_ROUNDS": str(limit), "OUROBOROS_MODEL_FALLBACKS": "other-local-fixture",
                        "USE_LOCAL_FALLBACK": "true"}.items():
        monkeypatch.setenv(name, value)
    env, core, task, _lines, plan, usable, _counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, tokenizer=_cyrillic_dearer if refused else _uniform, mark_lines=1_650)
    notice = bound_host_row(START_KIND, "[SYSTEM NOTICE]\n" + "\n".join(
        f"- fixture-capability-{i:04d}: this work's tools leave the fixture skill out" for i in range(300)))
    queue, renewals, (text, said) = model_concurrency.built_in_route(), [], _later_words(
        505 if refused else 300, " подробно" if refused else " detail")

    def renew(limit_ctx, tools, real=context_renewal.renew_after_refusal):  # its result, the latch, its counts
        before = len(counts)
        if refused:  # another task's generation holds the built-in server's one slot while the cut is judged
            with model_concurrency.model_call_slot(queue["usage_model"], True, route=queue):
                renewed = real(limit_ctx, tools)
        else:
            renewed = real(limit_ctx, tools)
        renewals.append((renewed, CONTEXT_REFUSAL_ROUND_KEY in limit_ctx.accumulated_usage, len(counts) - before))
        return renewed

    def answer(sent):  # the model reads the task from its source first, then answers by what the read returned
        if len(sent) == 1:
            read = _pointer_source(sent[0])["read"]
            call = {"id": "read-the-task", "type": "function", "function": {
                "name": read["tool"], "arguments": json.dumps({**read["arguments"], "max_chars": 600})}}
            return {"finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": None, "tool_calls": [call]}}
        results = [str(row.get("content")) for row in sent[-1]["messages"] if row["role"] == "tool"]
        read = any("Hello, world." in result for result in results)
        return {"message": {"role": "assistant", "content": "Read: the task." if read else "No tool result."}}

    monkeypatch.setattr(context_renewal, "renew_after_refusal", renew)
    order = _recovery_order(monkeypatch)
    reply, usage, sent, passes, _ctx = _first_turn(env, task, plan, monkeypatch, said=text, rows=[notice],
                                                   answer=answer if refused else None)  # else its default: "Reply."
    first = _flat(sent[0]["messages"])
    assert _facts_rounds(sent[0]) == [f"[CONTEXT_FACTS] round 1 of {limit} max"]  # this round, its one line
    assert said in first and "fixture-capability-" not in first and "other-local-fixture" not in first
    assert passes.count("context_view_renewed") == 1
    if refused:
        assert len(sent) == 2 and reply == "Read: the task." and "[Exact task input source]" in first
        assert json.loads(core.user_content_json) not in first  # behind its pointer
        forced = ["[ROUND_LIMIT]" in json.dumps(request["messages"]) for request in sent]
        assert forced == [False, limit == 1]  # only at 1 is the request after the read the limit's finalization
        assert (usage.get("reason_code") == "round_limit") is (limit == 1)  # as where one route refused
        assert renewals == [(True, False, 0), (False, True, 0)]  # the cut by its estimate, then none to cut
        assert passes.count("task_input_by_source") == 1
        assert order[0] == ("pointer", {}, False) and order[-1] == ("pointer", {"last": True}, True)
        assert all(count > usable for count in counts[1:-2]) and all(count <= usable for count in counts[-2:])
    else:
        assert len(sent) == 1 and reply == "Reply." and json.loads(core.user_content_json) in first
        assert "[ROUND_LIMIT]" not in json.dumps(sent[0]["messages"]) and "[Exact task input source]" not in first
        assert [(renewed, latched) for renewed, latched, _counts in renewals] == [(True, False)]
        assert "task_input_by_source" not in passes and counts[1] > usable >= counts[-1]


@pytest.mark.parametrize("latest,route,round_idx,kept", [
    ("exact_local_count", "own", 3, True), ("provider_stated", "own", 3, False),
    ("exact_local_count", "own", 2, False), ("exact_local_count", "other", 3, False)],
    ids=["both-unsent", "a-sent-refusal", "an-earlier-round", "no-walk"])
def test_a_later_routes_refusal_keeps_the_rounds_own_as_a_redial_basis_only_where_it_too_was_unsent(
        latest, route, round_idx, kept):
    """The pair's gate by itself: the renewal reads the round's own refusal where the latest one is a configured
    route's only through the walk's kept copy, in this round and of the plan's route, and only beside a later refusal
    that was a built-in server's exact count (taken before sending)."""
    from types import SimpleNamespace
    from ouroboros.context_renewal import _own_unsent_refusal
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY, SIZE_REFUSAL_KEY

    own = {"round": 3, "route_fp": "own-route", "basis": "exact_local_count", "tokens": 77_613}
    usage = {SIZE_REFUSAL_KEY: {"round": 3, "route_fp": "other-route", "basis": latest, "tokens": 77_887}}
    if route == "own":
        usage[FALLBACK_PRESEND_SIZE_KEY] = {"size": dict(own, round=round_idx)}
    plan = SimpleNamespace(route_fp="own-route")
    assert _own_unsent_refusal(usage, 3, plan, {}) == (own if kept else {})
    assert _own_unsent_refusal(usage, 3, plan, own) == own  # this route's own latest refusal stands as it was
    assert _own_unsent_refusal(usage, 3, None, {}) == {} and _own_unsent_refusal({}, 3, plan, {}) == {}


def test_a_configured_route_takes_a_refused_count_planned_start_whole_before_any_pointer(routes, monkeypatch, tmp_path):
    """Astra (pr1q-r1): where the memory passes end without a request that fits, the development branch hands the
    round to its configured routes (``loop_model_call._recover_failed_round``), and a route that holds the whole input
    delivers the task whole there; a pointer the local model answered first would end the round before it. The last
    rescue changes none of that: it is tried only where the round would otherwise end with nothing sent, so a
    configured, allowed route that can take the round takes it whole, with my human's words, and no pointer is ever
    tried (the two tests beside this one: without such a route, or where the routes send nothing, the pointer goes
    out)."""

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openai::fallback-fixture")
    env, core, task, _lines, plan, usable, _counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, mark_lines=1_650)
    text, said = _later_words(2_000)
    order = _recovery_order(monkeypatch)
    asked, call_round = [], loop._call_round_model

    def route(call):  # the configured route's own call: it holds the request and answers
        if call.active_use_local:
            return call_round(call)
        asked.append((call.active_model, _flat(call.messages)))
        return {"role": "assistant", "content": "The configured route's reply."}, 0.0, call.active_context_mode

    monkeypatch.setattr(loop, "_call_round_model", route)
    answer, _usage, sent, passes, ctx = _first_turn(env, task, plan, monkeypatch, said=text)
    whole = json.loads(core.user_content_json)
    assert answer == "The configured route's reply." and not sent  # nothing went to the local model
    [(model, request)] = asked
    assert model == "openai::fallback-fixture" and whole in request and said in request
    assert "[Exact task input source]" not in request
    # without the route: [..., ("pointer", {"last": True}, True)] and one local send
    assert order == [("pointer", {}, False), *MEMORY_PASSES] and "task_input_by_source" not in passes
    assert counts[1] > usable and len(counts) == 2
    assert next(row for row in ctx.messages if row["role"] == "user")["content"] == whole  # unmoved


@pytest.mark.parametrize("configured,refused", [
    ({"OUROBOROS_MODEL_FALLBACKS": "openai::fallback-fixture"}, 1),
    ({"OUROBOROS_MODEL_FALLBACKS": "other-local-fixture", "USE_LOCAL_FALLBACK": "true"}, 2)],
    ids=["a-cloud-route-without-a-key", "a-second-local-route"])
def test_the_last_rescue_follows_configured_routes_that_sent_nothing(routes, monkeypatch, tmp_path, configured, refused):
    """r36c (option A of the r36a report). r36a tried the pointer as the last step of the round's own recovery and
    skipped it while a configured route followed, a fact read before the walk. Two configurations therefore still
    ended with nothing sent, where the development branch delivers the reviewer's scenario by its start-time pointer:
    a configured cloud route without a key (the walk says it was not asked) and a second local route in the chain
    (each has the other to follow, and both refuse the request for its size). The rescue is tried exactly where the
    round would otherwise end with nothing sent, after the walk: its redial sends ONE pointer, my human's words
    kept."""

    for name, value in configured.items():
        monkeypatch.setenv(name, value)
    _one_notice(monkeypatch)
    env, core, task, lines, plan, usable, _counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, mark_lines=1_650)
    text, said = _later_words(2_000)
    order = _recovery_order(monkeypatch)
    answer, usage, sent, passes, ctx = _first_turn(env, task, plan, monkeypatch, said=text)
    # b6d9b9b1: nothing sent, ``context_overflow`` (notes/pr1-r36a-gap-cloud-nokey.log, -gap-local-pair.log)
    assert len(sent) == 1 and answer == "Reply.", usage.get("_last_llm_error_kind")
    assert order[:1 + len(MEMORY_PASSES)] == [("pointer", {}, False), *MEMORY_PASSES]  # the round's own recovery first
    assert order[-1] == ("pointer", {"last": True}, True) and order.count(order[-1]) == 1  # then, after the walk, once
    # Each local route refused the full request. No cut would shrink it, so renewal does not count it again.
    assert len(counts) == 2 + refused and min(counts[1:-1]) > usable >= counts[-1]
    assert passes.count("task_input_by_source") == 1 and sent[0]["max_tokens"] == 80_000 - counts[-1] > 8_192
    assert all(line in _one_pointer_went(env, core, task, sent, said, ctx) for line in lines)  # memory kept


@pytest.mark.parametrize("pages", [False, True], ids=["one-notice", "paged"])
def test_two_local_routes_refuse_and_then_one_pointer_keeps_my_humans_words(routes, monkeypatch, tmp_path, pages):
    """Astra pr1q-r2 (her probe ``late-check.py``): my human writes again before the first send, and the round's route
    is switched to another local model; the plan that reaches the send holds no count of its own (the rebind to
    another route drops it, r36b). That route refuses the request for its size, the round's caller walks to the task's
    own local route, which refuses too, and a pointer that asked for the count left the turn in ``context_overflow``
    with nothing sent, where the development branch delivered its pointer (64 208 in, 15 792 for the reply). The
    unread start's right to the last pointer is kept apart from any density: both routes asked with the whole task
    first, then one send carries the pointer, my human's words whole. ``pages``: the built-in model's default, its
    paged copy counted and, short of the window or of the reply's whole ceiling, its one notice counted after it
    (``local_request_pages``); the same one send goes."""
    if not pages:
        _one_notice(monkeypatch)
    env, core, task, lines, plan, usable, _counted, counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, mark_lines=1_650)
    text, said = _later_words(2_000)
    order = _recovery_order(monkeypatch)
    answer, usage, sent, passes, ctx = _first_turn(env, task, plan, monkeypatch, said=text, switch="other-local-fixture")
    assert len(sent) == 1 and answer == "Reply.", usage.get("_last_llm_error_kind")  # the count asked for: ``context_overflow``
    # the round's own route sends it, in the redial (b6d9b9b1: the task's own, asked last, inside the walk)
    assert (ctx.active_model, ctx.primary_route["model"]) == ("other-local-fixture", MODEL)
    assert ctx.context_fit_plan.provider == "local" and ctx.context_fit_plan.cold_sample is None  # dropped at the switch
    assert order[0] == ("pointer", {}, False) and order[-1] == ("pointer", {"last": True}, True)
    assert order.count(("pointer", {}, False)) == 2 and order.count(order[-1]) == 1  # each route's own door, then once
    assert len([count for count in counts[1:-1] if count > usable]) >= 2 and counts[-1] <= usable  # both refused it
    assert pages or min(counts[1:-1]) > usable  # one count per ask in the one notice
    assert passes.count("task_input_by_source") == 1 and sent[0]["max_tokens"] == 80_000 - counts[-1] > 8_192
    assert all(line in _one_pointer_went(env, core, task, sent, said, ctx) for line in lines)


@pytest.mark.parametrize("case", ["its-own-count", "count-dropped", "no-count", "own-wake", "read", "low", "max",
                                  "cloud-route", "required-handbook", "refused-otherwise", "attempt-unresolved",
                                  "another-view-acting"])
def test_the_send_time_pointer_serves_only_an_unread_ordinary_local_owner_nano_start(routes, monkeypatch, tmp_path,
                                                                                     case):
    """The other direction of r36, r36a and r36c, at the doors themselves (``exact_start_unread``,
    ``project_start_input``). None of these starts holds the exact receipt, so the doors before the memory passes stay
    shut for every one of them (r36 opened them for the start planned by its own count). The last rescue's door opens
    for an unread ordinary local owner-Nano start whose round its own size refusal left with nothing sent, whether
    its own count planned it, a rebind has dropped that count or its server could not count (Astra pr1q-r2: the right
    to the last pointer is kept apart from any density), and it walks the pointer's own view as the receipt's door
    does (r36c: the passes can fold it again; r36a, with no pass left, kept the passes' view), for which it opens
    this round's passes again and no other round's (r38: the same round is redialled). It stays
    shut, as before, for an own wake's start, for a start whose input a reply has read, for a Low or Max start (the
    pointer is owner-Nano's: ``rescued_start`` gives no other mode one, and their passes fold the frame first) and for
    a plan rebound to a cloud route; for a start whose task directly requires the development handbook, which no
    step pays for (owner 1.11): the start-time rescue names such a start instead of moving its work, and so does the
    send (``tests/test_required_development_book.py`` pins its two requests and no third). And, the loop's door
    (r36c), it stays shut for a round that ended for another reason than its own size refusal (an outage moves no
    task), for a round that holds an attempt whose outcome is unknown (the pointer's round would be a new generation
    over it), and where the walk left another view acting than this round's own."""
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_input_selection import SENT_POINTER_KEY, exact_start_unread, project_start_input
    from ouroboros.loop_model_call import _context_fit_round_id
    from ouroboros.transcript_prefix import note_prefix_answer

    local, _remote, foreign = routes
    env, core, task, _lines = _seeded(tmp_path, mark_lines=200, shape=_own_wake() if case == "own-wake" else None)
    uncounted = {"supported": False, "input_is_exact": False, "reason": "measurement_unavailable"}
    _instance(monkeypatch, (lambda _payload, **_kw: uncounted) if case == "no-count" else
              _exact(_uniform([]), window=80_000), window=80_000)
    plan = _start(env, core, task, local, mode=case if case in ("low", "max") else "nano")()
    # r36b: only an ordinary start in the owner's Nano mode takes a count; a Low or Max start plans without one
    assert (plan.cold_sample is None) == (case in ("own-wake", "no-count", "low", "max")) and plan.provider == "local"
    assert (plan.view_kind == "own_wake") == (case == "own-wake") and plan.projection("nano").user_content_json is None
    if case == "count-dropped":  # as a rebind to another route drops it (r36b: the count is its own request's alone)
        plan = replace(plan, cold_sample=context_fit.own_count(plan.cold_sample, foreign, plan.start_reasoning_effort))
        assert plan.cold_sample is None
    if case == "cloud-route":
        plan = replace(plan, provider="openai")
    if case == "required-handbook":
        plan = replace(plan, core=replace(plan.core, development_required=True, development_md="# Handbook\n\nIts practice."))
        assert plan.core.required_book_tokens() > 0
    call = _unsent_round(env, task, plan, monkeypatch)
    if case != "refused-otherwise":  # this round's own size refusal, as the round's call records it
        call.accumulated_usage[CONTEXT_REFUSAL_ROUND_KEY] = call.round_idx
    if case == "attempt-unresolved":
        call.accumulated_usage["_pending_transport_outcome"] = {"attempt_id": "fixture-attempt"}
    if case == "another-view-acting":
        call.tools._ctx.context_fit_plan = replace(plan)
    if case == "read":  # an empty reply at its output limit: it read the input, and left no row
        note_prefix_answer(call.accumulated_usage, {"prompt_tokens": 30_000, "completion_tokens": 8_192}, MODEL, True)
    served, whole = case in ("its-own-count", "count-dropped", "no-count"), json.loads(core.user_content_json)
    done = loop._context_overflow_retries(call.tools._ctx)  # the passes this round and another have used
    mine, other = (_context_fit_round_id(call), MEMORY_PASSES[0]), ("another-execution:round:1", MEMORY_PASSES[0])
    done.update({mine, other})

    def shown():
        return next(row for row in call.messages if row["role"] == "user")["content"]

    # 1487b6e3: both True for the start planned by its own count, its input moved before any memory pass
    assert not exact_start_unread(call) and not project_start_input(call) and shown() == whole
    assert done == {mine, other}  # the receipt's door, inside the round's own recovery, opens no pass
    assert project_start_input(call, last=True) is served
    assert done == ({other} if served else {mine, other})  # 54113fee: the round's passes stayed used
    assert (shown() == whole) is not served and shown().startswith("[Exact task input source]") is served
    view = call.context_fit_plan.projection("nano")  # served: the pointer's own view, walked; else the round's own, as it was
    assert (call.context_fit_plan is plan) is not served and bool(view.user_content_json) is served
    assert bool(view.memory_facts.get(SENT_POINTER_KEY)) is served


@pytest.mark.parametrize("finished", [5, 1, 0], ids=["refresh-frees-room", "refresh-frees-too-little", "refresh-frees-nothing"])
def test_a_refused_exactly_admitted_start_sends_its_refreshed_whole_input_before_its_pointer(routes, monkeypatch, tmp_path,
                                                                                            finished):
    """Astra r26 (her probe ``queue_transition.py``): works the start listed as running finish before its first send,
    which its count's missing round lines refuse. r19-r26 replaced the unread input by its pointer when the retry was
    chosen and sent it before the Runtime refresh: the model got the pointer and every finished work as active, where
    the development branch, refreshing first, sent the whole task with the current list. The refresh comes first:
    where it frees the room the whole input goes out at the reserve; where it frees too little or nothing, the exact
    pointer goes out, in the refreshed view, before any memory pass, its reply following that view."""
    from ouroboros import context_input_selection as selection, context_sections, live_works
    from ouroboros.focus import normalize_focus
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    ids, capture, focuses = [f"neighbour{i:02d}" for i in range(5)], live_works.context_present, {}

    def listed(root, done=0):  # the host's queue: the works that still run, each with its focus, authored once
        works = []
        for i, tid in enumerate(ids[done:], done):
            focus = focuses.setdefault(tid, normalize_focus(
                f"Neighbour {i}: " + "an independent work's focus line. " * 6,
                {"reader": "get_task_result", "task_id": tid}, task_id=tid, authored_at=utc_now_iso()))
            write_task_result(root, tid, "running", title="Independent work", chat_id=73, focus=focus)
            works.append({"id": tid, "attempt": 1, "task": {"id": tid, "type": "task", "text": "Independent work",
                                                            "chat_id": 73, "focus": focus}})
        write_queue_document(pathlib.Path(root) / "state" / "queue_snapshot.json",
                             {"ts": utc_now_iso(), "pending": [], "running": works})

    def running(env, task):  # five works run while the start is captured
        if not (pathlib.Path(env.drive_root) / "state" / "queue_snapshot.json").exists():
            listed(env.drive_root)
        return capture(env, task)

    monkeypatch.setattr(live_works, "context_present", running)
    env, task, plan = _admitted_band_start(routes, monkeypatch, tmp_path)
    assert all(tid in _flat(plan.messages_for("nano")) for tid in ids)
    for tid in ids[:finished]:
        write_task_result(env.drive_root, tid, "completed", result="Completed before the request.")
    listed(env.drive_root, finished)
    order, refresh, move = [], context_sections.refresh_runtime_for_overflow, selection.project_start_input
    monkeypatch.setattr(context_sections, "refresh_runtime_for_overflow",
                        lambda call, **kw: order.append(("refresh", refresh(call, **kw))) or order[-1][1])
    monkeypatch.setattr(selection, "project_start_input", lambda call: order.append(("pointer", move(call))) or order[-1][1])
    message, passes, sent, _call = _first_round(env, task, plan, monkeypatch)
    # the refresh first (fresh facts, r30: at any length, so its clock fields alone renew it), then the pointer
    assert [step for step, _ in order] == ["refresh"] + ["pointer"] * (finished < 5) and all(done for _, done in order)
    request, whole = _flat(sent[-1]["messages"]), json.loads(plan.user_content_json)
    assert message["content"] == "Reply." and not any(tid in request for tid in ids[:finished])  # the current list
    assert all(tid in request for tid in ids[finished:])
    assert not [step for step in passes if step.startswith("context_reclaim")]  # memory kept whole
    if finished == 5:
        assert len(sent) == 1 and whole in request and "[Exact task input source]" not in request
        assert sent[0]["max_tokens"] <= 8_192 and "task_input_by_source" not in passes
    else:
        assert whole not in request and "[Exact task input source]" in request and passes[0] == "task_input_by_source"
        assert sent[-1]["max_tokens"] > 8_192


HASH = "9f2c" * 16  # a commit-like line: its tokenizer reads it densely (her probe: hash lines in five works' focus)


@pytest.mark.parametrize("probe", ["fewer-chars-more-bytes", "longer-section", "another-instance"])
def test_a_refreshed_whole_input_is_compared_by_the_tokens_its_instance_counted(routes, monkeypatch, tmp_path, probe):
    """Astra r28 (``reproduce-r28.sh``, ``longer_queue.py``): five works whose focus holds hash lines finish before the
    start's first send, which its round lines refuse; new works take their place in the Runtime list. Her first probe:
    shorter Chinese focus lines, the request smaller in the instance's tokens (72 032 -> 71 495) and larger in bytes
    (223 106 -> 223 154); her second: longer English ones, the section grown in characters (13 490 -> 13 795). r28
    compared the whole retry in bytes and kept a refresh only when the section shrank in characters, so the pointer
    went out with 18 610 to reply where the development branch sent the whole task at 8 192. Fresh facts at any length,
    then the exact tokens of one instance decide; where another instance counted the retry (her "swapped" control, 31
    -> 32), bytes decide and the exact pointer goes out, before any memory pass."""
    from ouroboros import live_works, local_model
    from ouroboros.focus import normalize_focus
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    longer, capture = probe == "longer-section", live_works.context_present
    olds, news = [f"hashwork{i}" for i in range(5)], [f"newwork{i}" for i in range(5 if longer else 4)]
    text = "A new independent work's longer focus line. " * 5 if longer else "新的独立工作。" * 15  # more bytes

    def listed(root, tids, focus_of):
        works = []
        for tid in tids:
            focus = normalize_focus(focus_of(tid), {"reader": "get_task_result", "task_id": tid}, task_id=tid,
                                    authored_at=utc_now_iso())
            write_task_result(root, tid, "running", title="Independent work", chat_id=73, focus=focus)
            works.append({"id": tid, "attempt": 1, "task": {"id": tid, "type": "task", "text": "Independent work",
                                                            "chat_id": 73, "focus": focus}})
        write_queue_document(pathlib.Path(root) / "state" / "queue_snapshot.json",
                             {"ts": utc_now_iso(), "pending": [], "running": works})

    def running(env, task):
        if not (pathlib.Path(env.drive_root) / "state" / "queue_snapshot.json").exists():
            listed(env.drive_root, olds, lambda tid: f"{tid} rebased onto {HASH} and {HASH[::-1]}")
        return capture(env, task)

    monkeypatch.setattr(live_works, "context_present", running)
    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    chars, later = _counted_just_under([], (usable + 100) / view, usable), []

    def tokens(payload):  # the hash lines' characters cost two tokens more each: gone, they free that much
        flat = json.dumps(payload["messages"], ensure_ascii=False)
        later.append(HASH not in flat or any(later))  # the refreshed request on (her "swapped") another instance
        return chars(payload) - 2 * len(HASH) * (2 * len(olds) - flat.count(HASH) - flat.count(HASH[::-1]))

    measure = _exact(tokens, window=80_000)

    def swapped(payload, **_kw):  # her control: the server restarted (31 -> 32) once the refreshed request was counted
        row, proof = measure(payload), local_model.get_manager().serving_context_evidence()
        proof["process_id"] = 8 if later[-1] else proof["process_id"]
        return {**row, "process_id": proof["process_id"]}
    _instance(monkeypatch, swapped if probe == "another-instance" else measure, window=80_000)
    plan = _start(env, core, task, local)()
    assert plan.projection("nano").user_content_json is None and HASH in _flat(plan.messages_for("nano"))
    for tid in olds:
        write_task_result(env.drive_root, tid, "completed", result="Completed before the request.")
    listed(env.drive_root, news, lambda _tid: text)
    message, passes, sent, _call = _first_round(env, task, plan, monkeypatch)
    request, whole = _flat(sent[-1]["messages"]), json.loads(plan.user_content_json)
    assert message["content"] == "Reply." and HASH not in request and all(tid in request for tid in news)
    assert not [step for step in passes if step.startswith("context_reclaim")]  # memory kept whole
    if probe == "another-instance":
        assert whole not in request and "[Exact task input source]" in request and passes[0] == "task_input_by_source"
    else:
        assert len(sent) == 1 and whole in request and "[Exact task input source]" not in request
        assert sent[0]["max_tokens"] <= 8_192 and "task_input_by_source" not in passes


def test_a_remote_route_keeps_its_estimates_refusal_without_asking_the_instance(routes, monkeypatch, tmp_path):
    """Only the local route's serving instance counts what it sends: a remote route's refused minimum view keeps the
    pointer rescue, and no local count is asked. A remote probe sizes the view in its own send shape (#4571: a local
    route prices the copy it sends, the local notice opening the task)."""
    _local, remote, _foreign = routes
    env, core, task, refusals, _view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    asked = []
    _instance(monkeypatch, _exact(_dense_first(asked, 1.0, 1.0)))
    rows, memory_chars = context_fit._whole_request(core, None, "nano")
    size = context.estimate_context_prompt_tokens(rows, [], provider="openai", chars=True) // 4 + memory_chars // 4

    def witness(route_fp, density):
        ce.record_token_density(tmp_path, MODEL, prompt_chars=size * 4, prompt_tokens=math.ceil(size * density),
                                route_fp=route_fp, basis=ce.MAIN_DENSITY_BASIS, view_kind="owner_turn", tokenizer=REMOTE_TOKENIZER)

    probe = ce.route_fingerprint(provider="openai", base_url="http://probe.invalid/v1", model=MODEL)
    witness(probe, 3.0)  # its view and its pointer are both refused: the remote shape's minimum view, in raw tokens
    with pytest.raises(context_fit.MinimumViewUnfit):
        _start(env, core, task, probe, provider="openai")()
    witness(remote, (usable + 100) / refusals[-1].raw_input_tokens)
    plan = _start(env, core, task, remote, provider="openai")()
    assert len(refusals) == 3 and refusals[-1].deficit_tokens > 0 and not asked
    assert plan.projection("nano").user_content_json.startswith('"[Exact task input source]')


def test_a_start_asks_at_most_one_exact_count_of_a_refused_view(monkeypatch):
    """The start's forms hold the one count: the same rows again reuse it, other rows and images are not counted; a
    count that raises leaves the refusal standing (advice), while the view's own error stays the start's."""
    asked = []

    def count(rows, schemas, effort="", role="main"):
        sent = rows()
        asked.extend([sent] if sent is not None else [])
        if sent and sent[0]["content"] == "raises":
            raise OSError("the instance's answer failed")
        return 70_000 if sent is not None else 0

    monkeypatch.setattr(context_measurement, "_instance_count", count)
    start, rows = SimpleNamespace(), [{"role": "user", "content": "work"}]
    image = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]
    assert not context_measurement.exact_view_fits(lambda: image, [], 71_808, SimpleNamespace()) and not asked
    assert context_measurement.exact_view_fits(lambda: rows, [], 71_808, start) and len(asked) == 1
    assert not context_measurement.exact_view_fits(lambda: rows, [], 69_999, start) and len(asked) == 1  # the same count
    assert not context_measurement.exact_view_fits(lambda: [*rows, *rows], [], 71_808, start) and len(asked) == 1
    raised = SimpleNamespace()
    assert not context_measurement.exact_view_fits(lambda: [{"role": "user", "content": "raises"}], [], 71_808, raised)
    assert raised.exact_view[1] == 0  # its one count was asked: none follows

    def broken():
        raise KeyError("the view's own walk")

    with pytest.raises(KeyError, match="the view's own walk"):
        context_measurement.exact_view_fits(broken, [], 71_808, SimpleNamespace())


@pytest.mark.parametrize("counted,fits", [(71_808, True), (71_809, False)])
def test_a_first_exact_count_admits_its_view_up_to_the_usable_input_and_not_a_token_over(monkeypatch, counted, fits):
    """Opus A2 r12: the first count's own boundary, pinned (a tolerance on it passed every other test); one rule
    answers the first count and its reuse."""
    monkeypatch.setattr(context_measurement, "_instance_count", lambda rows, _schemas, effort="", role="main": counted if rows() else 0)
    start, rows = SimpleNamespace(), [{"role": "user", "content": "work"}]
    assert context_measurement.exact_view_fits(lambda: rows, [], 71_808, start) is fits
    assert start.exact_view == (rows, counted)
    assert context_measurement.exact_view_fits(lambda: rows, [], 71_808, start) is fits  # the same count, reused


@pytest.mark.parametrize("configured", [1, None], ids=["owner-number", "none-chosen"])
def test_a_generation_on_the_servers_slot_leaves_the_view_unwalked(routes, monkeypatch, tmp_path, configured):
    """Astra r12: the slot an owner's number gives was tried before the view was walked, the one the server computes
    with when none is chosen only inside the count's preparation, after the walk: a generation holding it cost a walk
    for a count that could not open. Both are tried first now, and the pointer rescue stands as before."""
    from ouroboros import model_concurrency as slots

    local, _remote, _foreign = routes
    env, core, task, _refusals, view, usable = _refused_by_its_estimate(monkeypatch, tmp_path)
    counted, density = [], (usable + 100) / view
    _instance(monkeypatch, _exact(_dense_first(counted, density, density * 0.98)))
    monkeypatch.setattr(slots, "_chosen_cap", lambda: configured)
    queue, ordinary = slots.built_in_route(), context_measurement.exact_view_fits

    def beside_a_generation(*args):
        with slots.model_call_slot(queue["usage_model"], True, route=queue):
            return ordinary(*args)

    monkeypatch.setattr(context_measurement, "exact_view_fits", beside_a_generation)
    walks = _walks(monkeypatch)
    plan = _start(env, core, task, local)()
    assert plan.projection("nano").user_content_json.startswith('"[Exact task input source]')
    assert len(counted) == 1 and walks.count(False) == 0  # the cold count alone; no walk for the count


def test_a_count_goes_to_the_port_whose_slot_it_holds(monkeypatch, tmp_path):
    """Astra r13: the count's preparation read the server's port again after the slot was taken for the configured
    one, so a port changed while the view rendered had its count opened beside the generation holding that slot."""
    from ouroboros import local_model, model_concurrency as slots

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_MODEL_PORT", "31001")
    monkeypatch.setattr(slots, "_chosen_cap", lambda: None)
    ports = []

    def measure(payload, *, expected_port=None):
        ports.append(expected_port)
        return _exact(lambda _payload: 500, window=80_000)(payload)

    evidence = {"port": 31001, "context_window": 80_000, "process_id": 7, "confirmed": True}
    monkeypatch.setattr(local_model, "get_manager", lambda **_kw: SimpleNamespace(
        serving_context_evidence=lambda **_kw: evidence, measure_prepared_input=measure))

    def render():  # the configured port changes while the view renders
        monkeypatch.setenv("LOCAL_MODEL_PORT", "31002")
        return [{"role": "user", "content": "Synthetic task input."}]

    with slots.model_call_slot("local-model", True, route=slots.built_in_route(31002)):  # a generation there
        assert context_measurement._instance_count(render, []) == 500
    assert ports == [31001]  # 149ecf9f: [31002], beside that generation


@pytest.mark.parametrize("busy", [True, False], ids=["generation-on-it", "free"])
def test_the_cold_sample_renders_only_once_its_slot_is_held(routes, monkeypatch, tmp_path, busy):
    """Astra r13: the cold witness rendered its sample's story and room before it tried the server's slot; while a
    generation holds it, the start renders nothing for a count that cannot open."""
    from ouroboros import model_concurrency as slots

    monkeypatch.setattr(slots, "_chosen_cap", lambda: None)
    env, core, task, _lines = _seeded(tmp_path)
    counted, sampled, sample = [], [], context_measurement._cold_start_sample
    _instance(monkeypatch, _exact(lambda _payload: counted.append(1) or 30_000))
    monkeypatch.setattr(context_measurement, "_cold_start_sample", lambda *args: sampled.append(1) or sample(*args))
    with slots.model_call_slot("local-model", True, route=slots.built_in_route()) if busy else nullcontext():
        _start(env, core, task, routes[0])()
    assert (len(sampled), bool(counted)) == ((0, False) if busy else (1, True))


@pytest.mark.parametrize("effort,switch", [("none", {"enable_thinking": False}), ("high", {"enable_thinking": True}),
                                           ("", {"enable_thinking": True})])
def test_a_planning_count_prepares_the_template_switch_its_send_carries(routes, monkeypatch, tmp_path, effort, switch):
    """Astra r14: both planning counts prepared their candidate at effort "", while a start at effort ``none`` sends the
    template switch S3 added (``llm_local.carry_template_effort``): on Qwen's template the minimum view counted 71 808,
    its send 71 810 before the round's own lines. The cold witness and the minimum view's count prepare it at the
    start's effort and as Main's own work now: any other effort switches reasoning on, as Main's send does (#4711)."""
    from ouroboros.local_model_server import template_arguments

    asked = []
    _instance(monkeypatch, _exact(lambda payload: asked.append(template_arguments(payload)) or 30_000))
    env, core, task, _lines = _seeded(tmp_path)
    _start(env, core, task, routes[0], effort=effort)()  # cold: its witness counts what it will send
    assert asked and all(arguments == switch for arguments in asked)  # 1774c1fb: {} at effort none
    asked.clear()
    rows = [{"role": "user", "content": "work"}]
    assert context_measurement.exact_view_fits(lambda: rows, [], 71_808, SimpleNamespace(effort=effort))
    assert asked == [switch]


def test_a_cold_counts_work_stays_in_the_build_receipt_as_calibration(routes, monkeypatch, tmp_path):
    """Astra r12: a cold local start's count renders and seals a sample of what the build renders again by design;
    r12 kept that work out of the build's receipt (a window nobody read). It now stands there under
    ``calibration.<verb>``, apart from the pass's own verbs and repeats: no false HOST WORK BEYOND ONE PASS."""
    from collections import Counter

    from ouroboros import context_health, memory_view
    from ouroboros.context_timing import counted as count_work, measured_sections, section_spans
    from ouroboros.transcript_prefix import _running_code

    local, _remote, _foreign = routes
    env, core, task, _lines = _seeded(tmp_path)
    _instance(monkeypatch, _exact(lambda _payload: 30_000))
    operations = Counter()

    def observed(verb, n=1, key=None):
        operations[verb] += n
        return count_work(verb, n, key)

    monkeypatch.setattr(context_measurement, "counted", observed)
    monkeypatch.setattr(memory_view, "counted", observed)
    with measured_sections():
        _start(env, core, task, local)()
        work = section_spans()["work"]
    assert work["calibration.request_serializations"] and work["calibration.view_renders"]  # its sample, sealed
    for verb in ("request_serializations", "view_renders"):
        assert work[verb] + work[f"calibration.{verb}"] == operations[verb]
    assert context_health._host_work_line([{"type": "context_memory_view", "code": _running_code(), "work": work}]) == ""


def _alternates(rows):
    """Whether ``rows`` pass a strict chat template's check (Mistral Small 3.2's class, ``local_role_order``): among
    user turns and answers without calls, each follows a turn of the other role, from a user turn."""
    turns = [row["role"] for row in rows
             if row["role"] == "user" or row["role"] == "assistant" and not row.get("tool_calls")]
    return all(role == ("user", "assistant")[index % 2] for index, role in enumerate(turns))


def _strict(tokens, taken):
    """A built-in server whose formatter applies such a template: a count of turns it refuses fails in the formatter,
    as llama-cpp-python's does. ``taken``: for every count asked, whether the formatter took its turns."""
    exact = _exact(tokens, window=80_000)

    def measure(payload, **_kw):
        taken.append(_alternates(payload["messages"]))
        return exact(payload) if taken[-1] else {"supported": False, "input_is_exact": False, "input_tokens": None,
                                                 "reason": "formatter_measurement_failed:TemplateError"}
    return measure


@pytest.mark.parametrize("template,record,quoted", [
    ("strict", False, True), ("strict", True, True), ("strict", False, False), ("accepting", False, True),
], ids=["strict", "strict-with-a-record", "strict-one-user-turn", "accepting"])
def test_a_cold_count_is_no_sender_on_a_strict_templates_route(routes, monkeypatch, tmp_path, template, record, quoted):
    """The seam with #4770 (``local_role_order``; its council S4: a strict route's record is read by the three senders
    alone, never by an estimate, and an estimate prices the ordinary copy). The cold count and the built-in sender
    prepare their request in one function (``_prepared_local_candidate``), so a count taken with the sender's default
    read the record, and where the formatter refused the ordinary copy it counted the alternating one and wrote the
    record itself. The count names the ordinary copy instead. A start whose request holds two user turns side by side
    (``quoted``: a quoted source after its task), which a strict template refuses: its count fails quietly, with a
    confirmed record too, reads no record and changes none, and the start plans on the cold estimate, as the
    development branch does. A start of one user turn is counted on a strict template as well (a count carries no
    clock line). The send of each start then goes as #4770 pins it: the ordinary copy refused, the alternating one
    counted and sent, the route confirmed by that send; with a record the alternating copy first and the record not
    renewed. On an accepting template the ordinary copy is counted, its turns apart, and sent; no record anywhere."""
    from ouroboros import llm_local, local_role_order, model_concurrency
    from ouroboros.context_budget import REPLY_CITATION_KIND, bound_host_row

    local, _remote, _foreign = routes
    monkeypatch.setattr(local_role_order, "_records", {})  # this test's own: no other test's route reaches it
    env, core, task, _lines = _seeded(tmp_path)
    source = bound_host_row(REPLY_CITATION_KIND, "A program's earlier answer, which the person replied to.")
    core = replace(core, supplementary_messages_json=json.dumps([source] if quoted else [], ensure_ascii=False,
                                                                sort_keys=True))
    counted, taken, touched = [], [], []
    tokens = _uniform(counted, 1.2)
    _instance(monkeypatch, _strict(tokens, taken) if template == "strict" else _exact(tokens, window=80_000),
              window=80_000)
    for name in ("alternating_route", "remember_alternating"):  # the sender's reading and writing of the record
        monkeypatch.setattr(llm_local, name, lambda *args, _name=name, _real=getattr(llm_local, name): (
            touched.append(_name), _real(*args))[1])
    route = {"local_dispatch_base_url": model_concurrency.built_in_route()["base_url"], "resolved_model": "local-model"}
    if record:
        local_role_order.remember_alternating(route, "local")  # an earlier send confirmed the route
    held = dict(local_role_order._records)

    plan = _start(env, core, task, local)()
    assert not touched and local_role_order._records == held  # the count read no record and changed none
    assert not _start_witnesses(tmp_path)
    if template == "strict" and quoted:  # one count asked, the ordinary copy's: refused, and the start is cold
        assert taken == [False] and not counted and plan.cold_sample is None
        assert plan.projection("nano").calibration_ratio == 1.0
        # Neon r35 ("seam A"): planning wrote no record before any send, and no count of the alternating copy
        # was divided by the ordinary rows' characters
        assert bool(local_role_order._records) is record
    else:  # the ordinary copy counted, its user turns apart, and the start planned at its density
        [sample] = counted
        assert taken == ([True] if template == "strict" else [])
        assert [row["role"] for row in sample["messages"]] == ["system", "user"] + (["user"] if quoted else [])
        assert plan.projection("nano").calibration_ratio == pytest.approx(plan.cold_sample[3])
        assert plan.cold_sample[3] == pytest.approx(1.2, rel=0.01)

    taken.clear()
    message, _passes, sent, _call = _first_round(env, task, plan, monkeypatch)  # that start's send
    assert len(sent) == 1 and message["content"] == "Reply." and "alternating_route" in touched  # a sender reads it
    assert _alternates(sent[0]["messages"]) is (template == "strict")
    assert (source["content"] in _flat(sent[0]["messages"])) is quoted
    if template == "accepting":
        assert "remember_alternating" not in touched and not local_role_order._records
    elif record:  # the record's copy first, never refused; the record neither renewed nor rewritten
        assert taken == [True] and "remember_alternating" not in touched and local_role_order._records == held
    else:  # the ordinary copy refused, the alternating one counted and sent, the route confirmed by this send
        assert taken == [False, True] and touched[-1] == "remember_alternating"
        [(key, (_expiry, confirmed))] = local_role_order._records.items()
        assert key == local_role_order._key(route, "local") and confirmed is True
