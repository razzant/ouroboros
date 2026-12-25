"""Main's Nano meter must follow its start producers without publishing Chronicle facts."""
import json
import socket
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, config, context_fit, memory_budget
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory import Memory
from tests._dialogue import confirm_first_use, import_all


@pytest.fixture
def profile(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)

    def no_network(*_args):
        pytest.fail("This synthetic profile must not use the network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)
    memory = Memory(tmp_path, repo)
    memory.identity_path().parent.mkdir(parents=True)
    memory.identity_path().write_text("Synthetic identity", encoding="utf-8")
    memory.scratchpad_path().write_text("Synthetic scratchpad", encoding="utf-8")
    confirm_first_use(tmp_path)
    import_all(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated(wait=True)["kind"] == "activation"
    return tmp_path


@pytest.mark.parametrize("long", [False, True], ids=["short", "long"])
def test_meter_uses_the_minimum_start_knowledge_form(profile, long):
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note
    from ouroboros.memory_floor import _host_steps
    from ouroboros.section_floor import predicted_section, section_views, view_tokens

    marker = "The glass orchard is the summary witness."
    summary = marker + (" Extra words in the summary." * 180 if long else "")
    address = resolve_knowledge_address(profile, "parity-topic", "global")
    assert write_knowledge_note(address, f'---\nsummary: "{summary}"\n---\n# Parity topic\n', "overwrite", writer="turn").ok
    captured = memory_budget._capture(profile, {})
    core = captured[0]
    part = next(p for p in (*core.semi_stable_sections, *core.dynamic_head_sections, *core.dynamic_sections)
                if p.section_id == "knowledge_index")
    # Only the variable contribution is needed here. Give the index 240 estimated tokens
    # beside a synthetic fixed minimum frame; use the ordinary host walk to select its form.
    def price(forms):
        return 30_000 + view_tokens(forms.get(part.section_id, part.full_text))

    receipts, _ = _host_steps([part], [], measure=price, shortest=lambda forms, _limit: price(forms),
                              window=30_240 + 8_192, reserve=8_192, ratio=1, saving=0, root=str(profile),
                              task_id="fixture", retain=predicted_section)
    native = section_views([part], receipts).get(part.section_id, part.full_text)
    rows, _ = list(memory_budget._variants(*captured, None, window_tokens=30_240 + 8_192))[2]
    metered = "\n".join(str(row["content"]) for row in rows)
    assert "parity-topic" in native and "parity-topic" in metered
    assert price({part.section_id: native}) <= 30_240
    assert (marker in native) is not long, (price({}), price({part.section_id: native}))
    assert (marker in metered) == (marker in native), (
        f"full={view_tokens(part.full_text)}, bare outline={view_tokens(part.operative_view)}, "
        f"native chosen={view_tokens(native)} estimated tokens; index allowance=240"
    )


@pytest.mark.parametrize("ack", [None, 60_000], ids=["no-ack", "60k-ack"])
def test_compatible_meter_uses_main_window_authority(profile, monkeypatch, ack):
    from ouroboros import memory_budget_counter
    from ouroboros.llm_routing import resolve_target
    from ouroboros.nano_budget_reference import LEXICAL_COUNT, _CHAT
    from ouroboros.server_window import SOURCE_SERVER_METADATA

    model, url = "openai-compatible::example", "http://127.0.0.1:8766/v1"
    settings = {"OUROBOROS_MODEL": model, "OPENAI_COMPATIBLE_BASE_URL": url, "OPENAI_COMPATIBLE_API_KEY": "synthetic"}
    monkeypatch.setattr(config, "runtime_settings", lambda: dict(settings))
    route, _ = context_fit._context_route({})
    declaration = {key: route[key] for key in ("model", "provider", "base_url")}
    assert declaration == {"model": model, "provider": "openai-compatible", "base_url": url}
    fp = ce.route_fingerprint(**declaration)
    binding = dict(port=None, process_id="fixture", context_window=80_000)
    metadata = ce.CapabilityEvidence(80_000, "confirmed", SOURCE_SERVER_METADATA, fp, model, "openai-compatible",
                                     ts=ce.utc_now_iso(), window_instance_id=binding["process_id"])
    ce._store_evidence(profile, "probes", fp, metadata.to_json())
    if ack:
        assert ce.record_owner_ack(profile, **declaration, window_tokens=ack)["route_fp"] == fp
    route, evidence = context_fit.resolve_context_fit_route({}, allow_fetch=False)
    main_window = context_fit.route_window(route, evidence, "nano")[-1]
    assert (main_window.total.tokens, main_window.total.source) == (
        ack or 80_000, ce.SOURCE_OWNER_ACK if ack else SOURCE_SERVER_METADATA)

    def counted(count, digest="synthetic"):
        return dict(**binding, input_is_exact=True, input_tokens=count, reference_text_tokens=LEXICAL_COUNT,
                    tokenizer_template_provenance=dict(source="llama_cpp_apply_template", library_version="fixture",
                                                      formatter="apply-template", rendered_prompt_sha256=digest))

    def probe(payload):
        assert payload["messages"][0]["content"] == "Keep the owner’s words."
        thinking = payload.get("chat_template_kwargs", {}).get("enable_thinking", True)
        count, digest = next(iter(_CHAT[thinking]))
        return counted(count, digest)

    rendered_windows = []

    @contextmanager
    def counter(current, selected):
        # Substitute the model I/O only, not capability precedence or the meter's capture/render/budget.
        target = resolve_target(selected, settings=current)
        assert target["base_url"] == url and target["resolved_model"] == "example"
        def measure(public, expected, payloads):
            assert probe(public) == expected
            for payload in payloads:
                facts, = [row["content"] for row in payload["messages"] if row["content"].startswith("[CONTEXT_FACTS]")]
                window, = [cell for cell in facts.split(" | ") if cell.startswith("window ") and not cell.startswith("window evidence:")]
                rendered_windows.append(window)
                yield counted(len(json.dumps(payload, ensure_ascii=False)) // 4)

        yield SimpleNamespace(probe=probe, measure=measure), {**binding, "target": target}

    monkeypatch.setattr(memory_budget_counter, "standalone_counter", counter)
    result = memory_budget.measure_main_memory_budget(settings, profile)
    assert result["status"] == "measured", result
    assert result["window_tokens"] == main_window.total.tokens, (
        f"server={binding['context_window']}, Main={main_window.total.tokens} ({main_window.total.source}), "
        f"meter={result['window_tokens']}"
    )
    assert len(rendered_windows) == 3 and len(set(rendered_windows)) == 1
    source = "owner confirmation" if ack else "the server's own window"
    assert rendered_windows[0].startswith(f"window {main_window.total.tokens:,} total: {source}")
    assert f"; usable input {main_window.usable:,}; reply reserve 8,192" in rendered_windows[0]
    if ack:
        assert "; the server's own window says 80,000 total (" in rendered_windows[0]


def test_meter_prices_main_runtime_under_an_old_task_snapshot(profile, monkeypatch):
    from ouroboros import context, memory_budget_counter, reviewer_slot_config
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.llm_routing import resolve_target
    from ouroboros.loop_messages import subagents_fact_line
    from ouroboros.nano_budget_reference import LEXICAL_COUNT, _CHAT
    from ouroboros.route_choice import live_route_scope
    from ouroboros.settings_integrity import runtime_setting, task_settings_scope, task_settings_snapshot
    from ouroboros.settings_scales import effort_range
    from tests.test_memory_budget import _configured_reviewers

    settings = {**config.SETTINGS_DEFAULTS, "OUROBOROS_MODEL": "openai-compatible::example",
                SUBAGENTS_SETTING: _configured_reviewers("snapshot-effort-reviewer", session=True),
                "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:8766/v1", "OPENAI_COMPATIBLE_API_KEY": "synthetic",
                "OUROBOROS_EFFORT_MIN": "none", "OUROBOROS_EFFORT_TASK": "none", "OUROBOROS_EFFORT_MAX": "medium",
                "OUROBOROS_WEBSEARCH_BACKEND": "ddgs", "OUROBOROS_SUBAGENTS_MODE": "swarm"}
    old = {**settings, "OUROBOROS_EFFORT_TASK": "medium", "OUROBOROS_WEBSEARCH_BACKEND": "auto",
           "OUROBOROS_SUBAGENTS_MODE": "off"}
    target = resolve_target(settings["OUROBOROS_MODEL"], settings=settings)
    binding = dict(port=None, process_id="fixture", context_window=80_000, target=target)
    monkeypatch.setattr(context, "utc_now_iso", lambda: "2026-12-11T00:00:00+00:00")
    settings_path = profile / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    settings_path.write_text(json.dumps({"OUROBOROS_WEBSEARCH_BACKEND": "auto", "OUROBOROS_SUBAGENTS_MODE": "off",
                                          SUBAGENTS_SETTING: settings[SUBAGENTS_SETTING]}), encoding="utf-8")

    def counted(count, digest="synthetic"):
        return dict(process_id=binding["process_id"], context_window=binding["context_window"],
                    input_is_exact=True, input_tokens=count, reference_text_tokens=LEXICAL_COUNT,
                    tokenizer_template_provenance=dict(source="llama_cpp_apply_template", library_version="fixture",
                                                      formatter="apply-template", rendered_prompt_sha256=digest))

    def probe(payload):
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        return counted(*next(iter(_CHAT[False])))

    rendered = []
    capture = memory_budget._capture

    def observe(*args):
        result = capture(*args)
        review = next(p for p in result[0].semi_stable_sections if p.section_id == "review_pool")
        (seat,) = json.loads(review.full_text.split("\n\n", 1)[1])["pool"]
        assert seat["seat_id"] == "snapshot-effort-reviewer" and seat["effort"] == "medium"
        return result

    monkeypatch.setattr(memory_budget, "_capture", observe)
    monkeypatch.setattr(reviewer_slot_config, "live_effort_range", lambda: {"min": "none", "recommended": "max", "max": "ultra"})

    def measure(public, expected, payloads):
        assert probe(public) == expected
        for payload in payloads:
            text = "\n".join(str(row["content"]) for row in payload["messages"])
            runtime, _ = json.JSONDecoder().raw_decode(text.split("## Runtime context\n\n", 1)[1])
            rendered.append((runtime, text))
            yield counted(len(text))  # deterministic substitute for model I/O only

    @contextmanager
    def counter(current, model):
        assert current == settings and model == settings["OUROBOROS_MODEL"]
        yield SimpleNamespace(probe=probe, measure=measure), binding

    monkeypatch.setattr(memory_budget_counter, "standalone_counter", counter)
    with task_settings_scope(task_settings_snapshot(old, old)), live_route_scope():
        assert subagents_fact_line() == "Subagents: Off — set by my human for this chat"
        result = memory_budget.measure_main_memory_budget(settings, profile)
        assert subagents_fact_line() == "Subagents: Off — set by my human for this chat"
        assert effort_range()["recommended"] == "medium"
        assert runtime_setting("OUROBOROS_WEBSEARCH_BACKEND") == "auto"

    assert result["status"] == "measured", result
    assert len(rendered) == 3
    supervision = "schedule_subagent on an Agent-session row creates a supervising child on openai-compatible::example; its calls bill as unknown;"
    for runtime, text in rendered:
        assert runtime["effort_range"]["recommended"] == "none"
        assert runtime["capabilities"]["web_search_route"]["source"] == "ddgs"
        assert "example (local)" not in text
        (header,) = [line for line in text.splitlines() if line.startswith("[CONTEXT_FACTS]")]
        assert [cell for cell in header.split(" | ") if cell.startswith("model ")] == [
            "model openai-compatible::example"]
        assert [line for line in text.splitlines() if line.startswith("Subagents:")] == [
            "Subagents: Swarm — set by my human for this chat"]
    assert supervision not in rendered[0][1] and all(supervision in text for _, text in rendered[1:])


def test_read_only_meter_keeps_the_chronicle_tail_when_a_page_writer_finishes(profile):
    from ouroboros import chat_chain, dialogue_store, memory_inventory
    from ouroboros.tools.chronicle import page_covers

    store = ChronicleStore(profile)
    writer = "synthetic-page-writer"
    dialogue_store.append(profile, "chat", dict(chat_id=1, direction="in", ts="2026-09-03T00:00:00+00:00",
                                               text="A row for the author to seal"))
    ((address, _, position),) = chat_chain.iter_room_rows(profile, "1")
    page = store.publish_page(room_id="1", text="I sealed the first row.",
                              covers=page_covers(profile, "1", from_addr=address, to_addr=address)["covers"],
                              metadata={"terminal_after_pos": position},
                              author={"kind": "mind", "task_id": writer, "focus": {"role": "root", "task_id": writer}})
    assert page.ok, page
    assert memory_inventory.fill_tail(profile, lambda: False) == {"state": "done", "items": 1}
    dialogue_store.append(profile, "chat", dict(chat_id=1, direction="out", task_id=writer, type="task_summary",
                                               status="completed", ts="2026-09-03T00:01:00+00:00", text="Finished"))
    terminal = list(chat_chain.iter_room_rows(profile, "1"))[-1][0]
    terminal_ref = chat_chain.format_address(terminal)
    before = store.tail_state(), sha256(store.index_path.read_bytes()).hexdigest()
    assert before[0]["complete"] and before[0]["upper"] < dialogue_store.stream_end(profile, "chat")

    try:
        _, capture, _, _ = memory_budget._capture(profile, {})
        (entry,) = [row for row in capture["memory_view"].story if row["id"] == page.record["id"]]
        assert any(terminal_ref in line for line in entry["terminal_links"]), entry
    finally:
        after = store.tail_state(), sha256(store.index_path.read_bytes()).hexdigest()
        assert after == before, f"read-only capture changed Chronicle tail/index: {before} -> {after}"
