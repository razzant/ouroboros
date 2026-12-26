import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import config, local_model, memory_budget
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory import Memory


@pytest.mark.parametrize("url", ["http://192.168.0.8:8080/v1", "http://lab.local:8080/v1", "https://api.example.test/v1",
                                 "http://secret@127.0.0.1:8080/v1"])
def test_standalone_measurement_only_targets_its_credential_free_loopback_address(url):
    from ouroboros.memory_budget_counter import CounterUnavailable, _loopback_root

    with pytest.raises(CounterUnavailable, match="non_loopback_counter"):
        _loopback_root(url)
    for host in ("127.1", "[::1]", "localhost"):
        assert _loopback_root(f"http://{host}:8080/v1").geturl() == f"http://{host}:8080"


def test_pinned_templates_reconcile_the_same_memory_with_a_physical_first_round(tmp_path, monkeypatch):
    sprint = os.getenv("NANO_METER_REFERENCE_SPRINT")
    assets = os.getenv("NANO_METER_REFERENCE_ASSETS")
    if not (sprint or assets):
        pytest.skip("Requires the existing pinned tokenizer/template assets, not weights")
    import socket
    from hashlib import sha256

    from ouroboros import context, deployment_policy, send_clock
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from scripts import nano_reference_capacity as ci

    if sprint:
        monkeypatch.syspath_prepend(str(Path(sprint) / "nano-ref-wheels"))
    assets = Path(assets) if assets else Path(sprint) / "nano-ref-assets"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "REPO_DIR", ci.ROOT)
    monkeypatch.setattr(context, "utc_now_iso", ci.WHEN.isoformat)
    monkeypatch.setattr(send_clock, "_now", lambda: ci.WHEN)
    monkeypatch.setattr(deployment_policy, "organization_rules", lambda: "Keep the synthetic glasshouse policy verbatim. \n")
    monkeypatch.setattr("ouroboros.contracts.skill_manifest.host_platform", lambda: ci.REFERENCE_PLATFORM)
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("No network in the Nano pair"))
    monkeypatch.setattr(socket.socket, "connect_ex", lambda *_: pytest.fail("No network in the Nano pair"))
    roster = _configured_reviewers("reference-pair-critic", session=True)
    monkeypatch.setenv(SUBAGENTS_SETTING, roster)
    monkeypatch.setenv("OUROBOROS_SUBAGENTS_MODE", "auto")
    monkeypatch.setenv("USE_LOCAL_MAIN", "1")
    monkeypatch.setenv("OUROBOROS_MODEL", "local-model")
    usage = {family: ci.reference_counter({name: ci.read_pin(assets / family / name, pin, "", False)
                                          for name, pin in pins.items()}, bos)
             for family, (_, _, bos, pins) in ci.MODELS.items()}
    work = ci.working_text(usage, 15_000)
    try:
        state, witnesses = _seed_pair(tmp_path, ci, assets)
        sources = (ChronicleStore(tmp_path).log_path, tmp_path / "memory" / "identity.md",
                   tmp_path / "memory" / "scratchpad_blocks.json", tmp_path / "memory" / "registry.md",
                   *sorted((tmp_path / "memory" / "knowledge").glob("*.md")))

        def stable():
            return sha256(b"".join(sha256(p.read_bytes()).digest() for p in sources) + state["rules"].encode()).hexdigest()

        settings = {**config.load_settings(), SUBAGENTS_SETTING: roster, "USE_LOCAL_MAIN": True, "OUROBOROS_MODEL": "local-model",
                    "OUROBOROS_SAFETY_OWNER_RULES": state["rules"]}
        revision = stable()
        for family, (count, tokens) in usage.items():
            _assert_pins(family, count, tokens)
            sent = ci.capture_start(work, family, count, {}, present=True, sizes=None, installed=state, tokens=tokens)
            assert stable() == revision, "the ordinary round changed the synthetic memory used for this pair"
            read = _measure_pair(tmp_path, monkeypatch, ci, family, count, tokens, settings)
            assert stable() == revision, "the meter published memory rather than measured it"
            spans = _assert_pair(ci, family, count, tokens, sent, work, read, witnesses, revision)
            standalone = {**settings, "USE_LOCAL_MAIN": False, "OUROBOROS_MODEL": "openai-compatible::reference",
                          "OPENAI_COMPATIBLE_BASE_URL": f"http://127.0.0.1:{ci.PORT}/v1",
                          "OPENAI_COMPATIBLE_API_KEY": "synthetic"}
            compatible = _measure_pair(tmp_path, monkeypatch, ci, family, count, tokens, standalone, local=False)
            assert stable() == revision, "standalone meter published memory"
            _assert_standalone_pair(ci, family, count, sent, read, compatible, spans)
    finally:
        ci.release_profile(tmp_path)


def _assert_pins(family, count, tokens):
    from ouroboros.local_model_server import template_arguments
    from ouroboros.nano_budget_reference import MIXED, identify, probe, prompt_sha

    for thinking in (False, True):
        payload = probe("local-model", thinking)
        rendered = count(payload["messages"], payload["tools"], arguments=template_arguments(payload), text=True)
        assert identify(thinking, tokens(MIXED), prompt_sha(rendered), tokens(rendered)) == family


def _seed_pair(root, ci, assets):
    from ouroboros import chat_chain, dialogue_store
    from ouroboros.chronicle_lead import LEAD_RULE_VERSION
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note
    from ouroboros.late_review_marks import publish_late_review
    from ouroboros.skill_loader import SkillReviewState, load_skill, save_enabled, save_review_state
    from ouroboros.store_import import ensure_current_store
    from ouroboros.tools.chronicle import page_covers
    from tests.test_late_review_marks import _record

    builtins, extensions = ci.install_default_builtins(root)
    ci.install_instruction(root, ci.reference_instruction(ci.read_pin(
        assets / ci.ANTI_SLOP, ci.SKILL_PIN, "", False)))
    memory = Memory(root, ci.ROOT)
    sizes = ci.marked_sizes(225)
    seeded = ci.seed_memory(memory, sizes)
    memory.world_path().write_text("# Synthetic world\n\n## Measured facts\n\n" + "This synthetic room has a violet window. " * 60,
                                  encoding="utf-8")
    rules = ci.abracadabra("Nano rules", sizes["rules"])
    seeded["owner_rules"] = rules
    marker = {"registry": "Registry Astral Ladder", "story": "Story Magnetic Compass",
              "held": "Held Mineral Cabinet", "late_reviews": "Late Resin Lens",
              "extra": "Extra Lacquered Beaker"}
    (root / "memory" / "registry.md").write_text(f"## {marker['registry']}\n\nDo not print this registry body in the outline.\n")
    store = ChronicleStore(root)
    author = {"kind": "mind", "task_id": "fixture", "focus": {"role": "root", "task_id": "fixture"}}
    source = store.write_note(room_id="1", task_id="fixture", text="Recall one compass.", author=author)
    account = store.publish_account(room_id="1", text=marker["story"] + ".",
                                    sources=[source.record["id"]], author=author)
    assert account.ok and store.select_account(account.record["id"], replaces=[], author=author, reason="fixture").ok
    dialogue_store.append(root, "chat", {"chat_id": 1, "ts": "2026-06-01T12:00:00+00:00",
                          "direction": "out", "text": "We repaired the sundial."}, emit_live=False)
    (page_row,) = [addr for addr, row, _ in chat_chain.iter_rows(root) if row.get("text") == "We repaired the sundial."]
    covers = page_covers(root, "1", from_addr=page_row, to_addr=page_row)["covers"]
    page = store.publish_page(room_id="1", author=author, covers=covers,
                              text="The sundial was repaired. " + "Details of the synthetic repair. " * 16,
                              metadata={"lead_rule": LEAD_RULE_VERSION})
    assert page.ok, page
    held = f'---\nclaims: ["room:1"]\nsummary: Pair witness\n---\n{marker["held"]}.\n\n## Detail\nSynthetic only.'
    assert write_knowledge_note(resolve_knowledge_address(root, "meter-claimed", "global"), held, "overwrite", writer="turn").ok
    # The review mark tests standing memory, not the routing history of a previous root task.
    assert publish_late_review(root, _record(root, "meter-late", 1, marker["late_reviews"], room_id="1")).status == "saved"
    folder = root / "skills" / "external" / "meter-extra"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text('---\nname: meter-extra\ndescription: Meter fixture.\nversion: 0.1.0\n'
                                     f'always_in_context: true\n---\n{marker["extra"]}.\n')
    skill = load_skill(folder, root)
    save_review_state(root, skill.name, SkillReviewState(status="pass", content_hash=skill.content_hash))
    save_enabled(root, skill.name, True, actor="nano-reference")
    # The first send writes to current.sqlite. Start both readers on the same initialized profile.
    ensure_current_store(root, with_children=False)
    return dict(builtins=builtins, extension_tools=extensions, seeded=seeded, rules=rules), marker


def _measure_pair(root, monkeypatch, ci, family, count, tokens, settings, *, local=True):
    from contextlib import contextmanager

    from ouroboros import memory_budget_counter
    from ouroboros.llm_routing import resolve_target
    from ouroboros.local_model_server import input_fingerprint, template_arguments
    from ouroboros.nano_budget_reference import MIXED, prompt_sha
    from tests._nano_context_fixture import llama_cpp_template_arguments

    binding = dict(confirmed=True, context_window=ci.WINDOW, port=ci.PORT, process_id=ci.PID,
                   source="owned_server_arguments")
    calibration = f"pinned:{family}"
    standalone_id = prompt_sha(f"standalone:{family}")[:16]
    envelopes = []

    def exact(payload, *, public=False):
        arguments = (template_arguments if local else llama_cpp_template_arguments)(payload)
        prompt = count(payload["messages"], payload.get("tools"), arguments=arguments, text=True)
        envelopes.append(payload)
        facts = dict(process_id=ci.PID if local else standalone_id, context_window=ci.WINDOW,
                     input_is_exact=True, input_tokens=tokens(prompt), tokenizer_template_provenance=dict(
                         source="serving_llama_formatter" if local else "llama_cpp_apply_template",
                         library_version="pinned-reference" if local else standalone_id,
                         formatter=family if local else "apply-template", rendered_prompt_sha256=prompt_sha(prompt)))
        if local:
            facts["tokenizer_template_provenance"]["chat_format"] = family
            facts.update(loaded_only=True, native_input_sha256=input_fingerprint(payload),
                         calibration_identity=calibration)
        if local or public:
            facts["reference_text_tokens"] = tokens(MIXED)
        return facts

    def probe(payload):
        assert not envelopes and payload["messages"][0]["content"] == "Keep the owner’s words."
        return exact(payload, public=True)

    @contextmanager
    def builtin(_manager, serving):
        assert serving == binding
        yield SimpleNamespace(probe=probe, measure=lambda _: pytest.fail("companion got private memory"),
                              open_batch=lambda: pytest.fail("in-process count must not open a serving batch"),
                              revalidate_vocabulary=lambda _: None), binding

    def standalone_measure(public, expected, payloads):
        assert captures and len(envelopes) == 1 and envelopes[0] == public
        assert exact(public, public=True) == expected
        return map(exact, payloads)

    @contextmanager
    def standalone(current, model):
        assert current == settings and model == "openai-compatible::reference"
        yield SimpleNamespace(probe=probe, measure=standalone_measure), dict(
            port=None, process_id=standalone_id, context_window=ci.WINDOW,
            target=resolve_target(model, settings=current))

    def vocabulary(_artifact, evidence, public):
        assert evidence["calibration_identity"] == calibration and envelopes == [public]
        return lambda payloads: [exact(payload)["input_tokens"] for payload in payloads]

    manager = SimpleNamespace(serving_context_evidence=lambda **_: binding.copy(), serving_artifact=lambda: {})
    captures, capture = [], memory_budget._capture

    def observe(*args):
        captures.append(snapshot := capture(*args))
        return snapshot

    with monkeypatch.context() as scope:
        scope.setattr(memory_budget, "_capture", observe)
        scope.setattr(memory_budget_counter, "built_in_counter", builtin)
        scope.setattr(memory_budget_counter, "standalone_counter", standalone)
        scope.setattr(memory_budget_counter, "owned_vocabulary_counter", vocabulary)
        scope.setattr(local_model, "get_manager", lambda **_: manager)
        scope.setattr(local_model, "local_dispatch_port", lambda: ci.PORT)
        pending = {"identity": "Pending identity witness. Новое."} if local else None
        fact = memory_budget.measure_main_memory_budget(settings, root, pending_edits=pending)
    diagnostic = (family, "built-in" if local else "standalone", fact, len(captures), len(envelopes))
    assert fact["status"] == "measured" and fact["reference"] == family and fact["model"] == settings["OUROBOROS_MODEL"], diagnostic
    # Built-in: probe and four renders including the draft. Standalone: two public probes and three renders.
    assert len(captures) == 1 and len(envelopes) == 5, diagnostic
    return fact, captures[0], envelopes[1 if local else 2:]


def _assert_pair(ci, family, count, tokens, sent, work, read, witnesses, revision):
    from ouroboros.held_notes import HeldNoteSection
    from ouroboros.local_model_server import template_arguments
    from ouroboros.memory_floor import telling_level
    from ouroboros.memory_view import _room_parts, render_story
    from ouroboros.subagent_runtime import subagent_supervision_fact_line

    # Independent deletion on the actual composed request, then exact re-tokenisation; not isolated string costs.
    fact, capture, (frame, base, full, pending) = read
    core, captured, _, _ = capture
    sections = {p.section_id: p for p in (*core.semi_stable_sections, *core.dynamic_head_sections, *core.dynamic_sections)}
    snapshot = captured["memory_view"]
    spans = {key: sections[key].full_text for key in ("identity", "scratchpad", "shared_understanding", "owner_rules")}
    native = _native_forms(core, sections.values())
    spans.update(knowledge_index=native["knowledge_index"], registry=native["registry"])
    assert spans["registry"] == sections["registry"].full_text
    assert spans["knowledge_index"] != sections["knowledge_index"].full_text
    spans.update({key: part.full_text for key, part in sections.items() if isinstance(part, HeldNoteSection)})
    level = telling_level(snapshot)
    spans["story"] = render_story(snapshot, level)
    spans.update(item for item in _room_parts(snapshot, dict(level.addressed), lambda key, make: (key[0], make()))
                 if item[0] in ("late_reviews", "marks"))
    physical = sent["prepared"][family]
    native_room = _native_standing_room(ci, sent, physical["tools"])
    spans["floor_note"] = native_room.note
    assert native_room.story == spans["story"]
    assert native_room.room == "\n\n".join(spans[key] for key in ("late_reviews", "marks", "floor_note"))
    assert len(spans) == 11, sorted(spans)
    price = lambda payload: count(payload["messages"], payload.get("tools"), arguments=template_arguments(payload))
    rows = full["messages"]
    costs = {}
    for key, text in spans.items():
        assert text and rows[0]["role"] == "system"
        pruned, i = ci.remove_span(rows, text, role="system" if text in rows[0]["content"] else "user")
        assert i in (0, 1), key  # story resides in B; other memory may be carried by the C notice
        costs[key] = price({**full, "messages": rows}) - price({**full, "messages": pruned})
        rows = pruned
    assert rows == base["messages"] and full.get("tools") == base.get("tools")
    flatten = lambda payload: "\n".join(row["content"] for row in payload["messages"])
    assert all(word in flatten(full) for word in witnesses.values())
    assert all(word not in flatten(base) for key, word in witnesses.items() if key != "extra")
    assert witnesses["extra"] in flatten(base) and witnesses["extra"] not in flatten(frame)
    note = spans["floor_note"]
    assert note not in flatten(frame) and note not in flatten(base) and flatten(pending).count(note) == 1
    floor_cost = lambda payload, text: price(payload) - price({**payload, "messages": _wire_span(ci, payload["messages"], text)})
    full_note_tokens = floor_cost(full, note)
    pending_note_tokens = floor_cost(pending, note)
    assert min(full_note_tokens, pending_note_tokens) > 0
    # The counterfactual reference has only default skills/Review, and no installation rules or startup notice.
    expected_frame = list(base["messages"])
    expected_frame, _ = ci.remove_span(expected_frame, sections["organization_rules"].full_text, role="system")
    expected_frame = _wire_span(ci, expected_frame, native["subagents"])
    supervision = subagent_supervision_fact_line({"use_local_model": True, "model": captured["settings"]["OUROBOROS_MODEL"]},
                                               catalog=captured["subagent_catalog"])
    assert " (local);" in supervision and supervision in flatten(full) and supervision not in flatten(frame)
    expected_frame = _wire_span(ci, expected_frame, supervision)
    reference = _native_forms(core, (captured["baseline_skills"], captured["baseline_review"]))
    for current, selected in ((sections["always_on_skills"].full_text, captured["baseline_instructions"]),
                              (native["installed_skills"], reference["installed_skills"]),
                              (native["review_pool"], reference["review_pool"]),
                              (sections["review_activity"].full_text, captured["baseline_review_activity"])):
        (i,) = [i for i, row in enumerate(expected_frame) if current in row["content"]]
        row = expected_frame[i]
        assert current and selected and row["content"].count(current) == 1
        expected_frame[i] = {**row, "content": row["content"].replace(current, selected, 1)}
    assert [row for row in expected_frame if not row["content"].startswith("[SYSTEM NOTICE]\n[CAPABILITY_")] == frame["messages"]
    assert frame["tools"] == base["tools"]  # the added skill is instruction-only; there is no schema change to price
    assert frame["messages"][-2:] == base["messages"][-2:] == full["messages"][-2:] == pending["messages"][-2:]
    assert frame["messages"][-2]["content"].startswith("[CONTEXT_FACTS]")
    f, b, s = price(frame), price(base), price(full)
    assert (f, b - f, s - b) == (fact["frame_tokens"], fact["installation_tokens"], fact["used_tokens"])
    assert fact["pending"]["used_tokens"] == price(pending) - b
    assert sum(costs.values()) == fact["used_tokens"] and min(costs.values()) > 0

    physical = {**physical, "chat_template_kwargs": physical["template_arguments"]}
    assert price(physical) == physical["input_tokens"]
    sent_rows = physical["messages"]
    sent_note = sent["observed"]["floor_note"]
    print(json.dumps({"family": family, "floor_note_tokens": {"meter": full_note_tokens, "pending": pending_note_tokens,
                      "physical": floor_cost(physical, sent_note) if sent_note else 0},
                      "physical_note_kind": sent_note.partition("\n")[0]}, sort_keys=True))
    assert all(word in flatten(physical) for word in witnesses.values())
    assert spans["registry"] in flatten(physical) and spans["registry"] in flatten(full)
    pressure_notice, _, _ = _split_opening(full["messages"][1]["content"])
    _, seam, physical_work = _split_opening(sent_rows[1]["content"])
    assert work in physical_work, (family, sent["round"], fact, physical_work[:400])
    assert full["messages"][1]["content"].endswith(seam + "(empty message)")
    assert physical["tools"] == full["tools"] and template_arguments(physical) == template_arguments(full)
    _compare_shared_wire(ci, sent, physical, full, capture, spans)
    _assert_round_fact_deletions(ci, sent, physical, full, capture, spans)
    clock = full["messages"][-1]
    wrong_zone = {**clock, "content": clock["content"].replace("sender's zone UTC:", "sender's zone Etc/UTC:")}
    with pytest.raises(AssertionError, match="reference Web clock"):
        _compare_shared_wire(ci, sent, physical, {**full, "messages": [*full["messages"][:-1], wrong_zone]}, capture, spans)
    runtime = _runtime_facts(sections["runtime"].full_text)
    heading = "## Runtime context\n\n"
    encode = lambda data: heading + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    for key in ("owner_client", "owner_client_note", "routing_contract"):
        with pytest.raises(AssertionError, match=key):
            _compare_runtime(encode(runtime), encode({k: v for k, v in runtime.items() if k != key}))
    for key in ("current_chat", "main_routing_manifest"):
        assert key not in runtime
        with pytest.raises(AssertionError, match=key):
            _compare_runtime(encode(runtime), encode({**runtime, key: {"unexpected": True}}))
    changed = _extra_shared_cell(physical)
    with pytest.raises(AssertionError, match="unexplained shared wire bytes"):
        _compare_shared_wire(ci, sent, changed, full, capture, spans)
    design = sections["design_bible"]
    assert native["design_bible"] != design.operative_view
    bare_design = {**full, "messages": _wire_span(ci, full["messages"], native["design_bible"], design.operative_view)}
    with pytest.raises(AssertionError, match="unexplained shared wire bytes"):
        _compare_shared_wire(ci, sent, physical, bare_design, capture, spans)

    # Keep the old CI definition on this very request: its six-producer ablation never removes the actual floor note.
    ci_f = ci.decompose(count, tokens, sent, family, work)["F"]
    six = ci.memory_spans(sent["observed"])
    lean = sent_rows
    for key in ci.MEMORY_PARTS:
        if key in six:
            lean, _ = ci.remove_span(lean, six[key], role="system" if six[key] in sent_rows[0]["content"] else "user")
    lean, _ = ci.remove_span(lean, work, role="user")
    physical_f = {**physical, "messages": lean}
    assert price(physical_f) == ci_f
    _compare_shared_wire(ci, sent, physical_f, base, capture, spans, old_frame=True)
    with pytest.raises(AssertionError, match="unexplained shared wire bytes"):
        _compare_shared_wire(ci, sent, _extra_shared_cell(physical_f), base, capture, spans, old_frame=True)

    # Independently add the reserved work to the metered frame in its wire position. The allocation is marginal.
    with_work = {**full, "messages": [full["messages"][0], {"role": "user", "content": pressure_notice + seam + physical_work},
                                       *full["messages"][2:]]}
    work_delta = price(with_work) - s
    limit = ci.WINDOW - 8_192 - 15_000 - b
    assert fact["available_tokens"] == limit and not fact["write_limited"]
    assert ci.WINDOW - price(with_work) - 8_192 == limit - fact["used_tokens"] + 15_000 - work_delta
    print(json.dumps({"family": family, "memory_revision": revision, "sent": price(physical), "F": f, "X": b - f,
                      "S": s - b, "M": limit, "parts": costs, "shared_wire_equal": True, "ci_F6": ci_f,
                      "work_delta": work_delta, "reply_room": ci.WINDOW - price(with_work)}, sort_keys=True))
    return spans


def _native_standing_room(ci, sent, tools):
    from dataclasses import replace

    from ouroboros import memory_floor as floor
    from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS
    # Select the reference form on the actual Main capture, with no chat/work material in that form.
    # This oracle has no dependency on the meter's rendered blocks or its receipt.
    snapshot = replace(sent["observed"]["core"].memory_view,
                       room=None, conversations=(), owner_words="")
    level = floor.telling_level(snapshot)
    assert dict(level.steps) == {"F5l": 1}
    view = floor.render_view_for_mode(snapshot, mode="nano", owner_mode="nano", window_tokens=ci.WINDOW,
                                      known_window=True, output_reserve=NANO_MIN_HEADROOM_TOKENS,
                                      ratio=1.0, non_memory_tokens=0, level=level,
                                      tool_names=[schema["function"]["name"] for schema in tools])
    assert view.note.startswith("### Physical floor\n") and view.room.endswith("\n\n" + view.note)
    return view


def _split_opening(text):
    from ouroboros.llm_messages import LOCAL_NOTICE_END

    # The isolated, synthetic work and memory never quote the marker. Count the join on both sides.
    seam = "\n" + LOCAL_NOTICE_END + "\n\n"
    assert text.startswith("[SYSTEM NOTICE]") and text.count(seam) == 1
    return text.partition(seam)


def _assert_standalone_pair(ci, family, count, sent, builtin, compatible, spans):
    from ouroboros.llm import LLMClient
    from ouroboros.local_model_server import template_arguments
    from tests._nano_context_fixture import llama_cpp_template_arguments

    fact, capture, (frame, base, full) = compatible
    built_full = builtin[2][2]
    built_label = "supervising child on local-model (local);"
    label = "supervising child on openai-compatible::reference;"
    assert all(label not in row["content"] for row in frame["messages"])
    # Chat Completions sanitizes and orders the catalogue; the local builder keeps its order.
    assert LLMClient._sanitize_chat_completion_tools(built_full["tools"]) == base["tools"] == full["tools"]
    # The built-in lane sends a flag; compatible Chat sends positive effort and leaves the flag to the server.
    assert template_arguments(built_full) == {"enable_thinking": True}
    assert all(template_arguments(payload) == {} and payload.get("reasoning_effort") not in (None, "", "none")
               for payload in (frame, base, full))
    for payload in (base, full):
        _wire_span(ci, payload["messages"], label, built_label)  # this change occurs exactly once
        assert all(built_label not in row["content"] for row in payload["messages"])
    ordinary = {**sent["prepared"][family]}
    # A separate route legitimately names a different supervisor; keep all bytes around it.
    ordinary["messages"] = _wire_span(ci, ordinary["messages"], built_label, label)
    _compare_shared_wire(ci, sent, ordinary, full, capture, spans, meter_model="openai-compatible::reference")
    _assert_round_fact_deletions(ci, sent, ordinary, full, capture, spans, meter_model="openai-compatible::reference")
    price = lambda p: count(p["messages"], p["tools"], arguments=llama_cpp_template_arguments(p))
    f, b, s = map(price, (frame, base, full))
    assert (f, b - f, s - b) == (fact["frame_tokens"], fact["installation_tokens"], fact["used_tokens"])
    note = spans["floor_note"]
    assert all(note not in row["content"] for p in (frame, base) for row in p["messages"])
    note_tokens = s - price({**full, "messages": _wire_span(ci, full["messages"], note)})
    assert note_tokens > 0
    print(json.dumps({"family": family, "route": "standalone", "F": f, "X": b - f, "S": s - b,
                      "M": fact["available_tokens"], "floor_note_tokens": note_tokens}, sort_keys=True))


def _configured_reviewers(seat, *, session=False):
    rows = [{"subagent_id": seat, "recommended_use": "Synthetic review.",
             "review_eligible": True, "route": {"kind": "api_model", "target_id": "openai/parity-critic"}}]
    if session:
        rows.append({"subagent_id": "wire-parity-session", "recommended_use": "Synthetic helper.",
                     "route": {"kind": "agent_session", "target_id": "codex=wire-parity"}})
    return json.dumps({"enabled": True, "items": rows})


def _assert_round_fact_deletions(ci, sent, physical, meter, capture, spans, **route):
    import re

    from ouroboros.memory_waiting import WAITING_CLASSES

    rows = meter["messages"]
    facts = rows[-2]
    # Both templates and both meter routes must detect missing facts on the meter side alone.
    for pattern in (
        r" \| window [0-9][^|]+(?= \| )", r" \| target 85,000(?= \| )", r" \| (?:target room|over target) [^|]+(?= \| )",
        r" \| input ~[^|]+(?= \| )", r" \| planned reply cap [^|]+(?= \| )", r" \| predicted free ~[^|]+(?= \| )",
        r"(?<=memory: story )[\d,]+", r"(?<=\) \+ rooms )[\d,]+",
        r"; reduced forms: [^;]+", r"; held note heads: [\d,]+ tokens stand whole",
        *(re.escape(WAITING_CLASSES["drafts"][field]) for field in ("reader", "act")),
    ):
        changed, drops = re.subn(pattern, "", facts["content"])
        assert drops == 1, pattern
        mutated = {**meter, "messages": [*rows[:-2], {**facts, "content": changed}, rows[-1]]}
        with pytest.raises(AssertionError, match="unexplained shared wire bytes"):
            _compare_shared_wire(ci, sent, physical, mutated, capture, spans, **route)

    without_floor = {**meter, "messages": _wire_span(ci, rows, spans["floor_note"])}
    with pytest.raises(AssertionError, match="unexplained shared wire bytes"):
        _compare_shared_wire(ci, sent, physical, without_floor, capture, spans, **route)


def _wire_frame(ci, payload, model, memory, *, reference=False):
    import re

    system, opening, *tail, facts, clock = payload["messages"]
    assert system["role"] == "system" and all(row["role"] == "user" for row in (opening, *tail, facts, clock))
    assert facts["content"].startswith("[CONTEXT_FACTS]")
    assert clock["content"] == (f"[Host clock at this request: {ci.WHEN:%Y-%m-%dT%H:%M:%SZ} UTC; "
                                f"sender's zone UTC: {ci.WHEN:%Y-%m-%d %H:%M:%S} (UTC+00:00)]"), "reference Web clock"
    header, *facts_tail = facts["content"].splitlines()
    cells = header.split(" | ")
    assert [cell for cell in cells if cell.startswith("mode ")] == ["mode nano"]
    assert [cell for cell in cells if cell.startswith("model ")] == [f"model {model}"]
    assert facts_tail == ["Subagents: Auto — set by my human for this chat"]
    notice, seam, _ = _split_opening(opening["content"])
    # The synthetic physical route's declaration differs from the meter's passive serving read.
    # Keep the window and usable size, validating the source dialect and timestamp before normalizing them.
    source = ("local serving window" if model == "local-model" else "the server's own window") if reference else "published_server_arguments"
    stamp = r" \d{4}-\d\d-\d\d \d\d:\d\dZ" if reference else r"(?: \d{4}-\d\d-\d\d \d\d:\d\dZ)?"
    window = [cell for cell in cells if cell.startswith("window ") and not cell.startswith("window evidence:")]
    shared = f"window {ci.WINDOW:,} total: "
    usable = f"; usable input {ci.WINDOW - 8_192:,}; reply reserve 8,192"
    assert len(window) == 1 and re.fullmatch(re.escape(shared + source) + stamp + re.escape(usable), window[0]), (
        "unexplained shared wire bytes: sourced window", window)
    before, estimate_facts = _wire_input_facts(header, ci.WINDOW, reference=reference,
                                              compact=any(s["function"]["name"] == "compact_context" for s in payload["tools"]))
    return [system, {**opening, "content": notice + seam}, *tail,
            {**facts, "content": cells[0] + " | " + shared + "<source>" + usable
                                 + _wire_memory_facts(before, memory) + estimate_facts}, clock]


def _wire_input_facts(header, window, *, reference, compact=False):
    import re

    from ouroboros.context_budget import over_target_cue

    before, marker, rest = header.partition(" | input ~")
    before, target_label, target = before.rpartition(" | target ")
    value, estimate_label, rest = rest.partition(" before this line (")
    basis, reserve_label, rest = rest.partition(") | planned reply cap ")
    reservation, free_label, rest = rest.partition(" | predicted free ~")
    free, _, rest = rest.partition(" | ")
    balance, tail_label, _ = rest.partition(" | largest by kind ")
    cold = "cold chars/4 estimate: no usable measurement of this model here yet"
    claim = "unexplained shared wire bytes: input facts"
    assert target_label and target == "85,000" and marker and estimate_label and reserve_label and free_label and tail_label, claim
    assert basis == cold or (not reference and basis == "fresh same-model measurement at comparable input size"), claim
    reserve = re.fullmatch(r"([\d,]+)(?: \(fit reserve ([\d,]+)\))?", reservation)
    assert reserve and re.fullmatch(r"[\d,]+", value) and re.fullmatch(r"-?[\d,]+", free), claim
    number = lambda text: int(text.replace(",", ""))
    allowance = number(reserve[1])
    floor = number(reserve[2]) if reserve[2] else allowance
    assert (floor == 8_192 and allowance >= floor and (not reference or allowance == floor)
            and number(value) > 0 and number(free) == window - number(value) - floor), claim
    fit = f" (fit reserve {floor:,})" if allowance != floor else ""
    assert reservation == f"{allowance:,}{fit}", claim
    slack = 85_000 - number(value) - floor
    cue = over_target_cue(input_only=False, compact_callable=compact) if slack < 0 else ""
    assert balance == ((f"target room {slack:,}" if slack >= 0 else f"over target {-slack:,}")
                       + (f" ({cue})" if cue else "") + fit), claim
    # Work is absent from one request, so these independently checked estimates can give different balances.
    return before, (target_label + target + marker + "<estimate>" + estimate_label + "<basis>)"
                    + f" | planned reply cap {floor:,}" + free_label + "<room> | <target balance>")


def _wire_memory_facts(header, memory):
    """Validate each capture's real sizes and forms before aligning the two different views."""
    import re

    _, marker, body = header.partition(" | memory: story ")
    assert marker, "unexplained shared wire bytes: missing memory frame"
    lead, waiting_marker, waiting = body.partition("; waiting for me at the start: ")
    assert waiting_marker and re.search(r"; marks in view \d+$", lead), "unexplained shared wire bytes: memory census"
    story_size, room_size, told, shown, held = memory
    sizes = re.fullmatch(r"([\d,]+) (\(.+?\) \+ rooms )([\d,]+)(.*)", lead)
    assert sizes and (sizes[1], sizes[3]) == (f"{story_size:,}", f"{room_size:,}"), (
        "unexplained shared wire bytes: memory block sizes", lead, memory)
    # A view that went below my shortest tellings names them by kind: a physical start may have, the reference stands at them.
    told = f"; my shortest tellings by kind: {told}" if told else ""
    rest = sizes[4].removeprefix(told)
    assert sizes[4].startswith(told) and "my shortest tellings by kind" not in rest, (
        "unexplained shared wire bytes: my tellings by kind", sizes[4], told)
    lead = f"<size> {sizes[2]}<size>{rest}"
    lead = re.sub(r"(; resident here, measured )\d{4}-\d\d-\d\d \d\d:\d\d UTC", r"\1<sample>", lead)
    lead = re.sub(r", this room's block [\d,]+(?=;|$)", "", lead)  # an admitted task has a room, the reference does not
    forms = re.findall(r"; reduced forms: [^;]+|; held note heads: [\d,]+ tokens stand whole", lead)
    assert forms == list(filter(None, (f"; reduced forms: {shown}" if shown else "", held))), (
        "unexplained shared wire bytes: selected memory forms", forms, memory)
    for form in forms:
        lead = lead.replace(form, "", 1)
    classes = []
    for cell in waiting.split(" | "):
        counts, sep, addresses = cell.partition("; ")
        subject = re.fullmatch(r"(.+?) \d+(?: in \d+ rooms?)?, oldest .+", counts)
        assert subject and sep, "unexplained shared wire bytes: malformed waiting fact"
        # Room names, counts and dates are values, but keep every byte of the reader and act.
        classes.append(subject[1] + sep + addresses)
    return marker + lead + waiting_marker + " | ".join(classes)


def _extra_shared_cell(payload):
    system, *others = payload["messages"]
    return {**payload, "messages": [{**system, "content": system["content"] + "\n\nUnexpected shared cell."}, *others]}


def _wire_span(ci, rows, text, replacement=""):
    hits = [i for i, row in enumerate(rows) if text and text in row["content"]]
    assert len(hits) == 1 and rows[hits[0]]["content"].count(text) == 1, (text[:100], hits)
    i = hits[0]
    if not replacement:
        return ci.remove_span(rows, text, role=rows[i]["role"], index=i)[0]
    return [*rows[:i], {**rows[i], "content": rows[i]["content"].replace(text, replacement, 1)}, *rows[i + 1:]]


_PRESSURE = ("design_bible", "body_map", "installed_skills", "world", "subagents", "review_pool", "drive_state",
             "review_continuity", "runtime", "knowledge_index", "registry", "return_facts_words")


def _native_forms(core, parts):
    """The ordinary section-floor readers, predicted without publishing any full text."""
    from ouroboros.section_floor import address_section, predicted_section

    forms = {}
    for part in parts:
        if part.section_id in _PRESSURE:
            forms[part.section_id] = part.full_text
            address_section(part, [], forms, root=core.section_root, task_id="physical-parity", retain=predicted_section)
    return forms


_RUNTIME_HEADING = "## Runtime context\n\n"


def _runtime_document(section):
    assert section.startswith(_RUNTIME_HEADING)
    body = section[len(_RUNTIME_HEADING):]
    data, end = json.JSONDecoder().raw_decode(body)
    return data, body[end:]


def _runtime_facts(section):
    return _runtime_document(section)[0]


def _compare_runtime(ordinary, pressure, *, readers=("", "")):
    """Keep the comparable Runtime bytes, allowing only the known capture-specific fields to differ."""
    (old, old_tail), (new, new_tail) = map(_runtime_document, (ordinary, pressure))
    for data in (old, new):
        for key in ("routing_contract", "owner_client", "owner_client_note"):
            assert data.get(key), f"missing reference Web Runtime field: {key}"
        assert data["routing_contract"]["source_chat_id"] == 1
        assert data["owner_client"]["timezone"] == "UTC"
        data["task"].pop("id")
        for key in ("free_bytes", "free_gb", "disk_read_at"):
            data.get("storage", {}).pop(key, None)  # two observations of the same disk while tests run
        data.get("vitals", {}).pop("engine_pool", None)  # the stub send settles between these two observations
        for key in ("per_task_tree_cap_default_usd", "per_task_tree_cap_rule"):
            data.get("budget", {}).pop(key, None)
        roots = data["capabilities"]["filesystem"]["root_paths"]
        for key in ("artifact_store", "task_drive"):
            roots[key] = str(Path(roots[key]).parent)  # task id vs detached interactive; preserve the owning root
    delta = {key: (old.get(key), new.get(key)) for key in old.keys() | new.keys()
             if key not in old or key not in new or old[key] != new[key]}
    assert not delta, "unexplained common Runtime facts: " + json.dumps(delta, ensure_ascii=False)
    tails = []
    for tail, reader in zip((old_tail, new_tail), readers):
        if reader:
            assert tail.count(reader) == 1
            tail = tail.replace(reader, "<reader of this capture>", 1)
        tails.append(tail)
    assert tails[0] == tails[1], "unexplained Runtime projection suffix"
    return _RUNTIME_HEADING + json.dumps(old, ensure_ascii=False, separators=(",", ":")) + tails[0]


def _compare_shared_wire(ci, sent, physical, meter, capture, spans, *, old_frame=False, meter_model="local-model"):
    """Account for deliberate framing differences, then compare *all* the remaining physical bytes in order."""
    from ouroboros import memory_floor as floor
    from ouroboros.context_fit import _governance_blocks
    from ouroboros.context_view_facts import held_heads_fact, start_facts
    from ouroboros.memory_view import _page_lines, _page_short
    from ouroboros.section_floor import predicted_section
    from ouroboros.subagent_runtime import COST_UNKNOWN_HINT, LOCAL_ROUTE_COST_HINT

    observed = sent["observed"]
    core, captured, _, _ = capture
    plan = sent["plan"]
    receipt = plan.projection("nano").memory_facts
    blocks = receipt["blocks"]
    actual = _wire_frame(ci, physical, "local-model", (blocks["story_tokens"], blocks["room_tokens"],
        start_facts(plan.core, plan.core.memory_view, receipt),
        floor.addressed_text(receipt["floor"]["steps"]), held_heads_fact(plan.core, receipt)))
    snapshot = captured["memory_view"]
    level = floor.telling_level(snapshot)
    # One intentionally shortened page and one whole claimed head witness the two optional clauses.
    (lead_id,) = dict(level.addressed)["F5l"]
    assert dict(level.steps) == {"F5l": 1}
    heads = sum(floor.view_tokens(text) for key, text in spans.items() if key.startswith("held_note:"))
    assert heads > 0
    expected = _wire_frame(ci, meter, meter_model, (floor.view_tokens(spans["story"]),
        floor.view_tokens("\n\n".join(spans[key] for key in ("late_reviews", "marks", "floor_note"))),
        "", "1 story records by first sentence", f"; held note heads: {heads:,} tokens stand whole"), reference=True)
    (page,) = [entry for entry in snapshot.story if entry["id"] == lead_id]
    lead = "\n" + _page_short(page, lead=True)
    (selected,) = [step for step in ("F5", "F5l") if lead_id in receipt["floor"].get("pointer_records", ())
                   and receipt["floor"]["steps"].get(step)] or [None]
    rendered = {None: "\n".join(_page_lines(page)), "F5": "\n" + _page_short(page), "F5l": lead}[selected]
    assert observed["story"].count(rendered) == 1 and observed["story"].replace(rendered, lead, 1) == spans["story"], (
        "unexplained shared wire bytes: authored story", selected, observed["story"], spans["story"])
    if not old_frame and selected != "F5l":  # old CI already ablated its physical story
        actual = _wire_span(ci, actual, rendered, lead)

    def parts(view, governance):
        return {p.section_id: p for p in (*governance[0], *view.semi_stable_sections, *view.dynamic_head_sections,
                                          *view.dynamic_sections)}

    ordinary = parts(observed["core"], observed["governance"])
    pressure = parts(core, _governance_blocks(None, core, mode="low"))
    if meter_model != "local-model":
        # The physical witness is built-in; only its local review cost label differs on the API lane.
        (original,) = [part.full_text for part in ordinary.values()
                       if getattr(part, "report_family", "") == "review_activity"]
        measured = pressure["review_activity"].full_text
        local_label = f'"cost_hint":"{LOCAL_ROUTE_COST_HINT}"'
        api_label = f'"cost_hint":"{COST_UNKNOWN_HINT}","plan_cost_hint":"{COST_UNKNOWN_HINT}"'
        assert original.count(local_label) == 1 and original.replace(local_label, api_label, 1) == measured, (
            "unexplained shared wire bytes: review activity", original, measured)
        actual = _wire_span(ci, actual, original, original.replace(local_label, api_label, 1))
    addressed = observed["addressed"]
    native_forms = _native_forms(observed["core"], ordinary.values())
    for key in ("body_map", "design_bible", "world", "installed_skills", "subagents", "review_pool", "drive_state"):
        native, compact = ordinary[key], pressure[key]
        assert (native.full_text, native.operative_view) == (compact.full_text, compact.operative_view), key
        # Reconstruct the minimum at the native boundary, including the reader, not from the meter's text.
        actual = _wire_span(ci, actual, addressed.get(key, native.full_text), native_forms[key])

    original, measured = ordinary["runtime"], pressure["runtime"]
    _compare_runtime(original.full_text, measured.full_text)
    native_runtime = addressed.get("runtime", original.full_text)
    ordinary_minimum = native_forms["runtime"]
    metered_runtime = _native_forms(core, (measured,))["runtime"]
    readers = tuple(predicted_section(part)["reader"] if form != part.full_text else ""
                    for part, form in ((original, ordinary_minimum), (measured, metered_runtime)))
    common_runtime = _compare_runtime(ordinary_minimum, metered_runtime, readers=readers)
    actual = _wire_span(ci, actual, native_runtime, common_runtime)
    expected = _wire_span(ci, expected, metered_runtime, common_runtime)

    # These captures deliberately have different tasks and activity/clock observations, not different common memory.
    # Remove only known producer spans as witnessed in their own captures, never a whole shared message or a heading range.
    def without_volatile(rows, section_set, choices):
        volatile_families = {"health", "recent_progress", "recent_events", "recent_tools"}
        for key, part in section_set.items():
            if getattr(part, "report_family", "") in volatile_families:
                rows = _wire_span(ci, rows, choices.get(key, part.full_text))
        return rows

    actual, expected = without_volatile(actual, ordinary, addressed), without_volatile(expected, pressure, {})
    room, actual_floor = observed["room"], observed["floor_note"]
    for key in ("late_reviews", "marks"):
        assert room.count(spans[key]) == 1, key
    assert actual_floor and room.endswith("\n\n" + actual_floor)
    for piece in observed["room_pieces"]:
        if piece["family"] in ("owner_words", "room", "other_conversation", "other_conversations"):
            start = piece["start"]
            actual = _wire_span(ci, actual, room[start:start + piece["chars"]])
    if old_frame:
        # Old CI already ablated marks; its token measurement remains unchanged above.
        actual = _wire_span(ci, actual, spans["late_reviews"])
        actual = _wire_span(ci, actual, actual_floor)
        for key in ("story", "registry", *(name for name in spans if name.startswith("held_note:"))):
            actual = _wire_span(ci, actual, observed["story"] if key == "story" else spans[key])
        # Old CI removed the combined rules producer, so it ablated organization rules too.
        expected = _wire_span(ci, expected, pressure["organization_rules"].full_text)
    elif actual_floor != spans["floor_note"]:
        # Re-select only the floor text when the admitted work took a different view. All other standing bytes stay as sent.
        actual = _wire_span(ci, actual, actual_floor, spans["floor_note"])

    assert len(actual) == len(expected), "unexplained shared wire bytes (row count)"
    for index, (a, b) in enumerate(zip(actual, expected)):
        if a != b:
            left, right = a["content"], b["content"]
            at = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), min(len(left), len(right)))
            raise AssertionError(f"unexplained shared wire bytes at row {index}, char {at}: "
                                 f"{left[at:at + 110]!r} != {right[at:at + 110]!r}")


def test_complete_main_capture_measures_and_never_uses_an_old_memory_value(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from ouroboros import memory_budget_counter

    data_root = tmp_path
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(config, "REPO_DIR", repo)
    memory = Memory(data_root, repo)
    memory.ensure_files()
    memory.identity_path().write_text("Identity witness █", encoding="utf8")
    assert ChronicleStore(data_root).ensure_activated(wait=True)["kind"] == "activation"
    monkeypatch.setattr(ChronicleStore, "ensure_activated", lambda *_a, **_kw: pytest.fail("meter imports history"))
    monkeypatch.setattr(Memory, "ensure_files", lambda *_a, **_kw: pytest.fail("meter initializes memory"))
    binding = dict(confirmed=True, context_window=80_000, port=7777, process_id=33)
    requests = []

    def exact(payload, seen):
        assert payload["model"] == "local-model"
        text = "\n".join(row["content"] for row in payload["messages"])
        if text.startswith("Keep the owner’s words."):
            from ouroboros.nano_budget_reference import _CHAT, LEXICAL_COUNT

            thinking = payload["chat_template_kwargs"]["enable_thinking"]
            count, digest = next(iter(_CHAT[thinking]))
            return dict(**binding, input_is_exact=True, input_tokens=count, reference_text_tokens=LEXICAL_COUNT,
                        calibration_identity="fixture",
                        tokenizer_template_provenance={"source": "serving_llama_formatter", "library_version": "stub",
                                                       "formatter": "stub", "rendered_prompt_sha256": digest})
        assert "BIBLE.md" in text and "Tools outside my standing" not in text
        assert payload.get("tools")
        assert "[CONTEXT_FACTS]" in text
        seen.append(text)
        return dict(**binding, input_is_exact=True, input_tokens=len(text), calibration_identity="fixture",
                    tokenizer_template_provenance={
            "source": "serving_llama_formatter", "library_version": "stub", "formatter": "stub"})

    @contextmanager
    def open_batch():
        batch = []

        def measure(payload):
            public = payload["messages"][0]["content"] == "Keep the owner’s words."
            assert public is (not batch)  # the reopened serving connection must verify its own public probe first
            batch.append(public)
            return exact(payload, requests)

        yield measure
        assert batch == [True, False, False, False]

    @contextmanager
    def counter(_manager, serving):
        assert serving == binding
        def revalidate(key):
            assert key == "fixture"
        yield SimpleNamespace(probe=lambda p: exact(p, requests), measure=lambda payloads: (exact(p, requests) for p in payloads),
                              open_batch=open_batch, revalidate_vocabulary=revalidate), serving

    manager = SimpleNamespace(serving_context_evidence=lambda **_: binding.copy(),
                              serving_artifact=lambda: {"model_path": "/synthetic"})
    monkeypatch.setattr(local_model, "get_manager", lambda **_: manager)
    monkeypatch.setattr(local_model, "local_dispatch_port", lambda: 7777)
    monkeypatch.setattr(memory_budget_counter, "built_in_counter", counter)
    monkeypatch.setattr(memory_budget_counter, "owned_vocabulary_counter", lambda *_: None)
    settings = {"OUROBOROS_MODEL": "selected", "USE_LOCAL_MAIN": True,
                "OUROBOROS_SAFETY_OWNER_RULES": "Rule witness Ж"}
    fact = memory_budget.measure_main_memory_budget(settings, data_root)
    assert fact["status"] == "measured", fact
    assert not fact["write_limited"]
    assert "Identity witness █" not in requests[0] + requests[1]
    assert "Rule witness Ж" not in requests[0] + requests[1]
    assert "Identity witness █" in requests[2] and "Rule witness Ж" in requests[2]
    assert fact["used_tokens"] == len(requests[2]) - len(requests[1])
    native = []
    with monkeypatch.context() as scope:
        scope.setattr(memory_budget, "_capture", lambda *_: pytest.fail("captured a draft without in-process proof"))
        result = memory_budget.measure_main_memory_budget(settings, data_root, pending_edits={"identity": "Short"})
        assert (result["status"], result["reason"]) == ("unavailable", "pending_counter_unavailable")
    monkeypatch.setattr(memory_budget_counter, "owned_vocabulary_counter", lambda *_:
                        lambda payloads: [exact(payload, native)["input_tokens"] for payload in payloads])
    result = memory_budget.measure_main_memory_budget(settings, data_root, pending_edits={"identity": "Short"})
    assert result["pending"]["used_tokens"] < result["used_tokens"]
    assert len(requests) == 3  # the draft was never rendered or counted by the serving peer
    assert len(native) == 4 and "Identity witness █" in native[-2] and "Short" in native[-1]
    assert memory.identity_path().read_text(encoding="utf8") == "Identity witness █"


def test_limits_do_not_round_non_fit_or_missing_facts_into_zero(tmp_path, monkeypatch):
    data_root = tmp_path
    assert memory_budget.memory_limit(80_000, 36_808) == 20_000
    assert memory_budget.work_floor(80_001) == 15_001
    assert memory_budget._budget(80_000, [36_808, 56_808, 57_808])["too_small"]
    assert memory_budget._budget(80_000, [36_808, 56_807, 57_807])["low_headroom"]
    assert memory_budget._budget(80_000, [36_808, 56_807, 57_807])["excess_tokens"] == 999
    with pytest.raises(memory_budget.MeasurementUnavailable, match="incomparable_renders"):
        memory_budget._budget(80_000, [36_808, 35_000, 37_000])

    monkeypatch.setattr(local_model, "get_manager", lambda **_: None)
    for settings, reason in [({"USE_LOCAL_MAIN": True}, "unknown_window"),
                             ({"OUROBOROS_MODEL": "openai-compatible::model"}, "non_loopback_counter"),
                             ({"OUROBOROS_MODEL": "anthropic::model"}, "not_builtin_local_main")]:
        result = memory_budget.measure_main_memory_budget(settings, data_root)
        assert result["status"] == "unavailable" and result["reason"] == reason
        assert "used_tokens" not in result and "available_tokens" not in result


@pytest.fixture
def memory_profile(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    memory = Memory(tmp_path, repo)
    memory.identity_path().parent.mkdir(parents=True)
    memory.identity_path().write_text("Synthetic identity")
    memory.scratchpad_path().write_text("Synthetic scratchpad")
    return memory


def _files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_capture_never_initializes_a_missing_chronicle(memory_profile, monkeypatch):
    root = memory_profile.drive_root
    before = _files(root)
    monkeypatch.setattr(ChronicleStore, "_publishing", lambda _self: pytest.fail("read entered publisher"))
    with pytest.raises(memory_budget.MeasurementUnavailable, match="memory_snapshot_unavailable"):
        memory_budget._capture(root, {})
    assert _files(root) == before


def test_nested_passive_capture_leaves_ordinary_tail_publication_on(memory_profile):
    from ouroboros.chronicle_store import capture

    root = memory_profile.drive_root
    store = ChronicleStore(root)
    store.ensure_activated(wait=True)
    before = _files(root)
    tail = {"source": {"fixture": "dialogue tail"}, "upper": 0, "anchor": None, "complete": True}
    with capture(root, tail="none"):
        with capture(root, tail="terminal", read_only=True), capture(root):
            assert store.tail_facts(tail["source"], terminal_only=True) is None  # broader read than the pinned snapshot
            assert not store.extend_tail(None, [], tail)
            assert _files(root) == before
        assert store.extend_tail(None, [], tail)
    assert store.tail_state() == tail


def test_capture_materializes_neither_held_version_nor_index_files(memory_profile, monkeypatch):
    from ouroboros import knowledge, knowledge_versions, platform_layer

    root = memory_profile.drive_root
    chronicle = ChronicleStore(root)
    chronicle.ensure_activated(wait=True)
    address = knowledge.resolve_knowledge_address(root, "claimed", "global")
    assert knowledge.write_knowledge_note(address, '---\nclaims: ["room:1"]\n---\nHeld witness\n', "overwrite",
                                          writer="turn").ok
    # A valid claim can lack its optimization proof, e.g. storage from before that proof was introduced.
    record = knowledge_versions.claim_record_path(address.shelf, address.topic)
    proof = json.loads(record.read_text())
    proof.pop("journal_proof", None)
    record.write_text(json.dumps(proof))
    monkeypatch.delitem(platform_layer._KERNEL_LOCK_TIER, str(chronicle.directory.resolve()), raising=False)
    real_open = os.open

    def no_probe(path, *args, **kwargs):
        assert ".kernel-lock-probe" not in str(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", no_probe)
    monkeypatch.setattr("ouroboros.server_routing_context._decision_turn_metadata",
                        lambda *_a, **_kw: pytest.fail("measurement entered the owner routing path"))
    before = _files(root)
    captured = memory_budget._capture(root, {})
    core = captured[0]
    runtime = _runtime_facts(next(part.full_text for part in core.dynamic_sections if part.section_id == "runtime"))
    assert runtime["owner_client"]["timezone"] == "UTC" and runtime["owner_client_note"]
    assert runtime["routing_contract"]["source_lane"] == "main"
    assert not {"main_routing_manifest", "current_chat"}.intersection(runtime)
    assert any("Held witness" in part and "Exact reader:" in part for part in core.dynamic_sections)
    from ouroboros.context_measurement import estimate_context_prompt_tokens
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.memory_waiting import WAITING_CLASSES
    from ouroboros.model_concurrency import built_in_route

    monkeypatch.setattr("ouroboros.task_pacing.round_money_observation",
                        lambda *_a, **_kw: pytest.fail("meter read live round money"))
    route = built_in_route(7777)
    window = WindowRecord("", total=WindowLimit(80_000, "total", "local_health"), reserve=8_192)
    rows, tools = list(memory_budget._variants(*captured, None, window_tokens=window.total_equivalent))[2]
    notice, facts = memory_budget._round_frame(rows, tools, captured[1]["registry"], window, captured[1]["settings"],
                                              route, "none")
    estimate = estimate_context_prompt_tokens([*rows, *notice], tools, provider="local", base_url=route["base_url"],
                                              reasoning_effort="none")
    assert f"input ~{estimate:,} before this line (cold chars/4 estimate:" in facts["content"]
    assert "shared wallet unknown (not observed)" in facts["content"]
    _wire_input_facts(facts["content"].splitlines()[0], 80_000, reference=True,
                      compact=any(s["function"]["name"] == "compact_context" for s in tools))
    assert "marks in view 0" in facts["content"]
    for cls in WAITING_CLASSES.values():
        assert f"{cls['subject']} 0, oldest none; {cls['reader']}; act {cls['act']}" in facts["content"]
    assert _files(root) == before


@pytest.mark.parametrize("name,data", [("registry.md", b"\xff"), ("knowledge", b"not a directory"),
                                      ("knowledge/one.md", b"\xff"), ("scratchpad_blocks.json", b"{}")])
def test_unreadable_standing_memory_does_not_get_a_price(memory_profile, name, data):
    root = memory_profile.drive_root
    ChronicleStore(root).ensure_activated(wait=True)
    file = root / "memory" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    before = _files(root)
    with pytest.raises(memory_budget.MeasurementUnavailable, match="memory_snapshot_unavailable"):
        memory_budget._capture(root, {})
    assert _files(root) == before


def test_mixed_identity_and_scratchpad_revisions_refuse(memory_profile, monkeypatch):
    root = memory_profile.drive_root
    ChronicleStore(root).ensure_activated(wait=True)
    identity, scratchpad = memory_profile.identity_path(), memory_profile.scratchpad_path()
    identity.write_text("Before identity")
    scratchpad.write_text("Before scratchpad")
    from ouroboros import context

    render = context.build_memory_sections

    def publish_between_sources(memory, partition, **kwargs):
        parts = render(memory, partition, **kwargs)
        if partition == "stable":
            identity.write_text("After identity")
            scratchpad.write_text("After scratchpad")
        return parts

    monkeypatch.setattr(context, "build_memory_sections", publish_between_sources)
    with pytest.raises(memory_budget.MeasurementUnavailable, match="memory_snapshot_changed"):
        memory_budget._capture(root, {})


def test_flat_windows_scratchpad_uses_the_same_wire_text(memory_profile):
    from ouroboros.context import _scratchpad_for_context

    memory_profile.scratchpad_path().write_bytes(b"first\r\nsecond\r\n")
    assert _scratchpad_for_context(memory_profile, read_only=True) == _scratchpad_for_context(memory_profile)
    assert _scratchpad_for_context(memory_profile, read_only=True)[1] == "first\nsecond\n"


@pytest.mark.parametrize("filler", ["Short", "an intact source paragraph " * 80])
def test_pressure_registry_matches_native_retention_without_a_meter_write(memory_profile, filler):
    from ouroboros.context_sections import _build_registry_section
    from ouroboros.llm_messages import BLOCK_ROLE_KEY
    from ouroboros.section_floor import address_section

    root = memory_profile.drive_root
    ChronicleStore(root).ensure_activated(wait=True)
    # Exercise Windows line endings regardless of the test runner's platform.
    source = f"## Registry heading\r\n\r\n{filler}"
    (root / "memory/registry.md").write_bytes(source.encode("utf-8"))
    captured = memory_budget._capture(root, {})
    before = _files(root)
    rows, _ = list(memory_budget._variants(*captured, None, window_tokens=80_000))[2]
    assert _files(root) == before

    # The ordinary reader may now retain a source; the meter must have only predicted its address.
    native = _build_registry_section(SimpleNamespace(drive_path=lambda rel: root / rel))
    assert native.full_text.endswith(source)
    selected = {}
    saved = address_section(native, [], selected, root=str(root), task_id="registry-reader")
    assert bool(saved) == (filler != "Short")
    block, = (item["text"] for item in rows[0]["content"] if item.get(BLOCK_ROLE_KEY) == "C")
    assert selected.get("registry", native.full_text) in block
    if saved:
        assert filler not in block


def test_helper_only_settings_charge_installation_not_frame(memory_profile, monkeypatch):
    from ouroboros import subagent_runtime

    root = memory_profile.drive_root
    ChronicleStore(root).ensure_activated(wait=True)
    marker = "Helper-only guidance that should not appear in the reference frame."
    monkeypatch.setattr(subagent_runtime, "model_visible_subagent_catalog", lambda settings: {"rows": [{
        "subagent_id": "witness", "recommended_use": marker,
    }]} if settings.get("OUROBOROS_SUBAGENTS") else {})
    bare = list(memory_budget._variants(*memory_budget._capture(root, {"OUROBOROS_SUBAGENTS_MODE": "auto"}),
                                        None, window_tokens=80_000))
    rich = list(memory_budget._variants(*memory_budget._capture(root, {"OUROBOROS_SUBAGENTS_MODE": "auto",
                                                                      "OUROBOROS_SUBAGENTS": "configured"}),
                                        None, window_tokens=80_000))
    assert marker not in json.dumps(bare[1]) and marker not in json.dumps(rich[0])
    assert marker in json.dumps(rich[1]) and marker in json.dumps(rich[2])


def test_actual_reviewers_and_passive_price_read_charge_installation_not_frame(memory_profile, monkeypatch):
    from ouroboros import context, review_price
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.reviewer_slot_config import LAST_EXECUTION_FILENAME
    from tests._usage_store_testing import ledger_rows, write_journal
    from tests.test_review_price import _attempt

    root = memory_profile.drive_root
    ChronicleStore(root).ensure_activated(wait=True)
    monkeypatch.setattr(config, "resolve_data_dir", lambda: root)
    # Only this counterfactual changes the roster. The physical-template pair exercises real host facts separately.
    monkeypatch.setattr(context, "utc_now_iso", lambda: "2026-12-11T00:00:00+00:00")
    monkeypatch.setattr(context, "build_health_invariants", lambda *a, **kw: "## Health Invariants\n\nFrozen.")
    observe_body = context.body_facts(root, observed_at="2026-12-11T00:00:00+00:00")
    monkeypatch.setattr(context, "body_facts", lambda *_a, **_kw: observe_body)
    model, first_id, second_id = "openai/parity-critic", "first-parity-seat", "second-parity-seat"
    write_journal(root, _attempt(1, wave="test-wave", row=first_id, model=model, cost=0.72))
    assert len(ledger_rows(root)) == 1
    history = "ordinary history witness"
    (root / "state" / LAST_EXECUTION_FILENAME).write_text(json.dumps({"main": {"status": history}}))
    # A roster setting change must leave the same clean-install Main review roster/activity in F.
    settings = {"USE_LOCAL_MAIN": True, "OUROBOROS_MODEL": "local-model", "OUROBOROS_SUBAGENTS_MODE": "off"}
    before = _files(root)
    captures = [memory_budget._capture(root, {**settings, SUBAGENTS_SETTING: _configured_reviewers(seat)})
                for seat in (first_id, second_id)]
    a, b = [list(memory_budget._variants(*captured, None, window_tokens=80_000)) for captured in captures]
    assert _files(root) == before
    for core, capture, *_ in captures:
        observed_runtime = next(p for p in core.dynamic_sections if p.section_id == "runtime")
        observed, reference = _runtime_facts(observed_runtime.full_text), _runtime_facts(capture["baseline_runtime"].full_text)
        history_fact = observed["capabilities"].pop("delegation")
        assert history_fact["reviewer_slots_last"] == [{"slot": "main", "outcome": history, "observed": None}]
        assert observed == reference
    assert a[0] == b[0] and a[1] != b[1]
    frame, first, second = [json.dumps(variant, ensure_ascii=False) for variant in (a[0], a[1], b[1])]
    assert "## Review seat activity" in frame and '\\"main\\"' in frame
    assert all(text not in frame for text in (first_id, second_id, "ordinary history witness", "$0.72"))
    assert first_id in first and second_id not in first and "$0.72" in first
    assert second_id in second and first_id not in second and "$0.72" not in second
    assert not list((root / "state").glob("review_price_table.*.json"))
    # Nothing here replaced the ordinary publication path; it can publish the same unpublished observation.
    assert review_price.review_price(root, first_id, model).usd == 0.72
    assert (root / "state" / f"review_price_table.{review_price.REVIEW_USAGE_CATEGORY}.json").is_file()


@pytest.mark.parametrize("companion", ["old", "wrong_process", "unflagged", "unflagged_wrong_process", "false_flag",
                                       "busy", "no_weights", "formatter"])
def test_first_models_request_in_fresh_worker_uses_published_instance_before_capture(tmp_path, monkeypatch, companion):
    from contextlib import contextmanager
    from ouroboros import memory_budget_counter, platform_layer, server_process, utils
    from ouroboros.local_model_server import MEASURE_LOADED_CHAT_PATH

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(local_model, "_manager", None)
    monkeypatch.setattr(utils, "in_worker_process", lambda: True)
    monkeypatch.setattr(local_model, "local_dispatch_port", lambda: 8766)
    monkeypatch.setattr(local_model.LocalModelManager, "start_server", lambda *_: pytest.fail("started server from Models"))
    binding = {"host": "127.0.0.1", "port": 8766, "pid": 123}
    monkeypatch.setattr(server_process, "read_service_bindings", lambda root: {"local_model": binding} if root == tmp_path else {})
    monkeypatch.setattr(server_process, "service_binding_is_live", lambda found: found == binding)
    monkeypatch.setattr(platform_layer, "process_command", lambda _pid: "--model /tmp/synthetic.gguf --port 8766 --n_ctx 80000")
    monkeypatch.setattr(memory_budget, "_capture", lambda *_: pytest.fail("failed preflight captured private memory"))
    reasons = {"busy": "count_busy", "no_weights": "no_weights", "formatter": "selected_formatter_unverified"}
    posts = []

    def read(path, payload):
        posts.append(path)
        assert path == MEASURE_LOADED_CHAT_PATH
        assert payload["messages"][0]["content"] == "Keep the owner’s words."
        if companion == "old":
            raise memory_budget_counter.CounterUnavailable("counter_unavailable")
        return {
            "reason": reasons.get(companion, "count_busy"),
            "process_id": 456 if companion in {"wrong_process", "unflagged_wrong_process"} else 123,
            **({} if companion.startswith("unflagged") else {"loaded_only": companion != "false_flag"})}

    @contextmanager
    def exchange(parts, headers):
        assert parts.geturl() == "http://127.0.0.1:8766" and headers == {"authorization": "Bearer local"}
        yield read

    monkeypatch.setattr(memory_budget_counter, "_pinned_json_exchange", exchange)
    result = memory_budget.measure_main_memory_budget({"USE_LOCAL_MAIN": True}, tmp_path)
    expected = {"old": "counter_unavailable", "wrong_process": "route_changed", "unflagged": "counter_unavailable",
                "false_flag": "counter_unavailable", "unflagged_wrong_process": "route_changed", "busy": "count_busy", "no_weights": "no_weights",
                "formatter": "unverified_template"}
    assert len(posts) == 1 and result["reason"] == expected[companion] and result["status"] == "unavailable"
    assert "used_tokens" not in result
    assert local_model._manager is not None and local_model._manager._proc is None


def test_concurrent_settings_capture_is_distinct_from_model_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(local_model, "get_manager", lambda: pytest.fail("second capture dialed the model"))
    with memory_budget._capture_slot:
        result = memory_budget.measure_main_memory_budget({"USE_LOCAL_MAIN": True}, tmp_path)
    assert result["reason"] == "measurement_running" and result["status"] == "unavailable"
