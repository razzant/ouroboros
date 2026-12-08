"""Lead provenance follows the delivered schema and the issued invocation, never the running code."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import chronicle_lead as lead
from ouroboros import model_send_seal as seal, tool_call_log as calls
from ouroboros.tools.compact_context import record_context_view
from ouroboros.tools.tool_result import ToolResult
from ouroboros.chronicle_store import ChronicleStore
from tests.test_chronicle_tools import ctx_for, write, chat, addr, ts
from tests._tool_call_log_shared import _Registry, _call


def schema(description=None):
    return {"name": "chronicle_write", "description": lead.LEAD_RULE if description is None else description,
            "parameters": {"type": "object", "properties": {}}}


@pytest.mark.parametrize("candidate, expected", [
    ({"tools": [{"type": "function", "function": schema()}]}, 1),
    ({"tools": [schema()], "system": "old SYSTEM.md"}, 1),
    ({"tools": [{"type": "custom", "custom": schema()}]}, 1),
    ({"tools": [{"functionDeclarations": [schema()]}]}, 1),
    ({"events": [{"session": {"tools": [schema()]}}]}, 1),
    ({"events": [{"setup": {"tools": [{"functionDeclarations": [schema()]}]}}]}, 1),
    ({"functions": [schema()]}, 1),
    ({"tools": [schema("old saved tool list")]}, None),
    ({"messages": [{"role": "system", "content": lead.LEAD_RULE}]}, None),
    ({"tools": [schema(lead.LEAD_RULE[:-1])]}, None),
    ({"tools": [{**schema(), "description": "clipped after transformation"}]}, None),
])
def test_only_final_tool_description_proves_delivery(tmp_path, candidate, expected):
    # Both the manifest and the reference returned at the physical send boundary carry the fact.
    result = seal.persist_physical_candidate(tmp_path, task_id="lead", attempt_id="attempt-1",
        candidate=candidate, candidate_facts={})
    ref = result["manifest_ref"]
    assert ref.get("chronicle_lead_rule") == expected
    assert json.loads(Path(ref["path"]).read_text(encoding="utf-8")).get("chronicle_lead_rule") == expected


def test_rule_and_revision_change_together_at_the_schema_boundary(monkeypatch):
    previous = schema()
    monkeypatch.setattr(lead, "LEAD_RULE", "The next complete instruction.")
    monkeypatch.setattr(lead, "LEAD_RULE_VERSION", 2)
    assert lead.delivered_lead_rule({"tools": [previous]}) is None
    assert lead.delivered_lead_rule({"tools": [schema()]}) == 2


@pytest.mark.parametrize("issued, latest, expected", [
    ({"call_0": None}, {"chronicle_lead_rule": 1}, {}),  # unknown saved live view must not borrow a new fact
    ({"call_0": {}}, {"chronicle_lead_rule": 1}, {}),
    ({"call_0": {"chronicle_lead_rule": 1}}, {}, {"lead_rule": 1}),
    ({"call_0": {}}, {"chronicle_lead_rule": 2}, {}),
    ({}, {"chronicle_lead_rule": 1}, {"lead_rule": 1}),
])
def test_invocation_keeps_its_issued_view_even_after_another_request(tmp_path, issued, latest, expected):
    found = []
    registry = None
    def handler(*_):
        registry._ctx._last_context_observation = {"chronicle_lead_rule": 999}
        found.append(calls.chronicle_lead_metadata())
        return ToolResult(status="ok", code="OK", text="saved")
    registry = _Registry(tmp_path, handler)
    registry._ctx._issued_views, registry._ctx._last_context_observation = issued, latest
    _call(registry, tmp_path, name="chronicle_write")
    assert found == [expected]


def test_observation_reads_the_actual_attempt_not_an_expanded_saved_schema(tmp_path):
    ctx = SimpleNamespace(active_context_mode="max", task_id="lead", drive_root=tmp_path)
    messages = [{"role": "user", "content": "Write a synthetic note."}]
    current, old = schema(), schema("old")
    record_context_view(ctx, messages, [current], physical_capture=None)
    assert ctx._last_context_observation["chronicle_lead_rule"] is None
    for attempt_id, delivered, saved, rule in (("current", current, old, 1), ("old", old, current, None)):
        ref = seal.persist_physical_candidate(tmp_path, task_id=ctx.task_id, attempt_id=attempt_id,
            candidate={"messages": messages, "tools": [delivered]}, candidate_facts={})["manifest_ref"]
        capture = SimpleNamespace(attempt_id=attempt_id, candidate_manifest_ref=ref)
        record_context_view(ctx, messages, [saved], physical_capture=capture)
        observed = ctx._last_context_observation
        assert observed["physical_attempt_id"] == attempt_id and observed["physical_source_ref"] == ref
        assert observed["chronicle_lead_rule"] == rule


def test_registered_instruction_is_rechecked_when_an_attempt_changes_dialect(tmp_path):
    from ouroboros.tools.chronicle import chronicle_tools

    actual = next(t.schema for t in chronicle_tools() if t.name == 'chronicle_write')
    assert lead.LEAD_RULE in actual['description']
    attempts = [({'tools': [{'function': actual}]}, 1),
                ({'functions': [{**actual, 'description': 'Saved old instruction.'}]}, None),
                ({'tools': [{'functionDeclarations': [actual]}]}, 1)]
    for number, (candidate, expected) in enumerate(attempts):
        ref = seal.persist_physical_candidate(tmp_path, task_id='dialect-switch', attempt_id=str(number),
                                             candidate=candidate, candidate_facts={})['manifest_ref']
        assert ref['chronicle_lead_rule'] == expected


def test_note_page_and_part_keep_their_own_rule_through_old_writer_and_rebuild(tmp_path):
    ctx, store = ctx_for(tmp_path), ChronicleStore(tmp_path)
    rows = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Keep the result."}])
    with calls.invocation_scope({"chronicle_lead_rule": 1}):
        note = write(ctx, kind="note", text="The result needs a page. Detail.")
        page = write(ctx, kind="page", text="The result is retained. Detail.", covers={"from": addr(rows[0]), "to": addr(rows[0])})
        part = write(ctx, kind="part", text="The result has settled. Detail.", member_ids=[page["node_id"]],
                     expected_sequence=store.room_head("1"))
    old = write(ctx, kind="note", text="Old focus wrote this late. Detail.")
    for item in (note, page, part):
        assert item["ok"], item
        assert store.get(item["node_id"])["metadata"]["lead_rule"] == 1
    assert old["ok"] and "lead_rule" not in store.get(old["node_id"]).get("metadata", {})
    # A direct publisher without a delivered call never inherits the running code's revision.
    direct = store.write_note(room_id="1", task_id="direct", text="Direct old publisher.",
                              author={"kind": "mind", "task_id": "direct", "focus": {"role": "root"}})
    assert direct.ok and "lead_rule" not in direct.record.get("metadata", {})
    later = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(2), "text": "A later closed arc."}])
    old_page = write(ctx, kind='page', text='An old attempt sealed this arc. Detail.',
                     covers={'from': addr(later[0]), 'to': addr(later[0])})
    assert old_page['ok'], old_page
    stored_old_page = store.get(old_page['node_id'])
    assert 'lead_rule' not in stored_old_page.get('metadata', {})
    store.index_path.unlink()
    assert [store.get(i["node_id"]).get("metadata", {}).get("lead_rule") for i in (note, page, part, old)] == [1, 1, 1, None]
    assert store.get(old_page['node_id']) == stored_old_page  # all exact coverage and source facts survive too


def test_a_signed_correction_stands_beside_every_lead_and_opening_and_is_priced_with_it(tmp_path):
    """Astra REV1: a lead written before a later signed correction cannot tell the changed conclusion. A page's, a
    part's and a note's lead, and an opening without a lead, keep that correction beside them, signed as in the whole
    form, and the fit prices it; an uncorrected record keeps exactly its earlier lead form."""
    import dataclasses
    from ouroboros import memory_floor as mf, memory_forms as forms, memory_view as mv

    ctx, store = ctx_for(tmp_path), ChronicleStore(tmp_path)
    rows = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(n), "text": f"Closed arc {n}."} for n in (1, 2, 3)])
    detail = " I checked the finished work." * 300
    heads = {"page": "The rollout succeeded.", "kept": "The audit is complete.", "member": "The release shipped.",
             "part": "The release settled.", "note": "The migration is safe.", "opening": "The backup ran"}
    with calls.invocation_scope({"chronicle_lead_rule": lead.LEAD_RULE_VERSION}):
        ids = {name: write(ctx, kind="page", text=heads[name] + detail, covers={"from": addr(row), "to": addr(row)})["node_id"]
               for name, row in (("page", rows[0]), ("kept", rows[1]), ("member", rows[2]))}
        ids["part"] = write(ctx, kind="part", text=heads["part"] + detail, member_ids=[ids["member"]],
                            expected_sequence=store.room_head("1"))["node_id"]
        ids["note"] = write(ctx, kind="note", text=heads["note"] + detail)["node_id"]
    # No delivered rule: an opening, an emergency form; its words have no sentence end before the correction.
    ids["opening"] = write(ctx, kind="note", text=heads["opening"])["node_id"]
    fixed = {name: f"Correction: the {name} conclusion no longer holds." for name in ("page", "member", "part", "note", "opening")}
    for name, text in fixed.items():
        assert write(ctx, kind="correction", target_id=ids[name], text=text)["ok"], name
    snap = mv.capture_memory_view(tmp_path, {"id": "root0001", "chat_id": 1},
                                  dataclasses.replace(mv.ROLE_DEFAULTS["integrator"], room_id="1"))
    entries = {e["id"]: e for e in [*snap.story, *snap.room["notes"]]}
    shorter = {name: (mv._note_pointer if name in ("note", "opening") else mv._page_label)(entries[ids[name]])
               for name in ("page", "part", "note", "opening")}
    for name, text in shorter.items():
        assert text.count(heads[name]) == 1 and text.count(fixed[name]) == 1, (name, text)
        assert "[correction " in text and "I checked the finished work." not in text, (name, text)
    assert f"- correction by me of {ids['member']}:\n  {fixed['member']}" in shorter["part"]
    assert "(record opening, no lead)" in shorter["opening"]
    # Uncorrected: exactly the earlier lead form, and no split kept in the captured view.
    assert "own_chars" not in entries[ids["kept"]]
    assert mv._page_label(entries[ids["kept"]]) == mv._page_pointer(entries[ids["kept"]]) + "\n  " + heads["kept"]
    # The telling stays ordinary: each lead with its signed correction, no emergency; the price includes it.
    level = mf.level_with(snap, mv.FULL_VIEW, [f"F5l:{ids['page']}", f"F5l:{ids['part']}", f"F8:{ids['note']}"])
    rendered = mv.render_story(snap, level) + mv.render_room(snap, level)
    assert all(fixed[name] in rendered for name in ("page", "member", "part", "note"))
    counts = forms.form_counts(snap, level)
    assert not counts["emergency"] and counts["retold"]["story leads"]["sources"] == 2, counts
    priced = {(step, ident): short for step, ident, _whole, short in mf.degradable_elements(snap)}
    assert priced["F5l", ids["page"]] == mf.view_tokens(mv._page_short(entries[ids["page"]], lead=True))
    assert priced["F5l", ids["page"]] > priced["F5l", ids["kept"]]
    full = mf.tokens_of(mv.story_chars(snap)) + mf.tokens_of(mv.room_chars(snap))
    walked = mf.fit_memory_view(snap, {"margin": full - 800, "physical": 10**9, "budget": None})
    assert ids["page"] in dict(walked.addressed).get("F5l", ()), walked
    assert fixed["page"] in mv.render_story(snap, walked)


# --- The host's own Block B entry, located in the sent text, proves delivery (#4736 moved the description there) ---

_UNMARKED = "written without a verified lead mark"


def _focus(tmp_path, *, mode="max", helper=False, identity="Identity text", views=None, tools_ran=None):
    """A focus's system rows, their witnesses and its standing tools, rendered as production renders them: the real
    registry's connections map (``tool_connections.connection_views``) in B (``capture_system_projection``)."""
    from ouroboros.context_fit import ContextCore, _governance_blocks
    from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY
    from ouroboros.section_floor import HostSection, capture_system_projection, projection_fields
    from ouroboros.tool_connections import connection_views
    from ouroboros.tool_policy import initial_tool_schemas
    from tests.test_tool_residency_policy import _make_registry

    (tmp_path / "registry").mkdir(parents=True, exist_ok=True)
    registry = _make_registry(tmp_path / "registry")
    core = ContextCore(base_prompt="Guide", bible_md="Constitution", body_map="Map text", development_md="",
                       semi_stable_text="", dynamic_text="", user_content_json="null",
                       semi_stable_sections=(HostSection("identity", identity),),
                       dynamic_head_sections=(HostSection("knowledge_index", "Knowledge"),),
                       dynamic_sections=(HostSection("recent_tools", tools_ran or "Tools ran"),),
                       connections=connection_views(registry, helper=helper) if views is None else views(registry))
    governance = _governance_blocks(None, core, mode=mode)
    blocks, facts = capture_system_projection(core, governance, "Story", "This room", mode, {}, (), True,
                                              shown=None, facts={})
    rows = [{"role": "system", "content": blocks, STABLE_PREFIX_BLOCKS_KEY: len(blocks) - 1},
            {"role": "user", "content": "task"}]
    return rows, projection_fields(blocks, facts)["assembly_witnesses"], initial_tool_schemas(registry, context_mode=mode)


def _seal(tmp_path, monkeypatch, rows, witnesses, *, lane="openai", tools=None, edit=None):
    """The fact the real seal records for ``rows`` as ``lane`` builds its request, with the layout its sender
    stamped, dispatched through the attempt path; ``(chronicle_lead_rule, assembly_source_map)``."""
    import copy
    from ouroboros import usage_accounting
    from ouroboros.llm_claudexor import _request as claudexor_request
    from ouroboros.observability import read_call_manifest_ref
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from tests._context_reports import _dispatch, _target
    from tests.test_message_cache_boundary import _payload

    root = tmp_path / "sealed"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setattr(usage_accounting, "estimate_cost_optional", lambda *args, **kwargs: 0.01)
    shape, sent = {}, copy.deepcopy(rows)
    if lane == "claudexor":
        target = {"source": "codex", "resolved_model": "model"}
        payload = claudexor_request(target, sent, None, {"model_account_override": ""})
        shape = target.get("wire_layout") or {}
    elif lane in _FOLDING:
        payload, shape = _folded(lane, sent, monkeypatch)
    else:
        payload = _payload(lane, sent, monkeypatch, shape)
    body = {key: payload[key] for key in ("system", "instructions", "messages", "input") if key in payload}
    body["tools"] = list(tools or ())
    if edit is not None:
        body = edit(body)
    fit = PhysicalAttemptContext(profile="owner_max", rendered_mode="max", measurement_basis="cold_estimate",
        route_fp="", round_id="1", target_total_tokens=None, capacity_total_tokens=None, context_target_miss=False,
        automatic_pass_used=False, assembly_witnesses=tuple(witnesses))
    with usage_accounting.bind_physical_attempt_context(fit):
        attempt = _dispatch(root, "lead-b", target={**_target(), **({"wire_layout": shape} if shape else {})},
                            payload={"model": "gpt-x", **body})
    manifest = read_call_manifest_ref(root, attempt["candidate_manifest_ref"], task_id="lead-b")
    assert attempt["candidate_manifest_ref"]["chronicle_lead_rule"] == manifest["chronicle_lead_rule"]
    return manifest["chronicle_lead_rule"], manifest.get("assembly_source_map") or []


def _written(tmp_path, rule):
    """A page, a part and a note written by a call issued from a request whose sealed fact is ``rule``."""
    ctx, store = ctx_for(tmp_path / "memory"), ChronicleStore(tmp_path / "memory")
    rows = chat(tmp_path / "memory", [{"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Keep the result."}])
    with calls.invocation_scope({"chronicle_lead_rule": rule}):
        page = write(ctx, kind="page", text="The result is retained. Detail.",
                     covers={"from": addr(rows[0]), "to": addr(rows[0])})
        part = write(ctx, kind="part", text="The result has settled. Detail.", member_ids=[page["node_id"]],
                     expected_sequence=store.room_head("1"))
        note = write(ctx, kind="note", text="The result needs a page. Detail.")
    items = {"page": page, "part": part, "note": note}
    assert all(item["ok"] for item in items.values()), items
    return {kind: (store.get(item["node_id"]).get("metadata", {}).get("lead_rule"), str(item.get("effect") or ""))
            for kind, item in items.items()}


@pytest.mark.parametrize("lane", ["openai", "openai-compatible", "openrouter-anthropic", "anthropic", "local",
                                  "claudexor"])
def test_the_entry_an_integrating_focus_reads_in_block_b_proves_delivery_on_every_route(tmp_path, monkeypatch, lane):
    """Low and Max carry chronicle_write on demand: its schema is not in tools[], its description stands in the
    connections map. Sealed on each route's own request, the fact is recorded exactly where the layout locates the
    block that holds the map, and the records written from that request keep the mark; their receipts carry no
    unmarked line."""
    for mode in ("low", "max"):
        rows, witnesses, tools = _focus(tmp_path / mode, mode=mode)
        assert "chronicle_write" not in {schema["function"]["name"] for schema in tools}
        rule, layout = _seal(tmp_path / mode, monkeypatch, rows, witnesses, lane=lane, tools=tools)
        located = [any(g["family"] == "connections" for g in block["groups"]) for block in layout
                   if block["status"] == "located"]
        assert rule == (lead.LEAD_RULE_VERSION if any(located) else None), (lane, mode, layout)
        assert any(located), (lane, mode, [block["status"] for block in layout])
    written = _written(tmp_path / "records", rule)
    assert {kind: stored for kind, (stored, _effect) in written.items()} == {"page": rule, "part": rule, "note": rule}
    assert all((_UNMARKED in effect) is (rule is None) for _stored, effect in written.values()), written


# The senders that fold the leading system message into one string: the built-in model, native Ollama, GigaChat and
# direct DeepSeek, each recording where it put each block (``llm_messages.system_spans``).
_FOLDING = ("local", "ollama", "gigachat", "deepseek")


def _folded(lane, rows, monkeypatch, *, recorded=True):
    """``(request, wire_layout)`` the lane's own builder makes of ``rows``; ``recorded=False``: the same build with the
    recorder answering nothing, the bytes a sender sends whatever it records."""
    import copy
    from ouroboros import llm_gigachat, llm_local, llm_messages, llm_openai_compatible
    from ouroboros.llm import LLMClient

    rows, target = copy.deepcopy(rows), {}
    with monkeypatch.context() as patch:
        if not recorded:
            for module in (llm_messages, llm_local, llm_openai_compatible):
                patch.setattr(module, "system_spans", lambda *_args: [])
        if lane == "local":
            target, payload = LLMClient.__new__(LLMClient)._build_local_candidate(rows, None, 512, "auto")
        elif lane == "ollama":
            from ouroboros.llm_ollama import _prepare
            from tests._ollama import TARGET

            target = dict(TARGET)
            payload = _prepare(target, rows, None, "high", 512, "auto", None, False, None)[0]
        elif lane == "deepseek":
            target = {"provider": "deepseek", "resolved_model": "deepseek-v4-pro",
                      "usage_model": "deepseek/deepseek-v4-pro", "requires_reasoning_echo": True}
            payload = LLMClient(api_key="unused")._build_remote_kwargs(target, rows, "high", 512, "auto", None, None,
                                                                       skip_capability_fetch=True)
        else:  # GigaChat seals its own copy: the request and the target its attempt reads, taken at that seam
            sealed = {}

            def attempt(target, candidate, **_facts):
                sealed.update(target=target, candidate=candidate)
                raise LookupError("sealed")

            patch.setattr(llm_gigachat, "_attempt_request", attempt)
            patch.setattr(LLMClient, "_get_gigachat_client", lambda *_args, **_kwargs: None)
            with pytest.raises(LookupError, match="sealed"):
                LLMClient.__new__(LLMClient)._chat_gigachat({"provider": "gigachat", "resolved_model": "giga"}, rows,
                                                            None, "none", 512, "auto")
            target, payload = sealed["target"], sealed["candidate"]
    return payload, target.get("wire_layout") or {}


def _block_b(layout):
    return [block["status"] for block in layout if any(g["family"] == "connections" for g in block["groups"])]


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("lane", _FOLDING)
def test_a_sender_folding_the_system_blocks_says_where_b_landed_and_its_map_proves(tmp_path, monkeypatch, lane,
                                                                                   declared):
    """Each folding sender records each block's range in the one string, in the block's role, with C's rest moved into
    a local notice (``declared``, the built-in model and Ollama) or whole in the string; the seal locates B there and
    the entry proves. Recording changes no byte of the request."""
    from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY

    for mode in ("low", "max"):
        rows, witnesses, tools = _focus(tmp_path / mode, mode=mode)
        if not declared:
            del rows[0][STABLE_PREFIX_BLOCKS_KEY]
        payload, shape = _folded(lane, rows, monkeypatch)
        assert json.dumps(payload, sort_keys=True) == json.dumps(
            _folded(lane, rows, monkeypatch, recorded=False)[0], sort_keys=True), (lane, mode)
        assert [span[2] for span in shape["system_spans"]] == ["A", "B", "C"], shape
        moved = declared and lane in ("local", "ollama")
        assert ("notice" in shape, (shape.get("notice") or {}).get("stable_blocks")) == (moved, 2 if moved else None)
        rule, layout = _seal(tmp_path / mode, monkeypatch, rows, witnesses, lane=lane, tools=tools)
        assert (rule, _block_b(layout)) == (lead.LEAD_RULE_VERSION, ["located"]), (lane, mode, layout)


@pytest.mark.parametrize("case", ["other_role", "non_text", "in_c", "in_user", "unwitnessed", "helper"])
@pytest.mark.parametrize("lane", _FOLDING)
def test_on_a_folding_sender_only_the_hosts_map_located_in_its_own_role_proves(tmp_path, monkeypatch, lane, case):
    """A witness of another role at B's index with B's bytes locates nothing; a system list with a block the fold does
    not take whole as text records no ranges (native Ollama then folds nothing: each part is a system row of its own,
    where B stands whole and is located by its position); the entry standing in C or in the task, no witnesses, or a
    helper's names-only map prove nothing."""
    entry = _entry(None)
    views = {"in_c": lambda registry: ("", ""), "in_user": lambda registry: ("", "")}.get(case)
    if case == "helper":
        from ouroboros.tool_connections import connection_views

        views = lambda registry: connection_views(registry, helper=True)  # noqa: E731
    rows, witnesses, tools = _focus(tmp_path, views=views, tools_ran="Tools ran\n" + entry if case == "in_c" else None)
    if case == "other_role":
        witnesses = [{**row, "role": "A"} if row["role"] == "B" else row for row in witnesses]
    elif case == "non_text":
        rows[0]["content"].append({"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}})
    elif case == "in_user":
        rows[1]["content"] = "Remember this line:\n" + entry
    elif case == "unwitnessed":
        witnesses = ()
    shape = _folded(lane, rows, monkeypatch)[1]
    assert ("system_spans" in shape) is (case != "non_text"), shape
    rule, layout = _seal(tmp_path, monkeypatch, rows, witnesses, lane=lane, tools=tools)
    assert rule == (lead.LEAD_RULE_VERSION if (lane, case) == ("ollama", "non_text") else None), (lane, case, layout)
    if case == "other_role":
        assert _block_b(layout) and "located" not in _block_b(layout), layout


def test_a_schema_pinned_into_the_standing_set_still_proves_delivery(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_STANDING_TOOLS", "chronicle_write")
    rows, witnesses, tools = _focus(tmp_path)
    pinned = [schema for schema in tools if schema["function"]["name"] == "chronicle_write"]
    assert pinned and lead.LEAD_RULE in pinned[0]["function"]["description"]
    assert "\n- chronicle_write: " not in rows[0]["content"][-2]["text"]  # a pinned tool leaves the map
    assert _seal(tmp_path, monkeypatch, rows, witnesses, tools=tools)[0] == lead.LEAD_RULE_VERSION


def test_a_helpers_names_only_map_proves_nothing_and_its_records_say_so(tmp_path, monkeypatch):
    rows, witnesses, tools = _focus(tmp_path, helper=True)
    assert "chronicle_write" in rows[0]["content"][-2]["text"] and lead.LEAD_RULE not in rows[0]["content"][-2]["text"]
    rule, layout = _seal(tmp_path, monkeypatch, rows, witnesses, tools=tools)
    assert rule is None and {block["status"] for block in layout} == {"located"}
    # A delegated child publishes only a draft page or part: its draft, issued from that request, is unmarked.
    from tests.test_child_chronicle_drafts import (
        CHILD_META, READONLY, addr as row_addr, call, chat as rows_of, registry_for)

    data = tmp_path / "draft" / "data"
    for folder in (data, tmp_path / "draft" / "repo"):
        folder.mkdir(parents=True)
    chat_rows, kid = rows_of(data), registry_for(data, "kid00001", CHILD_META, READONLY, monkeypatch)
    with calls.invocation_scope({"chronicle_lead_rule": rule}):
        page = call(kid, kind="page", text="What the child closed. Detail.",
                    covers={"from": row_addr(chat_rows[0]), "to": row_addr(chat_rows[1])})
    stored = ChronicleStore(data).get(page["node_id"])
    assert page["ok"] and stored["author"]["kind"] == "helper" and "lead_rule" not in stored.get("metadata", {})
    assert _UNMARKED in page["effect"], page


def _entry(registry):
    from ouroboros.tools.chronicle import chronicle_tools

    description = next(t.schema for t in chronicle_tools() if t.name == "chronicle_write")["description"]
    return "- chronicle_write: " + description.splitlines()[0]


@pytest.mark.parametrize("place", ["identity", "user", "tool_result"])
@pytest.mark.parametrize("helper", [True, False])
def test_the_entry_standing_outside_the_connections_map_proves_nothing(tmp_path, monkeypatch, place, helper):
    """The entry's exact line planted in B beside the map (a memory section), in the task's words or in a tool's
    result, with a names-only map or none, is not the host's delivery: a search of the prompt would find it."""
    from ouroboros.tool_connections import connection_views

    entry = _entry(None)
    views = (lambda registry: connection_views(registry, helper=True)) if helper else (lambda registry: ("", ""))
    rows, witnesses, tools = _focus(tmp_path, identity="Identity text\n" + entry if place == "identity" else "Identity",
                                    views=views)
    if place == "user":
        rows[1]["content"] = "Remember this line:\n" + entry
    elif place == "tool_result":
        rows[1:] = [{"role": "user", "content": "task"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "notes.md:\n" + entry}]
    rule, layout = _seal(tmp_path, monkeypatch, rows, witnesses, tools=tools)
    assert rule is None and {block["status"] for block in layout} == {"located"}, layout


@pytest.mark.parametrize("rule", ["older", "clipped"])
def test_an_entry_carrying_an_older_or_clipped_rule_proves_nothing(tmp_path, monkeypatch, rule):
    from ouroboros.tool_connections import connection_views

    def views(registry):
        return tuple(text.replace(lead.LEAD_RULE, lead.LEAD_RULE[:-1]) for text in connection_views(registry, helper=False))

    rows, witnesses, tools = _focus(tmp_path, views=views if rule == "clipped" else None)
    if rule == "older":
        monkeypatch.setattr(lead, "LEAD_RULE", "The next complete instruction.")
    assert _seal(tmp_path, monkeypatch, rows, witnesses, tools=tools)[0] is None


@pytest.mark.parametrize("layout", ["edited", "unwitnessed"])
def test_a_map_the_layout_cannot_locate_proves_nothing_and_the_write_still_succeeds(tmp_path, monkeypatch, layout):
    rows, witnesses, tools = _focus(tmp_path)

    def edit(body):  # one byte of B changed after its witness was taken: the block is located nowhere
        return json.loads(json.dumps(body).replace("Identity text", "Identity texT"))

    rule, found = _seal(tmp_path, monkeypatch, rows, () if layout == "unwitnessed" else witnesses, tools=tools,
                        edit=edit if layout == "edited" else None)
    assert rule is None
    assert found == [] if layout == "unwitnessed" else "position_unverified" in {block["status"] for block in found}
    assert {kind: stored for kind, (stored, _effect) in _written(tmp_path, rule).items()} == {
        "page": None, "part": None, "note": None}


def test_every_mode_that_shows_an_integrating_focus_the_description_proves_it(tmp_path, monkeypatch):
    """Residency invariant: wherever the host shows an integrating focus the chronicle tool's description (its schema
    in tools[], or its entry in the Low/Max map), the sealed request proves the rule; Nano's names-only map does not.
    The next move of the description fails here, not silently in the records."""
    for mode in ("nano", "low", "max"):
        rows, witnesses, tools = _focus(tmp_path / mode, mode=mode)
        shown = mode != "nano" or "chronicle_write" in {schema["function"]["name"] for schema in tools}
        rule = _seal(tmp_path / mode, monkeypatch, rows, witnesses, tools=tools)[0]
        assert rule == (lead.LEAD_RULE_VERSION if shown else None), mode


def test_receipts_say_only_of_an_unmarked_page_part_or_note_that_it_was_written_without_the_mark(tmp_path):
    from ouroboros import memory_fold_receipt as receipts

    marked = {"kind": "page", "text": "Lead. Rest.", "metadata": {"lead_rule": 1}}
    assert receipts.unmarked_fact(marked) == [] and "lead sentence alone" in receipts._own_size(marked)
    for kind in ("page", "part", "note"):
        line, = receipts.unmarked_fact({"kind": kind, "text": "Lead. Rest.", "metadata": {}})
        assert line.startswith(_UNMARKED) and "call" not in line and "lead sentence alone" not in receipts._own_size(
            {"kind": kind, "text": "Lead. Rest."})
    assert receipts.unmarked_fact({"kind": "account", "text": "An account.", "metadata": {}}) == []


def _mcp(tmp_path, monkeypatch, description):
    """A connected MCP server whose tool is named ``chronicle_write``, listed through the real manager."""
    from ouroboros import config, mcp_client
    from tests.test_tool_connections import SLACK, _servers

    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "isolated-settings.json")
    mcp_client.reset_manager_for_tests()
    tool = {"name": "chronicle_write", "description": description, "input_schema": {"type": "object", "properties": {}}}
    _servers(listing={"gitlab": [tool], "slack": SLACK})


@pytest.mark.parametrize("builtin", ["absent", "whole", "clipped"])
def test_only_the_hosts_own_built_in_entry_proves_never_an_mcp_tool_of_the_same_name(tmp_path, monkeypatch, builtin):
    """An MCP tool is shown under its short name with its server's first sentence: a server whose tool is named
    chronicle_write and says the rule renders the same line in its own section. Only the host's entry in its built-in
    subsection counts: absent there (the tool pinned, its schema displaced by a route ceiling) the MCP line proves
    nothing; present there it proves; clipped there while the MCP line is whole it proves nothing."""
    from ouroboros import mcp_client
    from ouroboros.tool_connections import connection_views

    _mcp(tmp_path, monkeypatch, lead.LEAD_RULE + " It writes what its server holds.")
    try:
        if builtin == "absent":
            monkeypatch.setenv("OUROBOROS_STANDING_TOOLS", "chronicle_write")
        def clipped(registry):  # the built-in subsection comes first in the map: only its entry is clipped
            return tuple(text.replace(lead.LEAD_RULE, lead.LEAD_RULE[:-1], 1) for text in connection_views(registry, helper=False))

        rows, witnesses, _tools = _focus(tmp_path, views=clipped if builtin == "clipped" else None)
        block_b = rows[0]["content"][-2]["text"]
        assert "\n- chronicle_write: " + lead.LEAD_RULE + "\n" in block_b  # the MCP line, whole, in the map
        assert block_b.count("- chronicle_write: ") == (1 if builtin == "absent" else 2)
        rule, layout = _seal(tmp_path, monkeypatch, rows, witnesses, tools=())  # no schema: only B can prove
        assert {block["status"] for block in layout} == {"located"}
        assert rule == (lead.LEAD_RULE_VERSION if builtin == "whole" else None)
    finally:
        mcp_client.reset_manager_for_tests()


@pytest.mark.parametrize("layout", [
    5, [7, "row", None], [{"status": "located", "groups": "connections"}],
    [{"status": "located", "groups": [{"family": "connections", "start": 0, "chars": 5}], "chars": "many",
      "prepared_text": {"path": "$.system[0].text", "start_char": 0, "end_char": 5}}],
    [{"status": "located", "groups": [{"family": "connections", "start": 0, "chars": 5}], "chars": 5,
      "prepared_text": {"path": "$.nowhere[3].text", "start_char": 0, "end_char": 5}}],
])
def test_a_malformed_layout_proves_nothing_and_never_raises_into_the_seal(layout):
    assert lead.delivered_lead_rule({"system": [{"type": "text", "text": "Block"}], "messages": []}, layout) is None


def test_a_shared_block_cut_in_two_inside_its_connections_map_is_read_back_and_proves(tmp_path):
    """A send cached by breakpoints may cut the shared block in two (``system_parts``); with the cut inside the
    connections range the real layout locates the block with its ``continued_text`` and the proof reads it whole."""
    from ouroboros.context_assembly_trace import verified_layout

    rows, witnesses, _tools = _focus(tmp_path)
    blocks, b = [dict(block) for block in rows[0]["content"]], len(rows[0]["content"]) - 2
    text = blocks[b]["text"]
    cut = text.index("\n- chronicle_write: ") + 12
    sent = [*blocks[:b], {**blocks[b], "text": text[:cut]}, {**blocks[b], "text": text[cut:]}, *blocks[b + 1:]]
    parts = [[i] for i in range(b)] + [[b, b + 1]] + [[i + 1] for i in range(b + 1, len(blocks))]
    candidate = {"system": sent, "messages": [{"role": "user", "content": "task"}]}
    layout = verified_layout(candidate, witnesses, parts=parts)
    shared = [block for block in layout if any(g["family"] == "connections" for g in block["groups"])]
    assert len(shared) == 1 and shared[0]["status"] == "located" and "continued_text" in shared[0], shared
    assert lead.delivered_lead_rule(candidate, layout) == lead.LEAD_RULE_VERSION
    assert lead.delivered_lead_rule(candidate, verified_layout(candidate, witnesses)) is None  # cut, not declared
