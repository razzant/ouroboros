"""One bounded planning batch on a Nano start, and only the accepted payload teaches its successor."""
import json
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, llm_local
from ouroboros import local_index_form as lif
from ouroboros.local_model_server import text_fingerprint
from ouroboros.section_floor import HostSection

COMMON = frozenset({"the", "of", "and", "notes", "note", "index", "summary", "outline", "knowledge", "list", "every", "by", "its"})
ROUTE, MODEL, VIEW = "local-route", "local-model", "owner_turn"
CALIBRATION = "a" * 64
OUTLINE = "## Knowledge index\n- note 00 — the of"


def vocabulary(text):
    return sum(1 if word.lower() in COMMON else len(word) for word in text.split())


def index(dense=False):
    words = "zxqwv kjhgf vbnmqab wrty plmko" if dense else "notes index summary list every"
    return "## Knowledge index\n" + "\n".join(f"- note {n:03d} — {words}" for n in range(200))


def manager(monkeypatch, *, supported=True, busy=False, wrong_bytes=False, disabled=False, calibration=CALIBRATION):
    calls = []

    def count_text_tokens(texts, *, expected_port=None):
        calls.append(list(texts))
        if not supported:
            return {"supported": False}
        return {"supported": True, "input_is_exact": True, "counts": [vocabulary(text) for text in texts],
                "native_input_sha256": text_fingerprint(["other"] if wrong_bytes else texts),
                "process_id": 7, "context_window": 80_000, "calibration_identity": calibration}

    monkeypatch.setattr("ouroboros.local_model.get_manager",
                        lambda **_kw: SimpleNamespace(count_text_tokens=count_text_tokens))
    monkeypatch.setattr(llm_local, "local_calibration_identity", lambda _instance: calibration)
    monkeypatch.setattr("ouroboros.model_concurrency._chosen_cap", lambda: 0 if disabled else None)
    monkeypatch.setattr("ouroboros.model_concurrency.built_in_route",
                        lambda port=None: {"provider": "local", "usage_model": MODEL, "base_url": "http://127.0.0.1:1/v1"})
    monkeypatch.setattr("ouroboros.model_concurrency._attempt_measurement_slot",
                        (lambda *_a, **_kw: None) if busy else (lambda *_a, **_kw: SimpleNamespace(close=lambda: None)))
    return calls


@pytest.fixture
def scene(monkeypatch, tmp_path):
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    core = SimpleNamespace(development_required=False, held_note_resume=None, section_root=str(tmp_path))
    params = dict(provider="local", known_window=True, kept=None, route_fp=ROUTE,
                  model=MODEL, view_kind=VIEW, preferred="nano", instance="7")
    parts = (HostSection("identity", "My identity with a longer heading"),
             HostSection("design_bible", "Complete DESIGN", "DESIGN outline"),
             HostSection("knowledge_index", index(), OUTLINE))
    schemas = [{"type": "function", "function": {"name": "answer", "description": "Reply to this person"}}]
    texts = {"room": "Recent room", "work": "note of what I shall do"}
    return core, params, parts, schemas, texts


def test_text_counts_come_from_the_running_instance_in_one_call(monkeypatch):
    calls = manager(monkeypatch)
    assert llm_local.local_text_token_counts(["note index", "zxqwv"]) == [2, 5]
    assert llm_local.count_local_text_tokens("the of and") == 3
    assert len(calls) == 2 and calls[0] == ["note index", "zxqwv"]


@pytest.mark.parametrize("case, posts, complete", [
    ("matched", 1, True), ("different-artifact", 0, False), ("different-port", 0, False),
    ("withdrawn", 0, False), ("changed-between-batches", 1, False), ("matched-batches", 2, True),
    ("rules-edit-between-batches", 2, True), ("rules-off-between-batches", 1, False),
    ("rules-off-keeps-other-prices", 1, False),
])
def test_ruled_nano_fragment_prices_require_approval_before_post(monkeypatch, scene, tmp_path, case, posts, complete):
    import requests

    from ouroboros import local_model, local_model_server, route_choice, route_rules, routing_policy
    from ouroboros.context_measurement import start_local_lead

    core, params, parts, schemas, texts = scene
    route = {"model": MODEL, "use_local": True}
    selected = [MODEL, "approved/example", MODEL]
    recipient = {"local": routing_policy._sha(selected)}
    metadata = {route_choice.LEAD_KEY: {"source": route_rules.SOURCE, **route},
                route_rules.APPROVAL_KEY: routing_policy._approval(route, recipient)}
    launch = {"port": 1, "selection": selected}
    profile = {"policy_version": "initial", "policy": {"router": "fixture:route", "rules": "Choose a model.",
        "evaluator": route, "options": [{"id": "lead", "name": "Lead", **route}], "default": "lead", "reads": []},
        "approvals": {"lead:lead": {"binding": route, "recipient": recipient}}}
    settings = {"LOCAL_MODEL_SOURCE": selected[1], "LOCAL_MODEL_FILENAME": selected[2],
                routing_policy.SETTINGS_KEY: profile}
    calls, slot = [], []
    manager(monkeypatch)  # retain the pricing fixture's calibration, slot cap and queue identity
    reuse = case == "rules-off-keeps-other-prices"
    new_texts = texts
    if reuse:
        previous = lif.StartIndexForms.for_start(core, **params)
        previous.measure(parts, schemas, [({}, texts)], 50_000, (70_800, 50_000, schemas, texts))
        ce.record_token_density(tmp_path, MODEL, prompt_chars=200_000, prompt_tokens=70_800, route_fp=ROUTE,
                                basis=ce.MAIN_DENSITY_BASIS, view_kind=VIEW,
                                local_start=previous.price(parts, {}, texts, 50_000).witness())
        new_texts = {"room": "New synthetic room", "work": "New synthetic work"}

    def current_settings():
        assert slot == ["acquired"]
        return settings, {}

    monkeypatch.setattr(route_choice, "route_settings_view", current_settings)

    def acquire(_model, queue):
        assert queue["base_url"] == "http://127.0.0.1:1/v1"
        slot.append("acquired")
        if case == "different-artifact":
            launch["selection"] = [MODEL, "previous/example", MODEL]
        elif case == "different-port":
            launch["port"] = 2
        elif case == "withdrawn":
            profile["approvals"].clear()
        return SimpleNamespace(close=lambda: slot.append("closed"))

    monkeypatch.setattr("ouroboros.model_concurrency._attempt_measurement_slot", acquire)
    monkeypatch.setattr(local_model, "local_dispatch_port", lambda: 2)  # transport must keep the slot's port

    def count(batch, *, expected_port=None):
        assert expected_port == 1
        return local_model_server.request_text_counts(owned, batch, expected_port=expected_port)

    owned = SimpleNamespace(count_text_tokens=count, serving_artifact=lambda *, for_routing: launch,
                            serving_context_evidence=lambda *, bind_endpoint: {
                                "confirmed": True, "source": "published_server_arguments", "port": 1,
                                "process_id": 7, "context_window": 80_000})
    monkeypatch.setattr(local_model, "get_manager", lambda: owned)

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def post(self, url, *, json, timeout, allow_redirects):
            assert slot == ["acquired"] and url == f"http://127.0.0.1:1{local_model_server.COUNT_TEXT_PATH}"
            payload = json["texts"]
            calls.append(payload)
            if len(calls) == 1:
                if case == "changed-between-batches":
                    launch["selection"] = [MODEL, "previous/example", MODEL]
                elif case.startswith("rules-off"):
                    profile["policy"] = None  # same running server, artifact, PID, port and prior approval bytes
                elif case == "rules-edit-between-batches":
                    profile["policy_version"] = "edited"
                    profile["policy"]["rules"] = "Use the revised rules."
            return SimpleNamespace(status_code=200, json=lambda: {
                "supported": True, "input_is_exact": True, "counts": [vocabulary(text) for text in payload],
                "native_input_sha256": text_fingerprint(payload), "process_id": 7, "context_window": 80_000,
                "calibration_identity": CALIBRATION})

    monkeypatch.setattr(requests, "Session", Session)
    if "batches" in case or reuse:
        monkeypatch.setattr(local_model_server, "count_text_batches", lambda batch: (batch[:1], batch[1:]))
    fit = lif.StartIndexForms.for_start(core, **params, local_lead=start_local_lead(SimpleNamespace(task_metadata=metadata)))
    fit.measure(parts, schemas, [({}, texts), ({}, new_texts)] if reuse else [({}, texts)], 50_000)
    offered = fit.price(parts, {}, new_texts, 50_000)
    assert slot == ["acquired", "closed"]
    assert len(calls) == posts and all(calls)
    if complete:
        assert offered is not None and offered.parts["work"][2] == vocabulary(texts["work"])
    else:
        assert offered is None
        assert fit.index_fits(offered, 71_808) is None
    if reuse:
        assert calls == [["\n\n" + new_texts["room"]]]
        provisional = fit.price(parts, {}, new_texts, 50_000, partial=True)
        assert provisional.parts["room"][2] is None  # even the accepted first-batch price is discarded
        assert fit.total(fit.price(parts, {}, texts, 50_000)) == 70_800


@pytest.mark.parametrize("case", ["busy", "disabled", "unsupported", "wrong_bytes", "wrong_instance"])
def test_unavailable_fragment_count_does_not_make_up_an_index_price(monkeypatch, scene, case):
    calls = manager(monkeypatch, busy=case == "busy", disabled=case == "disabled",
                    supported=case != "unsupported", wrong_bytes=case == "wrong_bytes")
    if case == "disabled":
        monkeypatch.setattr("ouroboros.model_concurrency._attempt_measurement_slot",
                            lambda *_a, **_kw: pytest.fail("disabled measurement must not claim a slot"))
    core, params, parts, schemas, texts = scene
    if case == "wrong_instance":
        params = {**params, "instance": "17"}
    fit = lif.StartIndexForms.for_start(core, **params)
    fit.measure(parts, schemas, [({}, texts)], 50_000, (66_000, 50_000, schemas, texts))
    fit.measure(parts, schemas, [({}, texts)], 50_000)
    assert fit.price(parts, {}, texts, 50_000) is None
    assert len(calls) == (0 if case in ("busy", "disabled") else 1)


def test_only_a_fresh_local_owner_nano_start_spends_the_batch(scene):
    core, params, *_ = scene
    assert lif.StartIndexForms.for_start(core, **params) is not None
    for name, value in {"provider": "openai", "preferred": "max", "known_window": False,
                        "kept": {}, "view_kind": "own_wake"}.items():
        assert lif.StartIndexForms.for_start(core, **{**params, name: value}) is None
    core.development_required = True
    assert lif.StartIndexForms.for_start(core, **params) is None


def test_unidentified_fragment_counter_is_not_called_without_a_cold_sample(monkeypatch, scene):
    calls = manager(monkeypatch, calibration="")
    core, params, parts, schemas, texts = scene
    fit = lif.StartIndexForms.for_start(core, **params)
    fit.measure(parts, schemas, [({}, texts)], 50_000, (70_800, 50_000, [], texts))  # not the same schema
    assert not calls and fit.price(parts, {}, texts, 50_000) is None
    cold = lif.StartIndexForms.for_start(core, **params)
    cold.measure(parts, schemas, [({}, texts)], 50_000, (70_800, 50_000, schemas, texts))
    assert len(calls) == 1 and cold.total(cold.price(parts, {}, texts, 50_000)) == 70_800


def test_same_local_start_witness_does_not_rewrite_after_reload(monkeypatch, scene, tmp_path):
    manager(monkeypatch)
    core, params, parts, schemas, texts = scene
    fit = lif.StartIndexForms.for_start(core, **params)
    fit.measure(parts, schemas, [({}, texts)], 50_000)
    fact = fit.price(parts, {}, texts, 50_000).witness()
    assert json.loads(json.dumps(fact)) == fact

    def record():
        ce.record_token_density(tmp_path, MODEL, prompt_chars=200_000, prompt_tokens=70_800, route_fp=ROUTE,
                                basis=ce.MAIN_DENSITY_BASIS, view_kind=VIEW, local_start=fact)

    record()
    assert ce.comparable_main_density_witnesses(tmp_path, ROUTE, MODEL, VIEW)[0]["local_start"] == fact
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    writes = []
    monkeypatch.setattr(ce, "_save", lambda *_: writes.append(True))
    record()
    assert not writes


@pytest.mark.parametrize("part_name", ["project_workpad", "runtime", "health", "recent_events", "always_on_skills",
                                       "another_host_section"])
def test_same_length_changes_need_a_comparable_price_or_the_wire(monkeypatch, scene, tmp_path, part_name):
    from ouroboros.section_floor import capture_sections, report_text

    calls = manager(monkeypatch)
    core, params, parts, schemas, texts = scene
    dense, ordinary = "zxqwv " * 1_000, "notes " * 1_000
    report = part_name in {"project_workpad", "health", "recent_events"}

    def section(text):
        return capture_sections([report_text(text, part_name)], prefix="dynamic")[0] if report else HostSection(part_name, text)

    old = (*parts, section(dense))
    current = (*parts, section(ordinary))
    fit = lif.StartIndexForms.for_start(core, **params)
    fit.measure(old, schemas, [({}, texts)], 50_000, (72_000, 50_000, schemas, texts))
    witness = fit.price(old, {}, texts, 50_000).witness()
    ce.record_token_density(tmp_path, MODEL, prompt_chars=200_000, prompt_tokens=72_000, route_fp=ROUTE,
                            basis=ce.MAIN_DENSITY_BASIS, view_kind=VIEW, local_start=witness)
    assert fit.index_fits(fit.price(old, {}, texts, 50_000), 71_808) is False
    next_fit = lif.StartIndexForms.for_start(core, **params)
    next_fit.measure(current, schemas, [({}, texts)], 50_000)
    offered = next_fit.price(current, {}, texts, 50_000)
    if part_name != "another_host_section":
        assert offered.parts[current[-1].section_id][2] == 1_000 and "\n\n" + ordinary in calls[1]
        assert offered.remainder == witness["remainder"] and next_fit.total(offered) == 68_000
        assert next_fit.index_fits(offered, 71_808) is True
    else:
        assert offered.remainder != witness["remainder"] and part_name not in offered.parts
        assert "\n\n" + dense not in calls[0] and "\n\n" + ordinary not in calls[1]
        assert next_fit.total(offered) == 72_000  # the extrapolation is a miss, but must not take a reader
        assert next_fit.index_fits(offered, 71_808) is None


@pytest.mark.parametrize("newer", ["none", "density_only", "schema", "calibration", "malformed"])
def test_next_start_counts_changed_text_once_not_the_previous_envelope(monkeypatch, scene, tmp_path, newer):
    calls = manager(monkeypatch)
    core, params, parts, schemas, texts = scene
    fit = lif.StartIndexForms.for_start(core, **params)
    fit.measure(parts, schemas, [({}, texts)], 50_000, (70_800, 50_000, schemas, texts))
    sent = fit.price(parts, {}, texts, 50_000)
    assert fit.total(sent) == 70_800
    fact = sent.witness()
    def record(count, local_start):
        ce.record_token_density(tmp_path, MODEL, prompt_chars=200_000, prompt_tokens=count, route_fp=ROUTE,
                                basis=ce.MAIN_DENSITY_BASIS, view_kind=VIEW, local_start=local_start)

    record(68_000, {**fact, "estimate": 49_999})  # another usable row, but not the most recent one
    record(70_800, fact)
    if newer != "none":
        record(60_000, {"density_only": None, "schema": {**fact, "schema": "another"},
                        "calibration": {**fact, "calibration": "8"},
                        "malformed": {**fact, "parts": {**fact["parts"], "work": ["digest", None, 1]}}}[newer])
        newest = ce.comparable_main_density_witnesses(tmp_path, ROUTE, MODEL, VIEW, estimate_tokens=50_000)[0]
        assert newest["prompt_tokens"] == 60_000  # the producer actually retained the newer row
    grown = (*parts[:2], HostSection("knowledge_index", index(dense=True), OUTLINE))
    assert len(parts[-1].full_text) == len(grown[-1].full_text)
    next_fit = lif.StartIndexForms.for_start(core, **params)
    next_fit.measure(grown, schemas, [({}, texts)], 50_000)
    full = next_fit.price(grown, {}, texts, 50_000)
    short_key = next(key for key in next_fit.prices if key[0] == "knowledge_index"
                     and next_fit.prices[key][0].startswith(OUTLINE) and next_fit.prices[key][0] != grown[-1].full_text)
    short_text = next_fit.prices[short_key][0]
    short = next_fit.price(grown, {"knowledge_index": short_text}, texts,
                           50_000 - full.parts["knowledge_index"][3] + next_fit.prices[short_key][3])
    assert next_fit.total(full) == 70_800 + full.parts["knowledge_index"][2] - sent.parts["knowledge_index"][2]
    assert next_fit.total(full) > 71_808 > next_fit.total(short)
    assert len(calls) == 2
    assert "\n\n" + texts["work"] in calls[0] and "\n\n" + texts["work"] not in calls[1]
    assert "\n\n" + parts[0].full_text in calls[0] and "\n\n" + parts[0].full_text not in calls[1]
    assert all("Complete DESIGN" not in text for text in calls[1])
    assert all(text not in repr(fact) for text in texts.values())


@pytest.mark.parametrize("key", ["schema", "calibration", "legacy"])
def test_start_without_a_compatible_witness_has_no_accepted_total(monkeypatch, scene, tmp_path, key):
    calls = manager(monkeypatch)
    core, params, parts, schemas, texts = scene
    fit = lif.StartIndexForms.for_start(core, **params)
    fit.measure(parts, schemas, [({}, texts)], 50_000)
    witness = fit.price(parts, {}, texts, 50_000).witness()
    different = {**witness, key: "another"} if key != "legacy" else {k: v for k, v in witness.items() if k != "calibration"}
    ce.record_token_density(tmp_path, MODEL, prompt_chars=200_000, prompt_tokens=70_800, route_fp=ROUTE,
                            basis=ce.MAIN_DENSITY_BASIS, view_kind=VIEW, local_start=different)
    next_fit = lif.StartIndexForms.for_start(core, **params)
    next_fit.measure(parts, schemas, [({}, texts)], 50_000)
    assert next_fit.total(next_fit.price(parts, {}, texts, 50_000)) is None
    assert calls[0] == calls[1]  # no old fragment prices escaped their schema/instance binding


def test_only_the_matching_wire_gets_a_price(monkeypatch, scene):
    from ouroboros.llm_messages import local_notice

    manager(monkeypatch)
    core, params, parts, schemas, texts = scene
    texts = {**texts, "work": "да"}  # also found in the host text; only its own user-row position is work
    fit = lif.StartIndexForms.for_start(core, **params)
    fit.measure(parts, schemas, [({}, texts)], 50_000)
    price = fit.price(parts, {}, texts, 50_000)
    plan = SimpleNamespace(start_index_forms=price)
    host = "\n\n".join(["Причина включает да", *(p.full_text for p in parts)])
    notice = local_notice(texts["room"])
    layout = {"notice": {"message": 1, "part": "lead", "chars": len(notice), "end": notice.rsplit("\n", 1)[1]}}
    payload = {"messages": [{"role": "system", "content": host},
                            {"role": "user", "content": notice + "\n\n" + texts["work"] + "\n\n[clock]"}], "tools": schemas,
               "chat_template_kwargs": {"enable_thinking": True}}
    request = SimpleNamespace(prompt_tokens_exact=60_000, candidate_raw_sha256="accepted",
                              physical_context=SimpleNamespace(dispatch_account="local-instance:7"))
    source = [payload["messages"][0], {"role": "user", "content": texts["work"]}]
    with lif.capture_start_price(lambda: plan) as accepted:
        lif.observe_candidate(request, payload, layout, source=source, calibration=CALIBRATION)
        assert accepted == {"accepted": price.witness()}
        edited = {**payload, "messages": [{"content": OUTLINE}, *payload["messages"][1:]]}
        other = SimpleNamespace(**{**vars(request), "candidate_raw_sha256": "different"})
        lif.observe_candidate(other, edited, layout, source=source, calibration=CALIBRATION)
        lif.observe_candidate(other, payload, layout, source=source, calibration="b" * 64)
        lif.observe_candidate(other, {**payload, "chat_template_kwargs": {}}, layout, source=source, calibration=CALIBRATION)
        assert list(accepted) == ["accepted"]
        assert price.matched({**payload, "tools": [{**schemas[0], "function": {"name": "answer"}}]}, layout, source=source) is None
    lif.observe_candidate(request, payload, source=source)  # no live round sink


def test_paged_wire_teaches_fragments_but_not_its_framing(monkeypatch, scene, tmp_path):
    from ouroboros.context_budget import bound_host_row
    from ouroboros.llm_messages import STABLE_HEAD_KEY, STABLE_PREFIX_BLOCKS_KEY, project_local_system_prefix
    from ouroboros.send_clock import CLOCK_ROW_NAME

    calls = manager(monkeypatch)
    core, params, parts, schemas, texts = scene
    room = "First closed page.\nSecond closed page.\nOpen room."
    texts = {**texts, "room": room}
    head = "The stable head"
    pages = {"room_chars": len(room), "room_sha256": lif._sha(room),
             "ends": [room.index("\n"), room.rindex("\n")], "lane_end": room.rindex("\n") + 1}
    source = [{"role": "system", STABLE_PREFIX_BLOCKS_KEY: 1, "content": [
                   {"type": "text", "text": "\n\n".join(p.full_text for p in parts)},
                   {"type": "text", "text": head + "\n\n" + room,
                    STABLE_HEAD_KEY: {"chars": len(head), "pages": pages}}]},
              {"role": "user", "content": texts["work"]}, bound_host_row(CLOCK_ROW_NAME, "a typed clock")]
    wired, _, notice = project_local_system_prefix(source, layered=True)
    assert len(notice["pieces"]) == 3 and notice["joined_tail"]
    first = lif.StartIndexForms.for_start(core, **params)
    first.measure(parts, schemas, [({}, texts)], 50_000)
    offered = first.price(parts, {}, texts, 50_000)
    fact = offered.matched({"messages": wired, "tools": schemas}, {"notice": notice}, source=source)
    assert fact == offered.witness(paged=True) and fact["paged"]
    ce.record_token_density(tmp_path, MODEL, prompt_chars=200_000, prompt_tokens=72_000, route_fp=ROUTE,
                            basis=ce.MAIN_DENSITY_BASIS, view_kind=VIEW, local_start=fact)
    after = lif.StartIndexForms.for_start(core, **params)
    after.measure(parts, schemas, [({}, texts)], 50_000)
    price = after.price(parts, {}, texts, 50_000)
    assert price.parts == offered.parts and after.total(price) is None
    assert len(calls) == 1  # all fragment forms, unchanged, already have their own vocabulary prices


def test_accepted_skill_snapshot_never_teaches_the_next_frame(monkeypatch, scene, tmp_path):
    from ouroboros.skill_context_snapshot import snapshot_note

    calls = manager(monkeypatch)
    core, params, parts, schemas, texts = scene
    texts = {"work": texts["work"]}
    walk = lif.StartIndexForms.for_start(core, **params)
    walk.measure(parts, schemas, [({}, texts)], 50_000)
    price = walk.price(parts, {}, texts, 50_000)
    rows = [{"role": "system", "content": "\n\n".join(p.full_text for p in parts)},
            {"role": "user", "content": texts["work"]}]
    clean = price.matched({"messages": rows, "tools": schemas}, source=rows)
    assert not clean.get("fragments_only")
    for snapshot in ({"state": "fresh", "text": "Big changing publisher text " * 1_000}, {"state": "stale"}):
        source = [*rows, snapshot_note({"skill": "example", **snapshot})]
        wire = [{"role": row["role"], "content": row["content"]} for row in source]
        fact = price.matched({"messages": wire, "tools": schemas}, source=source)
        assert fact["fragments_only"] and fact["parts"] == clean["parts"]
        ce.record_token_density(tmp_path, MODEL, prompt_chars=200_000, prompt_tokens=73_000, route_fp=ROUTE,
                                basis=ce.MAIN_DENSITY_BASIS, view_kind=VIEW, local_start=fact)
    after = lif.StartIndexForms.for_start(core, **params)
    after.measure(parts, schemas, [({}, texts)], 50_000)
    current = after.price(parts, {}, texts, 50_000)
    assert current.parts == price.parts and after.index_fits(current, 71_808) is None
    assert len(calls) == 1  # matched fragment counts survive the invalidation of the full price


@pytest.mark.parametrize("section_id", ["always_on_skills", "unpriced_part"])
def test_design_reserves_do_not_reuse_an_unchanged_estimate_for_changed_text(monkeypatch, scene, tmp_path, section_id):
    manager(monkeypatch)
    core, params, parts, schemas, texts = scene
    old = (*parts[:2], HostSection(section_id, "notes " * 1_000))
    changed = (*parts[:2], HostSection(section_id, "zxqwv " * 1_000))
    first = lif.StartIndexForms.for_start(core, **params)
    first.measure(old, schemas, [({}, texts)], 30_000, (36_000, 30_000, schemas, texts))
    sent = first.price(old, {}, texts, 30_000)
    assert not first.chapter_exceeds(sent, 80_000, 8_192, old)  # no accepted frame yet
    ce.record_token_density(tmp_path, MODEL, prompt_chars=120_000, prompt_tokens=36_000, route_fp=ROUTE,
                            basis=ce.MAIN_DENSITY_BASIS, view_kind=VIEW, local_start=sent.witness())
    after = lif.StartIndexForms.for_start(core, **params)
    after.measure(changed, schemas, [({}, texts)], 30_000)
    price = after.price(changed, {}, texts, 30_000)
    if section_id == "always_on_skills":
        assert price.remainder == sent.remainder and after.total(price) == 40_000
    else:
        assert price.remainder != sent.remainder and after.total(price) == 36_000
    assert after.chapter_exceeds(price, 80_000, 8_192, changed) is (section_id == "always_on_skills")
    assert not after.chapter_exceeds(price, 85_500, 8_192, changed)


def test_calibration_survives_a_server_process_restart_only_for_same_load(monkeypatch, scene, tmp_path):
    """Real HTTP and OS process replacement; tiny files and a stand-in vocabulary/formatter, no inference."""
    import subprocess
    import sys
    import textwrap
    from contextlib import contextmanager

    from ouroboros import local_model, local_model_server as server

    child = textwrap.dedent("""
        import json, os, sys
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from types import SimpleNamespace as N
        from ouroboros import local_model_server as s

        path, template, native, port = sys.argv[1:]
        class Formatter:
            bos_token, eos_token = 'bos', 'eos'
        formatter = Formatter()
        formatter.template = template
        sys.modules['llama_cpp'] = N(__version__='test', llama_chat_format=N(Jinja2ChatFormatter=Formatter),
                                      llama_cpp=N(_lib=N(_name=native)))
        sys.modules['jinja2'] = N(__version__='test')  # only the version is used by the identity function
        s.served_chat_formatter = lambda model: formatter
        artifact = s.calibration_artifact(N(model=path))
        multiplier = len(open(path, 'rb').read())
        calibration = s.calibration_identity(artifact, N(model_path=path, chat_format='chat_template.default'))
        class Handler(BaseHTTPRequestHandler):
            def reply(self, **body):
                blob = json.dumps(dict(process_id=os.getpid(), calibration_identity=calibration, **body)).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
            def do_GET(self):
                assert self.path == s.MEASURE_CHAT_PATH
                self.reply()
            def do_POST(self):
                assert self.path == s.COUNT_TEXT_PATH
                texts = json.loads(self.rfile.read(int(self.headers['Content-Length'])))['texts']
                self.reply(supported=True, input_is_exact=True, context_window=80_000,
                           native_input_sha256=s.text_fingerprint(texts),
                           counts=[len(text.split()) * multiplier for text in texts])
        with HTTPServer(('127.0.0.1', int(port)), Handler) as http:
            print(http.server_port, flush=True)
            http.serve_forever()
    """)
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"1")
    native = tmp_path / "fixture-native"
    native.write_bytes(b"native")

    launch_kwargs = local_model.server_popen_kwargs
    monkeypatch.setattr(local_model, "server_popen_kwargs",
                        lambda port: {**launch_kwargs(port), "stdout": subprocess.PIPE, "stderr": None})
    monkeypatch.setattr("ouroboros.process_custody.record_process", lambda *_a, **_kw: None)

    @contextmanager
    def launch(template, port=0):
        launcher = local_model.LocalModelManager()
        launcher._port = port
        with launcher._lock:
            proc = launcher._spawn([sys.executable, "-c", child, str(model), template, str(native), str(port)])
        try:
            yield proc, int(proc.stdout.readline())
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
            proc.stdout.close()

    core, params, parts, schemas, texts = scene
    calls = []
    monkeypatch.setattr("ouroboros.model_concurrency._chosen_cap", lambda: None)
    monkeypatch.setattr("ouroboros.model_concurrency._attempt_measurement_slot",
                        lambda *_a, **_kw: SimpleNamespace(close=lambda: None))

    def fit(proc, port, *, cold=None, busy=False):
        def evidence(**_kw):
            return {"confirmed": proc.poll() is None, "process_id": proc.pid, "port": port, "context_window": 80_000,
                    "source": "published_server_arguments"}

        def count(batch):
            calls.append(list(batch))
            return server.request_text_counts(owner, batch)

        owner = SimpleNamespace(serving_context_evidence=evidence, count_text_tokens=count)
        monkeypatch.setattr(local_model, "local_dispatch_port", lambda: port)
        monkeypatch.setattr(local_model, "get_manager", lambda **_kw: owner)
        walk = lif.StartIndexForms.for_start(core, **{**params, "instance": str(proc.pid)})
        with monkeypatch.context() as patch:
            if busy:
                patch.setattr("ouroboros.model_concurrency._attempt_measurement_slot", lambda *_a, **_kw: None)
            walk.measure(parts, schemas, [({}, texts)], 50_000, cold)
        return walk, walk.price(parts, {}, texts, 50_000)

    with launch("template A") as (proc, port):
        first_pid = proc.pid
        first, price = fit(proc, port, cold=(70_800, 50_000, schemas, texts))
        assert first.total(price) == 70_800 and price.calibration
        ce.record_token_density(tmp_path, MODEL, prompt_chars=200_000, prompt_tokens=70_800, route_fp=ROUTE,
                                basis=ce.MAIN_DENSITY_BASIS, view_kind=VIEW, local_start=price.witness())
    with launch("template A", port) as (proc, _):
        assert first_pid != proc.pid
        kept, offered = fit(proc, port, busy=True)
        assert kept.total(offered) == 70_800 and len(calls) == 1
        assert offered.calibration == price.calibration and offered.instance != price.instance
    with launch("template B", port) as (proc, _):
        changed, offer = fit(proc, port)
        assert changed.total(offer) is None
        assert changed.calibration and changed.calibration != price.calibration and calls[-1] == calls[0]
    model.write_bytes(b"22")  # same filename, different vocabulary; restore original template
    with launch("template A", port) as (proc, _):
        swapped, offered = fit(proc, port)
        assert swapped.total(offered) is None
        assert swapped.calibration and swapped.calibration != price.calibration and calls[-1] == calls[0]
        assert offered.parts["work"][2] == 2 * price.parts["work"][2]
    print(f"server PIDs {first_pid} -> {kept.instance}; batches: initial 1, restart 0, changed template 1, changed file 1")


def test_reserve_counts_only_the_difference_to_each_floor():
    price = lif.StartPrice("schema", 50_000, {
        "identity": ("", "", 1_432, 0), "room": ("", "", 568, 0), "work": ("", "", 15_001, 0),
        "held_note:people/key": ("", "", 10_000, 0), "project_workpad": ("", "", 8_000, 0),
        "body_map": ("", "", 5_000, 0)}, "7")
    assert lif.reserve_fits(price, 71_808, (80_000, 8_192, 20_000, 15_000)) is True
    assert lif.reserve_fits(price, 71_809, (80_000, 8_192, 20_000, 15_000)) is False
    assert lif.reserve_fits(price, 71_808, (80_000, 8_192, 20_001, 15_000)) == "nano reserves"


@pytest.mark.parametrize("family", ["owner_rules", "project_workpad"])
def test_measured_memory_reports_get_credit_under_their_captured_id(monkeypatch, scene, family):
    from ouroboros.section_floor import capture_sections, report_text

    manager(monkeypatch)
    core, params, parts, schemas, texts = scene
    part, = capture_sections([report_text("notes " * 3_001, family)], prefix="head")
    sections = (*parts[:2], part)
    fit = lif.StartIndexForms.for_start(core, **params)
    fit.measure(sections, schemas, [({}, texts)], 30_000, (39_700, 30_000, schemas, texts))
    price = fit.price(sections, {}, texts, 30_000)
    assert price.parts["head_0"][2] == 3_001
    assert lif.reserve_fits(price, fit.total(price), (80_000, 8_192, 20_000, 15_000), sections) is True
    assert lif.reserve_fits(price, fit.total(price), (80_000, 8_192, 20_000, 15_000)) == "nano reserves"


def test_room_price_excludes_its_dynamic_floor_receipt():
    def with_note(note):
        core = SimpleNamespace(opening_program_address="")
        view = SimpleNamespace(note=note, level=True, story="A story",
                               model_parts=lambda _: ("Kept room history\n\n" + note, ""))
        return lif.view_texts(view, '"да"', core)

    assert with_note("Floor at 60,000") == with_note("Floor at 62,000") == {
        "story": "A story", "room": "Kept room history", "program": "", "work": "да"}


def test_work_credit_uses_decoded_text_without_media_bytes():
    blocks = [{"type": "text", "text": 'A "quoted"\nassignment'},
              {"type": "image", "source": {"data": "Z" * 8_000}}, {"type": "text", "text": "Another line"}]
    assert lif.text_content(json.dumps(blocks)) == 'A "quoted"\nassignment\n\nAnother line'


def test_local_optional_excerpt_never_spends_a_map_that_fits_without_it(tmp_path):
    from ouroboros.memory_floor import _host_steps
    from ouroboros.section_floor import predicted_section

    parts = (HostSection("body_map", "Whole map of the application and its chapters\n" * 100, "Map parts", "Read the map"),
             HostSection("design_bible", "Whole design rules and their examples\n" * 100, "Design navigation", "Read the book"))

    def walk(map_limit, prefer_map):
        def price(forms):
            return 52_000 + (0 if "body_map" in forms else 12_000) + (0 if "design_bible" in forms else 10_000)
        rows, _ = _host_steps(parts, (), measure=price, window=80_000, reserve=8_192, ratio=1, saving=0,
            allowance=61_000, root=str(tmp_path), task_id="test", retain=predicted_section,
            maps_told=lambda forms: price(forms) <= map_limit,
            prefer_map=prefer_map, optional_reserves=(80_000, 8_192, 20_000, 15_000, 0),
            optional_fits=lambda forms, *_a, **_kw: price(forms) <= 63_000)
        return {r["section_id"] for r in rows}

    assert walk(68_000, False) == {"body_map"}  # the generic rule may step the map first
    assert walk(68_000, True) == {"design_bible"}
    assert walk(63_000, True) == {"body_map"}  # the map itself needed to step, independently of the excerpt


def test_returned_words_cannot_spend_the_map_to_keep_optional_design(tmp_path):
    from ouroboros.memory_floor import _host_steps
    from ouroboros.section_floor import predicted_section

    parts = (HostSection("body_map", "Whole Map and its chapters.\n" * 100, "Map parts"),
             HostSection("design_bible", "DESIGN and its examples.\n" * 100, "Design navigation"),
             HostSection("return_facts_words", "The returned words.\n" * 100, "Read the returned words"),
             HostSection("held_note:topic", "A held note.\n" * 100))
    prices = {"body_map": 12_000, "design_bible": 10_000, "return_facts_words": 4_000}
    price = lambda forms: 48_000 + sum(value for key, value in prices.items() if key not in forms)
    credits = []

    def optional(forms, _level, *, reserves):
        credits.append(reserves[-1])
        return price(forms) <= 71_808

    from ouroboros.section_floor import view_tokens

    rows, _ = _host_steps(parts, (), measure=price, window=80_000, reserve=8_192, ratio=1, saving=0,
        allowance=61_000, root=str(tmp_path), task_id="returned", retain=predicted_section,
        maps_told=lambda forms: price(forms) <= 71_808, told=lambda forms: price(forms) <= 71_808,
        prefer_map=True, optional_reserves=(80_000, 8_192, 20_000, 15_000, 0), optional_fits=optional)
    assert [r["section_id"] for r in rows] == ["design_bible"]
    assert credits == [view_tokens(parts[-1].full_text)]  # scalar path credits the same class of carried memory


@pytest.mark.parametrize("index_id", ["knowledge_index", "project_knowledge_index"])
@pytest.mark.parametrize("estimate, measured, shortened", [(50_000, False, True), (73_000, True, False)])
def test_local_index_answers_to_its_own_physical_price(tmp_path, index_id, estimate, measured, shortened):
    from ouroboros.memory_floor import _host_steps
    from ouroboros.section_floor import predicted_section

    index_part = HostSection(index_id, index(), OUTLINE)
    rows, _ = _host_steps((index_part,), (), measure=lambda forms: 45_000 if forms else estimate,
        window=80_000, reserve=8_192, ratio=1, saving=0, allowance=60_000, root=str(tmp_path), task_id="test",
        retain=predicted_section, index_check=lambda forms, physical: measured and physical == 71_808)
    assert bool(rows) is shortened
    if shortened:
        assert not rows[0].get("start_room")  # the measured physical miss also owns the rendered reader label


@pytest.fixture
def capture_start(tmp_path, monkeypatch):
    """Release the default extensions this profile installs in the worker, as run_profile does."""
    from scripts import nano_reference_capacity as ref

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    yield ref.capture_start
    ref.release_profile(tmp_path)


@pytest.mark.parametrize("retry", [False, True])
def test_ordinary_main_start_teaches_from_its_one_accepted_wire(tmp_path, capture_start, retry):
    """Run the ordinary start and local sender, not a projection standing in for its receipt."""
    from scripts.nano_reference_capacity import abracadabra, mature_sizes

    texts = []
    def tokenize(text):
        texts.append(text)
        return (len(text.encode()) + 2) // 3

    def count(rows, tools, *, arguments):
        packed = json.dumps([rows, tools, arguments], ensure_ascii=False)
        # A later wire row makes the whole-index offer too large even though the earlier cold sample fits.
        if retry and "[CONTEXT_FACTS]" in packed and summary in packed:
            return 72_400
        return (len(packed.encode()) + 2) // 3

    summary = abracadabra("Nano summary 00", 2).replace("\n", " ")
    result = capture_start("да", MODEL, count, {}, present=False, sizes=mature_sizes(2) if retry else None,
                           tokens=tokenize)
    assert result["round"]["sent"] == 1
    rows = ce.comparable_main_density_witnesses(tmp_path, "nano-reference", MODEL, "owner_turn")
    # This fixture is a root task (not a Main conversation); look under the actual view reported by its plan.
    if not rows:
        rows = ce.comparable_main_density_witnesses(tmp_path, "nano-reference", MODEL, result["plan"].view_kind)
    witness = rows[0]["local_start"]
    sent = result["prepared"][MODEL]
    assert rows[0]["prompt_tokens"] == sent["input_tokens"]
    assert witness["parts"]["work"][1] > 0
    if retry:
        assert result["round"]["counts"][0] == 72_400
        actual_index = result["observed"]["addressed"]["knowledge_index"]
        assert lif._sha(actual_index) == witness["parts"]["knowledge_index"][0]
    assert len(result["round"]["text_counts"]) == 1
    assert sum(len(text.encode()) for text in texts) < len(json.dumps(sent["messages"], ensure_ascii=False).encode())


@pytest.fixture
def index_only(monkeypatch):
    """Isolate the index/work ladders; separate tests exercise their composition with optional DESIGN."""
    from dataclasses import replace

    from ouroboros import context

    capture = context._capture_context_core

    def without_design(*args, **kwargs):
        core = capture(*args, **kwargs)
        return replace(core, dynamic_head_sections=tuple(p for p in core.dynamic_head_sections if p.section_id != "design_bible"))

    monkeypatch.setattr(context, "_capture_context_core", without_design)


@pytest.mark.usefixtures("index_only")
@pytest.mark.parametrize("case", ["fits", "priced_fits", "outline_fits", "neither_fits"])
def test_busy_unpriced_index_waits_for_the_wire_count(capture_start, monkeypatch, case):
    """The ordinary local sender's exact count, not a busy planner's estimate, decides the full index."""
    from ouroboros import context_fit, model_concurrency
    from scripts.nano_reference_capacity import abracadabra, mature_sizes

    summary = abracadabra("Nano summary 00", 2).replace("\n", " ")
    wire_measure = context_fit._wire_measure
    estimates, native = [], []

    def overestimate(*args, **kwargs):
        measure, complete = wire_measure(*args, **kwargs)

        def estimate(mode, sent, forms, *rest):
            raw = measure(mode, sent, forms, *rest)
            if "knowledge_index" not in forms:
                estimates.append(max(72_500, raw))
                return estimates[-1]
            return raw

        return estimate, complete

    denied = []

    def busy(*_args):
        denied.append(True)
        return None   # planning cannot get the local slot; ordinary send later can

    def price(rows, tools, arguments):
        payload = json.dumps([rows, tools, arguments], ensure_ascii=False)
        whole = summary in payload
        size = (len(payload.encode()) + 2) // 3
        return size + (30_000 if case == "neither_fits" else 15_000 if case in ("fits", "priced_fits") else 19_000 if whole else 0)

    def count(rows, tools, *, arguments):
        size = price(rows, tools, arguments)
        text = "\n".join(row["content"] for row in rows)
        native.append((summary in text, size, "Use this synthetic work material:\nда\nEnd of synthetic work material." in text,
                       lif._sha(json.dumps([rows, tools, arguments], ensure_ascii=False, sort_keys=True))))
        return size

    if case == "priced_fits":
        original = lif.StartIndexForms.total
        monkeypatch.setattr(lif.StartIndexForms, "total", lambda self, offered: 68_716 if offered else original(self, offered))
    else:
        monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", busy)
    monkeypatch.setattr(context_fit, "_wire_measure", overestimate)
    result = capture_start("да", MODEL, count, {}, present=False, sizes=mature_sizes(2), tokens=lambda _text: 1)
    round_ = result["round"]
    assert estimates and min(estimates) >= 72_500
    if case == "priced_fits":
        assert not denied and round_["text_counts"]
    else:
        assert denied and not round_["text_counts"] and not round_["plan_counts"]
    first_offer = round_["plan_counts"]
    assert native[first_offer][0] and native[first_offer][2], (case, round_, native)
    print(f"{case}: whole estimate >= {min(estimates)}, native {native[first_offer][:3]} (first offer), round {round_}")
    sent = result["prepared"][MODEL]
    if case == "neither_fits":
        assert round_["sent"] == 0 and sent["refused"] == "context_overflow"
        assert all(size > 71_808 for size in round_["counts"])
    else:
        fits = case in ("fits", "priced_fits")
        assert round_["sent"] == 1 and len(round_["counts"]) == (1 if fits else 2)
        assert (summary in json.dumps(sent["messages"], ensure_ascii=False)) == fits
        assert ("knowledge_index" in result["observed"]["addressed"]) == (case == "outline_fits")
        assert native[-1][2] and sent["max_tokens"] >= 8_192
        assert sent["input_tokens"] <= 71_808
        assert (round_["counts"][0] <= 71_808) == fits
        assert len(native) == round_["plan_counts"] + len(round_["counts"]) + 2
        assert native[first_offer + len(round_["counts"]) - 1] == native[-2] == native[-1]
        if case == "fits":
            from ouroboros.section_floor import predicted_section, relocated_text

            core = result["observed"]["core"]
            index = next(part for part in core.dynamic_head_sections if part.section_id == "knowledge_index")
            outline = relocated_text(index, predicted_section(index)["reader"])
            rows = sent["messages"]
            assert sum(row["content"].count(index.full_text) for row in rows) == 1
            shorter = [{**row, "content": row["content"].replace(index.full_text, outline)} for row in rows]
            counterfactual = price(shorter, sent["tools"], sent["template_arguments"])
            assert counterfactual < sent["input_tokens"]
            print(f"same native request with only the index changed: outline {counterfactual} vs full {sent['input_tokens']}")


def test_rich_start_refused_on_the_wire_uses_the_unread_input_rescue(capture_start, monkeypatch):
    from scripts import nano_reference_capacity as ref

    text = "Distinct synthetic work for the failed first send."
    running, offered_work, first_round = False, [], ref.first_round

    def run(*args):
        nonlocal running
        running = True
        return first_round(*args)

    def count(rows, tools, *, arguments):
        whole = any(row["role"] == "user" and text in row["content"] for row in rows)
        if running:
            offered_work.append(whole)
            if whole:
                return 71_809
        return (len(json.dumps([rows, tools, arguments], ensure_ascii=False).encode()) + 2) // 3

    monkeypatch.setattr(ref, "first_round", run)
    result = capture_start(text, MODEL, count, {}, present=False, sizes=None, tokens=vocabulary)
    measure, prepared = result["round"], result["prepared"][MODEL]
    assert measure["rescue_count"] is None  # the initial estimate did not take an early pointer
    assert measure["counts"][0] == 71_809 and offered_work[0]
    assert measure["sent"] == 1 and measure["passes"].count("task_input_by_source") == 1
    assert measure["counts"][-1] <= 71_808 and prepared["max_tokens"] >= 8_192
    assert not offered_work[-1] and ref.work_source(prepared["messages"], result, text)


@pytest.mark.usefixtures("index_only")
@pytest.mark.parametrize("case", ["busy_fit", "available_fit", "band", "overflow"])
def test_unpriced_start_reconciles_whole_and_minimum(capture_start, monkeypatch, case):
    """Both planning estimates miss; only the templated counts can distinguish the outcomes."""
    from ouroboros import context_fit, model_concurrency
    from scripts import nano_reference_capacity as ref

    work = "Keep this distinct synthetic work inline wherever it fits."
    summary = ref.abracadabra("Nano summary 00", 2).replace("\n", " ")
    wire_measure = context_fit._wire_measure

    def overestimate(core, governance, sections, form, user, *args, **kwargs):
        measure, complete = wire_measure(core, governance, sections, form, user, *args, **kwargs)
        if work not in user:
            return measure, complete

        def estimate(mode, sent, forms, *rest):
            raw = measure(mode, sent, forms, *rest)
            return max(raw, 73_205 if "knowledge_index" in forms else 75_202)

        return estimate, complete

    def count(rows, tools, *, arguments):
        packed = json.dumps(rows, ensure_ascii=False)
        if work not in packed:
            return 62_100
        if summary in packed:
            return 69_400 if case.endswith("fit") else 76_900
        return 72_230 if case == "overflow" or "[CONTEXT_FACTS]" in packed else 71_540

    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(context_fit, "_wire_measure", overestimate)
    if case == "busy_fit":
        monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", lambda *_a: None)
    result = capture_start(work, MODEL, count, {}, present=False, sizes=ref.mature_sizes(2), tokens=None)
    round_, sent = result["round"], result["prepared"][MODEL]
    assert round_["sent"] == 1 and sent["input_tokens"] <= 71_808
    payload = json.dumps(sent["messages"], ensure_ascii=False)
    assert summary in payload  # the pointer or a fitting original both have room for all index summaries
    if case.endswith("fit"):
        assert work in payload and round_["counts"] == [69_400] and not round_["passes"]
        assert round_.get("whole_probe_count") == (69_400 if case == "available_fit" else None)
        assert round_["rescue_count"] is None
    else:
        assert work not in payload and ref.work_source(sent["messages"], result, work)
        assert sent["max_tokens"] == 17_900
        assert round_["whole_probe_count"] == 76_900
        assert round_["rescue_count"] == (71_540 if case == "band" else 72_230)
        assert round_["counts"] == ([72_230, 62_100] if case == "band" else [62_100])
        assert round_["passes"] == (["task_input_by_source"] if case == "band" else [])


@pytest.mark.parametrize("mixed", [70_000, 73_000])
@pytest.mark.parametrize("busy", [False, True], ids=["planning-count", "wire-count"])
def test_an_exact_two_index_refusal_tries_the_project_outline_before_shedding_both(tmp_path, monkeypatch, mixed, busy):
    from dataclasses import replace

    from ouroboros import context, context_fit, model_concurrency
    from scripts import nano_reference_capacity as ref

    project, summary = "Distinct project summaries.", ref.abracadabra("Nano summary 00", 2).replace("\n", " ")
    capture, wire_measure = context._capture_context_core, context_fit._wire_measure
    chapter = ""

    def core(*args, **kwargs):
        nonlocal chapter
        original = capture(*args, **kwargs)
        chapter = next(p.full_text for p in original.dynamic_head_sections if p.section_id == "design_bible")
        shelf = HostSection("project_knowledge_index", project * 120, "Project outline")
        return replace(original, dynamic_head_sections=(*original.dynamic_head_sections, shelf))

    def overestimate(*args, **kwargs):
        measure, complete = wire_measure(*args, **kwargs)
        return lambda *args, **kw: max(73_205, measure(*args, **kw)), complete

    counted = []

    def count(rows, tools, *, arguments):
        text = "\n".join(row["content"] for row in rows)
        current = (project in text, summary in text)
        counted.append((*current, chapter in text))
        return {(True, True): 76_900, (False, True): mixed, (False, False): 66_000}[current]

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(context, "_capture_context_core", core)
    monkeypatch.setattr(context_fit, "_wire_measure", overestimate)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ref, "install_default_builtins", lambda _root: ((), ()))
    if busy:
        from ouroboros import local_request_pages

        monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", lambda *_a: None)
        # Fix the wire layout here: an independent pages-to-one-notice retry can count the same view twice.
        monkeypatch.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
    work = "Both index variations must keep this assignment whole."
    result = ref.capture_start(work, MODEL, count, {}, present=False, sizes=ref.mature_sizes(2), tokens=None)
    sent, round_ = result["prepared"][MODEL], result["round"]
    assert round_["plan_counts"] == (0 if busy else 2 if mixed <= 71_808 else 3)
    if busy:
        # Each new mandatory form gets a DESIGN offer. Here the price oracle deliberately gives
        # both chapter forms the same count, and without memory/work credits only the outline fits.
        views = [(True, True, True), (True, True, False), (False, True, True), (False, True, False)]
        counts = [76_900, 76_900, mixed, mixed]
        if mixed > 71_808:
            views.extend([(False, False, True), (False, False, False)])
            counts.extend([66_000, 66_000])
        assert round_["counts"] == counts and counted[:len(views)] == views, (round_, counted)
        assert not round_["passes"]  # each retry changes one index, not the whole memory
    else:
        assert [view[:2] for view in counted[:2]] == [(True, True), (False, True)], (round_, counted)
    assert round_["sent"] == 1 and sent["input_tokens"] == (mixed if mixed <= 71_808 else 66_000), (round_, counted)
    text = json.dumps(sent["messages"], ensure_ascii=False)
    assert work in text and project not in text and (summary in text) == (mixed <= 71_808)


@pytest.mark.parametrize("window,full_input,work_credit,whole", [
    (80_000, 36_000, None, True), (80_000, 40_000, None, False),
    (85_500, 40_000, None, True), (80_000, 40_000, 4_000, True),
])
def test_the_queued_count_decides_design_when_the_planning_slot_is_busy(
        tmp_path, monkeypatch, window, full_input, work_credit, whole):
    from dataclasses import replace

    from ouroboros import context, context_fit, model_concurrency
    from scripts import nano_reference_capacity as ref

    design, world = "Distinct full design instructions.", "Changed WORLD remains inline."
    capture = context._capture_context_core

    def core(*args, **kwargs):
        original = capture(*args, **kwargs)
        chapter = HostSection("design_bible", design * 200, "DESIGN navigation")
        world_section = HostSection("world", world)
        return replace(original, dynamic_head_sections=(*original.dynamic_head_sections, chapter, world_section))

    def count(rows, tools, *, arguments):
        text = "\n".join(row["content"] for row in rows)
        assert world in text
        return full_input if design in text else 32_000

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(context, "_capture_context_core", core)
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", lambda *_a: None)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ref, "WINDOW", window)
    monkeypatch.setattr(ref, "install_default_builtins", lambda _root: ((), ()))
    work = "Keep the request in its first message."
    tokens = lambda text: work_credit if work_credit is not None and work in text else vocabulary(text)
    result = ref.capture_start(work, MODEL, count, {}, present=False, sizes=None, tokens=tokens)
    sent, round_ = result["prepared"][MODEL], result["round"]
    assert round_["plan_counts"] == 0 and round_["sent"] == 1
    assert round_["counts"] == ([full_input] if whole else [full_input, 32_000])
    text = json.dumps(sent["messages"], ensure_ascii=False)
    assert (design in text) == whole and work in text
    if work_credit is not None:
        assert len(round_["text_counts"]) == 1 and work_credit in round_["text_counts"][0]
    assert "body_map" not in result["observed"]["addressed"]
    assert len(result["host_rows"]["round_facts"]) == 1
    if not whole:
        assert "DESIGN navigation" in text and "retained full text" in result["observed"]["addressed"]["design_bible"]
        facts = result["plan"].projection("nano").memory_facts
        assert any(row["section_id"] == "design_bible" and row.get("start_room") == "nano reserves"
                   for row in facts["host_sections_addressed"])


@pytest.mark.parametrize("mixed", [77_000, 77_309, None], ids=["fits", "outline-fits", "last-outline-overflows"])
def test_each_late_index_view_reconsiders_design(tmp_path, monkeypatch, mixed):
    from dataclasses import replace

    from ouroboros import context, context_input_selection, context_sections, local_request_pages, loop_model_call, model_concurrency
    from scripts import nano_reference_capacity as ref

    chapter, project = "Distinct full DESIGN text.", "Distinct project summaries."
    summary = ref.abracadabra("Nano summary 00", 2).replace("\n", " ")
    work = "Preserve this work and the whole Body Map."
    capture = context._capture_context_core

    def core(*args, **kwargs):
        original = capture(*args, **kwargs)
        return replace(original, dynamic_head_sections=(*original.dynamic_head_sections,
            HostSection("design_bible", chapter * 200, "DESIGN navigation"),
            HostSection("project_knowledge_index", project * 120, "Project outline")))

    seen, wires, prepared = [], [], []
    overflow = mixed is None

    def count(rows, tools, *, arguments):
        text = "\n".join(row["content"] for row in rows)
        indexes = (project in text, summary in text)
        seen.append((*indexes, chapter in text, work in text))
        wires.append(lif._sha(json.dumps([rows, tools, arguments], ensure_ascii=False, sort_keys=True)))
        assert work in text
        whole, outline = {(True, True): (83_000, 78_000), (False, True): (76_900, 73_000) if overflow else (mixed, 72_000),
                          (False, False): (75_000, 72_230)}[indexes]
        return whole if chapter in text else outline

    recover = loop_model_call._recover_context_overflow

    def recovery(*args, **kwargs):
        prepared.append(kwargs["prepared"])
        return recover(*args, **kwargs)

    def credits(text):
        return 20_000 if summary in text else 16_032 if work in text else 0

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(context, "_capture_context_core", core)
    monkeypatch.setattr(ref, "WINDOW", 80_000 if overflow else 85_500)
    monkeypatch.setattr(ref, "install_default_builtins", lambda _root: ((), ()))
    monkeypatch.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", lambda *_a: None)
    monkeypatch.setattr(loop_model_call, "_recover_context_overflow", recovery)
    if overflow:
        # None of the ordinary recovery passes can change this fixture. A phantom rebound would still
        # enter the real recovery loop as a prepared change and re-count the already refused last form.
        monkeypatch.setattr(context_sections, "refresh_runtime_for_overflow", lambda *_a, **_kw: False)
        monkeypatch.setattr(context_input_selection, "project_start_input", lambda *_a, **_kw: False)
        monkeypatch.setattr(loop_model_call, "_apply_refusal_pass", lambda *_a, **_kw: False)
    result = ref.capture_start(work, MODEL, count, {}, present=False, sizes=ref.mature_sizes(2), tokens=credits)
    round_, sent = result["round"], result["prepared"][MODEL]
    whole = mixed == 77_000
    assert round_["plan_counts"] == 0
    exact = wires[:len(round_["counts"])]
    if overflow:
        assert prepared == [""] and round_["sent"] == 0 and sent["refused"] == "context_overflow", (prepared, round_)
        assert round_["counts"] == [83_000, 78_000, 76_900, 73_000, 75_000, 72_230], (round_, seen)
        assert len(set(exact)) == len(exact)
        return
    assert round_["sent"] == 1 and len(set(exact)) == len(exact), (round_, list(zip(seen, wires)))
    assert round_["counts"] == [83_000, 78_000, mixed, *([] if whole else [72_000])], (round_, seen)
    assert seen[:len(round_["counts"])] == [(True, True, True, True), (True, True, False, True),
                                           (False, True, True, True), *([] if whole else [(False, True, False, True)])]
    assert (chapter in json.dumps(sent["messages"])) == whole
    assert set(result["observed"]["addressed"]) & {"body_map", "knowledge_index", "project_knowledge_index", "design_bible"} == (
        {"project_knowledge_index"} if whole else {"project_knowledge_index", "design_bible"})


@pytest.mark.parametrize("image_mode", ["off", "inline", "caption", "failed_caption", "different_work"])
def test_optional_design_prices_projected_images_beside_the_same_work(tmp_path, monkeypatch, image_mode):
    from dataclasses import replace

    from ouroboros import context, loop_llm_call, model_concurrency, vision_routing
    from scripts import nano_reference_capacity as ref

    chapter, work = "Distinct full DESIGN text.", "This original work is worth only 2000 tokens."
    capture, make_input = context._capture_context_core, context.build_user_content

    def core(*args, **kwargs):
        original = capture(*args, **kwargs)
        return replace(original, dynamic_head_sections=(*original.dynamic_head_sections,
            HostSection("design_bible", chapter * 200, "DESIGN navigation")))

    def attach(*args, **kwargs):
        content = make_input(*args, **kwargs)
        return [{"type": "text", "text": content}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]

    def count(rows, tools, *, arguments):
        text = "\n".join(row["content"] for row in rows)
        return 40_000 if chapter in text else 32_000

    checked, captions = [], []

    def tokenize(text):
        checked.append(text)
        return 2_000 if work in text else 0

    def caption(*args, **kwargs):
        captions.append(True)
        return ("", "Synthetic caption failed") if image_mode == "failed_caption" else ("Synthetic caption", "")

    if image_mode == "different_work":
        prepare = loop_llm_call._prepare_main_messages

        def different(*args, **kwargs):
            rows = prepare(*args, **kwargs)
            rows[1]["content"][0]["text"] = "Unrelated text replaced the work."
            return rows

        monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", different)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(context, "_capture_context_core", core)
    monkeypatch.setattr(context, "build_user_content", attach)
    monkeypatch.setattr(ref, "install_default_builtins", lambda _root: ((), ()))
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", lambda *_a: None)
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: image_mode if image_mode in ("off", "inline") else "caption")
    monkeypatch.setattr(vision_routing, "_caption_for_block", caption)
    result = ref.capture_start(work, MODEL, count, {}, present=False, sizes=None, tokens=tokenize)
    sent, round_ = result["prepared"][MODEL], result["round"]
    payload = json.dumps(sent["messages"], ensure_ascii=False)
    changed = image_mode == "different_work"
    assert round_["plan_counts"] == 0 and round_["sent"] == 1
    assert round_["counts"] == ([40_000] if changed else [40_000, 32_000]), round_
    assert (chapter in payload) == changed and (work in payload) != changed
    assert len(captions) == (image_mode not in ("off", "inline"))
    assert not any("Synthetic caption" in text or "image omitted" in text for text in checked)
    if not changed:
        assert any(work in text for text in checked)
    if image_mode in ("caption", "failed_caption"):
        assert "Synthetic caption" in payload


@pytest.mark.parametrize("case", ["pdf", "pdf-and-screenshot", "replaced-work"])
def test_optional_design_prices_projected_originals_beside_the_same_work(tmp_path, monkeypatch, case):
    from dataclasses import replace

    from ouroboros import context, loop_llm_call, model_concurrency, vision_routing
    from ouroboros.tools.vision_media import attachment_reference
    from scripts import nano_reference_capacity as ref

    chapter, work = "Distinct full DESIGN text.", "Keep these original instructions."
    capture, make_input = context._capture_context_core, context.build_user_content
    pdf = tmp_path / "attached.pdf"
    pdf.write_bytes(b"%PDF-1.7\n%%EOF\n")

    def core(*args, **kwargs):
        original = capture(*args, **kwargs)
        return replace(original, dynamic_head_sections=(*original.dynamic_head_sections,
            HostSection("design_bible", chapter * 200, "DESIGN navigation")))

    def attach(*args, **kwargs):
        content = [{"type": "text", "text": make_input(*args, **kwargs)}, attachment_reference(pdf, "attached.pdf")]
        if case != "pdf":
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}})
        return content

    def count(rows, tools, *, arguments):
        text = "\n".join(row["content"] for row in rows)
        assert "original omitted from this request" in text
        return 40_000 if chapter in text else 32_000

    checked = []

    def tokenize(text):
        checked.append(text)
        return 2_000 if work in text else 0

    if case == "replaced-work":
        prepare = loop_llm_call._prepare_main_messages

        def substitute(*args, **kwargs):
            rows = prepare(*args, **kwargs)
            rows[1]["content"][0] = {"type": "text", "text": "Unrelated text replaced the work."}
            return rows

        monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", substitute)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(context, "_capture_context_core", core)
    monkeypatch.setattr(context, "build_user_content", attach)
    monkeypatch.setattr(ref, "install_default_builtins", lambda _root: ((), ()))
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", lambda *_a: None)
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "off")
    result = ref.capture_start(work, MODEL, count, {}, present=False, sizes=None, tokens=tokenize)
    sent, round_ = result["prepared"][MODEL], result["round"]
    assert round_["plan_counts"] == 0 and round_["sent"] == 1
    replaced = case == "replaced-work"
    assert round_["counts"] == ([40_000] if replaced else [40_000, 32_000]), round_
    text = json.dumps(sent["messages"])
    assert "original omitted from this request" in text
    assert (work in text) == (not replaced) and (chapter in text) == replaced
    assert ("image-input mode is Off" in text) == (case != "pdf")
    assert any(work in text for text in checked) == (not replaced)
    assert not any("original omitted" in text or "image omitted" in text for text in checked)


@pytest.mark.parametrize("case", ["late-image", "all-opening-images-evicted", "already-evicted", "no-change", "replaced-work"])
def test_nano_start_reserves_work_after_image_floor(tmp_path, monkeypatch, case):
    from dataclasses import replace
    from queue import Queue

    from ouroboros import context, local_request_pages, loop, loop_messages, model_concurrency, vision_routing
    from scripts import nano_reference_capacity as ref

    chapter, work, followup = "Distinct full DESIGN text.", "Keep the original request.", "Here is another screenshot."
    capture, initialize = context._capture_context_core, loop_messages._initialize_owner_directives
    arrivals = {"late-image": 1, "all-opening-images-evicted": 2, "replaced-work": 1}.get(case, 0)
    evicted = {"already-evicted": 1, "late-image": 3, "all-opening-images-evicted": 4, "replaced-work": 3}.get(case, 0)
    full_input = 36_000 if case == "no-change" else 40_000

    def core(*args, **kwargs):
        original = capture(*args, **kwargs)
        return replace(original, dynamic_head_sections=(*original.dynamic_head_sections,
            HostSection("design_bible", chapter * 200, "DESIGN navigation")))

    def images(task, **kwargs):
        from ouroboros.context_images import image_placeholder

        count = arrivals if task["text"] == followup else 1 if case == "already-evicted" else 4
        blocks = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="},
                   "_source_path": f"synthetic-{i}.png"} for i in range(count)]
        return [image_placeholder(block) for block in blocks] if case == "already-evicted" else blocks

    def inject(ctx, messages):
        initialize(ctx, messages)
        if arrivals:
            incoming = Queue()
            incoming.put({"text": followup, "origin_suppressed": True})
            loop._drain_incoming_messages(messages, incoming, tmp_path, ctx.task_id, None, set(), owner_ctx=ctx)
            assert sum(block.get("_evicted_image") is True for block in messages[1]["content"]) == evicted
        if case == "replaced-work":
            messages[1]["content"][0] = {"type": "text", "text": "Unrelated replacement."}

    def count(rows, tools, *, arguments):
        text = "\n".join(row["content"] for row in rows)
        return full_input if chapter in text else 32_000

    priced = []

    def tokenize(text):
        priced.append(text)
        return 8_000 if "[image evicted" in text else 2_000 if work in text else 0

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(context, "_capture_context_core", core)
    monkeypatch.setattr(context, "_build_attachment_image_blocks", images)
    monkeypatch.setattr(loop_messages, "_initialize_owner_directives", inject)
    monkeypatch.setattr(ref, "install_default_builtins", lambda _root: ((), ()))
    monkeypatch.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", lambda *_a: None)
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "off")
    result = ref.capture_start(work, MODEL, count, {}, present=False, sizes=None, tokens=tokenize)
    sent, round_ = result["prepared"][MODEL], result["round"]
    text = "\n".join(row["content"] for row in sent["messages"])
    shortened = case not in ("no-change", "replaced-work")
    assert round_["plan_counts"] == 0 and round_["sent"] == 1
    assert round_["counts"] == ([full_input, 32_000] if shortened else [full_input]), round_
    assert (chapter not in text) == shortened and text.count("[image evicted") == evicted
    assert (work in text) == (case != "replaced-work")
    assert ("[Message from my human]: " + followup in text) == bool(arrivals)
    assert not any("[image evicted" in fragment or followup in fragment for fragment in priced)


def test_runtime_refresh_of_unopened_local_start_reuses_the_failed_caption(tmp_path, monkeypatch):
    from dataclasses import replace

    from ouroboros import context, context_sections, local_request_pages, model_concurrency, vision_routing
    from scripts import nano_reference_capacity as ref

    work, stale = "Keep this original work on retry.", "Stale runtime payload."
    capture, make_input = context._capture_context_core, context.build_user_content
    baked_live = {"works": [], "other_live_work": [], "incomplete": False, "synthetic": stale * 1000}

    def core(*args, **kwargs):
        original = capture(*args, **kwargs)
        runtime = context_sections.runtime_host_section({"live_works_present": baked_live})
        parts = tuple(part for part in original.dynamic_sections if part.section_id != "runtime")
        head = tuple(part for part in original.dynamic_head_sections if part.section_id != "design_bible")
        return replace(original, dynamic_sections=(*parts, runtime), dynamic_head_sections=head)

    def attach(*args, **kwargs):
        return [{"type": "text", "text": make_input(*args, **kwargs)},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]

    def count(rows, tools, *, arguments):
        text = "\n".join(row["content"] for row in rows)
        assert work in text
        return 73_000 if stale in text else 50_000

    captions = []

    def fail_caption(block, **kwargs):
        captions.append(block)
        return "", "Synthetic caption failed"

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(context, "_capture_context_core", core)
    monkeypatch.setattr(context, "build_user_content", attach)
    monkeypatch.setattr(ref, "install_default_builtins", lambda _root: ((), ()))
    monkeypatch.setattr(local_request_pages, "pages_allowed", lambda _strict: False)
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", lambda *_a: None)
    monkeypatch.setattr(context_sections, "_live_works_if_readable", lambda *_a, **_kw: {
        "works": [], "other_live_work": [], "incomplete": False})
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "caption")
    monkeypatch.setattr(vision_routing, "_caption_for_block", fail_caption)
    result = ref.capture_start(work, MODEL, count, {}, present=False, sizes=None)
    sent, round_ = result["prepared"][MODEL], result["round"]
    assert round_["sent"] == 1 and round_["counts"] == [73_000, 50_000], round_
    text = json.dumps(sent["messages"])
    assert work in text and "Synthetic caption failed" in text and stale not in text
    assert len(captions) == 1


def test_new_main_attempt_drops_the_unsent_caption_memo(monkeypatch, tmp_path):
    from ouroboros import loop_llm_call, vision_routing

    rows = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]
    outcomes = iter([("", "Synthetic failure"), ("Second attempt caption", "")])
    monkeypatch.setattr(vision_routing, "_caption_for_block", lambda *_a, **_kw: next(outcomes))
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "caption")

    def prepare(**kwargs):
        prepared = loop_llm_call._prepare_main_messages(rows, model=MODEL, llm=None, accumulated_usage={},
            drive_root=tmp_path, task_id="test", event_queue=None, use_local=True, **kwargs)
        return prepared[0]["content"][0]["text"]

    with vision_routing.retain_start_captions({}):
        assert prepare() == prepare() == "[image caption unavailable: Synthetic failure]"
        assert prepare(fresh_attempt=True) == "[image caption: Second attempt caption]"
