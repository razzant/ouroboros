"""Synthetic staged originals through Main projection, receipt settlement and Claudexor upload."""

import json

import pytest

from ouroboros.context_budget import OWNER_INPUT_STAMP_KEY
from ouroboros.tools import vision_media_recipient
from ouroboros.tools import vision_media as media
from tests._claudexor_input_fixtures import CLASSES, M, S, serve
from tests._native_model_testing import MODEL, setup as setup
from tests._openrouter_wire import isolated as isolated
from tests._usage_store_testing import ledger_rows
from tests._vision_media_fixtures import GEMINI, MP3, MP4, OGG, _ALL, _carried, _catalog, _wav, chat as chat
from tests.test_claudexor_tool_media import _read_in_tool_row


def _engine(setup, monkeypatch, *, limit=None):
    from ouroboros import llm_capability_policy

    root, gateway, client = setup
    serve(gateway)
    if limit is not None:
        gateway.sources = [{"id": "codex", "inputClasses": [dict(CLASSES[0], max_count=limit)]}]
    monkeypatch.setattr(llm_capability_policy, "read_owned_gateway", lambda **_kw: gateway)
    pin = {"model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role="main")}
    return root, gateway, client, pin


def _attach(tmp_path, pin, name, raw):
    path = tmp_path / name
    path.write_bytes(raw)
    return media.attachment_reference(path, name, admitted=pin)


def _parts(messages):
    return [part for row in messages if isinstance(row.get("content"), list) for part in row["content"]
            if part.get("type") in media.MEDIA_PART_TYPES]


@pytest.mark.parametrize("newer", ["unsupported_mime", "broken_bytes", "too_big_for_remaining_budget"])
def test_a_part_that_will_not_go_does_not_spend_room_or_a_class_slot(setup, tmp_path, monkeypatch, newer):
    _root, gateway, client, pin = _engine(setup, monkeypatch, limit=1)
    original = _wav()
    wav = _attach(tmp_path, pin, "voice.wav", original)
    raw = (MP3 if newer == "unsupported_mime" else original) + b"\x00" * len(original)
    other = _attach(tmp_path, pin, "other.mp3" if newer == "unsupported_mime" else "other.wav", raw)
    ceiling = len(raw) - int(newer == "too_big_for_remaining_budget")
    monkeypatch.setattr(media, "MEDIA_MAX_BYTES", ceiling)
    if newer == "broken_bytes":
        (tmp_path / "other.wav").write_bytes(b"different bytes")
    rows = [{"role": "user", "content": [wav]}, {"role": "user", "content": [other]}]

    usage = {}
    sent = media.project_media_originals(rows, MODEL, usage=usage)
    client.chat(messages=sent, model=MODEL, max_tokens=16, model_role="main")

    [wire] = gateway.uploaded_bytes
    assert [_carried(part) for part in _parts(json.loads(wire)["messages"])] == [original]
    assert gateway.queries == [S, M, S, M]  # one selection observation, one upload re-proof
    proof = usage["_media_projection"]["parts"][media._occurrence(other[media.MEDIA_REF_KEY])]
    assert proof["reason_code"] == {"unsupported_mime": "no_media_form", "broken_bytes": "unreadable",
                                     "too_big_for_remaining_budget": "over_request_limit"}[newer]


def _asleep(monkeypatch, gateway, turns, code="daemon_unreachable"):
    """This computer's engine, not ready: it answers the start asked of it after ``turns`` turns (None: never)."""
    from ouroboros import llm_claudexor as transport
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    starts, told = [], []

    def ensure(**_bounds):
        starts.append(1)
        if turns is None or len(starts) <= turns:
            raise ClaudexorUnavailable(code, "no engine yet")
        return gateway

    monkeypatch.setattr(transport, "ensure_owned_gateway", ensure)
    monkeypatch.setattr(transport, "engine_wait", lambda waited, **_kw: told.append(waited is not None))
    return starts, told


def test_the_first_question_after_a_start_waits_for_the_sleeping_engine_with_its_file(setup, tmp_path, monkeypatch):
    _root, gateway, client, pin = _engine(setup, monkeypatch)
    starts, told = _asleep(monkeypatch, gateway, 2)
    raw = _wav()
    rows = [{"role": "user", "content": [_attach(tmp_path, pin, "voice.wav", raw)]}]

    sent = media.project_media_originals(rows, MODEL, usage={})
    assert len(starts) == 3 and told == [True, True, False]  # started, its silence told, then its answer
    client.chat(messages=sent, model=MODEL, max_tokens=16, model_role="main")
    [wire] = gateway.uploaded_bytes
    assert [_carried(part) for part in _parts(json.loads(wire)["messages"])] == [raw]


@pytest.mark.parametrize("ends", ["Stop", "the call's time", "the call's time, while it recovers"])
def test_a_file_s_engine_that_stays_silent_ends_the_send_and_never_the_file(setup, tmp_path, monkeypatch, ends):
    """No note takes the file's place: Stop interrupts the send, and an engine silent for the whole call is the outage the
    work waits out on its own model, its other routes closed. The next send carries the file."""
    from ouroboros import llm_claudexor as transport, loop_llm_call
    from ouroboros.loop_transport import engine_unanswered

    root, gateway, client, pin = _engine(setup, monkeypatch)
    starts, _told = _asleep(monkeypatch, gateway, None,
                            "daemon_recovery_only" if "recovers" in ends else "daemon_unreachable")
    raw, usage = _wav(), {}
    rows = [{"role": "user", "content": [_attach(tmp_path, pin, "voice.wav", raw)]}]

    def ask():
        return loop_llm_call.call_llm_with_retry(client, rows, MODEL, None, "high", 3, root / "logs", "task-one", 1, None, usage)

    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_args, **_kw: True)
    if ends == "Stop":
        control = transport._ModelInvocation.check_control
        monkeypatch.setattr(transport._ModelInvocation, "check_control", lambda self, **kw: (
            setattr(self, "poll_control", lambda: "cancelled" if starts else ""), control(self, **kw))[1])
        with pytest.raises(transport.ClaudexorModelNotDispatched) as stopped:
            media.project_media_originals(rows, MODEL, usage=usage)
        assert stopped.value.code == "model_operation_interrupted" and len(starts) == 1
        return
    monkeypatch.setattr(transport, "llm_transport_timeout_sec", lambda _timeout: 0.05)
    assert ask()[0] is None and engine_unanswered(usage) and not gateway.uploaded_bytes, usage
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **_kw: gateway)
    monkeypatch.setattr(transport, "llm_transport_timeout_sec", lambda _timeout: 60.0)
    assert ask()[0]
    [wire] = gateway.uploaded_bytes
    assert [_carried(part) for part in _parts(json.loads(wire)["messages"])] == [raw]


def test_a_pause_already_in_force_prevents_even_the_first_engine_start(setup, tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.transport_custody import ProviderNotDispatched

    root, gateway, _client, pin = _engine(setup, monkeypatch)
    starts, told = _asleep(monkeypatch, gateway, 1)
    rows = [{"role": "user", "content": [_attach(tmp_path, pin, "voice.wav", _wav())]}]
    monkeypatch.setattr(owner_pause, "scope_fence", lambda: {"state": owner_pause.FENCE_REQUESTED})
    with pytest.raises(ProviderNotDispatched) as ended:
        media.project_media_originals(rows, MODEL, usage={})
    assert ended.value.control_reason == "owner_pause" and not starts and not told
    assert not gateway.uploaded_bytes and not gateway.creates and ledger_rows(root) == []


@pytest.mark.parametrize("preparing", ["the round", "the last answer on a spent budget"])
def test_a_pause_while_a_file_s_engine_sleeps_parks_the_work_and_keeps_its_file_and_picture(
        setup, tmp_path, monkeypatch, preparing):
    """The interrupted copy is never recorded, priced or sent with notes in place of the file and the picture beside
    it: the preparation ends as the typed Pause, the round's own exit parks the work, the round after Resume has both."""
    from types import SimpleNamespace

    from ouroboros import budget_pause, loop_llm_call, loop_round_limits, owner_pause, task_pacing
    from ouroboros.model_wait import ModelWaitInterrupted
    from tests.test_vision_child_deadline import PNG

    root, gateway, client, pin = _engine(setup, monkeypatch)
    starts, told = _asleep(monkeypatch, gateway, 1)
    raw, usage = _wav(), {}
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}}
    rows = [{"role": "user", "content": [_attach(tmp_path, pin, "voice.wav", raw), picture]}]
    # Pause only once the first unanswered start has put the send into its engine wait.
    fence = {"state": owner_pause.FENCE_REQUESTED}
    monkeypatch.setattr(owner_pause, "scope_fence", lambda: dict(fence) if any(told) else {})
    monkeypatch.setattr(task_pacing, "prospective_wrapup_attempt_request", lambda **_kw: pytest.fail("priced during Pause"))
    withheld = []
    monkeypatch.setattr("ouroboros.vision_routing.withhold_images", lambda *a, **_kw: withheld.append(a) or a[0])
    recorded, record = [], loop_llm_call.record_main_request
    monkeypatch.setattr(loop_llm_call, "record_main_request", lambda *a, **kw: recorded.append(1) or record(*a, **kw))

    def ask():
        return loop_llm_call.call_llm_with_retry(client, rows, MODEL, None, "high", 3, root / "logs", "task-one", 1, None, usage)

    ctx = SimpleNamespace(
        active_model=MODEL, active_use_local=False, active_effort="high", tool_schemas=None, tools=None, llm=client,
        accumulated_usage=usage, drive_root=root, drive_logs=root / "logs", task_id="task-one", event_queue=None,
        deadline_ts=None, round_idx=1, messages=rows)
    with pytest.raises(ModelWaitInterrupted) as ended:
        if preparing == "the round":
            ask()
        else:
            task_pacing.prepared_wrapup_candidate(ctx, rows, allow_server_web_search=False)
    parked, evidence = [], []
    monkeypatch.setattr(budget_pause, "enter_owner_pause", parked.append)  # a saved cold park never returns from here
    with pytest.raises(ModelWaitInterrupted) as left:
        loop_round_limits._loop_exit_after_exception(
            ended.value, ctx, SimpleNamespace(attach_exception_evidence=evidence.append), {}, None)
    assert told == [True] and ended.value.control_reason == "owner_pause"
    assert left.value is ended.value and parked == [ctx] and len(starts) == 1
    assert (withheld, recorded, gateway.uploaded_bytes) == ([], [], [])
    assert not gateway.creates and ledger_rows(root) == []

    fence.clear()
    assert ask()[0]
    [wire] = gateway.uploaded_bytes
    content = json.loads(wire)["messages"][0]["content"]
    assert [_carried(part) for part in _parts(json.loads(wire)["messages"]) if part["type"] != "image_url"] == [raw]
    assert any(part["type"] == "image_url" for part in content)


@pytest.mark.parametrize("producer,winner", [("owner", 1), ("view_media", 0)])
def test_one_class_slot_prefers_the_newest_attachment_or_first_tool_path(
        setup, tmp_path, monkeypatch, producer, winner):
    root, gateway, client, pin = _engine(setup, monkeypatch, limit=1)
    wav = _wav()
    files = [("first.wav", wav), ("second.wav", wav[:-2] + b"\x01\x00")]
    if producer == "view_media":
        rows = _read_in_tool_row(root, tmp_path, files, pin)
    else:
        rows = [{"role": "user", "content": [_attach(tmp_path, pin, name, raw) for name, raw in files]}]

    client.chat(messages=media.project_media_originals(rows, MODEL, usage={}), model=MODEL, max_tokens=16,
                model_role="main")
    [wire] = gateway.uploaded_bytes
    assert [_carried(part) for part in _parts(json.loads(wire)["messages"])] == [files[winner][1]]


def test_view_media_repeated_path_has_one_physical_part_without_losing_delivery_or_quarantine(setup, tmp_path, monkeypatch):
    root, gateway, client, pin = _engine(setup, monkeypatch, limit=1)
    wav = _wav()
    rows = _read_in_tool_row(root, tmp_path, [("voice.wav", wav), ("voice.wav", wav)], pin)
    usage = {}
    send = media.project_media_originals(rows, MODEL, usage=usage)
    client.chat(messages=send, model=MODEL, max_tokens=16, model_role="main")
    assert [_carried(part) for part in _parts(json.loads(gateway.uploaded_bytes[0])["messages"])] == [wav]
    [key] = usage["_media_projection"]["parts"]
    assert usage["_media_projection"]["parts"][key]["bytes"] == pin["key"]
    media.settle_media_seen(usage, None, rows)
    assert len(_parts(media.project_media_originals(rows, MODEL, usage=usage))) == 1

    media.quarantine_unknown_tool_media(usage)
    withheld = media.project_media_originals(rows, MODEL, usage=usage)
    [rep] = usage["_media_projection"]["parts"].values()
    assert not _parts(withheld) and "delivery is unknown" in rep["note"]
    assert rep["carried"] is True and "bytes" not in rep
    assert media.changed_media_rows(usage) == [len(rows) - 1]


def test_equal_bytes_from_distinct_paths_earn_distinct_source_records(setup, tmp_path, monkeypatch):
    root, gateway, client, pin = _engine(setup, monkeypatch)
    wav = _wav()
    rows = _read_in_tool_row(root, tmp_path, [("a.wav", wav), ("b.wav", wav)], pin)
    usage = {}
    client.chat(messages=media.project_media_originals(rows, MODEL, usage=usage), model=MODEL,
                max_tokens=16, model_role="main")
    assert [_carried(part) for part in _parts(json.loads(gateway.uploaded_bytes[0])["messages"])] == [wav, wav]
    recorded = usage["_media_projection"]["parts"]
    assert {item["tool_source"]["source_path"] for item in recorded.values() if "bytes" in item} == {
        str(tmp_path / "a.wav"), str(tmp_path / "b.wav")}


def test_quarantine_without_a_prior_answer_keeps_delivery_unknown(setup, tmp_path, monkeypatch):
    root, gateway, _client, pin = _engine(setup, monkeypatch, limit=1)
    wav = _wav()
    rows = _read_in_tool_row(root, tmp_path, [("voice.wav", wav), ("voice.wav", wav)], pin)
    usage = {}
    assert [_carried(part) for part in _parts(media.project_media_originals(rows, MODEL, usage=usage))] == [wav]
    media.quarantine_unknown_tool_media(usage)
    assert not _parts(media.project_media_originals(rows, MODEL, usage=usage))
    [rep] = usage["_media_projection"]["parts"].values()
    assert "delivery is unknown" in rep["note"] and not rep["carried"] and not gateway.uploads


def _owner(digest, content):
    return {"role": "user", "content": content, OWNER_INPUT_STAMP_KEY: [digest, True]}


def test_tool_round_and_unanswered_owner_correction_keep_the_prefix_but_the_next_answered_turn_gets_its_file(chat, monkeypatch):
    _catalog(_ALL)
    usage = {}
    rows = [_owner("opening", chat.message(("clip.mp4", MP4), words="What is this?"))]
    monkeypatch.setattr(media, "MEDIA_MAX_BYTES", len(MP4) + len(OGG) - 1)
    assert [_carried(part) for part in _parts(media.project_media_originals(rows, GEMINI, usage=usage))] == [MP4]
    media.settle_media_seen(usage, None, rows)

    rows += [{"role": "assistant", "content": "I will check", "tool_calls": [dict(id="call")]},
             {"role": "tool", "tool_call_id": "call", "content": "checked"},
             _owner("correction", "I mean the second scene.")]
    assert [_carried(part) for part in _parts(media.project_media_originals(rows, GEMINI, usage=usage))] == [MP4]
    assert media.changed_media_rows(usage) == []  # the correction arrived before an answer to the opening
    media.settle_media_seen(usage, None, rows)
    getattr(media, "mark_media_answered", lambda _usage: None)(usage)  # the baseline has no outward-answer stamp
    assert [_carried(part) for part in _parts(media.project_media_originals(rows, GEMINI, usage=usage))] == [MP4]

    rows += [_owner("fresh", chat.message(("voice.ogg", OGG), words="And this one?"))]
    send = media.project_media_originals(rows, GEMINI, usage=usage)
    assert [_carried(part) for part in _parts(send)] == [OGG]
    assert media.changed_media_rows(usage) == [0]
    assert "And this one?" in json.dumps(send)
    assert any(rep.get("reason_code") == "earlier_delivery" and rep.get("carried")
               for rep in usage["_media_projection"]["parts"].values())


@pytest.mark.parametrize("name,raw,maximum,expected", [
    ("large.mp4", MP4, len(MP4) - 1, "over_request_limit"),
    ("unsupported.avi", b"RIFF\x24\x00\x00\x00AVI LIST" + bytes(range(64)), len(MP4), "no_media_form"),
])
def test_real_staged_unsent_ref_keeps_typed_reason_and_question(chat, monkeypatch, name, raw, maximum, expected):
    monkeypatch.setattr(media, "MEDIA_MAX_BYTES", maximum)
    rows = [_owner("opening", chat.message((name, raw), words="Which sound is this?"))]
    usage = {}
    outbound = media.project_media_originals(rows, GEMINI, usage=usage)
    [rep] = usage["_media_projection"]["parts"].values()
    assert not _parts(outbound) and "Which sound is this?" in json.dumps(outbound)
    assert rep["reason_code"] == expected and media.MEDIA_REF_KEY not in json.dumps(outbound)


@pytest.mark.parametrize("reason", ["remote_media_unconfirmed", "request_too_large", "recipient_changed"])
def test_typed_refusals_are_preserved_across_physical_reprojection(chat, reason):
    _catalog(_ALL)
    rows = [_owner("opening", chat.message(("clip.mp4", MP4), words="Which sound is this?"))]
    usage = {}
    ready = media.project_media_originals(rows, GEMINI, usage=usage)
    if reason == "remote_media_unconfirmed":
        assert media.withhold_refused(usage, "sharing is not confirmed", reason_code=reason)
    elif reason == "request_too_large":
        assert media.withhold_for_fit(usage, None)
    outbound = (media.bind_projected_originals(ready, GEMINI, {}) if reason == "recipient_changed"
                else media.project_media_originals(rows, GEMINI, usage=usage))
    [rep] = usage["_media_projection"]["parts"].values()
    assert rep["reason_code"] == reason and "bytes" not in rep
    assert not _parts(outbound) and "Which sound is this?" in json.dumps(outbound)


@pytest.mark.parametrize("pin, remote, on_gigachat", [
    (None, "recipient_missing", "no_media_form"),
    ({"none": "the window showed another model"}, "recipient_missing", "no_media_form"),
    ({"model": GEMINI, "key": "another connection"}, "recipient_changed", "recipient_changed"),
], ids=["no record", "refused", "another connection"])
def test_nobody_confirmed_is_told_apart_from_another_recipient(chat, pin, remote, on_gigachat):
    _catalog(_ALL)
    rows = [_owner("opening", chat.message(("clip.mp4", MP4)))]
    [ref] = [block[media.MEDIA_REF_KEY] for block in rows[0]["content"] if media.MEDIA_REF_KEY in block]
    ref["route"] = pin
    for model, reason in ((GEMINI, remote), ("gigachat::GigaChat-2-Max", on_gigachat)):
        usage = {}
        assert not _parts(media.project_media_originals(rows, model, usage=usage))
        [rep] = usage["_media_projection"]["parts"].values()
        assert rep["reason_code"] == reason and "bytes" not in rep, model


@pytest.mark.parametrize("reason", ["no_media_form", "recipient_changed", "recipient_missing", "remote_media_unconfirmed"])
def test_typed_projection_reason_reaches_the_owner_receipt(isolated, tmp_path, monkeypatch, reason):
    from ouroboros import attachment_access, remote_recipients
    from tests._vision_media_fixtures import official
    from tests.test_attachment_access import _entry, _register, _rows, _slot

    role = "main"
    if reason == "no_media_form":
        model, _url, _sends = official(monkeypatch, "Anthropic Messages")
    elif reason == "remote_media_unconfirmed":
        model = MODEL
        monkeypatch.setattr(remote_recipients, "media_refusal", lambda *_a, **_kw: "sharing not confirmed")
    else:
        model = GEMINI
    admitted = None if reason == "recipient_missing" else {
        "model": model, "key": "another connection" if reason == "recipient_changed" else
        vision_media_recipient.media_route_key(model, role=role)}
    store = tmp_path / "attachments"
    store.mkdir()
    block = _attach(store, admitted, "voice.wav", _wav())
    ref = block[media.MEDIA_REF_KEY]
    slot, usage = _slot(), {}
    slot._usable_main_capture.attempt_id = "answered-1"
    _register(slot, tmp_path, [_entry(1, "voice.wav", "voice.wav", mime=ref["mime"], image=False,
                                     sha=ref["sha256"], size=ref["size"])], [block], [(1, "media_original")])
    rows = [_owner("opening", [{"type": "text", "text": "What is audible?"}, block])]
    assert not _parts(media.project_media_originals(rows, model, usage=usage, role=role))
    attachment_access.note_answered_request(slot, rows, usage)
    [receipt] = _rows(slot, usage)
    assert receipt["why"] == reason and receipt["access"] == "omitted"
