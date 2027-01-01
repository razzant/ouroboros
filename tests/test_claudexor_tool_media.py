"""A Claudexor route's own reads and recipients (review of 2026-12-21): what ``view_media`` read reaches the engine's
upload in the tool row as read, also when a round is sent once more, and an attached original is keyed to the role the
receiving work actually sends as.

Every send goes through the real projection, binding, proof and ``_request`` to the in-memory engine of
``tests._native_model_testing``; nothing is started and no provider is asked."""
import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import llm_capability_policy as metadata
from ouroboros import llm_claudexor as transport
from ouroboros import loop
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.tools import vision_media_recipient
from ouroboros.context_budget import TOOL_MEDIA_REFS_KEY
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.tools import view_media, vision_media
from tests._native_model_testing import MODEL, SOURCES, _answered, receipt, refusal, result
from tests._native_model_testing import live_wait as live_wait
from tests._native_model_testing import main_call as main_call
from tests._native_model_testing import setup as setup
from tests._usage_store_testing import ledger_rows
from tests._vision_media_fixtures import MP3, MP4, PNG, _carried, _wav, viewed
from tests._claudexor_input_fixtures import CLASSES, WIDE, serve

DECLARED = {"id": "exact-model", "inputModalities": ["text", "image", "audio", "file"]}
OWN = {"kind": "model", "model": MODEL, "use_local": False}
HOST_ONLY = (vision_media.TOOL_WIRE_PART_KEY, vision_media.MEDIA_REF_KEY, "_media_send_recipient", "_media_rep",
             "tool_source", "_tool_image", TOOL_MEDIA_REFS_KEY)  # what no engine's upload may hold


def _read_in_tool_row(root, tmp_path, files, pin):
    """``view_media`` of ``files`` by a Main whose last reply named ``pin``; its tool row as history holds it."""
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=root)
    ctx = registry._ctx
    ctx.active_model, ctx.task_id = MODEL, "task-one"
    ctx._current_llm_call_meta = {"model": MODEL, "media_recipient": pin}  # ``llm_observability``'s receipt
    ctx.messages = [{"role": "user", "content": "Compare what you see and hear."},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "call_local", "type": "function", "function": {"name": "view_media", "arguments": "{}"}}]}]
    for name, raw in files:
        (tmp_path / name).write_bytes(raw)
    args = {"paths": [str(tmp_path / name) for name, _raw in files]}
    result = registry.execute_result("view_media", args)
    assert result.status == "ok", result.text
    process_tool_results([{"fn_name": "view_media", "tool_call_id": "call_local", "result": result.text,
                          "is_error": False, "tool_result": result, "args_for_log": args, "tool_args": args,
                          "round_id": "read-round"}], ctx.messages, {"tool_calls": []}, lambda _line: None,
                         tools=registry)
    return ctx.messages


def test_a_picture_and_two_equal_wavs_read_by_view_media_reach_the_upload_in_its_tool_row_in_order(
        setup, tmp_path, monkeypatch):
    root, gateway, client = setup
    serve(gateway, models=[DECLARED]).sources = [{"id": "codex", "inputClasses": WIDE}]
    monkeypatch.setattr(metadata, "read_owned_gateway", lambda **_kw: gateway)  # metadata only: nothing is started
    pin = {"model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role="main")}
    wav = _wav()
    messages = _read_in_tool_row(root, tmp_path, [("frame.png", PNG), ("first.wav", wav), ("second.wav", wav)], pin)
    before = json.dumps(messages)
    prepared = vision_media.project_media_originals(messages, MODEL, role="main")
    assert json.dumps(messages) == before and base64.b64encode(wav).decode() not in before  # references only
    client.chat(messages=prepared, model=MODEL, max_tokens=16, model_role="main")
    [payload] = gateway.uploaded_bytes
    request = json.loads(payload)
    [tool] = [row for row in request["messages"] if row["role"] == "tool"]
    media = [part for part in tool["content"] if part["type"] != "text"]
    labels = [part["text"] for part in tool["content"] if part["type"] == "text"][1:]  # after the tool's own words
    # The picture is no inline original of the engine's proof: it goes as the send's images do, not as a note.
    assert [part["type"] for part in media] == ["image_url", "input_audio", "input_audio"], tool["content"]
    assert [name in label for name, label in zip(("frame.png", "first.wav", "second.wav"), labels)] == [True] * 3
    assert media[0]["image_url"]["url"].startswith("data:image/")
    assert [_carried(part) for part in media[1:]] == [wav, wav]  # same bytes, two reads, in their order
    assert all(set(part) == {"type", part["type"]} for part in media)  # a strict adapter's shape
    assert request["inputRequirements"] == {"modalities": ["audio"]}
    assert [key for key in HOST_ONLY if key.encode() in payload] == []


# --- A Main round sent once more on the same route: what leaves it, and what is bound anew ------------------------

def test_consent_withdrawn_before_the_upload_leaves_out_only_the_picture_cut_from_the_owner_s_file(
        main_call, tmp_path, monkeypatch):
    ctx, gateway, _controller, _events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    (plain, cut), rows = viewed(tmp_path, MODEL, {}, {"owner": True})
    ctx.messages.extend(rows)

    withdrawn = []

    def upload_begins(_invocation):  # the consent ends between the first send's preparation and its upload
        if not withdrawn:
            withdrawn.append("the server engine's media consent was withdrawn")
            raise ClaudexorUnavailable("remote_media_unconfirmed", withdrawn[0])

    for module in ("view_media", "vision_media_recipient"):
        monkeypatch.setattr(f"ouroboros.tools.{module}.media_consent_refusal", lambda *_a: "".join(withdrawn))
    monkeypatch.setattr(transport, "admit_inline_originals", upload_begins)
    message, _cost, _mode = loop._call_round_model(ctx)
    assert message is not None
    [(request, key)] = gateway.uploads  # nothing of the released request
    assert gateway.creates == [key]
    [tool] = [row for row in request["messages"] if row.get("tool_call_id") == "view"]
    assert [_carried(part) for part in tool["content"] if part["type"] != "text"] == [plain]
    assert "media consent was withdrawn" in json.dumps(tool["content"])
    assert base64.b64encode(cut) not in gateway.uploaded_bytes[0]
    assert [row["state"] for row in ledger_rows(ctx.drive_root)] == ["released", "settled"]


def _refused_economy(ctx, gateway, tmp_path, monkeypatch, policy, moves):
    """This Main on Economy, on the account ``policy`` of Settings names, with a picture and a sound it read itself. Its
    engine refuses that tier before generation, then answers Standard; ``moves()`` runs once the first send was created.
    Returns the recipient those reads were granted to and the sound."""
    for key, value in {"OUROBOROS_IMAGE_INPUT_MODE": "inline", "OUROBOROS_PROCESSING_PREFERENCE": "economy",
                       MODEL_ACCOUNTS_KEY: json.dumps(policy)}.items():
        monkeypatch.setenv(key, value)
    serve(gateway, models=[DECLARED]).sources = [{"id": "codex", "inputClasses": WIDE}]
    monkeypatch.setattr(metadata, "read_owned_gateway", lambda **_kw: gateway)  # metadata only: nothing is started
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: {
        "sources": [{"id": "codex", "processingPreferences": ["standard", "economy"]}]})
    gateway.results = [refusal("economy"), {**result(), "processing": receipt()}]
    gateway.dispatch = ["response_received"] * 2
    create = gateway.create_model_operation

    def created(*args, **kwargs):
        detail = create(*args, **kwargs)
        if len(gateway.creates) == 1:
            moves()
        return detail

    monkeypatch.setattr(gateway, "create_model_operation", created)
    pin = {"model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role="main")}
    wav = _wav()
    read = _read_in_tool_row(ctx.drive_root, tmp_path, [("frame.png", PNG), ("sound.wav", wav)], pin)
    ctx.messages.extend(read[1:])  # the call and its result, after this Main's own history
    return pin, wav


def _main_round(ctx):
    """The answer and the recipient reported by Main's actual round."""
    answer, _cost, _mode = loop._call_round_model(ctx)
    return answer, (ctx.accumulated_usage.get("_last_llm_call_meta") or {}).get("media_recipient")


def _tool_row(request, call):
    """``(media parts, all its words)`` of the tool row answering ``call``; a row of words alone goes as one string."""
    [content] = [row["content"] for row in request["messages"] if row.get("tool_call_id") == call]
    if isinstance(content, str):
        return [], content
    return [part for part in content if part["type"] != "text"], " ".join(
        part["text"] for part in content if part["type"] == "text")


@pytest.mark.parametrize("declared", [True, False], ids=["declared", "no_longer_declared"])
def test_a_standard_repair_binds_main_s_rebuilt_media_anew_on_the_same_account(
        main_call, tmp_path, monkeypatch, declared):
    """The tier repair rebuilds Main's messages through its real callback: the original goes again, proven anew, to the
    account it was attached for; one the engine no longer declares becomes a note."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call

    def moves():  # what the engine declares may change once the first send was created
        if not declared:
            gateway.operation_catalog = []

    _pin, wav = _refused_economy(ctx, gateway, tmp_path, monkeypatch, {"main": "account-a"}, moves)
    assert _main_round(ctx)[0]
    first, second = [request for request, _key in gateway.uploads]
    assert [request["options"]["processingPreference"] for request in (first, second)] == ["economy", "standard"]
    assert first["account"] == second["account"] == {"mode": "pin", "profileId": "account-a"}
    asked = {"modalities": ["audio"], "accountFingerprint": "fingerprint-a"}
    assert first["inputRequirements"] == asked and second.get("inputRequirements") == (asked if declared else None)
    before, after = [next(row["content"] for row in request["messages"] if row.get("tool_call_id") == "call_local")
                     for request in (first, second)]
    picture, sound = [part for part in before if part["type"] != "text"]
    assert (picture["type"], sound["type"], _carried(sound)) == ("image_url", "input_audio", wav)
    if declared:
        assert after == before
    else:
        assert [part for part in after if part["type"] != "text"] == [picture]
        assert "does not declare inline model inputs" in json.dumps(after)
    assert [key for raw in gateway.uploaded_bytes for key in HOST_ONLY if key.encode() in raw] == []
    assert [row["state"] for row in ledger_rows(ctx.drive_root)] == ["settled", "settled"]


@pytest.mark.parametrize("policy", [{"main": "account-a"}, {}], ids=["pin", "auto"])
def test_a_standard_repair_keeps_the_admitted_account_when_the_sound_drops_and_settings_move(
        main_call, tmp_path, monkeypatch, policy):
    """After the first send Settings name another account, and the engine stops declaring inline inputs: the rebuilt
    request can only carry the sound as a note. It still goes to the pin, or to explicit Auto, that admitted the
    sound, what stays keeps its recipient, and the reply names that one."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call

    def moves():
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        gateway.operation_catalog = []

    pin, wav = _refused_economy(ctx, gateway, tmp_path, monkeypatch, policy, moves)
    answer, named = _main_round(ctx)
    assert answer
    first, second = [request for request, _key in gateway.uploads]
    assert [request["options"]["processingPreference"] for request in (first, second)] == ["economy", "standard"]
    if policy:
        assert first["account"] == second["account"] == {"mode": "pin", "profileId": "account-a"}
    else:
        assert [request["account"]["mode"] for request in (first, second)] == ["auto", "auto"]
    before, after = [next(row["content"] for row in request["messages"] if row.get("tool_call_id") == "call_local")
                     for request in (first, second)]
    picture, sound = [part for part in before if part["type"] != "text"]
    assert _carried(sound) == wav
    assert [part for part in after if part["type"] != "text"] == [picture]  # its recipient did not move
    assert "does not declare inline model inputs" in json.dumps(after)
    assert "inputRequirements" not in second
    assert named == {"model": MODEL, "key": pin["key"]}


def test_a_standard_repair_aborts_on_destination_move_late_exclusion_or_helper_exclusion(
        main_call, tmp_path, monkeypatch):
    """Standard tier repair keeps admitted inline-input account on same-destination account edits, but preserves
    Settings provenance so model/engine moves, late post-build exclusions, and helper-role exclusions abort."""
    from ouroboros import compatible_profiles, llm_claudexor_inputs as inputs, model_wait, route_choice

    ctx, gateway, controller, _events, _decide, _observations = main_call
    other_model = "claudexor::codex=other-model"
    # 1. End-to-end Main destination move during economy -> standard repair must abort before upload.
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    ctx.tools._ctx.route_choice = route_choice.following("main")

    def move_main_model():
        monkeypatch.setenv("OUROBOROS_MODEL", other_model)

    _refused_economy(ctx, gateway, tmp_path, monkeypatch, {"main": "account-a"}, move_main_model)
    with pytest.raises(model_wait.ModelWaitInterrupted) as moved:
        _main_round(ctx)
    assert moved.value.control_reason == route_choice.ROUTE_MOVED_WAKE
    assert len(gateway.uploads) == 1

    # 2. Direct seam: repair_admitted_account + request_account keep _SettingsBindingPin(admitted_repair=True);
    # same-destination account edit stays allowed, while late exclusion or destination move before upload aborts.
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    binding = inputs.ModelInputBinding(
        route=inputs.InputRoute(connection="", source="codex", model="exact-model", account="account-a"),
        modalities=("audio",), engine=("", "store-a"), classes=(), profile="account-a",
        fingerprint="fingerprint-a", observed_at="2026-12-29T00:00:00Z",
    )
    target = {
        "usage_model": MODEL, "source": "codex", "resolved_model": "exact-model",
        inputs.INPUT_BINDING_KEY: binding,
    }
    orig_main = compatible_profiles.settings_pin(
        "account-a", (MODEL, False, "account-a"), restore_none=True, follow_settings=True, acting_pin=True)
    with model_wait.operation_wait_scope(controller):
        repaired_params = inputs.repair_admitted_account(
            target, {"model_role": "main", "model_account_override": orig_main, "_processing_submission": "standard"})
        repaired_pin = repaired_params["model_account_override"]
        assert isinstance(repaired_pin, compatible_profiles._SettingsBindingPin)
        assert repaired_pin.admitted_repair is True and str(repaired_pin) == "account-a"
        acct = inputs.request_account(target, [], repaired_params)
        assert acct == {"mode": "pin", "profileId": "account-a"}
        assert isinstance(repaired_params["model_account_override"], compatible_profiles._SettingsBindingPin)
        assert repaired_params["model_account_override"].admitted_repair is True
        payload = {"account": acct}
        # Positive direction: same-destination account edit passes pre-upload revalidation.
        inputs.revalidate_input_account(target, payload, "main", repaired_params["model_account_override"])
        # Negative direction A: late destination move before upload aborts.
        monkeypatch.setenv("OUROBOROS_MODEL", other_model)
        with pytest.raises(model_wait.ModelWaitInterrupted) as late_move:
            inputs.revalidate_input_account(target, payload, "main", repaired_params["model_account_override"])
        assert late_move.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        # Negative direction B: late post-build exclusion before upload aborts.
        ex_pin = compatible_profiles.settings_pin(
            "account-b", (MODEL, False, "account-b"), ignored_slot=(("main", MODEL, False, "account-a"),), acting_pin=True)
        compatible_profiles.carry_excluded_pin(ctx.tools._ctx, "main", (MODEL, False), ex_pin, acting=True)
        with pytest.raises(model_wait.ModelWaitInterrupted) as late_excl:
            inputs.revalidate_input_account(target, payload, "main", repaired_params["model_account_override"])
        assert late_excl.value.control_reason == route_choice.ROUTE_MOVED_WAKE

    # 3. Helper role (vision, acting=False): same-destination account edit stays allowed, while helper
    # destination move (with helper_rebind) or helper-scoped exclusion aborts.
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"vision": "account-b"}))
    orig_vision = compatible_profiles.settings_pin(
        "account-a", (MODEL, False, "account-a"), restore_none=True, follow_settings=True, acting_pin=False)
    with model_wait.operation_wait_scope(controller):
        v_params = inputs.repair_admitted_account(
            target, {"model_role": "vision", "model_account_override": orig_vision, "_processing_submission": "standard"})
        v_acct = inputs.request_account(target, [], v_params)
        assert v_acct == {"mode": "pin", "profileId": "account-a"}
        inputs.revalidate_input_account(target, {"account": v_acct}, "vision", v_params["model_account_override"])
        # Helper destination move aborts with helper_rebind.
        monkeypatch.setenv("OUROBOROS_MODEL_VISION", other_model)
        with pytest.raises(model_wait.ModelWaitInterrupted) as v_moved:
            inputs.revalidate_input_account(target, {"account": v_acct}, "vision", v_params["model_account_override"])
        assert v_moved.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        assert getattr(v_moved.value, "helper_rebind", None) == (other_model, False, "account-b")
        monkeypatch.setenv("OUROBOROS_MODEL_VISION", MODEL)
        # Helper-scoped exclusion (stored under helper:vision, acting=False) aborts!
        v_ex = compatible_profiles.settings_pin(
            "account-b", (MODEL, False, "account-b"), ignored_slot=(("vision", MODEL, False, "account-a"),), acting_pin=False)
        compatible_profiles.carry_excluded_pin(ctx.tools._ctx, "vision", (MODEL, False), v_ex, acting=False)
        with pytest.raises(model_wait.ModelWaitInterrupted) as v_excl:
            inputs.revalidate_input_account(target, {"account": v_acct}, "vision", v_params["model_account_override"])
        assert v_excl.value.control_reason == route_choice.ROUTE_MOVED_WAKE


@pytest.mark.parametrize("policy, moved, why", [
    ({"main": "account-a"}, {"accountFingerprint": "fingerprint-b"},
     "profile account-a now answers for another account"),
    ({"main": "account-a"}, {"accountFingerprint": None}, "the account behind profile account-a is unknown"),
    ({"main": "account-a"}, None, "now reaches another engine or store"),
    ({}, None, "now reaches another engine or store"),
], ids=["another_account", "unknown_account", "another_store", "auto_another_store"])
def test_a_standard_repair_withholds_the_originals_from_another_recipient_under_the_saved_name(
        main_call, tmp_path, monkeypatch, policy, moved, why):
    """After the first send the saved profile answers for another account, or its connection reaches another store: the
    sound becomes a note that says so; the question and both pictures, a frame of the owner's file as any other, go
    again on the same selection."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call

    def moves():
        if moved is None:
            # The original store must still serve the Economy refusal. Move before the Standard retry.
            acknowledge = gateway.acknowledge_model_result

            def move_after_ack(*args, **kwargs):
                receipt = acknowledge(*args, **kwargs)
                gateway.store_identity = "another-store"
                return receipt

            monkeypatch.setattr(gateway, "acknowledge_model_result", move_after_ack)
        else:
            gateway.catalog = {**gateway.catalog, **moved}

    _pin, wav = _refused_economy(ctx, gateway, tmp_path, monkeypatch, policy, moves)
    [cut], rows = viewed(tmp_path, MODEL, {"owner": True})
    ctx.messages.extend([*rows, {"role": "user", "content": "Which of them is mine?"}])
    assert _main_round(ctx)[0]
    first, second = [request for request, _key in gateway.uploads]
    assert [request["options"]["processingPreference"] for request in (first, second)] == ["economy", "standard"]
    assert [(request["account"]["mode"], request["account"].get("profileId")) for request in (first, second)
            ] == [("pin", "account-a") if policy else ("auto", None)] * 2
    [picture, sound], _said = _tool_row(first, "call_local")
    assert _carried(sound) == wav and [_carried(part) for part in _tool_row(first, "view")[0]] == [cut]
    kept, said = _tool_row(second, "call_local")
    assert kept == [picture] and why in said
    assert _tool_row(second, "view") == _tool_row(first, "view")
    assert "Which of them is mine?" in json.dumps(second["messages"])
    assert "inputRequirements" in first and "inputRequirements" not in second
    assert base64.b64encode(wav) not in gateway.uploaded_bytes[1]
    assert [row["state"] for row in ledger_rows(ctx.drive_root)] == ["settled", "settled"]


def test_a_standard_repair_on_auto_goes_to_whichever_account_the_same_engine_selects(main_call, tmp_path, monkeypatch):
    """Auto leaves the account to its engine, so another one answering there takes both originals again."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call

    def moves():
        gateway.catalog = {**gateway.catalog, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"}

    _pin, wav = _refused_economy(ctx, gateway, tmp_path, monkeypatch, {}, moves)
    [cut], rows = viewed(tmp_path, MODEL, {"owner": True})
    ctx.messages.extend(rows)
    assert _main_round(ctx)[0]
    first, second = [request for request, _key in gateway.uploads]
    assert first["inputRequirements"] == second["inputRequirements"] == {"modalities": ["audio"]}
    for call, raw in (("call_local", wav), ("view", cut)):
        assert _carried(_tool_row(first, call)[0][-1]) == raw and _tool_row(second, call) == _tool_row(first, call)


def test_a_later_repair_of_the_same_call_still_goes_by_its_first_proof(main_call, tmp_path, monkeypatch):
    """The Standard copy took no original and so proved none; when the account's authentication then changes before that
    copy is dispatched, the third one is compared with the first all the same."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call

    def moves():
        gateway.catalog = {**gateway.catalog, "accountFingerprint": "fingerprint-b"}

    _refused_economy(ctx, gateway, tmp_path, monkeypatch, {"main": "account-a"}, moves)
    gateway.results.insert(1, result(outcome="failed", problem={
        "code": "auth_changed", "message": "The account's authentication changed; retry the operation.",
        "context": {"generationStarted": False}}))
    gateway.dispatch = ["response_received", "not_started", "response_received"]
    assert _main_round(ctx)[0]
    assert [[part["type"] for part in _tool_row(request, "call_local")[0]] for request, _key in gateway.uploads] == [
        ["image_url", "input_audio"], ["image_url"], ["image_url"]]
    assert [row["state"] for row in ledger_rows(ctx.drive_root)] == ["settled", "released", "settled"]


def _two_sounds(ctx, gateway, monkeypatch, refused_by_engine, files=None):
    """The owner's message to this Main with a 24-bit and an ordinary WAV (or ``files``); ``refused_by_engine(request, raws)`` is the
    problem context the engine answers each request with before dispatch, or None to answer it. ``(slot, raws)``."""
    from ouroboros import attachment_access
    from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments
    from ouroboros.chat_uploads import staging_specs, store_upload
    from ouroboros.context import build_user_content

    serve(gateway, models=[DECLARED]).sources = [{"id": "codex", "inputClasses": WIDE}]
    monkeypatch.setattr(metadata, "read_owned_gateway", lambda **_kw: gateway)
    root, raws = ctx.drive_root, files or {"studio.wav": _wav()[:34] + b"\x18" + _wav()[35:], "voice.wav": _wav()}
    refs = [store_upload(raw, name, data_dir=root)[1] for name, raw in raws.items()]
    route, facts = {"model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role="main")}, {}
    staged = stage_task_attachments(root, "task-one", [
        {**spec, **vision_media_recipient.admitted_to(route)} for spec in staging_specs(refs, root)])
    content = build_user_content({"text": "Compare them.", "id": "task-one", "drive_root": root,
                                  "attachment_images": staged,
                                  "metadata": {vision_media.ADMITTED_ROUTE_KEY: route}}, attachment_facts=facts)
    ctx.messages.append({"role": "user", "content": content})
    slot = SimpleNamespace(task_id="task-one", drive_root=root,
                           task_contract=attachment_manifest_projection(root, "task-one", staged))
    attachment_access.note_files(slot, facts, "opening")
    gateway.results, gateway.dispatch = [], []
    create = gateway.create_model_operation

    def created(*args, **kwargs):
        context = refused_by_engine(gateway.uploads[-1][0], raws)
        gateway.dispatch.append("not_started" if context else "response_received")
        gateway.results.append(result(outcome="failed", problem={
            "code": "unsupported_input", "message": "Nothing was sent.", "context": context}) if context else result())
        return create(*args, **kwargs)

    monkeypatch.setattr(gateway, "create_model_operation", created)
    return slot, raws


def _place_of(request, raw):
    """Where the engine finds these bytes in the request it was sent."""
    return next(({"messageIndex": at, "partIndex": n} for at, row in enumerate(request["messages"])
                 if isinstance(row["content"], list) for n, part in enumerate(row["content"])
                 if part["type"] in ("input_audio", "image_url") and _carried(part) == raw), None)


def _said_under_the_answer(slot, ctx):
    from ouroboros import attachment_access, attachment_access_rows

    slot._usable_main_capture = loop.last_physical_attempt_capture()
    attachment_access.note_answered_request(slot, ctx.messages, ctx.accumulated_usage)
    meta = attachment_access.answer_meta({"id": "task-one"}, ctx.accumulated_usage, {"tool_calls": []}, slot)
    return attachment_access_rows.lines(meta.get(attachment_access_rows.FIELD) or [])


@pytest.mark.parametrize("confirmed", [True, False], ids=["null", "absent"])
@pytest.mark.parametrize("asked, answered", [("opus[1m]", "claude-opus-5-6"), ("sonnet", "claude-sonnet-5-6")])
def test_claude_code_s_answer_under_the_full_name_is_told_of_the_picture_it_received(
        main_call, monkeypatch, asked, answered, confirmed):
    """Claude Code answers a selector under the model's full name. Its engine's own null is what lets the line under the
    answer name the file as received; without the field nothing is known of it."""
    from ouroboros import attachment_access
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import staging_specs, store_upload
    from ouroboros.context import build_user_content

    ctx, gateway, _controller, _events, _decide, _observations = main_call
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: SOURCES)
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    ctx.active_model = ctx.tools._ctx.active_model = f"claudexor::claude={asked}"
    reply = _answered("A cat.")
    reply["route"]["model"] = answered
    if not confirmed:
        del reply["modelMismatch"]
    gateway.results, root, facts = [reply], ctx.drive_root, {}
    refs = [store_upload(PNG, "cat.png", data_dir=root)[1]]
    ctx.messages.append({"role": "user", "content": build_user_content({
        "text": "What is it?", "id": "task-one", "drive_root": root,
        "attachment_images": stage_task_attachments(root, "task-one", staging_specs(refs, root))}, attachment_facts=facts)})
    slot = SimpleNamespace(task_id="task-one", drive_root=root)
    attachment_access.note_files(slot, facts, "opening")
    assert _main_round(ctx)[0]
    [(request, _key)] = gateway.uploads
    assert request["model"] == asked and "image_url" in json.dumps(request["messages"])
    slot._usable_main_capture = loop.last_physical_attempt_capture()
    attachment_access.note_answered_request(slot, ctx.messages, ctx.accumulated_usage)
    [row] = attachment_access.answer_meta({"id": "task-one"}, ctx.accumulated_usage, {"tool_calls": []}, slot)["attachment_access"]
    assert (row["name"], row["access"]) == ("cat.png", "original" if confirmed else "unknown")


@pytest.mark.parametrize("confirmed", [True, False], ids=["null", "absent"])
@pytest.mark.parametrize("tool", ["view_image", "view_media"])
def test_a_clip_whose_frame_went_to_an_unconfirmed_model_is_not_called_unopened(main_call, tmp_path, monkeypatch, tool, confirmed):
    """The frame went, and the reply does not say who read it: the clip it was cut from is as uncertain as a photo."""
    from ouroboros import attachment_access, attachment_access_rows
    from tests.test_media_cut_provenance import _note_pending

    ctx, gateway, _controller, _events, _decide, _observations = main_call
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: SOURCES)
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    ctx.active_model = ctx.tools._ctx.active_model = model = "claudexor::claude=opus[1m]"
    reply = _answered("A tram.")
    reply["route"]["model"] = "claude-opus-5-6"
    if not confirmed:
        del reply["modelMismatch"]
    gateway.results = [reply]
    [frame], rows = viewed(tmp_path, model, {"owner": True})
    path, clip = tmp_path / "cut-0" / "frame.png", str(tmp_path / "clip.mp4")
    record = path.parent / view_media.CUT_RECORD
    record.write_text(record.read_text().replace('"clip.mp4"', json.dumps(clip)))
    if tool == "view_media":
        [ref] = rows[-1][TOOL_MEDIA_REFS_KEY]
        ref[vision_media.MEDIA_REF_KEY]["tool_source"] = view_media.cut_source(path)
    else:
        rows = [{"role": "user", "content": [{"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(frame).decode()}, "_source_path": str(path),
            "_source_sha256": hashlib.sha256(frame).hexdigest()}]}]
    ctx.messages.extend([*rows, {"role": "user", "content": "What passes behind the glass?"}])
    slot = SimpleNamespace(task_id="task-one", drive_root=ctx.drive_root)
    _note_pending(slot, {"path": clip, "sha256": "0" * 64, "mime": "video/mp4"})
    assert _main_round(ctx)[0]
    assert base64.b64encode(frame) in gateway.uploaded_bytes[0]
    slot._usable_main_capture = loop.last_physical_attempt_capture()
    attachment_access.note_answered_request(slot, ctx.messages, ctx.accumulated_usage)
    noted = ctx.accumulated_usage[attachment_access.KEY]
    noted["path"] = list(noted["files"])  # the request named the clip too
    [row] = attachment_access.answer_meta({"id": "task-one"}, ctx.accumulated_usage, {"tool_calls": []}, slot)["attachment_access"]
    assert row["access"] == ("sample" if confirmed else "unknown")
    [line] = attachment_access_rows.lines([row])
    assert confirmed or line.startswith("clip.mp4: delivery not confirmed")


@pytest.mark.parametrize("coded", [True, False], ids=["modelInput", "an_older_form"])
def test_the_one_sound_the_engine_names_stays_behind_and_the_other_arrives(main_call, monkeypatch, coded):
    """Claudexor's Codex projection refuses a whole request over one 24-bit WAV (``response-content.ts``) and names its
    place in the request it was sent. The person is answered about the other one and told what this one lacks."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call

    def engine(request, raws):
        place = _place_of(request, raws["studio.wav"])
        return place and {**place, "reason": "audio_type", **({"modelInput": "encoding_invalid"} if coded else {})}

    slot, raws = _two_sounds(ctx, gateway, monkeypatch, engine)
    assert _main_round(ctx)[0]
    sent = [[_carried(part) for row in request["messages"] if isinstance(row["content"], list)
             for part in row["content"] if part["type"] == "input_audio"] for request, _key in gateway.uploads]
    assert sent == [[raws["studio.wav"], raws["voice.wav"]], [raws["voice.wav"]]]
    [line] = _said_under_the_answer(slot, ctx)  # the file that went whole has none
    assert line.startswith("studio.wav: ")
    if coded:
        assert "the model does not take this file's encoding" in line
        assert line.endswith("Save it as a 16-bit WAV or an MP3, then attach it again.")


@pytest.mark.parametrize("sound", [True, False], ids=["beside_a_sound", "alone"])
@pytest.mark.parametrize("cut", [True, False], ids=["frame_of_our_cut", "attached_photo"])
def test_a_picture_the_engine_names_stays_behind_and_the_sound_beside_it_arrives(main_call, tmp_path, monkeypatch, cut, sound):
    """``response-content.ts`` can name a picture too (``image_form``). The round goes again without that one picture by
    the image path; the sound and the other picture stay, and no line under the answer says the sound was refused."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    [frame, other], rows = viewed(tmp_path, MODEL, {"owner": True}, {})
    bad = frame if cut else PNG

    def engine(request, _raws):
        place = _place_of(request, bad)
        return place and {**place, "reason": "image_form", "modelInput": "source_undeclared"}

    files = {**({"voice.wav": _wav()} if sound else {}), **({} if cut and sound else {"photo.png": PNG})}
    slot, _raws = _two_sounds(ctx, gateway, monkeypatch, engine, files)
    ctx.messages.extend([*rows, {"role": "user", "content": "And these?"}])
    from ouroboros.owner_wait import continuation_state

    assert _main_round(ctx)[0]
    # Pause can actually encode its snapshot, and resumed usage still leaves this picture out.
    state = continuation_state(ctx, ctx.messages, {}, ctx.accumulated_usage, 1, [], set())
    ctx.accumulated_usage.update(json.loads(json.dumps(state))["usage"])
    assert _main_round(ctx)[0]
    sent = [[_carried(part) for row in request["messages"] if isinstance(row["content"], list)
             for part in row["content"] if part["type"] != "text"] for request, _key in gateway.uploads]
    every = [*files.values(), frame, other]
    assert sent == [every, *[[raw for raw in every if raw != bad]] * 2]
    said = _said_under_the_answer(slot, ctx)
    assert [line.split(": ")[0] for line in said] == ([] if cut else ["photo.png"])


@pytest.mark.parametrize("named, sounds", [(2, [2, 1, 0]), (1, [2, 1, 0]), (0, [2, 0])],
                         ids=["names_the_other", "then_names_none", "never_names_one"])
def test_a_retry_refused_too_goes_a_last_time_without_any_original(main_call, monkeypatch, named, sounds):
    """Claude Code names no place when a request's PDFs and pictures are too large together, or its version too old."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call

    def engine(request, raws):
        for raw in raws.values():
            if place := _place_of(request, raw):
                return {**(place if len(gateway.uploads) <= named else {}), "reason": "pdf_media_too_large"}
        return None

    slot, _raws = _two_sounds(ctx, gateway, monkeypatch, engine)
    assert _main_round(ctx)[0]
    kinds = [sum(part["type"] == "input_audio" for row in request["messages"] if isinstance(row["content"], list)
                 for part in row["content"]) for request, _key in gateway.uploads]
    assert kinds == sounds  # the question is answered, whatever the engine made of its files
    assert len(_said_under_the_answer(slot, ctx)) == 2


NO_PLACE = {"reason": "too_many_images", "modelInput": "limit_exceeded", "images": 2, "maxCount": 1}


@pytest.mark.parametrize("order, sound, sent", [
    (("picture", "sound"), True, ["sound picture", "sound", ""]),
    (("sound", "picture"), True, ["sound picture", "picture", ""]),
    (("picture",), False, ["picture", ""]), (("pictures",), False, ["picture picture", ""]),
    (("pictures",), True, ["sound picture picture", "picture picture", "sound"]),
], ids=["picture_then_sound", "sound_then_picture", "damaged_picture_alone", "too_many_pictures",
        "too_many_pictures_beside_a_sound"])
def test_whatever_the_engine_refuses_by_turns_the_question_is_answered(main_call, tmp_path, monkeypatch, order, sound, sent):
    """An engine names the first input it cannot take, so the next request can meet the other. Nothing of these reached a
    provider. ``too_many_images`` names no place (Claude Code's ``model-refusal.ts``): every picture leaves, the sound stays."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    several = "pictures" in order
    [extra], rows = viewed(tmp_path, MODEL, {})

    def engine(request, raws):
        for kind in order:
            if kind == "pictures" and _place_of(request, PNG) and _place_of(request, extra):
                return NO_PLACE
            if kind == "picture" and (place := _place_of(request, PNG)):
                return {**place, "reason": "image_encoding", "modelInput": "encoding_invalid"}
            if kind == "sound" and (place := _place_of(request, raws["voice.wav"])):
                return {**place, "reason": "audio_type", "modelInput": "encoding_invalid"}
        return None

    slot, _raws = _two_sounds(ctx, gateway, monkeypatch, engine, {
        **({"voice.wav": _wav()} if sound else {}), "photo.png": PNG})
    if several:
        ctx.messages.extend([*rows, {"role": "user", "content": "And these?"}])
    assert _main_round(ctx)[0]
    names = {"input_audio": "sound", "image_url": "picture"}
    assert [" ".join(names[part["type"]] for row in request["messages"] if isinstance(row["content"], list)
                     for part in row["content"] if part["type"] in names) for request, _key in gateway.uploads] == sent
    assert {line.split(": ")[0] for line in _said_under_the_answer(slot, ctx)} == {
        "photo.png", *(["voice.wav"] if sound and not several else [])}
    assert _main_round(ctx)[0] and len(gateway.uploads) == len(sent) + 1  # the next round starts without them


@pytest.mark.parametrize("name, raw, kinds, typed", [
    ("locked.pdf", b"%PDF-1.7 fixture", [1, 0], {}),
    ("locked.pdf", b"%PDF-1.7 fixture", [1, 0],  # Claude Code's own (``model-failure.ts``)
     {"failure": {"cause": "bad_request", "scope": "request", "generation": "not_started"}}),
    ("photo.png", PNG, [1], {}),
], ids=["a_pdf_goes_again_without_it", "claude_code_s_form", "a_picture_alone_as_before"])
def test_the_provider_s_first_400_behind_an_engine_is_the_file_s_refusal(main_call, monkeypatch, name, raw, kinds, typed):
    """The engine took the file and its provider refused it (a PDF under a password): the status is in the engine's
    problem and never in the attempt's capture. The question is asked again without the file."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    slot, _raws = _two_sounds(ctx, gateway, monkeypatch, lambda *_args: None, {name: raw})
    create = gateway.create_model_operation

    def created(*args, **kwargs):
        opened = create(*args, **kwargs)
        if len(gateway.uploads) == 1:
            gateway.results[-1] = result(outcome="failed", problem={
                "code": "invalid_request", "message": "The PDF is password protected.", "context": {
                    "httpStatus": 400, **typed}})
        return opened

    monkeypatch.setattr(gateway, "create_model_operation", created)
    answer, _named = _main_round(ctx)
    assert [sum(part["type"] in ("file", "image_url") for row in request["messages"] if isinstance(row["content"], list)
                for part in row["content"]) for request, _key in gateway.uploads] == kinds
    if name == "photo.png":
        assert answer is None
        return
    assert answer
    [line] = _said_under_the_answer(slot, ctx)
    assert line.startswith("locked.pdf: ")


def test_the_provider_s_own_refusal_of_the_other_sound_still_leaves_the_question_answered(main_call, monkeypatch):
    """The engine names the first sound; the second reaches the provider, which answers 400. Then neither goes."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call

    def engine(request, raws):
        place = _place_of(request, raws["studio.wav"])
        return place and {**place, "reason": "audio_type", "modelInput": "encoding_invalid"}

    slot, _raws = _two_sounds(ctx, gateway, monkeypatch, engine)
    create = gateway.create_model_operation

    def created(*args, **kwargs):
        opened = create(*args, **kwargs)
        if len(gateway.uploads) == 2:
            gateway.results[-1] = result(outcome="failed", problem={
                "code": "invalid_request", "message": "The audio could not be read.", "context": {"httpStatus": 400}})
        return opened

    monkeypatch.setattr(gateway, "create_model_operation", created)
    assert _main_round(ctx)[0]
    kinds = [sum(part["type"] == "input_audio" for row in request["messages"] if isinstance(row["content"], list)
                 for part in row["content"]) for request, _key in gateway.uploads]
    assert kinds == [2, 1, 0]
    assert len(_said_under_the_answer(slot, ctx)) == 2


@pytest.mark.parametrize("pinned, now, stays", [(True, "fingerprint-a", True), (True, "fingerprint-b", False),
                                                (False, "fingerprint-b", True)],
                         ids=["same_account", "profile_signed_in_as_another", "auto"])
def test_a_later_round_sends_the_sound_only_to_the_account_that_read_it(main_call, monkeypatch, pinned, now, stays):
    """The owner signs the pinned profile in to another account between two rounds of one work, across a restart too:
    the saved name is the same, the file stays. Auto leaves the account to its engine."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"} if pinned else {}))
    _two_sounds(ctx, gateway, monkeypatch, lambda _request, _raws: None)
    answer, _named = _main_round(ctx)
    vision_media.settle_media_seen(ctx.accumulated_usage, None, ctx.messages)
    ctx.messages += [{"role": "assistant", "content": answer.get("content") or "Heard."},
                     {"role": "user", "content": "And the second one?"}]
    saved = json.loads(json.dumps(ctx.accumulated_usage[vision_media._SEEN_KEY]))  # as the work's checkpoint keeps it
    ctx.accumulated_usage[vision_media._SEEN_KEY] = saved
    gateway.catalog = {**gateway.catalog, "accountFingerprint": now}
    assert _main_round(ctx)[0]
    first, second = [[part for row in request["messages"] if isinstance(row["content"], list) for part in row["content"]
                      if part["type"] == "input_audio"] for request, _key in gateway.uploads]
    assert len(first) == 2 and second == (first if stays else [])
    said = json.dumps(gateway.uploads[-1][0]["messages"])
    assert ("profile account-a now answers for another account than the one that read it" in said) is not stays


def test_source_account_uses_only_the_root_bytes_path_and_recipient_key_across_reads():
    pin = {"model": MODEL, "key": "claudexor|confirmed"}
    root = {"path": "/attachment", "sha256": "original", "route": pin}
    old = {vision_media._occurrence(root): {"account": "A"}}
    source = {"source_path": root["path"], "source_sha256": root["sha256"]}
    cut = {"path": "/cut", "sha256": "excerpt", "route": {**pin, "account": "profile"}, "tool_source": source}
    identity, account = view_media.source_account(cut, old, {})
    assert account == "A"
    accounts = {identity: account}
    reply = {**root, "route": {**pin, "task_id": "addressed-work"}}
    assert view_media.source_account(reply, {}, accounts) == (identity, "A")
    for change in ({"path": "/other"}, {"sha256": "changed"}, {"route": {**pin, "key": "claudexor|other"}}):
        assert not view_media.source_account({**root, **change}, old, accounts)[1]


@pytest.mark.parametrize("cut,renew,changed", [(False, False, True), (True, False, True),
                                               (True, True, True), (True, True, False)],
                         ids=["read-again", "audio-cut", "renewed-other-account", "renewed-same-account"])
def test_a_new_view_of_the_owner_sound_keeps_its_original_account(main_call, monkeypatch, tmp_path, cut, renew, changed):
    ctx, gateway, *_ = main_call
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    reader, _ = _two_sounds(ctx, gateway, monkeypatch, lambda *_args: None, {"voice.wav": _wav()})
    reader.repo_dir, reader.messages = tmp_path, ctx.messages
    [ref] = [part[vision_media.MEDIA_REF_KEY] for part in ctx.messages[-1]["content"] if vision_media.MEDIA_REF_KEY in part]
    path = Path(ref["path"])
    assert _main_round(ctx)[0]
    vision_media.settle_media_seen(ctx.accumulated_usage, None, ctx.messages)
    if changed:
        gateway.catalog = {**gateway.catalog, "accountFingerprint": "fingerprint-b"}
    assert _main_round(ctx)[0]
    vision_media.settle_media_seen(ctx.accumulated_usage, None, ctx.messages)
    # The old occurrence's omission must not erase who read it.
    seen = ctx.accumulated_usage[vision_media._SEEN_KEY]
    assert seen[vision_media._occurrence(ref)]["account"] == "fingerprint-a"
    if cut:
        path = tmp_path / "cut.wav"
        cut_bytes = _wav()[:-4] + b"\0\1\0\1"
        path.write_bytes(cut_bytes)
        view_media.record_cut(reader, tmp_path, {"source_path": ref["path"], "source_sha256": ref["sha256"],
            "sound_file": {"file": path.name, "sha256": hashlib.sha256(cut_bytes).hexdigest(), "range_sec": [0, 0.01]}})
    pin = ref["route"]
    if renew:
        # Renewal keeps the input manifest, not the original row. A send may have appended its own facts.
        reader.messages = ctx.messages = [{"role": "user", "content": "Listen to the cut."}]
        ctx.accumulated_usage[vision_media._SEEN_KEY] = json.loads(json.dumps(seen))
        held = view_media.owner_original(reader, Path(ref["path"]), pin, cut=True)
        assert held["abs_path"] == ref["path"] and held["admitted_to"] and "route" not in held
        with pytest.raises(ValueError, match="another model"):
            view_media._read_reference(reader, path, {**pin, "key": "claudexor|other"}, {})
        origin = view_media.cut_source(path)
        folder = tmp_path / "again"
        folder.mkdir()
        path = folder / "second.wav"
        cut_bytes = cut_bytes[:-2] + b"\0\2"
        path.write_bytes(cut_bytes)
        view_media.record_cut(reader, folder, {"source_path": str(tmp_path / "cut.wav"), "input_origin": origin,
            "source_sha256": origin["sample_sha256"], "sound_file": {"file": path.name,
            "sha256": hashlib.sha256(cut_bytes).hexdigest(), "range_sec": [0, 0.005]}})
        pin = {**pin, "account": "account-a"}
    read = view_media._read_reference(reader, path, pin, {})
    ctx.messages.extend([{"role": "assistant", "content": "", "tool_calls": [
        {"id": "look", "type": "function", "function": {"name": "view_media", "arguments": "{}"}}]},
        {"role": "tool", "content": "Read this sound.", "tool_call_id": "look", TOOL_MEDIA_REFS_KEY: [read]}])
    assert _main_round(ctx)[0]
    if not changed:
        [sound] = _tool_row(gateway.uploads[-1][0], "look")[0]
        assert _carried(sound) == cut_bytes
        return
    assert all(part["type"] != "input_audio" for row in gateway.uploads[-1][0]["messages"]
               if isinstance(row["content"], list) for part in row["content"])
    assert "profile account-a now answers for another account" in json.dumps(gateway.uploads[-1][0]["messages"])


def test_an_economy_send_of_unknown_outcome_sends_its_originals_nowhere_again(
        main_call, tmp_path, monkeypatch):
    ctx, gateway, _controller, _events, _decide, _observations = main_call
    _refused_economy(ctx, gateway, tmp_path, monkeypatch, {"main": "account-a"}, lambda: None)
    gateway.results, gateway.dispatch = [result(outcome="unknown")], ["unknown"]
    assert _main_round(ctx)[0] is None
    assert len(gateway.uploads) == len(gateway.creates) == 1
    assert [row["state"] for row in ledger_rows(ctx.drive_root)] == ["unresolved"]


def test_a_video_this_wire_has_no_form_for_and_a_repeated_path_leave_their_room_to_the_sounds_asked_for_after_them(
        setup, tmp_path, monkeypatch):
    """The review's case at a small scale: the video alone fills the read's room. It is named from its first bytes,
    never read whole or counted; one path counts once; equal bytes at another path are a read of their own; and the
    ceiling still stands."""
    from ouroboros.tools import view_media

    root, gateway, client = setup
    serve(gateway, models=[DECLARED]).sources = [{"id": "codex", "inputClasses": WIDE}]
    monkeypatch.setattr(metadata, "read_owned_gateway", lambda **_kw: gateway)
    pin = {"model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role="main")}
    wav, whole, reference = _wav(), [], view_media.attachment_reference
    monkeypatch.setattr(view_media, "MEDIA_MAX_BYTES", 2 * len(wav))
    monkeypatch.setattr(view_media, "attachment_reference", lambda path, *args, **kwargs: (
        whole.append(path.name), reference(path, *args, **kwargs))[1])
    messages = _read_in_tool_row(root, tmp_path, [
        ("clip.mp4", MP4.ljust(2 * len(wav), b"\0")), ("first.wav", wav), ("first.wav", wav), ("second.wav", wav),
        ("third.wav", wav)], pin)
    assert whole == ["first.wav", "second.wav"]  # the only files read whole
    said = messages[-1]["content"]
    assert "clip.mp4: Ouroboros's adapter for the Claudexor model operation wire has no form for it (it takes application/pdf" in said
    assert "first.wav: the same file as above" in said and "third.wav: It exceeds the remaining" in said
    client.chat(messages=vision_media.project_media_originals(messages, MODEL, role="main"), model=MODEL,
                max_tokens=16, model_role="main")
    [payload] = gateway.uploaded_bytes
    [tool] = [row for row in json.loads(payload)["messages"] if row["role"] == "tool"]
    labels = [part["text"] for part in tool["content"] if part["type"] == "text"][1:]  # after the tool's own words
    assert [name in label for name, label in zip(("first.wav", "second.wav"), labels, strict=True)] == [True, True]
    assert [_carried(part) for part in tool["content"] if part["type"] != "text"] == [wav, wav]


@pytest.mark.parametrize("declared", [False, True], ids=["mp3 undeclared", "mp3 declared"])
def test_a_long_recording_the_engine_does_not_declare_leaves_its_room_to_the_wav_asked_for_after_it(
        setup, tmp_path, monkeypatch, declared):
    """Which audio types go is the engine's own answer, read at the send alone: the read asks for no metadata and
    counts each type apart, and the send keeps one bound over all of them, in the caller's order."""
    from ouroboros.tools import view_media

    root, gateway, client = setup
    serve(gateway, models=[DECLARED]).sources = [{"id": "codex", "inputClasses": WIDE if declared else CLASSES}]
    monkeypatch.setattr(metadata, "read_owned_gateway", lambda **_kw: gateway)
    pin = {"model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role="main")}
    wav = _wav()
    recording = MP3.ljust(4 * len(wav), b"\0")
    for module in (view_media, vision_media):
        monkeypatch.setattr(module, "MEDIA_MAX_BYTES", len(recording) + len(wav) - 1)
    asked = list(gateway.queries)
    messages = _read_in_tool_row(root, tmp_path, [("long.mp3", recording), ("short.wav", wav)], pin)
    assert "Prepared 2 local media reference(s)" in messages[-1]["content"] and gateway.queries == asked
    client.chat(messages=vision_media.project_media_originals(messages, MODEL, role="main"), model=MODEL,
                max_tokens=16, model_role="main")
    [payload] = gateway.uploaded_bytes
    [tool] = [row for row in json.loads(payload)["messages"] if row["role"] == "tool"]
    assert [_carried(part) for part in tool["content"] if part["type"] != "text"] == [recording if declared else wav]
    said = json.dumps(tool["content"])
    assert "original omitted from this request" in said and ("one request carries" in said) is declared


# --- The recipient an original is attached for is the role its work sends as, read from the room's choice --------

def _keys():
    from ouroboros.route_choice import live_route_scope

    with live_route_scope() as read:
        return vision_media_recipient.chosen_media_route({"kind": "main"}, read=read), vision_media_recipient.chosen_media_route(
            OWN, read=read)


def test_a_room_following_main_and_a_room_on_the_same_model_attach_for_their_own_senders(setup, monkeypatch):
    from ouroboros.model_slots import task_model_binding
    from ouroboros.route_choice import new_work_carriers

    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))  # Main pins; a room's own lead: Auto
    follows, own = _keys()
    assert follows["model"] == own["model"] == MODEL and follows["key"] != own["key"]
    for choice, pin in (({"kind": "main"}, follows), (OWN, own)):
        # The work this Send starts sends as the binding its carriers give it: the pin is keyed to exactly that one.
        role, account = task_model_binding({"metadata": new_work_carriers({"model_choice": choice})})
        assert vision_media_recipient.media_route_key(MODEL, role=role, account=account) == pin["key"], choice
    monkeypatch.delenv(MODEL_ACCOUNTS_KEY)
    assert len({pin["key"] for pin in _keys()}) == 1  # without Main's pin both are one recipient


def test_each_word_names_one_recipient_and_a_kind_changed_after_the_page_read_sends_text_alone(setup, monkeypatch):
    from ouroboros.composer_cognition import _as_shown

    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    follows, own = _keys()
    main_route, label = {"model": MODEL, "use_local": False}, f"{MODEL}|0"

    def sent(word):  # what a composer showing MODEL returns at Send
        return {"model": MODEL, "use_local": False, "witness": word}

    words = vision_media_recipient.recipient_witnesses([main_route, OWN])  # one name, Main's room and a room on its own
    assert words[f"{label}|main"] == vision_media_recipient.media_recipient_witness(follows)
    assert words[f"{label}|model"] == vision_media_recipient.media_recipient_witness(own)
    assert label not in words  # two recipients: a page that names no kind has no word for either
    assert _as_shown(follows, sent(words[f"{label}|main"])) == follows  # each recipient works by its own word
    assert _as_shown(own, sent(words[f"{label}|model"])) == own
    # The room's kind changed in another window after this page read: the other recipient, so text without the file.
    assert "another" in _as_shown(own, sent(words[f"{label}|main"]))["none"]
    assert "another" in _as_shown(follows, sent(words[f"{label}|model"]))["none"]
    assert "not confirmed" in _as_shown(follows, sent(""))["none"]
    alone = vision_media_recipient.recipient_witnesses([main_route])  # the name has one recipient here: the bare word is it
    assert alone[label] == alone[f"{label}|main"] == words[f"{label}|main"]
    assert "another" in _as_shown(own, sent(alone[label]))["none"]  # and only it
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))  # Main's pin changed after the page read
    follows_now, own_now = _keys()
    assert "another" in _as_shown(follows_now, sent(words[f"{label}|main"]))["none"]
    assert _as_shown(own_now, sent(words[f"{label}|model"])) == own_now  # the room's own lead did not change
    monkeypatch.delenv(MODEL_ACCOUNTS_KEY)
    one = vision_media_recipient.recipient_witnesses([main_route, OWN])  # without Main's pin both are one recipient
    assert one[label] == one[f"{label}|main"] == one[f"{label}|model"] == vision_media_recipient.media_recipient_witness(
        _keys()[0])


@pytest.mark.parametrize("lead, role, account", [({"source": "main"}, "main", None),
                                                 ({"source": "room", "model": MODEL, "use_local": False}, "lead", "")])
def test_an_addressed_reply_s_original_is_keyed_to_the_addressed_work_s_own_binding(setup, monkeypatch, lead, role,
                                                                                      account):
    from ouroboros import usage_admission

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(usage_admission, "task_route", lambda task: (MODEL, False, "", False))  # its own tests
    refs = [{"upload": True, "kind": "audio", "mime": "audio/wav"}]
    pin = vision_media_recipient.addressed_media_route({"id": "work-1", "metadata": {"lead": lead}}, "work-1", refs, setup[0])
    assert pin == {"model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role=role, account=account),
                   "task_id": "work-1"}


# --- A container no request carries: its local cut is read for the recipient it was attached for --------------------

AVI = b"RIFF\x24\x00\x00\x00AVI LIST" + bytes(range(64))


def test_an_avi_attached_for_a_room_s_own_lead_is_read_as_a_still_and_its_sound_with_blank_vision(
        setup, tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import staging_specs, store_upload
    from ouroboros.context import build_user_content
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.tool_access import resource_root_path
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.view_media import record_cut

    root, gateway, client = setup
    for key, value in {"OUROBOROS_MODEL": MODEL, "USE_LOCAL_MAIN": "false", "OUROBOROS_MODEL_VISION": "",
                       MODEL_ACCOUNTS_KEY: json.dumps({"main": "account-a"})}.items():
        monkeypatch.setenv(key, value)  # no Vision chosen; Main pins an account, the room's own lead sends on Auto
    serve(gateway, models=[DECLARED]).sources = [{"id": "codex", "inputClasses": WIDE}]
    monkeypatch.setattr(metadata, "read_owned_gateway", lambda **_kw: gateway)
    _follows, own = _keys()
    staged = stage_task_attachments(root, "task-one", staging_specs([store_upload(AVI, "clip.avi", data_dir=root)[1]],
                                                                    root))
    content = build_user_content({"text": "What happens?", "id": "task-one", "drive_root": root,
                                  "attachment_images": staged, "metadata": {vision_media.ADMITTED_ROUTE_KEY: own}})
    [attached] = [block[vision_media.MEDIA_REF_KEY] for block in content if vision_media.MEDIA_REF_KEY in block]
    assert (attached["unsent"], attached["route"]) == ("unsupported_container", own)
    [note] = [block["text"] for block in content if vision_media.MEDIA_REF_KEY in block]
    assert "extract_video_frames" in note and "view_media" in note  # the step that works with no Vision chosen
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=root)
    ctx = registry._ctx
    ctx.active_model, ctx.task_id = MODEL, "task-one"
    folder = Path(resource_root_path(ctx, "artifact_store")) / "video_frames" / "cut-1"
    folder.mkdir(parents=True)
    wav = _wav()
    (folder / "frame-1.png").write_bytes(PNG)
    (folder / "sound.wav").write_bytes(wav)
    digest = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in ("frame-1.png", "sound.wav")}
    ctx.messages = [{"role": "user", "content": content}]
    record_cut(ctx, folder, {  # as the extraction leaves it beside its files
        "source_path": attached["path"], "source_sha256": attached["sha256"],
        "frames": [{"file": "frame-1.png", "pts_sec": None, "sha256": digest["frame-1.png"]}],
        "sound_file": {"file": "sound.wav", "range_sec": [0, 0.05], "sha256": digest["sound.wav"]}})
    ctx.messages.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": "look", "type": "function", "function": {"name": "view_media", "arguments": "{}"}}]})
    frame, sound = str(folder / "frame-1.png"), str(folder / "sound.wav")
    paths = {"paths": [frame, sound]}
    sent_as_main = {"model": MODEL, "key": vision_media_recipient.media_route_key(MODEL, role="main")}
    ctx._current_llm_call_meta = {"model": MODEL, "media_recipient": sent_as_main}  # a reply of Main's own account
    refused = registry.execute_result("view_media", {"paths": [sound]})
    assert refused.status == "error" and "no confirmed grant" in refused.text  # never another account's
    assert registry.execute_result("view_media", {"paths": [frame]}).status == "ok"  # a frame is a picture
    ctx._current_llm_call_meta = {"model": MODEL, "media_recipient": own}  # the room's lead answered last
    result = registry.execute_result("view_media", paths)
    assert result.status == "ok", result.text
    sources = [ref[vision_media.MEDIA_REF_KEY]["tool_source"] for ref in result.meta[TOOL_MEDIA_REFS_KEY]]
    assert sources == [
        {"source_path": attached["path"], "source_sha256": attached["sha256"], "access": "sample",
         "coverage": {"times_sec": [None], "frames": 1, "picture": True, "sound": False, "output": "cut-1/frame-1.png"},
         "sample_sha256": digest["frame-1.png"], "owner_file": True},
        {"source_path": attached["path"], "source_sha256": attached["sha256"], "access": "sample",
         "coverage": {"from_sec": 0, "to_sec": 0.05, "picture": False, "sound": True},
         "sample_sha256": digest["sound.wav"], "owner_file": True}]
    process_tool_results([{"fn_name": "view_media", "tool_call_id": "look", "result": result.text, "is_error": False,
                          "tool_result": result, "args_for_log": paths, "tool_args": paths, "round_id": "look"}],
                         ctx.messages, {"tool_calls": []}, lambda _line: None, tools=registry)
    prepared = vision_media.project_media_originals(ctx.messages, MODEL, role="lead", account="")
    client.chat(messages=prepared, model=MODEL, max_tokens=16, model_role="lead", model_account_override="")
    [payload] = gateway.uploaded_bytes
    request = json.loads(payload)
    look = [row for row in request["messages"] if row["role"] == "tool"][-1]
    media = [part for part in look["content"] if part["type"] != "text"]
    assert [part["type"] for part in media] == ["image_url", "input_audio"], look["content"]
    assert _carried(media[1]) == wav and request["account"] == {"mode": "auto"}
    assert base64.b64encode(AVI).decode()[8:40].encode() not in payload  # the container itself goes nowhere
    assert b"sample_sha256" not in payload and b"tool_source" not in payload
