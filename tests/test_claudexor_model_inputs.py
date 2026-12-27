"""Inline originals on the Claudexor transport: proven before upload, asked again of the engine, refused unsent."""
import base64
import binascii
import dataclasses
import hashlib
import io
import json
import wave
from types import SimpleNamespace

import pytest

from ouroboros import llm_capability_policy as metadata
from ouroboros import llm_claudexor as transport
from ouroboros import llm_claudexor_inputs as inputs
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests._native_model_testing import MODEL, setup as setup
from tests._claudexor_input_fixtures import CATALOG, CLASSES, FIVE, M, OPS, S, WIDE, serve  # noqa: F401
from tests._usage_store_testing import ledger_rows

PIN = inputs.InputRoute("", "codex", "exact-model", "account-a")
AUTO = PIN._replace(account="")
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


def _audio(frames=1600):
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setparams((1, 2, 16000, 0, "NONE", ""))
        clip.writeframes(b"\x00\x01" * frames)
    return {"type": "input_audio", "input_audio": {"format": "wav", "data": base64.b64encode(out.getvalue()).decode()}}


def _payload(*messages, account=None):
    return {"source": "codex", "model": "exact-model", "account": account or {"mode": "auto"},
            "messages": list(messages)}


def _user(*parts):
    return {"role": "user", "content": [{"type": "text", "text": "Listen."}, *parts]}


def _call(payload, target, engine):
    """A send that reached ``engine``, no Stop asked of it."""
    return SimpleNamespace(payload=payload, target=target, gateway=engine, role="", check_control=lambda: None)


def _refused(invocation, operations=OPS):
    with pytest.raises(inputs.ModelInputRefused) as raised:
        inputs.require_model_inputs(invocation, operations, 5.0)
    assert raised.value.code == "unsupported_parameter" and "VLM_NO_MEDIA_ROUTE: nothing was sent" in str(raised.value)
    return raised.value.reason


@pytest.mark.parametrize("data", ["QUJD", "QQ==", "QUI=", "QR==", "QUJ=", "Q-_D", "QQ", "QU JD", "QUJD\n", "", "===="])
def test_canonical_base64_is_matched_like_the_engine_round_trip(data):
    try:
        decoded = base64.b64decode(data, validate=True)
    except binascii.Error:
        decoded = None
    canonical = bool(data) and decoded is not None and base64.b64encode(decoded).decode() == data
    assert inputs._canonical_size(data) == (len(decoded) if canonical else None)


def test_inline_inputs_read_user_and_tool_blocks_only():
    clip = _audio()
    found = inputs.inline_inputs([{"role": "system", "content": "s"}, _user(IMAGE, clip),
                                  {"role": "tool", "tool_call_id": "a", "content": [clip]}])
    assert [(item.index, item.role, item.mime) for item in found] == [(1, "user", "audio/wav"),
                                                                       (2, "tool", "audio/wav")]
    assert found[0].size == len(base64.b64decode(clip["input_audio"]["data"]))
    for messages, reason in (([{"role": "assistant", "content": [clip]}], "role_unsupported"),
                             ([_user({**clip, "cache_control": {}})], "encoding_invalid"),
                             ([_user({"type": "input_audio", "input_audio": {"format": ["wav"], "data": "QQ=="}})],
                              "encoding_invalid"),
                             ([_user({"type": "input_audio", "input_audio": {"format": "opus", "data": "QQ=="}})],
                              "encoding_invalid")):  # a format no canonical part names
        with pytest.raises(inputs.ModelInputRefused) as raised:
            inputs.inline_inputs(messages)
        assert raised.value.reason == reason and raised.value.code == "unsupported_parameter"


def test_the_sealed_ask_names_a_witnessed_pin_and_leaves_text_and_auto_untouched():
    text = _payload(_user(IMAGE))
    assert inputs.with_input_requirements(text, {}) is text
    auto = _payload(_user(_audio()), account={"mode": "auto", "preferredProfileId": "account-a"})
    asked = inputs.with_input_requirements(auto, {})
    assert asked["inputRequirements"] == {"modalities": ["audio"]} and asked["account"] == auto["account"]
    binding = inputs.qualify_model_input(serve(SimpleNamespace()), OPS, PIN, timeout_sec=5)
    pinned = _payload(_user(_audio()), account={"mode": "pin", "profileId": "account-a"})
    assert inputs.with_input_requirements(pinned, {inputs.INPUT_BINDING_KEY: binding})["inputRequirements"] == {
        "modalities": ["audio"], "accountFingerprint": "fingerprint-a"}
    other = {"connection": "server", inputs.INPUT_BINDING_KEY: binding}  # the same name on another engine
    assert inputs.with_input_requirements(pinned, other)["inputRequirements"] == {"modalities": ["audio"]}
    witnessed = inputs.qualify_model_input(serve(SimpleNamespace()), OPS, AUTO, timeout_sec=5)
    assert witnessed.fingerprint == "fingerprint-a"  # Auto names its account too, and never asks the engine for it
    assert inputs.with_input_requirements(auto, {inputs.INPUT_BINDING_KEY: witnessed})["inputRequirements"] == {
        "modalities": ["audio"]}


SPLIT = [{"method": "GET", "path": "/v2/model-sources", "parameters": [parameter]}
         for parameter in OPS[0]["parameters"]]


@pytest.mark.parametrize("change, route, reason", [
    ({"operation_catalog": []}, AUTO, "engine_undeclared"),
    ({"operation_catalog": [*SPLIT, OPS[1]]}, AUTO, "engine_undeclared"),  # values split over duplicate descriptors
    ({"sources": []}, AUTO, "source_undeclared"),
    ({"sources": [{"id": "codex", "inputClasses": [dict(CLASSES[0], max_count=0)]}]}, AUTO, "source_undeclared"),
    ({"sources": [{"id": "codex", "inputClasses": [dict(CLASSES[0], transport="file_path")]}]}, AUTO,
     "source_undeclared"),
    ({"sources": [{"id": "codex", "inputClasses": [dict(CLASSES[0], kind="image")]}]}, AUTO, "source_undeclared"),
    ({"catalog": dict(CATALOG, provenance="cache")}, AUTO, "model_unproven"),
    ({"catalog": dict(CATALOG, admission={"requestedModel": "other", "inventoryAbsence": "advisory"})}, AUTO,
     "model_unproven"),
    ({"catalog": dict(CATALOG, models=CATALOG["models"] * 2)}, AUTO, "model_unproven"),
    ({"catalog": dict(CATALOG, models=[{"id": "exact-model", "inputModalities": ["text", "Audio"]}])}, AUTO,
     "model_unproven"),
    ({"catalog": dict(CATALOG, credentialProfileId="account-b")}, PIN, "model_unproven"),
    ({"catalog": dict(CATALOG, accountFingerprint=None)}, PIN, "account_unwitnessed"),
    ({"catalog": {key: value for key, value in CATALOG.items() if key != "accountFingerprint"}}, AUTO,
     "account_unwitnessed"),
    ({"catalog": dict(CATALOG, accountFingerprint=7)}, AUTO, "account_unwitnessed"),
])
def test_each_missing_declaration_refuses_before_upload(change, route, reason):
    engine = serve(SimpleNamespace())
    vars(engine).update(change)
    with pytest.raises(inputs.ModelInputRefused) as raised:
        inputs.qualify_model_input(engine, engine.operation_catalog, route, timeout_sec=5)
    assert raised.value.reason == reason
    assert not engine.queries if reason == "engine_undeclared" else engine.queries


def test_upload_check_compares_and_refuses_never_rewrites():
    engine = serve(SimpleNamespace(store_identity="store-1"))
    text = _payload(_user(IMAGE))
    assert inputs.require_model_inputs(_call(text, {}, engine), OPS, 5) == {}
    assert not engine.queries  # text and images read nothing
    auto = inputs.with_input_requirements(_payload(_user(_audio()), {"role": "tool", "content": [_audio()]}), {})
    evidence = inputs.require_model_inputs(_call(auto, {}, engine), OPS, 5)
    assert evidence["model_input_evidence"]["blocks"] == 2
    assert evidence["model_input_evidence"]["profile"] == "account-a"
    assert "accountFingerprint" not in evidence["model_input_evidence"] and "accountFingerprint" not in auto[
        "inputRequirements"]
    witness = serve(SimpleNamespace(store_identity="store-1"))
    target = {inputs.INPUT_BINDING_KEY: inputs.qualify_model_input(witness, OPS, PIN, timeout_sec=5)}
    pin = {"mode": "pin", "profileId": "account-a"}
    pinned = inputs.with_input_requirements(_payload(_user(_audio()), account=pin), target)
    sealed = json.dumps(pinned, sort_keys=True)
    call = _call(pinned, target, engine)
    assert inputs.require_model_inputs(call, OPS, 5)["model_input_evidence"]["accountFingerprint"] == "fingerprint-a"
    elsewhere = dataclasses.replace(inputs.qualify_model_input(witness, OPS, AUTO, timeout_sec=5),
                                    route=AUTO._replace(model="other-model"))  # an old Auto binding, another route
    read = list(engine.queries)
    for supplied in (elsewhere, None):  # the fresh route itself proves fine without it
        assert _refused(_call(auto, {inputs.INPUT_BINDING_KEY: supplied}, engine)) == "request_mismatch" and engine.queries == read
    engine.catalog = dict(CATALOG, accountFingerprint="fingerprint-b")  # the same profile id, another account
    assert _refused(call) == "account_changed" and json.dumps(pinned, sort_keys=True) == sealed
    engine.catalog, engine.store_identity = CATALOG, "store-2"  # the same name, another engine store
    assert _refused(call) == "engine_changed"
    witnessed_auto = {inputs.INPUT_BINDING_KEY: inputs.qualify_model_input(witness, OPS, AUTO, timeout_sec=5)}
    assert _refused(_call(auto, witnessed_auto, engine)) == "engine_changed"
    assert _refused(call, operations=[]) == "engine_undeclared"  # an older engine behind the name
    assert _refused(_call(pinned, {}, engine)) == "account_unwitnessed"
    assert _refused(SimpleNamespace(payload={**pinned, "account": {"mode": "auto"}}, target=target, gateway=engine,
                                    role="")) == "request_mismatch"
    engine.store_identity = "store-1"
    engine.sources = [{"id": "codex", "inputClasses": [dict(CLASSES[0], max_bytes=9)]}]
    assert _refused(call) == "limit_exceeded"  # limits read at upload, whatever the selection saw


@pytest.mark.parametrize("classes, reason", [([dict(CLASSES[0], max_count=1)], "limit_exceeded"),
                                             ([dict(CLASSES[0], max_bytes=100)], "limit_exceeded"),
                                             ([dict(CLASSES[0], roles=["user"])], "role_unsupported")])
def test_limits_count_every_block_of_the_request(classes, reason):
    engine = serve(SimpleNamespace())
    engine.sources = [{"id": "codex", "inputClasses": classes}]
    history = [_user(_audio()), {"role": "assistant", "content": "Heard."}, {"role": "tool", "content": [_audio()]}]
    payload = inputs.with_input_requirements(_payload(*history), {})
    assert _refused(_call(payload, {}, engine)) == reason


def test_pinned_send_uploads_the_witnessed_ask_and_an_unwitnessed_one_nothing(setup, monkeypatch):
    root, gateway, client = setup
    serve(gateway)
    monkeypatch.setattr(metadata, "read_owned_gateway", lambda **_kw: gateway)  # metadata only: nothing is started
    target = client._resolve_remote_target(MODEL)
    route = inputs.input_route(MODEL, model_account_override="account-a")
    assert route == PIN and inputs.input_route(MODEL) == AUTO
    messages = [_user(IMAGE, _audio())]
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        transport.chat_claudexor(dict(target), messages, None, model_account_override="account-a")
    assert raised.value.code == "unsupported_parameter"
    assert raised.value.problem["context"]["modelInput"] == "account_unwitnessed"
    assert not gateway.uploads and not gateway.creates
    closed = gateway.closed
    target[inputs.INPUT_BINDING_KEY] = _prove(route, [("user", _audio())])[0]
    assert gateway.closed == closed + 1
    gateway.queries.clear()
    transport.chat_claudexor(target, messages, None, model_account_override="account-a")
    [request] = [json.loads(raw) for raw in gateway.uploaded_bytes]
    assert request["account"] == {"mode": "pin", "profileId": "account-a"}
    assert request["inputRequirements"] == {"modalities": ["audio"], "accountFingerprint": "fingerprint-a"}
    assert [part["type"] for part in request["messages"][0]["content"]] == ["text", "image_url", "input_audio"]
    assert gateway.queries == ["/v2/model-sources?view=accounts&includeInputClasses=true",
                               "/v2/model-sources/codex/models?credentialProfileId=account-a&requestedModel=exact-model"
                               "&includeAdmission=true"]
    assert [row["state"] for row in ledger_rows(root)] == ["released", "settled"]


def test_an_older_engine_keeps_text_and_images_and_gets_no_original(setup):
    root, gateway, client = setup
    serve(gateway).operation_catalog = []
    target = client._resolve_remote_target(MODEL)
    transport.chat_claudexor(dict(target), [_user(IMAGE)], None)
    [request] = [json.loads(raw) for raw in gateway.uploaded_bytes]
    assert "inputRequirements" not in request and not gateway.queries
    with pytest.raises(transport.ClaudexorModelNotDispatched, match="nothing was sent") as raised:
        transport.chat_claudexor(dict(target), [_user(_audio())], None)
    assert raised.value.problem["context"]["modelInput"] == "engine_undeclared"
    assert len(gateway.uploads) == 1 and [row["state"] for row in ledger_rows(root)] == ["settled", "released"]


# --- One proof per send preparation: what goes, what becomes a note, and who answered ---------------------------------



def _block(mime, raw=b"\x00\x01\x02"):
    from ouroboros.tools.vision_media import media_part

    return media_part(raw, mime, "file" if mime == "application/pdf" else "audio", "clip")


def _prove(route, parts, **options):
    """A send preparation's proof, on the engine reached as the send reaches it."""
    return inputs.prove_inline_parts(route, parts, observe=transport.observe_inline_inputs, **options)


def _engine(monkeypatch, **catalog):
    """The owned engine a send preparation reaches as the send does (``transport.observe_inline_inputs``): none is started."""
    engine = serve(SimpleNamespace(), **catalog)
    engine.operations = lambda **_kw: list(engine.operation_catalog)
    engine.close = lambda: None
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **_kw: engine)
    return engine


@pytest.mark.parametrize("mime", [*FIVE, "application/pdf"])
def test_each_canonical_audio_and_pdf_block_is_one_inline_input(mime):
    [item] = inputs.inline_inputs([_user(_block(mime))])
    assert (item.mime, item.modality, item.size) == (mime, "file" if mime == "application/pdf" else "audio", 3)


def test_one_proof_sends_what_the_source_declares_and_notes_the_rest(monkeypatch):
    engine = _engine(monkeypatch, models=[{"id": "exact-model", "inputModalities": ["text", "audio", "file"]}])
    engine.sources = [{"id": "codex", "inputClasses": [dict(CLASSES[0], mime_types=["audio/mpeg", "application/pdf"])]}]
    binding, reasons = _prove(AUTO, [("user", _block("audio/mpeg")),
                                      ("user", _block("application/pdf")), ("tool", _block("audio/ogg"))])
    assert reasons == ["", "", "the source declares no inline audio/ogg input"]
    assert binding.modalities == ("audio", "file") and binding.fingerprint == "fingerprint-a"
    assert engine.queries == [S, M]  # one observation of the engine for the whole request


def test_a_block_that_does_not_go_spends_no_place_of_its_class(monkeypatch):
    _engine(monkeypatch).sources = [{"id": "codex", "inputClasses": [dict(CLASSES[0], max_bytes=3, max_count=1)]}]
    small = _block("audio/wav")
    _binding, reasons = _prove(AUTO, [("user", _audio()), ("user", small)])
    assert reasons[0].startswith("audio/wav block of") and reasons[1] == ""
    _binding, reasons = _prove(AUTO, [("user", small), ("user", small)])
    assert reasons == ["", "the source takes at most 1 audio/wav blocks in one request"]


def test_an_older_engine_takes_no_original_and_is_read_no_further(monkeypatch):
    engine = _engine(monkeypatch)
    engine.operation_catalog = []
    with pytest.raises(inputs.ModelInputRefused, match="this Claudexor engine does not declare inline model inputs"):
        _prove(AUTO, [("user", _audio()), ("tool", _block("application/pdf"))])
    assert engine.queries == []


@pytest.mark.parametrize("route, change, reason", [
    (PIN, {}, ""),
    (PIN, {"catalog": dict(CATALOG, accountFingerprint="fingerprint-b")}, "account_changed"),
    (PIN, {"catalog": dict(CATALOG, accountFingerprint=None)}, "account_unwitnessed"),
    (PIN, {"store_identity": "store-2"}, "engine_changed"),
    (AUTO, {"catalog": dict(CATALOG, credentialProfileId="account-b", accountFingerprint="fingerprint-b")}, ""),
    (AUTO, {"store_identity": "store-2"}, "engine_changed"),
], ids=["pin", "pin-another-account", "pin-unwitnessed", "pin-another-store", "auto-another-account",
        "auto-another-store"])
def test_a_repair_s_proof_holds_to_whom_its_call_was_first_proven_for(monkeypatch, route, change, reason):
    """The saved names outlive an account and an engine: the fresh observation is compared with the call's first
    binding, also when no part is left to prove."""
    engine = _engine(monkeypatch)
    engine.store_identity = "store-1"
    held, _reasons = _prove(route, [("user", _audio())])
    vars(engine).update(change)
    for parts in ([("tool", _audio())], []):
        if reason:
            with pytest.raises(inputs.ModelInputRefused) as raised:
                _prove(route, parts, held=held)
            assert raised.value.reason == reason
        else:
            again, reasons = _prove(route, parts, held=held)
            assert reasons == [""] * len(parts) and (again is None) is (not parts)


def test_a_price_reads_no_engine_and_rests_on_its_projection_s_own_proof(monkeypatch):
    engine = _engine(monkeypatch)
    proof, parts = (PIN, transport.observe_inline_inputs(PIN)), [("user", _audio()), ("tool", _audio())]
    engine.queries.clear()
    binding, reasons = inputs.prove_inline_parts(PIN, parts, proofs=[proof, proof])
    assert reasons == ["", ""]
    assert binding.requirements() == {"modalities": ["audio"], "accountFingerprint": "fingerprint-a"}
    # Without that one proof for every part, or for another route, the parts stay as they are and nothing is claimed.
    for route, proofs in ((PIN, [proof, None]), (PIN, []), (AUTO, [proof, proof])):
        assert inputs.prove_inline_parts(route, parts, proofs=proofs) == (None, ["", ""])
    assert engine.queries == []


HELD = {"model": MODEL, "key": "claudexor|fixture"}
REPLY = {"route": {"source": "codex", "model": "exact-model", "credentialProfileId": "account-a"}}
REMOTE = SimpleNamespace(engine_ref={"kind": "remote", "connection": "server", "ssh_host": "h", "engine_home": "/e",
                                     "store": "s", "principal": "p"}, store_identity="s")


def _answered(payload=None, *, target=None, gateway=None, binding=None, evidence=None, witnessed_account=None):
    """The facts ``accepted_recipient`` reads of one finished send (its target keyed by ``bind_for_target``)."""
    payload = payload or _payload(_user(IMAGE))
    if witnessed_account is None:
        witnessed_account = inputs.request_route(payload, target or {}).account
    return SimpleNamespace(payload=payload,
                           target={inputs.RECIPIENT_TARGET_KEY: {**HELD, "account": witnessed_account}, **(target or {})},
                           gateway=gateway or SimpleNamespace(), input_binding=binding, input_evidence=evidence or {})


def test_only_a_reply_naming_who_answered_publishes_its_recipient():
    proven = inputs.qualify_model_input(serve(SimpleNamespace()), OPS, AUTO, timeout_sec=5)
    evidence, audio = {"model_input_evidence": {"blocks": 1}}, _payload(_user(_audio()))
    pinned = {"mode": "pin", "profileId": "account-a"}
    for sent in (_answered(),  # a text or image reply names its recipient too (a later local excerpt is granted to it)
                 _answered(_payload(_user(IMAGE), account=pinned)),
                 _answered(target={"connection": "server"}, gateway=REMOTE),
                 _answered(audio, binding=proven, evidence=evidence)):
        assert inputs.accepted_recipient(sent, REPLY) == {inputs.RECIPIENT_TARGET_KEY: HELD}
    route = REPLY["route"]
    for sent, reply in ((_answered(), {"route": dict(route, credentialProfileId=None)}),
                        (_answered(), {"route": dict(route, source="")}),
                        (_answered(), {"route": dict(route, model="other-model")}),
                        (_answered(), {"route": dict(route, source="claude")}),
                        (_answered(), {}),
                        (_answered(_payload(_user(IMAGE), account=pinned), witnessed_account=""), REPLY),
                        (_answered(_payload(_user(IMAGE), account={"mode": "pin", "profileId": "account-b"})), REPLY),
                        (_answered(target={inputs.RECIPIENT_TARGET_KEY: None}), REPLY),
                        (_answered(target={"connection": "server"}), REPLY),  # a server engine of no proven identity
                        (_answered(gateway=REMOTE), REPLY),  # an identity its target does not name
                        (_answered(audio, binding=proven), REPLY),  # proven at selection, no upload evidence
                        (_answered(audio, gateway=SimpleNamespace(store_identity="store-2"), binding=proven,
                                   evidence=evidence), REPLY),  # another store answered
                        (_answered(_payload(_user(_audio()), account=pinned), binding=proven, evidence=evidence),
                         REPLY)):  # the proof was for Auto, the send a pin
        assert inputs.accepted_recipient(sent, reply) == {}


@pytest.mark.parametrize("asked", ["opus[1m]", "sonnet", "claude-opus-5-6[1m]"])
@pytest.mark.parametrize("said, confirmed", [
    ({"modelMismatch": None}, True), ({}, False),
    ({"modelMismatch": {"requested": "opus", "observed": "claude-haiku-5-5"}}, False)], ids=["null", "absent", "another"])
def test_claude_code_s_reply_under_the_full_name_is_confirmed_by_its_engine_s_own_null_alone(asked, said, confirmed):
    sent = _answered({**_payload(_user(IMAGE)), "source": "claude", "model": asked})
    reply = {"route": {"source": "claude", "model": "claude-opus-5-6", "credentialProfileId": "claude-login"}, **said}
    assert inputs.accepted_recipient(sent, reply) == ({inputs.RECIPIENT_TARGET_KEY: HELD} if confirmed else {})
    # Another source answers under the name asked: its null says nothing of a different one.
    assert inputs.accepted_recipient(_answered(), {**REPLY, "route": {**REPLY["route"], "model": "other"}, **said}) == {}


def test_media_consent_is_read_again_only_for_a_proven_original_to_a_server_engine(monkeypatch):
    asked = []
    monkeypatch.setattr("ouroboros.remote_recipients.admit_send", lambda _gateway, target, role, *, waiter=None,
                        media=False: asked.append((target.get("connection"), role, media)))
    evidence = {"model_input_evidence": {"blocks": 1}}
    for target, proven in (({}, evidence), ({"connection": "server"}, {})):
        inputs.admit_inline_originals(SimpleNamespace(input_evidence=proven, target=target, gateway=None, role="main"))
    assert asked == []
    inputs.admit_inline_originals(SimpleNamespace(input_evidence=evidence, target={"connection": "server"},
                                                  gateway=None, role="main"))
    assert asked == [("server", "main", True)]


def test_a_frame_of_the_owner_s_file_needs_the_server_s_media_consent_as_its_upload_begins(monkeypatch, tmp_path):
    from ouroboros import remote_recipients
    from ouroboros.tools import vision_media
    from tests._vision_media_fixtures import viewed

    model = "claudexor@server::codex=exact-model"
    target = {"provider": "claudexor", "connection": "server", "source": "codex", "resolved_model": "exact-model"}
    monkeypatch.setattr(remote_recipients, "media_refusal", lambda *_a, **_kw: "")

    def withdrawn(*_args, media=False, **_kwargs):
        assert media
        raise ClaudexorUnavailable("remote_media_unconfirmed", "consent was withdrawn before upload")

    monkeypatch.setattr(remote_recipients, "admit_send", withdrawn)
    for name, facts in (("owner", {"owner": True}), ("plain", {})):
        (tmp_path / name).mkdir()
        _raws, rows = viewed(tmp_path / name, model, facts)
        prepared = vision_media.project_media_originals(rows, model, role="main", account="")
        bound, reached = vision_media.bind_for_target(prepared, model, target, role="main", account="")
        assert bound[-1]["content"][-1]["type"] == "image_url" and inputs.INPUT_BINDING_KEY not in reached
        assert bool(reached.get(inputs.PROTECTED_PICTURES_KEY)) is bool(facts)
        invocation = SimpleNamespace(input_evidence={}, target=reached, gateway=None, role="main")
        if facts:
            with pytest.raises(ClaudexorUnavailable, match="consent was withdrawn"):
                inputs.admit_inline_originals(invocation)
        else:
            inputs.admit_inline_originals(invocation)


def test_consent_withdrawn_while_the_engine_was_read_uploads_nothing(setup, monkeypatch):
    root, gateway, client = setup
    serve(gateway)

    def withdrawn(invocation):  # the engine has proven the original; the server's consent is gone before the upload
        assert invocation.input_evidence and gateway.queries == [S, M]
        raise ClaudexorUnavailable("remote_media_unconfirmed", "the server engine's media consent was withdrawn")

    monkeypatch.setattr(transport, "admit_inline_originals", withdrawn)
    target = client._resolve_remote_target(MODEL)
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        transport.chat_claudexor(dict(target), [_user(_audio())], None)
    assert raised.value.code == "remote_media_unconfirmed" and not gateway.uploads and not gateway.creates
    assert [row["state"] for row in ledger_rows(root)] == ["released"]


@pytest.mark.parametrize("code", ["input_requirements_unmet", "remote_media_unconfirmed"])
def test_a_refused_original_is_a_bad_request_never_resent_elsewhere(code):
    from ouroboros.loop_llm_call import classify_llm_exception

    found = classify_llm_exception(transport.ClaudexorModelNotDispatched({"code": code, "message": "refused"}))
    assert (found.kind, found.retry_same_request, found.provider_code) == ("bad_request", False, code)


def test_a_refusal_s_place_is_read_in_the_request_that_was_sent():
    from ouroboros.llm_claudexor_inputs import input_refusal_facts, refused_input
    from ouroboros.vision_routing import query_image_digests

    PICTURE = "data:image/png;base64,cGl4ZWxz"
    pdf = b"%PDF-1.7 fixture"
    file = {"type": "file", "file": {
        "filename": "a.pdf", "file_data": "data:application/pdf;base64," + base64.b64encode(pdf).decode()}}
    sent = [{"role": "system", "content": "rules"}, {"role": "user", "content": [
        {"type": "text", "text": "look"}, _audio(), file, {"type": "image_url", "image_url": {"url": PICTURE}}]}]
    digest, picture = hashlib.sha256(pdf).hexdigest(), query_image_digests([{"url": PICTURE}])[0]
    for context, named in (({"messageIndex": 1, "partIndex": 2, "reason": "pdf_too_large"}, {"refused_input": digest}),
                           ({"messageIndex": 1, "partIndex": 3, "reason": "image_form"}, {"refused_image": picture}),
                           ({"messageIndex": 1, "partIndex": 0}, {}), ({"messageIndex": 0, "partIndex": 1}, {}),
                           ({"messageIndex": 9, "partIndex": 0}, {}), ({"reason": "pdf_cli_version"}, {}), (None, {})):
        problem = {"code": "unsupported_input", "message": "refused", "context": context}
        assert refused_input(problem, sent) == named
        error = transport.ClaudexorModelNotDispatched(problem)
        error.refused_input = named
        assert input_refusal_facts(error) == named
    assert refused_input(None, sent) == refused_input({"context": {"messageIndex": 0, "partIndex": 0}}, None) == {}


def test_only_this_attempt_s_refused_originals_earn_the_retry_without_them(monkeypatch):
    from ouroboros import vision_routing

    monkeypatch.setitem(vision_routing._CANDIDATE_IMAGES, "with-originals", (frozenset(), True))
    monkeypatch.setitem(vision_routing._CANDIDATE_IMAGES, "images-only", (frozenset({"digest"}), False))
    failed = SimpleNamespace(candidate_raw_sha256="with-originals", attempt_id="a-1")
    sent_none = {"physical_attempt_id": "a-1", "provider_not_dispatched": True}  # a refusal proving nothing went
    for failure in ({"model_input": "limit_exceeded"}, {"provider_code": "input_requirements_unmet"},
                    {"provider_code": "remote_media_unconfirmed"},
                    {"provider_code": "unsupported_input", "refused_input": "digest"}):
        found = vision_routing.model_input_refusal({"_last_llm_failure": {**sent_none, **failure}}, failed)
        assert found["model_input"] is True and found["status"] is None and found["code"]
        assert found["refused_input"] == failure.get("refused_input", "")
        # The same words without that proof (an upload or create whose answer is unknown) are no refusal to act on.
        assert vision_routing.model_input_refusal({"_last_llm_failure": {**sent_none, **failure,
                                                                         "provider_not_dispatched": False}}, failed) is None
    for failure, candidate in (({**sent_none, "physical_attempt_id": "a-0", "model_input": "limit_exceeded"}, failed),
                               ({**sent_none, "provider_code": "invalid_request"}, failed),
                               ({"physical_attempt_id": "a-1", "provider_code": "input_requirements_unmet"}, failed),
                               ({**sent_none, "model_input": "limit_exceeded"},
                                SimpleNamespace(candidate_raw_sha256="unknown", attempt_id="a-1")),
                               ({**sent_none, "model_input": "limit_exceeded"},
                                SimpleNamespace(candidate_raw_sha256="images-only", attempt_id="a-1"))):
        assert vision_routing.model_input_refusal({"_last_llm_failure": failure}, candidate) is None


def test_withdrawn_consent_earns_its_own_released_attempt_one_retry_with_pictures_alone(monkeypatch):
    """No original travelled, so the retry withholds nothing by itself: its projection reads the consent again."""
    from ouroboros import vision_routing
    from ouroboros.tools import vision_media

    parts = {"cut": {"kind": "image", "bytes": "claudexor|fixture", "image_digest": "cut"}}
    failure = {"physical_attempt_id": "a-1", "provider_not_dispatched": True, "provider_code": "remote_media_unconfirmed"}
    usage = {vision_media._PROJECTED_KEY: {"parts": parts}, "_last_llm_failure": failure}
    monkeypatch.setitem(vision_routing._CANDIDATE_IMAGES, "pictures", (frozenset({"cut"}), False))
    failed = SimpleNamespace(candidate_raw_sha256="pictures", attempt_id="a-1", state="released")
    found = vision_routing.model_input_refusal(usage, failed)
    assert (found["code"], found["status"], found["model_input"]) == ("remote_media_unconfirmed", None, True)
    for changed, candidate in (({"physical_attempt_id": "a-0"}, failed), ({"provider_not_dispatched": False}, failed),
                               ({"provider_code": "input_requirements_unmet"}, failed)):
        assert vision_routing.model_input_refusal({**usage, "_last_llm_failure": {**failure, **changed}}, candidate) is None
    assert vision_media.withhold_refused(usage, "why", carried=True) == []


def test_a_turn_is_bound_to_the_engine_that_proved_its_file_and_never_to_the_one_replaced_during_the_wait(monkeypatch):
    """The connection's name can reach another engine (another store) while its first one is silent on the catalog. The
    first held nothing of this conversation: the second proves the file itself and the turn begins there."""
    monkeypatch.setattr(transport.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0)
    engines = []
    for store in ("store-1", "store-2"):
        engine = serve(SimpleNamespace(operations=lambda **_kw: OPS, close=lambda: None, store_identity=store, engine_ref={
            "kind": "remote", "connection": "vps", "ssh_host": "host", "engine_home": "/engine", "store": store}))
        engines.append(engine)
    proves = engines[0]._request

    def silent(method, path, *, timeout_sec):
        if "/models?" in path:
            raise ClaudexorUnavailable("daemon_unreachable", "offline", observation_timeout=True)
        return proves(method, path, timeout_sec=timeout_sec)

    engines[0]._request, reached = silent, iter(engines)
    monkeypatch.setattr(transport, "metadata_gateway", lambda *_args, **_kw: next(reached))
    payload = {**_payload(_user(_audio())), "inputRequirements": {"modalities": ["audio"]}}
    slot = transport.ModelTurnState()
    call = transport._ModelInvocation({"connection": "vps"}, payload, {"model_turn_state": slot, "timeout": 30})
    monkeypatch.setattr(call, "admit_role", lambda: None)
    call.open(SimpleNamespace(attempt_id="a-1", drive_root=None))
    assert call.gateway is engines[1] and call.input_evidence["model_input_evidence"]["blocks"] == 1
    assert slot.identity == inputs.turn_engine_identity(engines[1]) != inputs.turn_engine_identity(engines[0])
    assert engines[0].queries == [S] and engines[1].queries == [S, M]
