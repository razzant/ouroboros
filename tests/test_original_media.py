"""What an original's own bytes prove it is (``chat_uploads.original_media``), the one reader every send, staging and
ingress decision asks: a WebM declares in its Tracks whether it holds sound alone, read as Claudexor reads it
(``audio-media.ts``); an AVI or Matroska container keeps its upload's ``file`` view; a name never decides."""
import base64
from pathlib import Path

import pytest

from ouroboros import chat_uploads
from ouroboros.chat_uploads import matroska_track_kinds, original_media
from tests._openrouter_wire import isolated as isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import chat as chat

EBML, SEGMENT, TRACKS, CLUSTER, INFO = b"\x1a\x45\xdf\xa3", b"\x18\x53\x80\x67", b"\x16\x54\xae\x6b", b"\x1f\x43\xb6\x75", b"\x15\x49\xa9\x66"
UNKNOWN = b"\x01\xff\xff\xff\xff\xff\xff\xff"  # an all-ones size: a live recording's segment


def _el(name: bytes, *children: bytes, unknown: bool = False) -> bytes:
    body = b"".join(children)
    return name + (UNKNOWN if unknown else b"\x01" + len(body).to_bytes(7, "big")) + body


def _header(doc: bytes, *, unknown: bool = False) -> bytes:
    return _el(EBML, _el(b"\x42\x82", doc), unknown=unknown)


def _file(doc: bytes, *children: bytes) -> bytes:
    return _header(doc) + _el(SEGMENT, *children, unknown=True)


def _tracks(*kinds: int) -> bytes:
    return _el(TRACKS, *(_el(b"\xae", _el(b"\x83", bytes([kind]))) for kind in kinds))


INFO_EL = _el(INFO, _el(b"\x2a\xd7\xb1", b"\x0f\x42\x40"))
CLUSTER_EL = _el(CLUSTER, _el(b"\xe7", b"\x00"))
VOICE, FILM = _file(b"webm", INFO_EL, _tracks(2), CLUSTER_EL), _file(b"webm", INFO_EL, _tracks(1, 2), CLUSTER_EL)
AVI = b"RIFF\x24\x00\x00\x00AVI LIST" + bytes(range(64))


def test_the_tracks_a_webm_declares_before_its_first_cluster():
    assert matroska_track_kinds(VOICE) == {"audio": True, "video": False}
    assert matroska_track_kinds(FILM) == {"audio": True, "video": True}
    assert matroska_track_kinds(_file(b"webm", _tracks(1))) == {"audio": False, "video": True}
    assert matroska_track_kinds(_file(b"webm", _tracks(17))) == {"audio": False, "video": False}
    seek = _el(b"\x11\x4d\x9b\x74", _el(b"\x4d\xbb", _el(b"\x53\xab", TRACKS)))  # elements ahead are skipped by size
    assert matroska_track_kinds(_file(b"webm", seek, _el(b"\xec", bytes(10)), INFO_EL, _tracks(2))) == {
        "audio": True, "video": False}
    assert matroska_track_kinds(_header(b"webm") + _el(SEGMENT, INFO_EL, _tracks(2, 1))) == {"audio": True, "video": True}


@pytest.mark.parametrize("name, prefix", [
    ("empty", b""),
    ("WAV", b"RIFF\x04\x00\x00\x00WAVE"),
    ("Tracks cut off", VOICE[:VOICE.index(CLUSTER) - 1]),
    ("header only", _header(b"webm")),
    ("cluster before Tracks", _file(b"webm", CLUSTER_EL, _tracks(2))),
    ("unknown-size element before Tracks", _file(b"webm", _el(INFO, unknown=True), _tracks(2))),
    ("no Tracks before the end", _file(b"webm", INFO_EL)),
    ("header of unknown size", _header(b"webm", unknown=True) + _el(SEGMENT, _tracks(2))),
    ("no segment after the header", _header(b"webm") + CLUSTER_EL),
    ("malformed size", _header(b"webm") + SEGMENT + b"\x00"),
    ("entry overruns Tracks", _file(b"webm", _el(TRACKS, b"\xae\x85\x83\x81\x02"))),
])
def test_an_incomplete_or_foreign_prefix_declares_nothing_rather_than_a_guess(name, prefix):
    assert matroska_track_kinds(prefix) is None, name


@pytest.mark.parametrize("raw, name, expected", [
    (VOICE, "voice.webm", ("audio/webm", "audio", False)),
    (VOICE, "voice.mkv", ("audio/webm", "audio", False)),  # the name never decides
    (FILM, "film.weba", ("video/webm", "video", False)),
    (_file(b"webm", INFO_EL), "voice.webm", ("video/webm", "video", False)),  # no complete Tracks: it stays video
    (_file(b"matroska", INFO_EL, _tracks(2), CLUSTER_EL), "song.mkv", ("audio/x-matroska", "audio", True)),
    (_file(b"matroska", INFO_EL, _tracks(1, 2), CLUSTER_EL), "song.mka", ("video/x-matroska", "video", True)),
    (AVI, "clip.mp4", ("video/x-msvideo", "video", True)),
    (b"%PDF-1.7\n", "scan.bin", ("application/pdf", "file", False)),
    (b"plain words", "voice.webm", ("", "", False)),
])
def test_an_original_is_what_its_own_bytes_prove(raw, name, expected):
    assert original_media(raw, name) == expected


def test_an_upload_keeps_its_public_view_and_its_stored_bytes_are_read_only_as_its_ref_witnessed(tmp_path):
    for raw, name, view in ((VOICE, "voice.webm", ("video/webm", "video")),
                            (AVI, "clip.avi", ("application/octet-stream", "file")),
                            (_file(b"matroska", INFO_EL, _tracks(2), CLUSTER_EL), "song.mka",
                             ("application/octet-stream", "file"))):
        path, ref = chat_uploads.store_upload(raw, name, data_dir=tmp_path)
        assert (ref["mime"], ref["kind"]) == view, name  # what the chat shows is unchanged
        assert chat_uploads.stored_original(ref, tmp_path) == original_media(raw, name), name
    path.write_bytes(raw + b"!")  # rewritten after its ref measured it: proves nothing
    assert chat_uploads.stored_original(ref, tmp_path) == ("", "", False)
    for forged in ({**ref, "upload": "../" + ref["upload"]}, {**ref, "upload": ""}, "not a ref"):
        assert chat_uploads.stored_original(forged, tmp_path) == ("", "", False)


def test_a_voice_webm_goes_as_audio_and_a_film_webm_as_video_in_every_reader(tmp_path):
    from ouroboros.tools import vision_media

    for raw, name, mime, kind in ((VOICE, "voice.webm", "audio/webm", "audio"), (FILM, "film.webm", "video/webm", "video")):
        path = tmp_path / name
        path.write_bytes(raw)
        ref = vision_media.attachment_reference(path, name)[vision_media.MEDIA_REF_KEY]
        assert (ref["mime"], ref["kind"], "unsent" in ref) == (mime, kind, False), name
        assert vision_media.media_kind(raw, name) == (mime, kind)
    assert vision_media.media_part(VOICE, "audio/webm", "audio", "voice.webm") == {
        "type": "input_audio", "input_audio": {"data": base64.b64encode(VOICE).decode("ascii"), "format": "webm"}}
    assert vision_media.media_kind(AVI, "clip.avi") == ("", "")  # a container is no original a request carries


def test_only_audio_webm_is_admitted_by_the_responses_audio_wire(chat, monkeypatch):
    from ouroboros.llm import LLMClient
    from tests._vision_media_fixtures import _carried, _media_parts, _turn, official

    model, _, sent = official(monkeypatch, "OpenAI Responses")
    content = chat.message(("voice.webm", VOICE), ("film.webm", FILM), turn=_turn(model))
    LLMClient().chat(chat.send(content, model), model, max_tokens=16)
    [voice] = [p for p in _media_parts(sent[-1].body) if p.get("type") == "input_audio"]
    assert voice["audio_url"].startswith("data:audio/webm;base64,") and _carried(voice) == VOICE
    assert "no form for it" in sent[-1].content.decode()


def test_webm_staging_drives_engine_admission_without_changing_a_retained_import(tmp_path):
    from types import SimpleNamespace

    from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments
    from ouroboros.delegate_documents import attach_selected_documents
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from tests._delegate_documents_shared import DocumentEngine

    voice, film = tmp_path / "voice.webm", tmp_path / "film.webm"
    voice.write_bytes(VOICE)
    film.write_bytes(FILM)
    rows = stage_task_attachments(tmp_path, "webm-media", [str(voice), str(film)])
    assert [(r["mime"], r["is_image"]) for r in rows] == [("audio/webm", False), ("video/webm", False)]
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="webm-media",
                          task_contract=attachment_manifest_projection(tmp_path, "webm-media", rows))
    engine = DocumentEngine(mimes=("audio/webm",))
    start = attach_selected_documents(ctx, engine, "some-route", ["attachments/voice.webm"])
    assert start.request == {"attachments": [{"resourceId": "res_1"}]}
    assert [(b["kind"], b["mime"]) for _, _, b in engine.of("import") if "content" in b] == [("file", "audio/webm")]
    assert [body for _, _, body in engine.of("put")] == [VOICE]
    with pytest.raises(ClaudexorUnavailable, match="video/webm") as exc:
        attach_selected_documents(ctx, engine, "some-route", ["attachments/film.webm"])
    assert exc.value.code == "document_route_unsupported" and len(engine.of("put")) == 1

    [old] = stage_task_attachments(tmp_path, "old-webm-media", [str(voice)])
    old["mime"] = "video/webm"  # manifest kept by the preceding installation
    old_ctx = SimpleNamespace(drive_root=tmp_path, task_id="old-webm-media",
                              task_contract=attachment_manifest_projection(tmp_path, "old-webm-media", [old]))
    old_engine = DocumentEngine(mimes=("video/webm",))
    path = ["attachments/voice.webm"]
    old_first = attach_selected_documents(old_ctx, old_engine, "some-route", path)
    Path(old["abs_path"]).unlink()  # old replay uses its import key before touching the staged source
    old_second = attach_selected_documents(old_ctx, old_engine, "some-route", path)
    first_call, *replays = old_engine.of("import")
    assert first_call[2]["mime"] == "video/webm" and "content" in first_call[2]
    assert all(key == first_call[1] and body["mime"] == "video/webm" and "content" not in body for _, key, body in replays)
    assert old_first.request == old_second.request and len(old_engine.of("put")) == 1


@pytest.mark.parametrize("raw, mime", [
    (VOICE, "audio/webm"), (FILM, "video/webm"),
    (_file(b"webm", _el(b"\xec", bytes(chat_uploads.ORIGINAL_SCAN_BYTES // 2)), _tracks(2), CLUSTER_EL), "audio/webm"),
    (_file(b"webm", _el(b"\xec", bytes(chat_uploads.ORIGINAL_SCAN_BYTES)), _tracks(2), CLUSTER_EL), "video/webm"),
], ids=["voice", "film", "tracks_within_the_scan", "tracks_beyond_the_scan"])
def test_staging_and_a_quote_declare_one_upload_alike_by_one_bounded_scan(tmp_path, raw, mime):
    """Its chat view stays video. Tracks the scan does not reach are not guessed."""
    from ouroboros.artifacts import stage_task_attachments

    _path, ref = chat_uploads.store_upload(raw, "talk.webm", data_dir=tmp_path)
    assert (ref["mime"], ref["kind"]) == ("video/webm", "video")
    [attached] = stage_task_attachments(tmp_path, "asked", chat_uploads.staging_specs([ref], tmp_path))
    [quoted] = chat_uploads.quoted_inputs(tmp_path, [ref])
    assert attached["relpath"] == quoted["relpath"]
    for row in (attached, quoted):
        assert (row["status"], row["mime"], row["is_image"]) == ("staged", mime, False)


@pytest.mark.parametrize("kept", ["audio/webm", "video/webm"])
def test_a_quote_of_a_file_the_task_holds_keeps_that_rows_mime(tmp_path, kept):
    """The MIME of a kept row keys its saved import, also one written before sound was told apart."""
    from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments
    from ouroboros.delegate_documents import select_inputs
    from ouroboros.owner_continue import declared_inputs

    _path, ref = chat_uploads.store_upload(VOICE, "talk.webm", data_dir=tmp_path)
    [row] = stage_task_attachments(tmp_path, "asked", chat_uploads.staging_specs([ref], tmp_path))
    row["mime"] = kept
    result = {"task_contract": attachment_manifest_projection(tmp_path, "asked", [row])}
    rows = declared_inputs("asked", result, {"drives": (tmp_path,), "attached": [], "quoted": [ref]})
    assert [(item["relpath"], item["mime"]) for item in rows] == [(row["relpath"], kept)] * 2
    assert len(select_inputs(rows, [row["relpath"]])) == 1
    [other] = chat_uploads.quoted_inputs(tmp_path, [ref], [{**row, "sha256": "0" * 64}])
    assert other["mime"] == "audio/webm"  # a row of other bytes under that name says nothing of this file
