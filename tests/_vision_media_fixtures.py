"""Synthetic media originals, a route-scoped catalog, the official OpenAI and Anthropic receivers and the ordinary web
Send of a file, shared by the native media tests (``tools/vision_media``). Every byte is an inert marker; every
receiver is an in-memory double."""
from __future__ import annotations

import base64
import hashlib
import json
import struct
from types import SimpleNamespace

import pytest

from tests._openrouter_wire import _COMPLETION, _keepalive_wire, _peer
from tests._web_chat import _send_web, _web_bridge

MP4 = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00\x00\x00\x08free" + bytes(range(256)) * 4
OGG = b"OggS\x00\x02" + bytes(range(200))
MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + bytes(range(200))
M4A = b"\x00\x00\x00\x18ftypM4A \x00\x00\x02\x00M4A isom" + bytes(range(200))
FLAC = b"fLaC\x00\x00\x00\x22" + bytes(range(200))
AAC = b"\xff\xf1\x50\x80" + bytes(range(200))
WEBM = b"\x1aE\xdf\xa3\x9fB\x86\x81\x01B\xf7\x81\x01B\x82\x84webm" + bytes(range(200))
PDF = b"%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n"
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII=")
FIXTURE = "openai-compatible::vision-fixture"
GEMINI = "openrouter::google/gemini-fixture"
SUBSCRIPTION = "claudexor::fixture=gpt-fixture"


def _wav() -> bytes:
    pcm = b"\x00\x00" * 800
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


def _carried(part: dict) -> bytes:
    """The bytes a content part carries, in Chat's form or a wire's own, decoded as a receiver decodes them."""
    inner = part.get(part["type"]) or part.get("source") or part
    said = next(inner[key] for key in ("data", "url", "file_data", "audio_url") if key in inner)
    return base64.b64decode(said.split(";base64,", 1)[-1])


def _media_parts(body: dict) -> list:
    return [part for message in body.get("messages") or body["input"] if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") not in ("text", "input_text", "output_text")]


_OR = "https://openrouter.ai/api/v1"
_GATEWAY = "https://compatible.invalid/v1"
_ALL = ["text", "image", "file", "audio", "video"]


def _catalog(modalities, *models, provider="openrouter", base_url=_OR, api_key=""):
    """One route's catalog statement (a later one replaces it), listing ``models`` (default: the lead's)."""
    from ouroboros.vision_routing import record_catalog_image_input

    rows = [{"id": model, "architecture": {"input_modalities": modalities}}
            for model in models or ("google/gemini-fixture",)]
    record_catalog_image_input(provider, base_url, rows, api_key=api_key,
                               source="OpenRouter /models" if provider == "openrouter" else "the gateway's /models")


def _public(monkeypatch, **entries):
    """The public model catalog (``pricing_catalog``) stating ``entries``; without any, unreadable."""
    from ouroboros import pricing_catalog as catalog
    from ouroboros.utils import utc_now_iso

    raw = json.dumps(entries)

    def fetch():
        if not entries:
            raise OSError("the public catalog is not read in this test")
        return catalog._decode({"url": catalog.CATALOG_URL, "content": raw, "fetched_at": utc_now_iso(),
                                "sha256": hashlib.sha256(raw.encode()).hexdigest()})

    monkeypatch.setattr(catalog, "_fetch_catalog", fetch)
    catalog._cache_path(None).unlink(missing_ok=True)
    catalog._retry_after.clear()


# The official wires: the model id and address each is reached at, and what the public catalog states of that model.
CLAUDE, GPT, VOICE = "claude-fixture", "gpt-fixture", "gpt-voice-fixture"
ASTRA = "gpt-6.3-astra"
WIRES = {"Anthropic Messages": (f"anthropic::{CLAUDE}", "https://api.anthropic.com/v1/messages"),
         "OpenAI Responses": (f"openai::{ASTRA}", "https://api.openai.com/v1/responses"),
         "OpenAI Chat Completions": (f"openai::{VOICE}", "https://api.openai.com/v1/chat/completions")}
STATED = {CLAUDE: {"litellm_provider": "anthropic", "mode": "chat", "supports_vision": True},
          GPT: {"litellm_provider": "openai", "mode": "chat", "supports_vision": True, "supports_audio_input": True,
                "supported_endpoints": ["/v1/chat/completions", "/v1/responses"]},
          VOICE: {"litellm_provider": "openai", "mode": "chat", "supports_vision": True, "supports_audio_input": True,
                  "supports_audio_output": True}}


def official(monkeypatch, wire, *, redirect=False):
    """``(model, url, sent)`` of one official wire, its synthetic key, its model as the public catalog states it and a
    receiver that answers in that API's shape (``redirect``: points elsewhere instead) and records each request."""
    import httpx
    import requests

    sent: list = []
    replies = {"/v1/messages": {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                                "usage": {"input_tokens": 1, "output_tokens": 1}},
               "/v1/responses": {"id": "r", "object": "response", "status": "completed", "model": ASTRA, "output": [{
                   "id": "m", "type": "message", "role": "assistant", "status": "completed",
                   "content": [{"type": "output_text", "text": "ok", "annotations": []}]}],
                   "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}},
               "/v1/chat/completions": _COMPLETION}
    elsewhere = {"Location": "https://elsewhere.example/v1"}

    def record(url, headers, content):
        sent.append(SimpleNamespace(url=str(url), headers=headers, content=content, body=json.loads(content)))

    def openai_peer(request):
        record(request.url, request.headers, request.content)
        return httpx.Response(307, headers=elsewhere) if redirect else httpx.Response(200, json=replies[request.url.path])

    def anthropic_peer(_adapter, request, **_kwargs):
        record(request.url, request.headers, request.body)
        reply = requests.models.Response()
        reply.request, reply.url, reply.status_code, reply.reason = request, request.url, 307 if redirect else 200, "Said"
        reply.headers.update(elsewhere if redirect else {})
        reply._content, reply._content_consumed = b"" if redirect else json.dumps(replies["/v1/messages"]).encode(), True
        return reply

    _keepalive_wire(monkeypatch, openai_peer)
    monkeypatch.setattr("requests.adapters.HTTPAdapter.send", anthropic_peer)
    for key, value in {"OPENAI_API_KEY": "dummy-openai-key", "ANTHROPIC_API_KEY": "dummy-anthropic-key",
                       "OPENAI_API_SURFACE": "responses" if wire == "OpenAI Responses" else ""}.items():
        monkeypatch.setenv(key, value)
    _public(monkeypatch, **STATED)
    return (*WIRES[wire], sent)


# An original each official wire has no form for, and the formats its refusal names instead.
_RESPONSES_TAKES = "application/pdf, audio/wav, audio/mpeg, audio/mp4, audio/ogg, audio/webm"
NO_FORM = [("Anthropic Messages", "voice.mp3", MP3, "application/pdf"),
           ("OpenAI Responses", "clip.mp4", MP4, _RESPONSES_TAKES),
           ("OpenAI Responses", "voice.webm", WEBM, _RESPONSES_TAKES),  # a container we read as a video, never as sound
           ("OpenAI Responses", "voice.flac", FLAC, _RESPONSES_TAKES),
           ("OpenAI Responses", "voice.aac", AAC, _RESPONSES_TAKES),
           ("OpenAI Chat Completions", "voice.ogg", OGG, "application/pdf, audio/wav, audio/mpeg"),
           ("OpenAI Chat Completions", "clip.mp4", MP4, "application/pdf, audio/wav, audio/mpeg")]
no_form = pytest.mark.parametrize("wire,name,raw,takes", NO_FORM, ids=[f"{w.split()[-1]}-{n}" for w, n, _r, _t in NO_FORM])


def _turn(model=GEMINI, *, use_local=False, role="main", source=None, waited=None, choice=None):
    """The route state a turn carries: the primary it opened on, whose choice it is, and an owner's wait choice."""
    return SimpleNamespace(primary_route={"model": model, "use_local": use_local, "role": role},
                           task_route_source=source, model_wait_context=SimpleNamespace(overrides=waited or {}),
                           route_choice=choice)


def viewed(folder, model=GEMINI, *cuts):
    """``(each picture's bytes, the two rows)`` of one ``view_media`` call that read a local picture for each of
    ``cuts``: ``{"owner": True}`` leaves beside it the record of a frame of the owner's file, ``{}`` is a plain read."""
    from PIL import Image

    from ouroboros.tools.view_media import CUT_RECORD, TOOL_MEDIA_REFS_KEY, _fresh_reference
    from ouroboros.tools.vision_media import MEDIA_MAX_BYTES, MEDIA_REF_KEY
    from ouroboros.tools.vision_media_recipient import media_route_key

    raws, refs = [], []
    for index, facts in enumerate(cuts or ({},)):
        path = folder / f"cut-{index}" / "frame.png"
        path.parent.mkdir()
        Image.new("RGB", (12, 24 + index), "turquoise").save(path)
        if facts:
            (path.parent / CUT_RECORD).write_text(json.dumps({
                "source_path": "clip.mp4", "source_sha256": "0" * 64, "owner_file": facts["owner"], "frames": [
                    {"file": path.name, "pts_sec": 0.0, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]}))
        ref = _fresh_reference(path, {"model": model, "key": media_route_key(model)}, MEDIA_MAX_BYTES)
        ref[MEDIA_REF_KEY]["tool_source"] = {"source_path": str(path), "access": "read"}
        raws.append(path.read_bytes())
        refs.append(ref)
    call = {"id": "view", "type": "function", "function": {"name": "view_media", "arguments": "{}"}}
    return raws, [{"role": "assistant", "content": None, "tool_calls": [call]},
                  {"role": "tool", "tool_call_id": "view", "content": "Prepared picture.", TOOL_MEDIA_REFS_KEY: refs}]


@pytest.fixture
def chat(isolated, monkeypatch):
    """One owner message with attachments, from the upload store to the receiver's HTTP request."""
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import staging_specs, store_upload
    from ouroboros.context import build_user_content
    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import _prepare_main_messages

    data = isolated / "data"
    data.mkdir()
    for key, value in {"OUROBOROS_DATA_DIR": str(data), "OPENROUTER_API_KEY": "dummy-key",
                       "OUROBOROS_MODEL_VISION": ""}.items():
        monkeypatch.setenv(key, value)
    for key in ("OPENAI_CUSTOM_HEADERS", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):  # the SDK's own identity environment
        monkeypatch.delenv(key, raising=False)
    _public(monkeypatch)
    sent: list = []
    _keepalive_wire(monkeypatch, _peer(sent))

    def message(*files, words="When does the tone start?", turn="owner's", facts=None):
        """Materialize a staged input with its already recorded recipient; None means no recorded recipient.
        ``facts`` receives what the assembly says of each file (``attachment_access.note_files``)."""
        refs = [store_upload(raw, name, data_dir=data)[1] for name, raw in files]
        manifest = stage_task_attachments(data, "media-task", staging_specs(refs, data))
        assert all(row["status"] == "staged" for row in manifest)
        return build_user_content({"text": words, "id": "media-task", "drive_root": data,
                                   "attachment_images": manifest,
                                   "metadata": {"_attachment_route": _fixture_route(turn)}}, attachment_facts=facts)

    def send(content, model=GEMINI, use_local=False, account=None):
        return _prepare_main_messages([{"role": "user", "content": content}], model=model, llm=LLMClient(),
                                      accumulated_usage={}, drive_root=data, task_id="media-task",
                                      event_queue=None, use_local=use_local, model_account_override=account)

    def wire(prepared, model=GEMINI):
        LLMClient().chat(messages=prepared, model=model, max_tokens=16)
        request = sent.pop()
        return request, json.loads(request.content)

    return SimpleNamespace(message=message, send=send, wire=wire, data=data, sent=sent)


def _fixture_route(turn):
    from ouroboros.route_choice import follows, live_reader
    from ouroboros.tools.vision_media_recipient import chosen_media_route

    if turn is None or getattr(turn, "task_route_source", None) == "switch_model":
        return None
    if turn == "owner's":
        turn = _turn()
    selected = turn.model_wait_context.overrides.get("main") or turn.primary_route
    choice = {"kind": "main"} if follows(turn.route_choice) else {"kind": "model", **selected}
    return chosen_media_route(choice, read=live_reader())


OTHER = "openrouter::google/gemini-fallback-fixture"


def shown_route(model):
    """What a capsule showing ``model`` returns at Send: the model and the witness ``/api/state`` publishes for it."""
    from ouroboros.tools.vision_media_recipient import recipient_witnesses

    return {"model": model, "use_local": False, "witness": recipient_witnesses([{"model": model}]).get(f"{model}|0", "")}


def accepted_message(root, monkeypatch, task_id, files, shown="main"):
    """The web Send of ``files``; ``shown`` is what its capsule showed ("main": the Main model it follows, as the
    state body named its recipient then)."""
    import os

    from ouroboros.chat_uploads import store_upload
    from ouroboros import config

    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    bridge, _echoes = _web_bridge(root, monkeypatch)
    uploads = []
    for label, raw in files:
        path, ref = store_upload(raw, label, data_dir=root)
        uploads.append({"filename": path.name, "display_name": label, "mime": ref["mime"]})
    if shown == "main":
        shown = shown_route(os.environ.get("OUROBOROS_MODEL", ""))
    _send_web(bridge, "Files?", uploads, cmid=task_id, shown=shown)
    return bridge.get_updates(0, timeout=0)[0]["message"]


def prepared_turn(root, task_id, message):
    from supervisor import worker_chat_lane as lane

    task = lane._seed_task(1, message["text"], None, None, message["task_metadata"])
    task["id"] = task_id
    lane._stamp_admitted_choice(task, root)
    return lane.prepare_conversation_task(SimpleNamespace(), task, root)


def originals(body):
    return [_carried(part) for part in _media_parts(body) if "image" not in part["type"]]


def own_vision_process(monkeypatch):
    """Vision's tracked child, run here with what a new process holds: none of its parent's context or image records
    (``vision_routing._CANDIDATE_IMAGES``), so only its validated stdout comes back. Install it once any earlier
    subprocess of the test (a page cut) is done."""
    import contextlib
    import contextvars
    import io

    from ouroboros import vision_routing
    from ouroboros.tools import shell, vision_process

    def child(argv, **_kwargs):
        out = io.StringIO()
        with monkeypatch.context() as own, contextlib.redirect_stdout(out):
            own.setattr(vision_routing, "_CANDIDATE_IMAGES", {})
            contextvars.Context().run(vision_process.child_main, argv[-1])
        return SimpleNamespace(stdout=out.getvalue(), stderr="", returncode=0)

    monkeypatch.setattr(shell, "_tracked_subprocess_run", child)
