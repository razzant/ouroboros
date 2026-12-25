"""Synthetic media originals, a route-scoped catalog and the ordinary web Send of a file, shared by the native media
tests (``tools/vision_media``). Every byte is an inert marker; every receiver is an in-memory double."""
from __future__ import annotations

import base64
import json
import struct
from types import SimpleNamespace

import pytest

from tests._openrouter_wire import _keepalive_wire, _peer
from tests._web_chat import _send_web, _web_bridge

MP4 = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00\x00\x00\x08free" + bytes(range(256)) * 4
OGG = b"OggS\x00\x02" + bytes(range(200))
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
    """The bytes a content part carries, decoded as a receiver decodes them."""
    if part["type"] == "input_audio":
        return base64.b64decode(part["input_audio"]["data"])
    url = part["video_url"]["url"] if part["type"] == "video_url" else part["file"]["file_data"]
    return base64.b64decode(url.split(";base64,", 1)[1])


def _media_parts(body: dict) -> list:
    return [part for message in body["messages"] if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") != "text"]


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


def _turn(model=GEMINI, *, use_local=False, role="main", source=None, waited=None, choice=None):
    """The route state a turn carries: the primary it opened on, whose choice it is, and an owner's wait choice."""
    return SimpleNamespace(primary_route={"model": model, "use_local": use_local, "role": role},
                           task_route_source=source, model_wait_context=SimpleNamespace(overrides=waited or {}),
                           route_choice=choice)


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
    sent: list = []
    _keepalive_wire(monkeypatch, _peer(sent))

    def message(*files, words="When does the tone start?", turn="owner's"):
        """Materialize a staged input with its already recorded recipient; None means no recorded recipient."""
        refs = [store_upload(raw, name, data_dir=data)[1] for name, raw in files]
        manifest = stage_task_attachments(data, "media-task", staging_specs(refs, data))
        assert all(row["status"] == "staged" for row in manifest)
        return build_user_content({"text": words, "id": "media-task", "drive_root": data,
                                   "attachment_images": manifest,
                                   "metadata": {"_attachment_route": _fixture_route(turn)}})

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
    from ouroboros.tools.vision_media import chosen_media_route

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
    from ouroboros.tools.vision_media import recipient_witnesses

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
    return [_carried(part) for part in _media_parts(body) if part["type"] in ("video_url", "input_audio", "file")]
