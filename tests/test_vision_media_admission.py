"""Web acceptance, the conversation worker, and the ordinary HTTP send on synthetic media."""
from __future__ import annotations

import json

import pytest

from tests._openrouter_wire import isolated as isolated  # noqa: F401
from tests._vision_media_fixtures import (
    GEMINI, MP4, OGG, OTHER, PDF, PNG, _ALL, _catalog, _media_parts, accepted_message, originals, prepared_turn)
from tests._vision_media_fixtures import chat as chat


@pytest.mark.parametrize("changed", ["none", "model", "account"])
def test_send_pins_the_accepted_recipient_before_the_carrier_prepares_it(chat, monkeypatch, changed):
    from ouroboros.context import build_user_content
    from ouroboros.tools.vision_media import ADMITTED_ROUTE_KEY

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    files = [("pixel.png", PNG), ("clip.mp4", MP4), ("voice.ogg", OGG), ("scan.pdf", PDF)]
    message = accepted_message(chat.data, monkeypatch, "media-task", files)
    if changed == "model":
        monkeypatch.setenv("OUROBOROS_MODEL", OTHER)
    elif changed == "account":
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-new-account-key")
    task = prepared_turn(chat.data, "media-task", message)
    model = OTHER if changed == "model" else GEMINI
    request, body = chat.wire(chat.send(build_user_content(task), model=model), model=model)
    assert originals(body) == ([MP4, OGG, PDF] if changed == "none" else [])
    assert json.dumps(body).count('"type": "image_url"') == 1 and "Files?" in json.dumps(body)
    assert task["metadata"][ADMITTED_ROUTE_KEY] == message["accepted_source_row"][ADMITTED_ROUTE_KEY]
    assert not any(k in request.content for k in (b"_media_send_recipient", b"_attachment_route"))


def test_another_named_connection_with_the_same_model_endpoint_and_key_gets_no_original(chat, monkeypatch):
    from ouroboros.context import build_user_content
    from ouroboros.provider_models import CONNECTIONS_KEY

    a, b = [f"openrouter@{name}::google/gemini-fixture" for name in ("first", "second")]
    monkeypatch.setenv(CONNECTIONS_KEY, json.dumps([
        {"kind": "openrouter", "name": name, "api_key": "same-fixture-key"} for name in ("first", "second")]))
    monkeypatch.setenv("OUROBOROS_MODEL", a)
    _catalog(_ALL)
    message = accepted_message(chat.data, monkeypatch, "media-task", [("clip.mp4", MP4)])
    content = build_user_content(prepared_turn(chat.data, "media-task", message))
    _, displaced = chat.wire(chat.send(content, model=b), model=b)
    _, same = chat.wire(chat.send(content, model=a), model=a)
    assert not originals(displaced) and originals(same) == [MP4]


def test_opening_an_old_attachment_without_an_accepted_recipient_does_not_grant_one(chat, monkeypatch):
    from ouroboros.context import build_user_content

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL)
    message = accepted_message(chat.data, monkeypatch, "media-task", [("clip.mp4", MP4)])
    message["task_metadata"].pop("_attachment_route", None)
    task = prepared_turn(chat.data, "media-task", message)
    _, body = chat.wire(chat.send(build_user_content(task)))
    assert not originals(body) and "no route was confirmed" in json.dumps(body)


def test_manifest_media_after_the_image_limit_still_reaches_the_chosen_model(chat, monkeypatch):
    from ouroboros.context import build_user_content
    from ouroboros import context_budget

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    monkeypatch.setattr(context_budget, "MAX_LIVE_IMAGE_BLOCKS", 1)
    _catalog(_ALL)
    message = accepted_message(chat.data, monkeypatch, "media-task", [("p1.png", PNG), ("p2.png", PNG), ("scan.pdf", PDF)])
    task = prepared_turn(chat.data, "media-task", message)
    _, body = chat.wire(chat.send(build_user_content(task)))
    assert originals(body) == [PDF] and len(_media_parts(body)) == 2


def test_the_wire_withholds_an_original_if_the_connection_changed_after_projection(chat, monkeypatch):
    from ouroboros.context import build_user_content

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL)
    message = accepted_message(chat.data, monkeypatch, "media-task", [("clip.mp4", MP4)])
    task = prepared_turn(chat.data, "media-task", message)
    prepared = chat.send(build_user_content(task))
    assert originals({"messages": prepared}) == [MP4]
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-new-account-key")
    _, body = chat.wire(prepared)
    assert not originals(body) and "connection changed" in json.dumps(body)
