"""``docs/examples/card_object`` without a browser: what the example's own server answers, whoever asks it.

The widgets check a card's numbers before they ask (web/tests/widget_card_example.test.js); the server checks them
again, because an address can be typed by hand. A real engine opens the exhibits in tests/test_card_object_browser.py.
"""
from __future__ import annotations

import importlib.util
import json
from html import unescape
from pathlib import Path
from urllib.parse import urlencode

import pytest
from starlette.requests import Request

PLUGIN = Path(__file__).resolve().parents[1] / "docs/examples/card_object/plugin.py"
NOT_A_NUMBER = "Nothing to open: the exhibit's number or version is not a whole number."


@pytest.fixture(scope="module")
def museum():
    spec = importlib.util.spec_from_file_location("card_object_example", PLUGIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _asked(route, **query):
    answer = route(Request({"type": "http", "method": "GET", "path": "/", "headers": [],
                            "query_string": urlencode(query).encode()}))
    return answer.status_code, answer.body.decode("utf-8")


@pytest.mark.parametrize("wrong", ["", "seven", "7.5", "[7]", "null"])
def test_a_number_that_is_not_whole_is_refused_in_words(museum, wrong):
    for query in ({"exhibit": wrong}, {"exhibit": wrong, "version": 3}, {"exhibit": 7, "version": wrong}):
        status, body = _asked(museum.exhibit, **query)
        assert (status, json.loads(body)) == (400, {"error": NOT_A_NUMBER}), query
        status, page = _asked(museum.page, **query)
        assert status == 400 and f"<p>{NOT_A_NUMBER}</p>" in unescape(page), query


def test_a_number_that_is_whole_opens_its_exhibit(museum):
    status, body = _asked(museum.exhibit, exhibit=7, version=3)
    assert status == 200 and json.loads(body)["name"] == "Brass astrolabe"
    status, page = _asked(museum.page, exhibit=7)
    assert status == 200 and "Brass astrolabe, version 3" in page
    assert _asked(museum.exhibit)[0] == 400  # no number at all
