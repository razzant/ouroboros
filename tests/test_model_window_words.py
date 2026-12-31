"""The window a model's server states reaches a person before Start: on its row, with the numbers the budget holds."""
import asyncio
import pathlib
import re

import httpx
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_the_page_and_the_measuring_script_hold_the_budgets_numbers():
    from ouroboros.context_budget import MAIN_WINDOW_PROMISED, MAIN_WINDOW_STARTS
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    page = (ROOT / "web/modules/chat_model_routes.js").read_text(encoding="utf-8")
    assert f"const MAIN_WINDOW = {{ starts: {MAIN_WINDOW_STARTS}, works: {MAIN_WINDOW_PROMISED} }};" in page
    script = (ROOT / "scripts/nano_reference_capacity.py").read_text(encoding="utf-8")
    assert int(re.search(r"^WINDOW = ([\d_]+)$", script, re.M).group(1)) == MAIN_WINDOW_PROMISED == SETTINGS_DEFAULTS["LOCAL_MODEL_CONTEXT_LENGTH"]


@pytest.mark.parametrize("stated, window", [
    ({"max_model_len": 32768}, 32768), ({"meta": {"n_ctx": 16384}}, 16384), ({"context_length": 131072}, 131072), ({}, None)])
def test_a_servers_model_list_keeps_the_window_it_states(stated, window):
    from ouroboros.gateway import models

    listing = {"data": [{"id": "qwen3-32b", **stated}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=listing))

    async def read():
        async with httpx.AsyncClient(transport=transport) as client:
            return await models._fetch_openai_compatible_model_catalog(client, "openai-compatible", "Server", "", "http://10.0.0.5:8000/v1")

    [row] = asyncio.run(read())
    assert row.get("context_window") == window and row["value"] == "openai-compatible::qwen3-32b"
