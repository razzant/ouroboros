"""A display placeholder must never be stored as a credential.

The Settings API answers a GET with a placeholder instead of the stored secret,
so any client can post that placeholder back. Persisting it replaces the working
credential with a placeholder, and every consumer (env apply, provider catalogs,
capability probes) then sends it as an ``Authorization`` value — which is what an
OpenAI-compatible gateway rejects with "expected to start with 'sk-'".

Values here are fixtures, never real credentials.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_KINDS
from ouroboros.secret_masking import (
    MASKED_SECRET_SETTING_KEYS,
    PASSWORD_SECRET_SETTING_KEYS,
    looks_masked_mcp_secret,
    looks_masked_secret,
    looks_masked_settings_secret,
)
from tests._cases import case_folders

REAL_KEY = "sk-original-secret"
TOKEN_MASKS = ("***", "***set***", "sk-origi...")


@pytest.fixture()
def settings_client(tmp_path, monkeypatch):
    """TestClient over the real GET/POST settings endpoints with an in-memory disk."""
    import server as srv

    on_disk: Dict[str, Any] = {
        "OPENAI_COMPATIBLE_API_KEY": REAL_KEY,
        "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:4000/v1",
        "OPENROUTER_API_KEY": "sk-or-original",
        "OPENAI_API_KEY": "sk-openai-original",
        "ANTHROPIC_API_KEY": "sk-ant-original",
        "GITHUB_TOKEN": "ghp-original",
    }
    saved: Dict[str, Any] = {}

    def fake_load_settings():
        return copy.deepcopy(on_disk)

    def fake_read_view(**_):
        # The effective list is empty before the first import. The saved document stays sparse.
        return {"MCP_SERVERS": [], **fake_load_settings()}, fake_load_settings()

    def fake_save_settings(settings, *_a, **_k):
        saved.clear()
        saved.update(settings)
        on_disk.update(settings)

    gateway = srv._gateway_settings

    def provider_defaults(settings):
        return dict(settings), False, []

    # server's compatibility shim still assigns this retired module attribute.
    # Record its absence so monkeypatch removes the temporary assignment again.
    monkeypatch.setattr(gateway, "save_settings", fake_save_settings, raising=False)
    monkeypatch.setattr(gateway, "_apply_settings_to_env", lambda *a, **k: None)
    monkeypatch.setattr(gateway, "apply_runtime_provider_defaults", provider_defaults)
    monkeypatch.setattr(gateway, "_owner_read_settings_raw", fake_load_settings)
    monkeypatch.setattr(gateway, "settings_read_view", fake_read_view)
    monkeypatch.setattr(gateway, "_owner_write_settings", fake_save_settings)

    # server's compatibility wrapper copies these four globals into the gateway
    # on every request. Patch the gateway first so monkeypatch restores both
    # modules to their real functions after the fixture.
    monkeypatch.setattr(srv, "load_settings", fake_load_settings)
    monkeypatch.setattr(srv, "save_settings", fake_save_settings)
    monkeypatch.setattr(srv, "_apply_settings_to_env", lambda *a, **k: None)
    monkeypatch.setattr(srv, "apply_runtime_provider_defaults", provider_defaults)

    app = Starlette(
        routes=[
            Route("/api/settings", endpoint=srv.api_settings_get, methods=["GET"]),
            Route("/api/settings", endpoint=srv.api_settings_post, methods=["POST"]),
        ]
    )
    app.state.drive_root = tmp_path
    app.state.repo_dir = tmp_path
    with TestClient(app) as client:
        yield client, on_disk, saved


def test_get_masks_the_stored_key(settings_client):
    client, _on_disk, _saved = settings_client
    resp = client.get("/api/settings")
    assert resp.status_code == 200
    assert REAL_KEY not in resp.text
    assert looks_masked_settings_secret("OPENAI_COMPATIBLE_API_KEY", resp.json()["OPENAI_COMPATIBLE_API_KEY"])


def test_reposting_the_served_mask_keeps_the_real_key(settings_client):
    """The exact UI flow: load, then save without touching the field."""
    client, on_disk, saved = settings_client
    mask = client.get("/api/settings").json()["OPENAI_COMPATIBLE_API_KEY"]

    resp = client.post("/api/settings", json={"OPENAI_COMPATIBLE_API_KEY": mask})

    assert resp.status_code == 200, resp.text
    assert "OPENAI_COMPATIBLE_API_KEY" not in saved  # an untouched field is no choice of this save (#5044)
    assert on_disk["OPENAI_COMPATIBLE_API_KEY"] == REAL_KEY


@pytest.mark.parametrize("mask", TOKEN_MASKS)
def test_a_mask_is_never_persisted_even_with_nothing_stored(settings_client, mask):
    """Without this, an empty field turns the placeholder into the credential."""
    client, on_disk, saved = settings_client
    on_disk["OPENAI_COMPATIBLE_API_KEY"] = ""

    resp = client.post("/api/settings", json={"OPENAI_COMPATIBLE_API_KEY": mask})

    assert resp.status_code == 200, resp.text
    assert "OPENAI_COMPATIBLE_API_KEY" not in saved and on_disk["OPENAI_COMPATIBLE_API_KEY"] == ""


@pytest.mark.parametrize("mask", TOKEN_MASKS)
def test_a_mask_is_never_persisted_as_a_custom_secret(settings_client, mask):
    """Custom secret keys share the contract; they are masked by the same GET."""
    client, _on_disk, saved = settings_client

    resp = client.post("/api/settings", json={"MY_CUSTOM_TOKEN": mask})

    assert resp.status_code == 200, resp.text
    assert not saved.get("MY_CUSTOM_TOKEN")


def test_password_mask_is_never_persisted_with_nothing_stored(settings_client):
    client, on_disk, saved = settings_client
    on_disk["OUROBOROS_NETWORK_PASSWORD"] = ""

    resp = client.post("/api/settings", json={"OUROBOROS_NETWORK_PASSWORD": "***set***"})

    assert resp.status_code == 200, resp.text
    assert "OUROBOROS_NETWORK_PASSWORD" not in saved and on_disk["OUROBOROS_NETWORK_PASSWORD"] == ""


@pytest.mark.parametrize("saved_password,echo_mask", [(None, False), (None, True), ("", True)])
def test_unrelated_save_keeps_a_launch_password_effective_only(settings_client, monkeypatch, saved_password, echo_mask):
    import server as srv

    client, document, saved = settings_client
    password_key = "OUROBOROS_NETWORK_PASSWORD"
    host_key = "OUROBOROS_SERVER_HOST"
    if saved_password is not None:
        document[password_key] = saved_password
    launch = {password_key: "synthetic-launch-password", host_key: "192.0.2.10"}
    projected = {}
    monkeypatch.setattr(srv._gateway_settings, "settings_read_view", lambda **_: ({**document, **launch}, dict(document)))
    monkeypatch.setattr(srv, "_apply_settings_to_env", projected.update)
    payload = {"EXAMPLE_API_KEY": "synthetic-new-key"}
    if echo_mask:
        payload[password_key] = "***set***"

    response = client.post("/api/settings", json=payload)

    assert response.status_code == 200, response.text
    assert saved["EXAMPLE_API_KEY"] == payload["EXAMPLE_API_KEY"]
    assert host_key not in saved and password_key not in saved  # only the save's choice is written (#5044)
    assert host_key not in document and document.get(password_key) == saved_password
    assert projected[password_key] == launch[password_key] and projected[host_key] == launch[host_key]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("OUROBOROS_NETWORK_PASSWORD", "correct-horse..."),
        ("MY_CUSTOM_TOKEN", "owner-chosen..."),
    ],
)
def test_a_real_secret_ending_in_ellipsis_is_persisted(settings_client, key, value):
    client, on_disk, saved = settings_client
    on_disk[key] = ""

    resp = client.post("/api/settings", json={key: value})

    assert resp.status_code == 200, resp.text
    assert saved[key] == value


def test_a_new_key_replaces_the_old_one(settings_client):
    client, on_disk, saved = settings_client

    resp = client.post("/api/settings", json={"OPENAI_COMPATIBLE_API_KEY": "sk-new-secret"})

    assert resp.status_code == 200, resp.text
    assert saved["OPENAI_COMPATIBLE_API_KEY"] == "sk-new-secret"
    assert on_disk["OPENAI_COMPATIBLE_API_KEY"] == "sk-new-secret"


def test_explicit_clear_removes_the_key(settings_client):
    """The Clear button posts an empty string; that must really delete it."""
    client, on_disk, saved = settings_client

    resp = client.post("/api/settings", json={"OPENAI_COMPATIBLE_API_KEY": ""})

    assert resp.status_code == 200, resp.text
    assert saved["OPENAI_COMPATIBLE_API_KEY"] == ""
    assert on_disk["OPENAI_COMPATIBLE_API_KEY"] == ""


def test_a_removed_own_key_leaves_its_name_free(settings_client, monkeypatch):
    """New key refuses, as built-in, a name GET shows outside ``custom_secret_keys``. Remove stores a blank, so GET
    leaves a blank own key out, however old; a built-in blank and a name the organization fixed stay shown (#3469)."""
    import server as srv

    client, on_disk, _saved = settings_client
    on_disk.update({"OLD_HOOK_TOKEN": "", "TEAM_HOOK_TOKEN": "fixture-first", "DEEPSEEK_API_KEY": "", "ORG_DSN": ""})
    monkeypatch.setattr("ouroboros.deployment_policy.fixed_settings", lambda: {"ORG_DSN": "fixture-extension"})
    monkeypatch.setattr(srv._gateway_settings, "settings_read_view", lambda **_: (
        {"MCP_SERVERS": [], **on_disk, "ORG_DSN": "fixture-organization"}, dict(on_disk)))

    def team_hook(**save):
        if save:
            assert client.post("/api/settings", json=save).status_code == 200
        shown = client.get("/api/settings").json()
        assert "OLD_HOOK_TOKEN" not in shown
        assert (shown["DEEPSEEK_API_KEY"], shown["ORG_DSN"]) == ("", "***set***")
        return shown.get("TEAM_HOOK_TOKEN", "absent"), shown["_meta"]["custom_secret_keys"]

    assert team_hook() == ("fixture-...", ["ORG_DSN", "TEAM_HOOK_TOKEN"])
    assert team_hook(TEAM_HOOK_TOKEN="") == ("absent", ["ORG_DSN"])
    assert on_disk["TEAM_HOOK_TOKEN"] == on_disk["OLD_HOOK_TOKEN"] == ""  # the file keeps what Remove wrote
    assert team_hook(TEAM_HOOK_TOKEN="fixture-second") == ("fixture-...", ["ORG_DSN", "TEAM_HOOK_TOKEN"])
    assert on_disk["TEAM_HOOK_TOKEN"] == "fixture-second"


def test_absent_key_keeps_the_stored_secret(settings_client):
    client, on_disk, saved = settings_client

    resp = client.post("/api/settings", json={"OUROBOROS_MODEL": "openai-compatible::local-reason"})

    assert resp.status_code == 200, resp.text
    assert "OPENAI_COMPATIBLE_API_KEY" not in saved and on_disk["OPENAI_COMPATIBLE_API_KEY"] == REAL_KEY


@pytest.mark.parametrize(
    "key",
    [
        "OPENROUTER_API_KEY",
        "GITHUB_TOKEN",
        "OPENAI_COMPATIBLE_API_KEY",
    ],
)
def test_every_provider_secret_round_trips(settings_client, key):
    """One contract for all masked secrets, not a per-provider patch."""
    client, on_disk, saved = settings_client
    original = on_disk[key]
    mask = client.get("/api/settings").json()[key]
    assert looks_masked_settings_secret(key, mask)

    assert client.post("/api/settings", json={key: mask}).status_code == 200
    assert key not in saved and on_disk[key] == original

    assert client.post("/api/settings", json={key: "brand-new-value-123"}).status_code == 200
    assert saved[key] == "brand-new-value-123"


def _prefix_secrets(value):
    """``value`` as every secret Settings shows by its first characters: each built-in key, GITHUB_TOKEN, the owner's
    own secret, the key of an added connection of each kind but GigaChat (``***set***``) and an MCP server's token."""
    rows = [{"kind": kind, "name": "added", "api_key": value,
             **({"base_url": "https://models.example/v1"} if kind == "openai-compatible" else {})}
            for kind, spec in PROVIDER_KINDS.items() if spec.flat_key("api_key")]
    return {**dict.fromkeys(MASKED_SECRET_SETTING_KEYS - PASSWORD_SECRET_SETTING_KEYS, value), "MY_CUSTOM_TOKEN": value,
            CONNECTIONS_KEY: rows,
            "MCP_SERVERS": [{"id": "docs", "name": "Docs", "url": "https://mcp.example/mcp", "auth_token": value}]}


def _by_place(document):
    """What ``document`` holds at each place ``_prefix_secrets`` fills."""
    flat = {key: document[key] for key in _prefix_secrets("") if key not in (CONNECTIONS_KEY, "MCP_SERVERS")}
    return {**flat, **{f"{row['kind']} row": row["api_key"] for row in document[CONNECTIONS_KEY]},
            "MCP token": document["MCP_SERVERS"][0]["auth_token"]}


@pytest.mark.parametrize("edges", [" {}", "\t{}", "\n{}", "{} ", "{}\t", "{}\r\n", " \t{}\n"], ids=repr)
def test_a_secret_saved_with_outer_whitespace_outlives_its_own_mask(settings_client, edges):
    """Its mask counts the secret's own characters, so the view posted back beside other edits keeps each one as saved."""
    client, on_disk, _saved = settings_client
    stored = _prefix_secrets(edges.format("synthetic-secret-0123456789"))
    on_disk.update(copy.deepcopy(stored))

    view = client.get("/api/settings").json()
    assert set(_by_place(view).values()) == {"syntheti..."}

    response = client.post("/api/settings", json={
        **{key: view[key] for key in stored}, "NEIGHBOUR_TOKEN": "typed-neighbour",
        CONNECTIONS_KEY: [{**row, "label": "Renamed"} for row in view[CONNECTIONS_KEY]],
        "MCP_SERVERS": [{**server, "name": "Renamed"} for server in view["MCP_SERVERS"]]})

    assert response.status_code == 200, response.text
    assert (on_disk["NEIGHBOUR_TOKEN"], on_disk[CONNECTIONS_KEY][0]["label"], on_disk["MCP_SERVERS"][0]["name"]) == (
        "typed-neighbour", "Renamed", "Renamed")
    assert _by_place(on_disk) == _by_place(stored)


@pytest.mark.parametrize("mask", [" synthet...", "\tsynthet...", "\nsynthet...", "  synthe..."], ids=repr)
def test_a_mask_from_a_page_opened_before_the_update_still_keeps_the_secret(settings_client, mask):
    """That mask counted the secret's own whitespace among its eight characters: trimmed, it is shorter than a mask."""
    client, on_disk, _saved = settings_client
    stored = _prefix_secrets(mask.removesuffix("...") + "ic-secret-0123456789")
    on_disk.update(copy.deepcopy(stored))

    response = client.post("/api/settings", json=_prefix_secrets(mask))

    assert response.status_code == 200, response.text
    assert _by_place(on_disk) == _by_place(stored)


def test_a_stored_mask_reads_back_as_unset(subtests, tmp_path, monkeypatch):
    """Repair for an install an older round-trip already poisoned."""
    case_paths = case_folders(tmp_path)
    for mask in TOKEN_MASKS:
        tmp_path = next(case_paths)
        with subtests.test(mask=mask), monkeypatch.context() as monkeypatch:
            from ouroboros import config as cfg

            settings_path = tmp_path / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "OPENAI_COMPATIBLE_API_KEY": mask,
                        "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:4000/v1",
                    }
                ),
                encoding="utf-8",
            )
            monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)
            monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)

            loaded = cfg.load_settings()

            assert loaded["OPENAI_COMPATIBLE_API_KEY"] == ""
            assert loaded["OPENAI_COMPATIBLE_BASE_URL"] == "http://127.0.0.1:4000/v1"


def test_a_stored_password_mask_reads_back_as_unset(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"OUROBOROS_NETWORK_PASSWORD": "***set***"}), encoding="utf-8")
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)

    assert cfg.load_settings()["OUROBOROS_NETWORK_PASSWORD"] == ""


def test_disk_mask_does_not_block_a_real_environment_secret(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"OPENAI_COMPATIBLE_API_KEY": "***"}), encoding="utf-8")
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "sk-real-from-env")

    assert cfg.load_settings()["OPENAI_COMPATIBLE_API_KEY"] == "sk-real-from-env"


def test_environment_secret_ending_in_ellipsis_is_not_repaired(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    settings_path = tmp_path / "settings.json"
    settings_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "sk-real-ending...")

    assert cfg.load_settings()["OPENAI_COMPATIBLE_API_KEY"] == "sk-real-ending..."


def test_real_stored_password_ending_in_ellipsis_is_not_repaired(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps({"OUROBOROS_NETWORK_PASSWORD": "correct-horse..."}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)

    assert cfg.load_settings()["OUROBOROS_NETWORK_PASSWORD"] == "correct-horse..."


def test_custom_stored_masks_read_back_as_unset(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "MY_CUSTOM_TOKEN": "***",
                "TELEGRAM_BOT_TOKEN": "telegram...",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)

    loaded = cfg.load_settings()

    assert loaded["MY_CUSTOM_TOKEN"] == ""
    assert loaded["TELEGRAM_BOT_TOKEN"] == ""


def test_the_owners_own_secret_shaped_like_an_earlier_mask_survives_reading_and_saving(tmp_path, monkeypatch):
    """An old padded mask and a working secret can have exactly the same spelling."""
    from ouroboros import config as cfg
    from ouroboros.llm_routing import resolve_target

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({
        "MY_CUSTOM_TOKEN": " Bonjour...", "OPENAI_COMPATIBLE_API_KEY": " Bonjour...",
        "OPENAI_COMPATIBLE_BASE_URL": "https://example.invalid/v1"}),
                             encoding="utf-8")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)

    loaded = cfg.load_settings()
    assert (loaded["MY_CUSTOM_TOKEN"], loaded["OPENAI_COMPATIBLE_API_KEY"]) == (" Bonjour...", " Bonjour...")

    assert resolve_target("openai-compatible::m", loaded)["api_key"] == "Bonjour..."
    cfg.save_settings(loaded)
    raw = json.loads(settings_path.read_text(encoding="utf-8"))
    assert (raw["MY_CUSTOM_TOKEN"], raw["OPENAI_COMPATIBLE_API_KEY"]) == (" Bonjour...", " Bonjour...")


def test_common_writer_blanks_top_level_masks(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)

    cfg.save_settings(
        {
            "OPENAI_COMPATIBLE_API_KEY": "sk-origi...",
            "MY_CUSTOM_TOKEN": "my-token...",
        }
    )

    raw = json.loads(settings_path.read_text(encoding="utf-8"))
    assert raw["OPENAI_COMPATIBLE_API_KEY"] == ""
    assert raw["MY_CUSTOM_TOKEN"] == ""


def test_a_stored_mask_never_reaches_the_environment(tmp_path, monkeypatch):
    """apply_settings_to_env writes the real process env, so restore it after."""
    from ouroboros import config as cfg

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "OPENAI_COMPATIBLE_API_KEY": "***",
                "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:4000/v1",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)

    saved_env = dict(os.environ)
    try:
        cfg.apply_settings_to_env(cfg.load_settings())
        assert os.environ.get("OPENAI_COMPATIBLE_API_KEY", "") == ""
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


@pytest.mark.parametrize("value", ["***", "sk-origi...", "abcd...", " sk-origi...\n"])
def test_looks_masked_secret_accepts_every_placeholder(value):
    assert looks_masked_secret(value) is True


@pytest.mark.parametrize(
    "value",
    ["", "p@ssw0rd", "correct-horse...", " sk-orig...", " abc...", " Bonjour..."],
)
def test_looks_masked_secret_rejects_real_values(value):
    assert looks_masked_secret(value) is False


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("OPENAI_API_KEY", "***", True),
        ("OPENAI_API_KEY", " sk-orig...", False),
        ("OPENAI_API_KEY", "sk-orig...", False),
        ("OUROBOROS_NETWORK_PASSWORD", "***", False),
        ("OUROBOROS_NETWORK_PASSWORD", "sk-origi...", False),
        ("OUROBOROS_NETWORK_PASSWORD", " sk-orig...", False),
    ],
)
def test_settings_masks_are_key_class_specific(key, value, expected):
    assert looks_masked_settings_secret(key, value) is expected


@pytest.mark.parametrize("value", ["***", "abcd...", "sk-origi..."])
def test_mcp_recognizer_accepts_both_emitted_prefix_lengths(value):
    assert looks_masked_mcp_secret(value) is True


@pytest.mark.parametrize("value", ["***set***", "abcde...", "correct-horse...", " abc...", "\tsk-orig..."])
def test_mcp_recognizer_rejects_other_shapes(value):
    assert looks_masked_mcp_secret(value) is False
