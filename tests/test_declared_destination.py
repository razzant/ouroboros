"""One word says which service a thing belongs to: at the top of a skill's manifest and on a saved MCP server, in the form a
contribution uses. Settings › Extensions joins its rows by it (web/modules/connections.js); nothing runs differently for it."""
from __future__ import annotations

import pytest

from ouroboros import mcp_client
from ouroboros import skill_source_catalog as catalog
from ouroboros.contracts.skill_manifest import parse_skill_manifest_text
from ouroboros.extension_ui_validation import destination_problem
from ouroboros.tools.skill_preflight import _widget_schema_findings
from tests.test_extension_icons import staged_icon
from tests.test_settings_secret_mask import settings_client  # noqa: F401

GOOD = ["host", "device", "vendor:Slack", "vendor: Jira and Confluence"]
WRONG = ["Slack", "vendor:", "vendor:   ", "", "HOST", 7, None, ["host"], "vendor:" + "x" * 114]
SERVER = {"id": "slack", "name": "Slack", "transport": "streamable_http", "enabled": True, "url": "https://slack.example.test/mcp"}


def test_the_word_is_host_device_or_a_named_vendor():
    assert [destination_problem(value) for value in GOOD] == ["", "", "", ""]
    assert all(destination_problem(value).startswith("destination must be ") for value in WRONG)
    assert destination_problem("vendor:" + "x" * 113) == "", "120 characters are the longest"


def test_a_saved_server_keeps_the_word_and_runs_as_without_it():
    plain = mcp_client.normalize_server_config(dict(SERVER))
    for value in GOOD:
        assert mcp_client.normalize_server_config({**SERVER, "destination": value}) == plain, "no warning, the same server"
    wrong = mcp_client.normalize_server_config({**SERVER, "destination": "Slack"})
    assert wrong.configuration_warnings == ("Fields retained but not applied: destination",) and wrong.url == plain.url


def test_the_word_survives_a_real_save_of_the_list(settings_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mcp_client.MCPManager, "refresh_all_background", lambda *args, **kwargs: None)
    client, on_disk, saved = settings_client
    on_disk.update(MCP_ENABLED=False, MCP_SERVERS=[{**SERVER, "destination": "vendor:Slack"}])
    shown = client.get("/api/settings").json()["MCP_SERVERS"]
    assert shown[0]["destination"] == "vendor:Slack"
    response = client.post("/api/settings", json={"MCP_SERVERS": [{**shown[0], "enabled": False}]})
    assert response.status_code == 200, response.text
    assert (saved["MCP_SERVERS"][0]["destination"], saved["MCP_SERVERS"][0]["enabled"]) == ("vendor:Slack", False)
    assert client.get("/api/settings").json()["MCP_SERVERS"][0]["destination"] == "vendor:Slack"


def test_the_installed_listing_says_it_beside_the_services_its_places_connect(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.skill_install_record.read_install_record", lambda *a: None)
    skill, _ = staged_icon(tmp_path)
    assert "destination" not in catalog.install_listing(tmp_path, skill, {})
    skill.manifest.raw_extra["destination"] = "vendor:Mail"
    row = catalog.install_listing(tmp_path, skill, {})
    assert (row["destination"], row["connects"]) == ("vendor:Mail", ["Service"]), "a word of its own, never one of its places"
    skill.manifest.raw_extra["destination"] = "Mail"
    assert "destination" not in catalog.install_listing(tmp_path, skill, {}), "a wrong word leaves the skill without one"


@pytest.mark.parametrize("line,ok", [("destination: host", True), ("destination: Slack", False), ("", None)])
def test_a_skills_check_names_a_wrong_word_without_any_contribution(tmp_path, line, ok):
    manifest = parse_skill_manifest_text(f"---\nname: alpha\ndescription: d\nversion: 0.1\ntype: instruction\n{line}\n---\n# alpha\n")
    rows = [row for row in _widget_schema_findings(tmp_path, manifest) if row["item"] == "destination_schema"]
    assert [row["ok"] for row in rows] == ([] if ok is None else [ok])
    assert all(ok or "vendor:<Name>" in row["detail"] for row in rows)
