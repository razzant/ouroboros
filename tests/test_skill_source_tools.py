"""Ouroboros's own skill tools: search and install by catalog id, review rows review, owner-only changes."""

from __future__ import annotations

import json

import pytest

from ouroboros.skill_install_record import read_install_record
from ouroboros.tools import skill_source_tools as tools
from ouroboros.tools.registry import ToolContext
from tests._skill_source_fixtures import HubFixture, builtin_repo, join_source_refreshes


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    import ouroboros.config as cfg

    drive = tmp_path / "data"
    (drive / "skills").mkdir(parents=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_NAME", raising=False)
    hub = HubFixture(tmp_path / "remote")
    hub.add_hosted("weather", official=True, recommended=True)
    hub.add_hosted("notes", category=["writing"])
    hub.commit()
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(hub.rows()))
    monkeypatch.setattr(cfg, "REPO_DIR", builtin_repo(tmp_path))
    reviews = []
    monkeypatch.setattr("ouroboros.skill_source_install.start_review", lambda d, name, **k: reviews.append(name))
    context = ToolContext(repo_dir=tmp_path, drive_root=drive)
    context.task_id = "task-1"
    yield context, drive, reviews, hub
    join_source_refreshes()


def test_my_folder_tool_trust_follows_the_origin_and_remove_clears_path(ctx, monkeypatch):
    from ouroboros.config import SETTINGS_PATH
    from ouroboros.skill_sources import FOLDER_SETTING, LOCAL_ID, load_sources, source_by_id

    context, drive, _reviews, _hub = ctx
    origin, next_origin = drive / "first", drive / "next"
    for folder in (origin, next_origin):
        folder.mkdir()
    monkeypatch.setattr(tools, "_cyber", lambda: True)
    monkeypatch.setenv(FOLDER_SETTING, str(origin))

    def change(action, **kwargs):
        return _typed_call("skill_sources", context, action=action, source_id=LOCAL_ID, **kwargs)

    assert change("trust", trust="trusted").status == "ok"
    assert source_by_id(load_sources(), LOCAL_ID)["trust"] == "trusted"
    assert FOLDER_SETTING not in json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    monkeypatch.setenv(FOLDER_SETTING, str(next_origin))
    new = source_by_id(load_sources(), LOCAL_ID)
    assert (new["path"], new["trust"]) == (str(next_origin), "review")
    before = SETTINGS_PATH.read_bytes()
    monkeypatch.setenv(FOLDER_SETTING, str(next_origin / "unavailable"))
    refused = change("trust", trust="trusted")
    assert (refused.status, refused.code) == ("error", "TOOL_ERROR") and "existing directory" in refused.text
    assert SETTINGS_PATH.read_bytes() == before
    monkeypatch.setenv(FOLDER_SETTING, str(next_origin))
    assert change("remove").status == "ok"
    assert json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))[FOLDER_SETTING] == ""
    assert source_by_id(load_sources(), LOCAL_ID) is None and origin.is_dir() and next_origin.is_dir()


def _call(tool, ctx, **kwargs):
    return _typed_call(tool, ctx, **kwargs).text


def _typed_call(tool, ctx, **kwargs):
    from ouroboros.tools.tool_result import (
        ToolResult, _install_tool_result_sidecar, _published_tool_result, _restore_tool_result_sidecar,
    )

    entry = next(e for e in tools.get_tools() if e.name == tool)
    sentinel = object()
    token = _install_tool_result_sidecar(ctx, sentinel)
    try:
        text = entry.handler(ctx, **kwargs)
        published = _published_tool_result(ctx, sentinel)
    finally:
        _restore_tool_result_sidecar(token)
    assert isinstance(published, ToolResult), f"{tool} did not publish a typed result"
    assert published.text == text
    return published


@pytest.mark.parametrize("tool, arguments, code, status", [
    ("skill_sources", {"action": "unknown"}, "TOOL_ARG_ERROR", "argument_error"),
    ("skill_install", {"id": "https://example.test/skill", "reason": "r"}, "TOOL_ARG_ERROR", "argument_error"),
    ("skill_update", {"name": "absent", "mode": "replace"}, "TOOL_ERROR", "error"),
])
def test_refusals_publish_argument_or_host_errors(tmp_path, monkeypatch, tool, arguments, code, status):
    from ouroboros.loop_tool_execution import _typed_execution_failure, _typed_result_metadata

    monkeypatch.setattr(tools, "_cyber", lambda: False)
    context = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    result = _typed_call(tool, context, **arguments)
    assert result.status == "error" and result.code == code
    assert _typed_execution_failure(True, result)
    assert _typed_result_metadata(tool, result.text, True, result)["status"] == status


@pytest.mark.parametrize(("error_code", "expected", "http_status", "tool"), [
    ("bad_check", "TOOL_ARG_ERROR", 400, "skill_install"),
    ("registry_host_failed", "TOOL_ERROR", 502, "skill_update"),
])
def test_installer_error_classification_uses_code_not_http_status(tmp_path, monkeypatch, tool, http_status,
                                                                error_code, expected):
    from ouroboros import skill_source_install as installer

    def fail(*args, **kwargs):
        raise installer.SkillInstallError(error_code, "injected producer failure", http_status)

    monkeypatch.setattr(installer, "install_item" if tool == "skill_install" else "update_installed", fail)
    arguments = {"id": "clawhub/demo", "reason": "r"} if tool == "skill_install" else {
        "name": "demo", "mode": "replace"}
    result = _typed_call(tool, ToolContext(repo_dir=tmp_path, drive_root=tmp_path), **arguments)
    assert (result.status, result.code) == ("error", expected)
    assert f'"code": "{error_code}"' in result.text


@pytest.mark.parametrize("failure", ["probe", "source"])
def test_source_host_failures_publish_tool_error(ctx, monkeypatch, failure):
    context, _drive, _reviews, _hub = ctx
    monkeypatch.setattr(tools, "_cyber", lambda: True)
    if failure == "probe":
        monkeypatch.setattr("ouroboros.skill_source_catalog.probe_source",
                            lambda *a, **kw: {"error": "Repository is unavailable."})
        arguments = {"action": "add", "url": "https://example.test/skills.git"}
    else:
        arguments = {"action": "remove", "source_id": "no-longer-connected"}
    result = _typed_call("skill_sources", context, **arguments)
    assert (result.status, result.code) == ("error", "TOOL_ERROR")


def _with_clawhub(hub, monkeypatch, search):
    from ouroboros.marketplace import clawhub

    rows = [*hub.rows(), {"id": "clawhub", "name": "ClawHub", "kind": "registry", "trust": "review", "confirmed": True}]
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(rows))
    monkeypatch.setattr(clawhub, "search", search)
    return clawhub


def test_skill_search_lists_a_named_registrys_popular_page(ctx, monkeypatch):
    context, _drive, _reviews, hub = ctx
    asked = []

    def search(query, **kwargs):
        asked.append((query, kwargs.get("sort")))
        name = "weather-kit" if query else "popular-one"
        return {"results": [clawhub._summary_from_record({"name": name, "summary": "Most downloaded."})]}

    clawhub = _with_clawhub(hub, monkeypatch, search)
    found = json.loads(_call("skill_search", context, source="clawhub"))
    assert asked == [("", "popular")]
    assert [item["id"] for item in found["items"]] == ["clawhub/popular-one"]
    assert "most downloaded" in found["listing"] and found["count"] == 1
    # Other calls keep their behaviour: no registry for an empty All sources, its text search for words.
    asked.clear()
    assert "listing" not in json.loads(_call("skill_search", context))
    assert asked == []
    words = json.loads(_call("skill_search", context, source="clawhub", query="weather"))
    assert "listing" not in words
    assert asked == [("weather", None)], "a text search asks the registry without a listing order"
    assert "clawhub/weather-kit" in [item["id"] for item in words["items"]]
    assert not [note for note in words["notes"] if note.startswith("ClawHub")]


def test_a_registry_query_strips_the_exact_local_id_prefix_and_keeps_the_namespace(ctx, monkeypatch):
    context, _drive, _reviews, hub = ctx
    asked = []

    def search(query, **kwargs):
        asked.append(query)
        return {"results": [clawhub._summary_from_record({"name": "ns/weather-kit", "displayName": "Forecast Desk"})]}

    clawhub = _with_clawhub(hub, monkeypatch, search)
    found = json.loads(_call("skill_search", context, source="clawhub", query="clawhub/ns/weather-kit"))
    assert asked == ["ns/weather-kit"], "only the exact local <source_id>/ prefix is stripped; the namespace stays"
    item = found["items"][0]
    assert item["id"] == "clawhub/ns/weather-kit" and item["registry_slug"] == "ns/weather-kit"
    assert item["title"] == "Forecast Desk" and item.get("source_key"), "the registry's name and the key ride along"
    asked.clear()
    json.loads(_call("skill_search", context, source="clawhub", query="clawhub/plain"))
    assert asked == ["plain"]
    asked.clear()
    json.loads(_call("skill_search", context, query="weather"))
    assert asked == ["weather"], "a plain word is asked as it is"


def test_a_name_several_authors_publish_is_answered_with_an_id_for_each(ctx, monkeypatch):
    from tests._clawhub_registry import ROW, Registry

    context, _drive, _reviews, _hub = ctx
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([ROW]))
    Registry("steipete/weather", "lfengwa2/weather").attach(monkeypatch)
    asked = json.loads(_call("skill_search", context, id="clawhub/weather"))
    assert (asked["found"], asked["choices"]) == (False, ["clawhub/steipete/weather", "clawhub/lfengwa2/weather"])
    assert [json.loads(_call("skill_search", context, id=each))["item"]["id"] for each in asked["choices"]] == asked["choices"]
    refused = _call("skill_install", context, id="clawhub/weather", reason="r")
    assert "author_needed" in refused and ", ".join(asked["choices"]) in refused, "in the form an install takes"
    assert json.loads(_call("skill_install", context, id=asked["choices"][1], reason="r"))["name"] == "weather"


def test_skill_search_says_when_a_named_registry_cannot_be_listed(ctx, monkeypatch):
    context, _drive, _reviews, hub = ctx
    asked = []

    def search(*_a, **_k):
        asked.append(1)
        raise RuntimeError("HTTP 503")

    _with_clawhub(hub, monkeypatch, search)
    failed = json.loads(_call("skill_search", context, source="clawhub"))
    assert failed["items"] == [] and "listing" not in failed and "ClawHub: HTTP 503" in failed["notes"]
    asked.clear()
    by_category = json.loads(_call("skill_search", context, source="clawhub", category="writing"))
    assert asked == [] and any("no categories" in note for note in by_category["notes"])


@pytest.mark.parametrize("tool", ["skill_sources", "skill_install", "skill_update"])
def test_successful_calls_publish_ok(ctx, tool):
    context, _drive, _reviews, _hub = ctx
    _call("skill_search", context)
    if tool == "skill_update":
        _call("skill_install", context, id="ouroboros/weather", reason="forecast")
    arguments = {"skill_sources": {}, "skill_search": {"query": "weather"},
                 "skill_install": {"id": "ouroboros/weather", "reason": "forecast"},
                 "skill_update": {"name": "weather", "mode": "keep"}}[tool]
    result = _typed_call(tool, context, **arguments)
    assert (result.status, result.code) == ("ok", "OK")
    assert isinstance(json.loads(result.text), dict)


@pytest.mark.parametrize("tool", ["skill_install", "skill_update"])
def test_invalid_self_check_is_an_argument_error(ctx, tool):
    context, drive, _reviews, _hub = ctx
    _call("skill_search", context)
    arguments = {"id": "ouroboros-community/notes", "reason": "notes"}
    if tool == "skill_update":
        _call("skill_install", context, **arguments)
        arguments = {"name": "notes", "mode": "replace"}
    result = _typed_call(tool, context, **arguments, check="self", check_notes="")
    assert (result.status, result.code) == ("error", "TOOL_ARG_ERROR")
    assert '"code": "bad_check"' in result.text
    if tool == "skill_install":
        assert read_install_record(drive, "notes") is None


def test_the_four_tools_are_registered_with_schemas():
    names = {entry.name: entry for entry in tools.get_tools()}
    assert set(names) == {"skill_sources", "skill_search", "skill_install", "skill_update"}
    assert names["skill_install"].schema["parameters"]["required"] == ["id", "reason"]
    assert {name: entry.safety_policy for name, entry in names.items()} == {
        "skill_sources": "check", "skill_search": "skip", "skill_install": "check", "skill_update": "check",
    }


def test_search_reads_a_new_source_once_and_returns_catalog_ids(ctx):
    context, _drive, _reviews, _hub = ctx
    result = json.loads(_call("skill_search", context, query="weather"))
    assert [item["id"] for item in result["items"]] == ["ouroboros/weather"]
    assert result["items"][0]["trust"] == "trusted" and result["items"][0]["official"] is True
    everything = json.loads(_call("skill_search", context, category="writing"))
    assert [item["id"] for item in everything["items"]] == ["ouroboros-community/notes"]


@pytest.mark.parametrize("title", ["Account limits", "Claudexor Quotas"])
def test_search_finds_an_entry_by_the_titles_its_card_and_widget_show_and_names_them(ctx, title):
    context, _drive, _reviews, hub = ctx
    hub.add_hosted("claudexor_quotas", official=True, extra="ui_tab:\n  tab_id: quotas\n  title: Quota Board\n")
    hub.entries["claudexor_quotas"].update(title=title, description="Shows what is left of each subscription.")
    hub.commit("titled entry")
    for query in (title, title.upper(), "claudexor_quotas", "Claudexor Quotas", "claudexor-quotas", "Quota Board"):
        found = json.loads(_call("skill_search", context, query=query))
        assert [item["id"] for item in found["items"]] == ["ouroboros/claudexor_quotas"], query
        row = found["items"][0]
        assert (row["name"], row["title"], row["widget_title"]) == ("claudexor_quotas", title, "Quota Board")
    # Filters and neighbours keep their meaning; a row without titles of its own adds none.
    assert json.loads(_call("skill_search", context, query=title, category="writing"))["items"] == []
    assert json.loads(_call("skill_search", context, query=title, source="ouroboros-community"))["items"] == []
    weather = json.loads(_call("skill_search", context, query="weather"))["items"]
    assert [item["id"] for item in weather] == ["ouroboros/weather"] and not {"title", "widget_title"} & set(weather[0])


def test_a_whole_title_or_id_is_listed_before_partial_matches_so_the_result_cap_never_hides_it(ctx):
    context, _drive, _reviews, hub = ctx
    for index in range(45):  # more partial matches than one answer lists, ahead of the exact one in catalog order
        hub.add_hosted(f"aaa_kit_{index:02d}")
        hub.entries[f"aaa_kit_{index:02d}"]["description"] = "Keeps notes of a meeting."
    hub.add_hosted("zz_notebook")
    hub.entries["zz_notebook"].update(title="Notes", description="A notebook.")
    hub.commit("crowded catalog")
    found = json.loads(_call("skill_search", context, query="Notes"))
    assert found["count"] == 47 and found["omitted"] == 47 - 40  # the 45 kits, the titled one and the «notes» skill
    ids = [item["id"] for item in found["items"]]
    assert ids[:2] == ["ouroboros-community/notes", "ouroboros-community/zz_notebook"], "whole names first, in catalog order"
    assert ids[2:] == [f"ouroboros-community/aaa_kit_{index:02d}" for index in range(38)], "the rest keep their order"
    by_id = json.loads(_call("skill_search", context, query="zz_notebook"))
    assert [item["id"] for item in by_id["items"]] == ["ouroboros-community/zz_notebook"]


def test_the_exact_id_comes_before_more_cards_than_one_answer_lists_that_print_it_as_their_title(ctx):
    context, _drive, _reviews, hub = ctx
    for index in range(41):  # each prints the id spelled out, ahead of it in catalog order
        hub.add_hosted(f"aa_quota_{index:02d}")
        hub.entries[f"aa_quota_{index:02d}"]["title"] = "Claudexor Quotas"
    hub.add_hosted("claudexor_quotas", extra="ui_tab:\n  tab_id: quotas\n  title: Claudexor Quotas\n")
    hub.entries["claudexor_quotas"]["title"] = "Account limits"
    hub.commit("crowded catalog")
    found = json.loads(_call("skill_search", context, query="claudexor_quotas"))
    assert (found["count"], found["omitted"]) == (42, 2)
    ids = [item["id"].partition("/")[2] for item in found["items"]]
    assert ids == ["claudexor_quotas", *[f"aa_quota_{index:02d}" for index in range(39)]]
    by_id = json.loads(_call("skill_search", context, query="ouroboros-community/claudexor_quotas"))
    assert [item["id"] for item in by_id["items"]] == ["ouroboros-community/claudexor_quotas"], "its catalog id"
    # A dash between words is no word, so the spaced spelling finds all 42; a dash alone finds only what holds one.
    assert json.loads(_call("skill_search", context, query="Claudexor - Quotas"))["count"] == 42
    assert json.loads(_call("skill_search", context, query="-"))["count"] == 0


def test_a_registry_searched_alone_keeps_its_own_order_and_joins_the_ranking_among_all_sources(ctx, monkeypatch):
    from ouroboros.marketplace import clawhub

    context, _drive, _reviews, hub = ctx
    _with_clawhub(hub, monkeypatch, lambda query, **_k: {"results": [
        clawhub._summary_from_record({"name": "weather-kit", "displayName": "Forecast Desk", "summary": "More."}),
        clawhub._summary_from_record({"name": "weather", "summary": "Forecasts."})]})
    alone = json.loads(_call("skill_search", context, source="clawhub", query="weather"))
    assert [item["id"] for item in alone["items"]] == ["clawhub/weather-kit", "clawhub/weather"], "its relevance"
    # The registry's name for people titles its card; the id and name install takes stay the slug's, and a hit
    # without a display name of its own looks as before.
    kit, plain = alone["items"]
    assert (kit["title"], kit["name"], plain["name"]) == ("Forecast Desk", "weather-kit", "weather")
    assert "title" not in plain
    joined = json.loads(_call("skill_search", context, query="weather"))
    assert [item["id"] for item in joined["items"]] == ["ouroboros/weather", "clawhub/weather", "clawhub/weather-kit"]


def test_search_returns_the_names_whole_and_says_where_a_long_description_was_cut(ctx):
    context, _drive, _reviews, hub = ctx
    title = " ".join(["Account limits"] + ["and resets"] * 20)  # longer than any one-line cut
    hub.add_hosted("claudexor_quotas", extra="title: Quota board\n")
    hub.entries["claudexor_quotas"].update(title=title, description="Shows what is left. " * 20)
    hub.commit("titled entry")
    row = json.loads(_call("skill_search", context, query="Quota board"))["items"][0]
    assert (row["id"], row["title"], row["search_names"]) == ("ouroboros-community/claudexor_quotas", title,
                                                              ["Quota board"])
    assert row["description"].startswith("Shows what is left.") and "original length 400" in row["description"]


def test_install_from_a_review_row_starts_the_review_and_records_the_reason(ctx):
    context, drive, reviews, _hub = ctx
    _call("skill_search", context)
    out = json.loads(_call("skill_install", context, id="ouroboros-community/notes", reason="the owner's notes task"))
    assert out["needs_review"] and reviews == ["notes"] and "reviewed before it runs" in out["message"]
    record = read_install_record(drive, "notes")
    assert record["installed_by"] == "ouroboros" and record["reason"] == "the owner's notes task"
    assert record["task_id"] == "task-1" and record["basis"] == "review"


@pytest.mark.parametrize(("expected", "tool"), [
    pytest.param(["a"], "skill_install", id='expected0-skill_install'),
    pytest.param(["a"], "skill_update", id='expected1-skill_update'),
])
def test_skill_tools_carry_the_admitted_panel_before_mutation(tmp_path, monkeypatch, tool, expected):
    from ouroboros import skill_source_install as installer
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
    set_review_pool(monkeypatch, pool_roster(pool_seat("a", "openai/a"), pool_seat("b", "openai/b")))
    called, panels = [], []
    def install(*_args, **kwargs):
        called.append(kwargs)
        return {"name": "notes", "needs_review": True, "source": {"name": "community"}}
    monkeypatch.setattr(installer, "install_item" if tool == "skill_install" else "update_installed", install)
    monkeypatch.setattr(installer, "start_review", lambda *_a, **kw: panels.append(kw["panel"]))
    args = ({"id": "community/notes", "reason": "notes for the trip"} if tool == "skill_install"
            else {"name": "notes", "mode": "replace"})
    why = "review_reason" if tool == "skill_install" else "reason"  # the install reason never explains reviewers
    context = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    invalid = _typed_call(tool, context, **args, reviewers=["a"], **{why: 42})
    assert invalid.code == "TOOL_ARG_ERROR" and f"{why} must be a string" in invalid.text
    assert called == panels == []
    refused = _typed_call(tool, context, **args, reviewers=["a"])
    assert refused.code == "TOOL_ARG_ERROR" and "REVIEW_PANEL_REASON_REQUIRED" in refused.text
    assert f"Supply {why} or omit reviewers" in refused.text
    assert called == panels == []
    result = _typed_call(tool, context, **args, reviewers=["a"], **{why: "one area changed"})
    assert result.code == "OK" and len(called) == len(panels) == 1
    assert panels[0].facts["assigned"] == expected and panels[0].facts["reason"] == "one area changed"
    assert panels[0].facts["chosen_by"] == "ouroboros"
    assert called[0].get("reason", "") == ("notes for the trip" if tool == "skill_install" else "")


def test_install_from_a_trusted_row_is_accepted_at_once(ctx):
    context, drive, reviews, _hub = ctx
    _call("skill_search", context)
    out = json.loads(_call("skill_install", context, id="ouroboros/weather", reason="forecast for a trip"))
    assert out["basis"] == "trusted" and "acceptance" in out and reviews == []
    assert "installs without review" in out["message"] and "Keys granted:" in out["message"]
    assert read_install_record(drive, "weather")["basis"] == "trusted"


def test_install_refuses_urls_missing_reasons_and_unconfirmed_replacement(ctx):
    context, drive, _reviews, _hub = ctx
    assert "never a URL" in _call("skill_install", context, id="https://github.com/x/y", reason="r")
    assert "reason is required" in _call("skill_install", context, id="ouroboros/weather", reason=" ")
    refused = _call("skill_install", context, id="ouroboros/weather", reason="r", replace=True)
    assert refused.startswith("⚠️ SKILL_INSTALL_REFUSED") and "owner's instruction" in refused
    assert read_install_record(drive, "weather") is None


def test_changing_sources_needs_the_owner_outside_cyber_pro(ctx, tmp_path, monkeypatch):
    context, _drive, _reviews, _hub = ctx
    listed = json.loads(_call("skill_sources", context))
    assert [row["id"] for row in listed["sources"]] == ["builtin", "ouroboros", "ouroboros-community"]
    folder = tmp_path / "folder"
    folder.mkdir()
    refused = _call("skill_sources", context, action="add", path=str(folder), name="Mine")
    assert refused.startswith("⚠️ SKILL_SOURCES_REFUSED")
    monkeypatch.setattr(tools, "_cyber", lambda: True)
    added = json.loads(_call("skill_sources", context, action="add", path=str(folder), name="Mine", trust="review"))
    assert added["sources"][-1]["id"] == "mine" and added["sources"][-1]["trust"] == "review"


def test_update_keep_records_the_skipped_release(ctx):
    context, drive, _reviews, _hub = ctx
    _call("skill_search", context)
    _call("skill_install", context, id="ouroboros-community/notes", reason="r")
    assert "SKILL_UPDATE_ERROR" in _call("skill_update", context, name="notes", mode="later")
    hub_digest = json.loads(_call("skill_search", context, query="notes"))["items"][0]
    out = json.loads(_call("skill_update", context, name="notes", mode="keep"))
    assert out["mode"] == "keep" and read_install_record(drive, "notes")["skipped_release_digest"]
    assert hub_digest["installed"]["state"] == "installed"


def test_a_merge_ouroboros_asks_for_is_its_own_task_never_the_owner_door(ctx, monkeypatch):
    from ouroboros.skill_source_catalog import refresh_source

    context, drive, _reviews, hub = ctx
    _call("skill_search", context)
    _call("skill_install", context, id="ouroboros-community/notes", reason="r")
    manifest = drive / "skills" / "ouroboroshub" / "notes" / "SKILL.md"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\nlocal edit\n", encoding="utf-8")
    hub.add_hosted("notes", "2.0.0", category=["writing"])
    hub.commit()
    refresh_source(drive, hub.rows()[2])

    def owner_door():
        raise AssertionError("Ouroboros never speaks through the owner's door")

    monkeypatch.setattr("supervisor.message_bus.get_bridge", owner_door)
    out = json.loads(_call("skill_update", context, name="notes", mode="merge"))
    assert out["task"] == "current" and out["base_available"] is True
    assert out["local_tree"] == "skills/ouroboroshub/notes" and "skill_review" in out["instructions"]
    assert read_install_record(drive, "notes")["merge"]["requested_by"] == "ouroboros"


def test_search_serves_release_capabilities_and_current_local_digest(ctx):
    from ouroboros.skill_loader import find_skill

    context, drive, _reviews, _hub = ctx
    first = json.loads(_call("skill_search", context, query="notes"))["items"][0]
    assert first["digest"] and first["type"] == "instruction"
    assert first["needs_keys"] == [] and first["permissions"] == []
    assert "local_digest" not in first
    _call("skill_install", context, id=first["id"], reason="r")
    loaded = find_skill(drive, "notes")
    (loaded.skill_dir / "edit.txt").write_text("local", encoding="utf-8")
    item = json.loads(_call("skill_search", context, query="notes"))["items"][0]
    assert item["digest"] == first["digest"]
    assert item["local_digest"] == find_skill(drive, "notes").content_hash != item["digest"]
    refused = _call("skill_update", context, name="notes", mode="replace", local_digest=first["digest"])
    assert "local_changed" in refused
    assert (loaded.skill_dir / "edit.txt").exists()


@pytest.fixture
def cyber_pro():
    import ouroboros.config as cfg

    cfg.reset_runtime_mode_baseline_for_tests()
    cfg.initialize_runtime_mode_baseline("cyber_pro")
    yield
    cfg.reset_runtime_mode_baseline_for_tests()


@pytest.mark.parametrize("tool", ["skill_install", "skill_update"])
def test_self_check_outside_cyber_pro_is_refused_with_the_rule(ctx, tool):
    context, drive, reviews, _hub = ctx
    _call("skill_search", context)
    arguments = {"id": "ouroboros-community/notes", "reason": "notes"}
    if tool == "skill_update":
        _call("skill_install", context, **arguments)
        arguments = {"name": "notes", "mode": "replace"}
    result = _typed_call(tool, context, **arguments, check="self", check_notes="Read every file.")
    assert (result.status, result.code) == ("error", "TOOL_ARG_ERROR")
    assert "only in Cyber Pro" in result.text and "only the owner skips one" in result.text
    record = read_install_record(drive, "notes")
    assert record is None if tool == "skill_install" else record["basis"] == "review"


def test_tools_record_self_check_without_starting_panel(ctx, cyber_pro):
    context, drive, reviews, _hub = ctx
    _call("skill_search", context)
    installed = json.loads(_call("skill_install", context, id="ouroboros-community/notes", reason="r",
                                 check="self", check_notes="Read this release; it only describes note formatting."))
    assert installed["basis"] == "self_check" and not reviews
    updated = json.loads(_call("skill_update", context, name="notes", mode="replace",
                               check="self", check_notes="Read the exact offered release."))
    assert updated["basis"] == "self_check" and not reviews
    assert read_install_record(drive, "notes")["check"]["task_id"] == "task-1"
    schemas = {e.name: e.schema["parameters"]["properties"] for e in tools.get_tools()}
    assert schemas["skill_install"]["check"]["enum"] == schemas["skill_update"]["check"]["enum"] == ["review", "self"]
    assert "skip_review" not in schemas["skill_update"]


def test_sources_tool_adds_a_view_and_lists_only_suggestions_not_yet_connected(ctx, monkeypatch):
    context, _drive, _reviews, hub = ctx
    monkeypatch.setattr(tools, "_cyber", lambda: True)
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCE_SUGGESTIONS", json.dumps([
        {"name": "Hub skills folder", "url": str(hub.bare), "ref": "main", "path": "skills"}]))
    listed = json.loads(_call("skill_sources", context))
    assert [item["name"] for item in listed["suggestions"]] == ["Hub skills folder"]
    added = json.loads(_call("skill_sources", context, action="add", url=str(hub.bare), revision="main",
                             subfolder="skills", name="Hub folder", trust="review"))
    row = added["sources"][-1]
    assert (row["id"], row["kind"], row["ref"], row["path"]) == ("hub-folder", "git", "main", "skills")
    assert "suggestions" not in added, "a connected suggestion is no longer offered"
    refused = _call("skill_sources", context, action="add", path=str(hub.work), subfolder="skills", name="X")
    assert refused.startswith("⚠️ SKILL_SOURCES_ERROR") and "read as it is" in refused


def test_ranked_search_matches_when_to_use_pitch_compounds_partial_fallback_and_zero_hit_recovery(ctx):
    context, _drive, _reviews, hub = ctx
    hub.add_hosted("freshdesk", official=True,
                   extra="when_to_use: Manage support tickets, SLAs and customer helpdesk queues.\n")
    hub.entries["freshdesk"].update(title="Freshdesk", pitch="Helpdesk and ticket workflows", connects=["Freshdesk"])
    hub.add_hosted("table_tools", official=True, extra="when_to_use: Analyze tabular data and CSV files.\n")
    hub.entries["table_tools"].update(title="Table Tools", pitch="Excel and spreadsheet workbooks")
    hub.add_hosted("google-workspace", official=True)
    hub.entries["google-workspace"].update(title="Google Workspace", connects=["Google Workspace"])
    hub.commit("ranked discovery")

    assert json.loads(_call("skill_search", context, query="support tickets"))["items"][0]["id"] == "ouroboros/freshdesk"
    assert json.loads(_call("skill_search", context, query="excel"))["items"][0]["id"] == "ouroboros/table_tools"
    assert json.loads(_call("skill_search", context, query="fresh desk"))["items"][0]["id"] == "ouroboros/freshdesk"
    assert json.loads(_call("skill_search", context, query="googleworkspace"))["items"][0]["id"] == "ouroboros/google-workspace"

    # Zero-stopword partial fallback finds freshdesk #1 even with natural multi-word or mixed-language prompts.
    for natural in ("freshdesk setup", "freshdesk integration", "настроить freshdesk"):
        found = json.loads(_call("skill_search", context, query=natural))
        assert found["match_mode"] == "partial" and found["items"][0]["id"] == "ouroboros/freshdesk", natural

    # Zero-hit query returns typed provenance + English recovery guidance.
    miss = json.loads(_call("skill_search", context, query="суперредкийинструмент"))
    assert miss["count"] == 0 and miss["searched_sources"]
    assert "not proof" in miss["recovery_note"] and "English" in miss["recovery_note"]

    # Prose descriptions do NOT collapse across word boundaries (no false positives on "sand"/"aws"/"git"),
    # 2-char tokens match whole words only ("in" never matches "plugin", while "go" matches "go"),
    # and duplicate query tokens never invert IDF weights.
    from ouroboros.skill_source_search import matches_words, rank_items

    prose_pool = [
        {"id": "s/draw", "name": "draw", "title": "Draw", "description": "Create diagrams and raw strings in python."},
        {"id": "s/flag", "name": "flag", "title": "Flag", "description": "Flag it and log items with a plugin."},
        {"id": "s/go_kit", "name": "go_kit", "title": "Go Kit", "description": "Build Go, Rust, and AI. services (AI)."},
        {"id": "s/a-b", "name": "a-b", "title": "A-B", "description": "Two-letter hyphenated skill."},
    ]
    assert not any(matches_words(it, "aws") for it in prose_pool)
    assert not any(matches_words(it, "git") for it in prose_pool)
    assert not any(matches_words(it, "sand") for it in prose_pool)
    assert not any(matches_words(it, "in") for it in prose_pool[1:])  # "plugin" must not match 2-char "in"
    assert [it["id"] for it in rank_items(prose_pool, "go")[0]] == ["s/go_kit"]
    assert [it["id"] for it in rank_items(prose_pool, "ai")[0]] == ["s/go_kit"]  # punctuation-adjacent AI. / (AI)
    assert [it["id"] for it in rank_items(prose_pool, "a-b")[0]] == ["s/a-b"]  # 2-char hyphenated identity

    dup_pool = [{"id": f"s/d{i}", "name": f"d{i}", "title": f"D{i}", "description": "sync to cloud"} for i in range(10)]
    dup_pool.append({"id": "s/to_title", "name": "to_title", "title": "To", "description": "exact title"})
    ranked_dup, _ = rank_items(dup_pool, "to to to to")
    assert ranked_dup[0]["id"] == "s/to_title"


def test_skill_search_id_preview_local_bare_ambiguous_truncated_and_clawhub(ctx, monkeypatch):
    from ouroboros.marketplace import clawhub
    from ouroboros.skill_source_catalog import refresh_source

    context, drive, _reviews, hub = ctx
    long_body = "Freshdesk playbook line.\n" * 1200  # > 20,000 chars
    extra = (
        "when_to_use: Triage support tickets.\n"
        "env_from_settings: [FRESHDESK_API_KEY]\n"
        "secret_fields:\n"
        "  apiKey: FRESHDESK_API_KEY\n"
        "sign_in:\n"
        "  - id: freshdesk_oauth\n"
        "    label: Freshdesk OAuth\n"
        "    issuer: https://auth.example.test\n"
        "    scopes: [read]\n"
    )
    hub.add_hosted("freshdesk", official=True, body=long_body, extra=extra)
    hub.commit("rich freshdesk")
    refresh_source(drive, hub.rows()[1])

    detail = json.loads(_call("skill_search", context, id="ouroboros/freshdesk"))
    assert detail["found"] is True and detail["about_truncated"] is True
    assert "Freshdesk playbook line." in detail["about"] and len(detail["about"]) == 20_000
    assert detail["secret_fields"] == ["apiKey"]
    assert detail["sign_ins"] == ["freshdesk_oauth (Freshdesk OAuth)"]
    assert detail["item"]["when_to_use"] == "Triage support tickets."
    assert "not a full code audit" in detail["preview_note"]

    # Unique bare id resolves across local sources.
    bare = json.loads(_call("skill_search", context, id="freshdesk"))
    assert bare["found"] is True and bare["item"]["id"] == "ouroboros/freshdesk"

    # Unknown id returns typed miss (found=False + recovery_note).
    missing = json.loads(_call("skill_search", context, id="nonexistent_skill"))
    assert missing["found"] is False and missing["searched_sources"]

    # Ambiguous bare id across two sources returns TOOL_ARG_ERROR.
    local_dir = drive.parent / "extra-local"
    (local_dir / "notes").mkdir(parents=True)
    (local_dir / "notes" / "SKILL.md").write_text(
        "---\nname: notes\ndescription: local twin\nversion: 1.0.0\ntype: instruction\n---\nLocal.\n",
        encoding="utf-8",
    )
    rows = [*hub.rows(), {"id": "local-twin", "name": "Local Twin", "kind": "local",
                          "path": str(local_dir), "trust": "review", "confirmed": True}]
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(rows))
    ambiguous = _typed_call("skill_search", context, id="notes")
    assert ambiguous.code == "TOOL_ARG_ERROR" and "ambiguous catalog id" in ambiguous.text

    # ClawHub id preview uses single _detail_summary call and maps ClawHubNotFoundError to typed miss.
    _with_clawhub(hub, monkeypatch, lambda *_a, **_k: {"results": []})
    summary = clawhub._summary_from_record({
        "name": "zendesk-cli", "displayName": "Zendesk CLI", "summary": "Desk helper.",
        "latestVersion": "1.2.0", "readme": "# Zendesk CLI\nTicket commands.\n",
    })
    monkeypatch.setattr(clawhub, "_detail_summary", lambda slug, **_k: (
        summary if slug == "zendesk-cli" else (_ for _ in ()).throw(clawhub.ClawHubNotFoundError("missing"))
    ))
    ch = json.loads(_call("skill_search", context, id="clawhub/zendesk-cli"))
    assert ch["found"] is True and ch["item"]["id"] == "clawhub/zendesk-cli" and "Ticket commands." in ch["about"]
    ch_miss = json.loads(_call("skill_search", context, id="clawhub/nope"))
    assert ch_miss["found"] is False and "not in" in ch_miss["message"]


def test_skill_search_pagination_fast_clawhub_and_balanced_merge(ctx, monkeypatch):
    from ouroboros.marketplace import clawhub

    context, _drive, _reviews, hub = ctx
    for i in range(6):
        hub.add_hosted(f"item_{i:02d}")
        hub.entries[f"item_{i:02d}"]["description"] = "Shared widget helper."
    hub.commit("paginated")

    page1 = json.loads(_call("skill_search", context, query="Shared widget", offset=0, limit=2))
    assert (page1["count"], page1["offset"], page1["limit"], page1["next_offset"], page1["omitted"]) == (6, 0, 2, 2, 4)
    page3 = json.loads(_call("skill_search", context, query="Shared widget", offset=4, limit=2))
    assert page3["next_offset"] is None and page3["omitted"] == 0 and len(page3["items"]) == 2
    # Explicit JSON null for optional offset/limit normalizes to defaults.
    null_paged = json.loads(_call("skill_search", context, query="Shared widget", offset=None, limit=None))
    assert (null_paged["offset"], null_paged["limit"], null_paged["count"]) == (0, 40, 6)
    assert _typed_call("skill_search", context, offset=-1).code == "TOOL_ARG_ERROR"
    assert _typed_call("skill_search", context, limit=0).code == "TOOL_ARG_ERROR"
    assert _typed_call("skill_search", context, limit=101).code == "TOOL_ARG_ERROR"

    # List search calls clawhub.search with enrich=False and ranks exact/identity ClawHub hits above weak local hits,
    # including on multi-word queries where local only matches a generic word via partial fallback.
    from ouroboros.skill_source_catalog import refresh_source

    enrich_flags = []
    hub.add_hosted("misc_helper")
    hub.entries["misc_helper"]["description"] = "Can talk to zendesk in a pinch."
    for idx in range(42):
        hub.add_hosted(f"setup_util_{idx:02d}")
        hub.entries[f"setup_util_{idx:02d}"]["description"] = f"Utility {idx} with easy setup steps."
    hub.commit("weak local and 42 setup utilities")
    refresh_source(context.drive_root, hub.rows()[2])

    def fake_search(query, **kwargs):
        enrich_flags.append(kwargs.get("enrich"))
        if "freshdesk" in query:
            return {"results": [clawhub._summary_from_record({
                "name": "freshdesk", "displayName": "Freshdesk",
                "summary": "Freshdesk helpdesk ticket setup and management."})]}
        return {"results": [clawhub._summary_from_record({"name": "zendesk", "summary": "Zendesk skill."})]}

    _with_clawhub(hub, monkeypatch, fake_search)
    merged = json.loads(_call("skill_search", context, query="zendesk"))
    assert enrich_flags == [False]
    assert [it["id"] for it in merged["items"][:2]] == ["clawhub/zendesk", "ouroboros-community/misc_helper"]

    multi = json.loads(_call("skill_search", context, query="freshdesk setup"))
    assert multi["items"][0]["id"] == "clawhub/freshdesk", "identity ClawHub hit must not be buried by 42 local partial hits"
    assert multi.get("match_mode") == "mixed"


def test_skill_search_respects_network_constraint_and_bounded_cold_cache_wait(ctx, monkeypatch):
    from ouroboros import skill_source_catalog, skill_source_git

    context, drive, _reviews, hub = ctx
    # Populate local cache first while online.
    _call("skill_search", context)
    _with_clawhub(hub, monkeypatch, lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("network call forbidden")))
    monkeypatch.setattr(skill_source_git, "refresh_in_background",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("refresh forbidden offline")))

    offline_ctx = ToolContext(
        repo_dir=context.repo_dir, drive_root=drive, task_id="offline-1",
        task_contract={"allowed_resources": {"network": False}},
        task_metadata={"task_contract": {"allowed_resources": {"network": False}}},
    )
    found = json.loads(_call("skill_search", offline_ctx, query="weather"))
    assert [it["id"] for it in found["items"]] == ["ouroboros/weather"]
    assert any("allowed_resources.network=false" in n for n in found["notes"])
    blocked = _typed_call("skill_search", offline_ctx, id="clawhub/zendesk")
    assert blocked.code == "RESOURCE_CONSTRAINT_BLOCKED"

    # Offline pointer preview reports about_error without touching checkout_at_commit.
    hub.add_pointer("ext_ptr", "https://example.test/ext.git", "a" * 40, "b" * 64)
    hub.commit("pointer entry")
    skill_source_catalog.refresh_source(drive, hub.rows()[2])
    monkeypatch.setattr(skill_source_catalog, "checkout_at_commit",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("pointer checkout forbidden offline")))
    ptr_detail = json.loads(_call("skill_search", offline_ctx, id="ouroboros-community/ext_ptr"))
    assert ptr_detail["found"] is True and "network" in ptr_detail["about_error"].lower()

    # Bounded cold-cache wait retries stale errors, skips fresh errors, deduplicates shared view_cache_dir
    # (default 2-part hub waits ONCE, not 30s), and enforces one shared wall-clock deadline.
    started, waited = [], []
    row_stale = {"id": "stale-err", "name": "Stale", "kind": "git", "url": "https://example.test/s.git", "ref": "main"}
    row_stale_part2 = {"id": "stale-err-2", "name": "Stale 2", "kind": "git", "url": "https://example.test/s.git",
                       "ref": "main", "part": "community"}
    row_fresh = {"id": "fresh-err", "name": "Fresh", "kind": "git", "url": "https://example.test/f.git", "ref": "main"}
    monkeypatch.setattr(skill_source_catalog, "read_snapshot", lambda _d, _r: None)
    monkeypatch.setattr(skill_source_git, "read_meta", lambda _d, r: {"error": "offline", "id": r["id"]})
    monkeypatch.setattr(skill_source_catalog, "_stale", lambda meta: meta.get("id", "").startswith("stale-err"))
    monkeypatch.setattr(skill_source_git, "refresh_in_background",
                        lambda _d, r, _fn: started.append(r["id"]) or True)
    monkeypatch.setattr(skill_source_git, "wait_for_refresh",
                        lambda _d, r, timeout=15.0: waited.append((r["id"], round(timeout, 1))) or False)
    tools._warm_cold_sources(drive, [row_stale, row_stale_part2, row_fresh], "", network_ok=True)
    assert started == ["stale-err"] and len(waited) == 1 and waited[0][0] == "stale-err"
    assert 0.0 < waited[0][1] <= tools._COLD_CACHE_WAIT_SEC


def test_skill_install_receipt_includes_manifest_address_setup_fields_and_honest_review_state(ctx):
    context, drive, _reviews, hub = ctx
    extra = (
        "env_from_settings: [FRESHDESK_TOKEN]\n"
        "secret_fields:\n"
        "  token: FRESHDESK_TOKEN\n"
        "sign_in:\n"
        "  - id: fd\n"
        "    label: Freshdesk\n"
        "    issuer: https://auth.example.test\n"
        "    scopes: [read]\n"
    )
    hub.add_hosted("trusted_desk", official=True, extra=extra)
    hub.add_hosted("community_desk", official=False, extra=extra)
    hub.commit("receipt fixtures")
    _call("skill_search", context)

    ready = json.loads(_call("skill_install", context, id="ouroboros/trusted_desk", reason="helpdesk"))
    assert ready["ready"] is True and "review_pending" not in ready
    assert ready["manifest_read"] == {
        "tool": "read_file",
        "arguments": {"root": "skill_payload", "bucket": "ouroboroshub",
                      "skill_name": "trusted_desk", "path": "SKILL.md"},
    }
    assert ready["secret_fields"] == ["token"]
    assert ready["sign_ins"] == ["fd (Freshdesk)"]

    pending = json.loads(_call("skill_install", context, id="ouroboros-community/community_desk", reason="helpdesk"))
    assert pending["needs_review"] is True and pending["ready"] is False and pending["review_pending"] is True
    assert pending["manifest_read"]["arguments"]["bucket"] == "ouroboroshub"
    assert pending["secret_fields"] == ["token"]


def test_cyber_pro_act_wake_honors_light_cap_for_self_check_and_skill_sources(ctx, cyber_pro, tmp_path):
    context, drive, _reviews, _hub = ctx
    _call("skill_search", context)
    act_ctx = ToolContext(
        repo_dir=context.repo_dir, drive_root=drive, task_id="wake-act",
        task_metadata={"initiator": "consciousness", "consciousness_autonomy": "act", "runtime_mode_cap": "light"},
    )
    assert tools._cyber() is True and tools._is_cyber(act_ctx) is False
    refused_self = _typed_call("skill_install", act_ctx, id="ouroboros-community/notes", reason="r",
                               check="self", check_notes="Read every file.")
    assert refused_self.code == "TOOL_ARG_ERROR" and "only in Cyber Pro" in refused_self.text
    _call("skill_install", context, id="ouroboros-community/notes", reason="r")
    refused_upd = _typed_call("skill_update", act_ctx, name="notes", mode="replace",
                              check="self", check_notes="Read every file.")
    assert refused_upd.code == "TOOL_ARG_ERROR" and "only in Cyber Pro" in refused_upd.text
    folder = tmp_path / "extra_src"
    folder.mkdir()
    refused_src = _call("skill_sources", act_ctx, action="add", path=str(folder), name="Extra")
    assert refused_src.startswith("⚠️ SKILL_SOURCES_REFUSED")


def test_clawhub_id_preview_joins_namespaced_and_deduped_installs_without_false_name_taken(ctx, monkeypatch):
    from ouroboros.marketplace import clawhub
    from ouroboros.skill_install_record import write_install_record

    context, drive, _reviews, hub = ctx
    # Install built-in/official weather so leaf name "weather" exists in another bucket.
    _call("skill_search", context)
    _call("skill_install", context, id="ouroboros/weather", reason="forecast")

    clawhub_row = {"id": "clawhub", "name": "ClawHub", "kind": "registry", "url": "https://clawhub.ai/api/v1",
                   "trust": "review", "confirmed": True}
    # Install a namespaced ClawHub skill (acme/freshdesk -> acme__freshdesk).
    ns_dir = drive / "skills" / "clawhub" / "acme__freshdesk"
    ns_dir.mkdir(parents=True, exist_ok=True)
    (ns_dir / "SKILL.md").write_text("---\nname: acme__freshdesk\ntype: instruction\ndescription: d\n---\nBody\n",
                                     encoding="utf-8")
    write_install_record(drive, "acme__freshdesk", {
        "source": clawhub_row, "entry": "acme/freshdesk", "release": {"digest": "2" * 64, "version": "1.2.0"},
        "basis": "review",
    })

    s_ns = clawhub._summary_from_record({
        "name": "acme/freshdesk", "displayName": "Freshdesk", "summary": "Desk.",
        "latestVersion": "1.2.0", "versions": ["1.2.0"], "readme": "# Freshdesk",
    })
    s_w = clawhub._summary_from_record({
        "name": "weather", "displayName": "ClawHub Weather", "summary": "Forecast.",
        "latestVersion": "2.0.0", "versions": ["2.0.0"], "readme": "# Weather",
    })
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([*hub.rows(), clawhub_row]))
    monkeypatch.setattr(clawhub, "search", lambda *_a, **_k: {"results": []})
    monkeypatch.setattr(clawhub, "_detail_summary", lambda slug, **_k: s_ns if slug == "acme/freshdesk" else s_w)

    # Installed namespaced ClawHub skill reports installed + real local name + local_digest.
    d_ns = json.loads(_call("skill_search", context, id="clawhub/acme/freshdesk"))
    assert d_ns["found"] is True and d_ns["item"]["name"] == "acme__freshdesk"
    assert d_ns["item"]["installed"]["state"] == "installed" and d_ns.get("local_digest")

    # Uninstalled clawhub/weather beside ouroboros/weather must NOT falsely report name_taken.
    d_uninst = json.loads(_call("skill_search", context, id="clawhub/weather"))
    assert d_uninst["item"].get("installed") is None

    # After deduped install at weather-clawhub, clawhub/weather reports installed + local_digest.
    dd_dir = drive / "skills" / "clawhub" / "weather-clawhub"
    dd_dir.mkdir(parents=True, exist_ok=True)
    (dd_dir / "SKILL.md").write_text("---\nname: weather-clawhub\ntype: instruction\ndescription: d\n---\nBody\n",
                                     encoding="utf-8")
    write_install_record(drive, "weather-clawhub", {
        "source": clawhub_row, "entry": "weather", "release": {"digest": "3" * 64, "version": "2.0.0"},
        "basis": "review",
    })
    d_inst = json.loads(_call("skill_search", context, id="clawhub/weather"))
    assert d_inst["item"]["name"] == "weather-clawhub"
    assert d_inst["item"]["installed"]["state"] == "installed" and d_inst.get("local_digest")
