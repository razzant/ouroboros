"""HTTP surface of skill sources, the catalog and the install lifecycle, checked against its published shapes."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros.gateway.router import collect_routes
from ouroboros.gateway.schema import json_schema_for, validate_ingress
from ouroboros.gateway.skill_source_contracts import (
    SkillCatalogInstallResponse,
    SkillCatalogItem,
    SkillCatalogItemDetailResponse,
    SkillCatalogResponse,
    SkillCatalogSearchResponse,
    SkillSourceProbeResponse,
    SkillSourceRow,
    SkillSourceSuggestion,
    SkillSourcesResponse,
    StarterSkillItem,
    StarterSkillsResponse,
)
from ouroboros.skill_install_record import read_install_record
from tests._clawhub_registry import Registry
from tests._skill_source_fixtures import HubFixture, builtin_repo, join_source_refreshes, write_skill
from tests.test_client_contract_bindings import assert_bound


@pytest.fixture
def env(tmp_path, monkeypatch):
    import ouroboros.config as cfg
    from ouroboros.skill_source_catalog import refresh_source

    drive = tmp_path / "data"
    (drive / "skills").mkdir(parents=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_NAME", raising=False)
    hub = HubFixture(tmp_path / "remote")
    hub.add_hosted("weather", "0.3.2", official=True, recommended=True)
    hub.add_hosted("notes", category=["writing"])
    hub.commit()
    rows = hub.rows()
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(rows))
    refresh_source(drive, rows[1])
    app = Starlette(routes=collect_routes(data_dir=drive))
    app.state.drive_root = drive
    app.state.repo_dir = builtin_repo(tmp_path)
    try:
        with TestClient(app) as client:
            yield client, drive, hub, tmp_path
    finally:
        join_source_refreshes()


def _wait(predicate, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_sources_list_probe_add_change_and_remove(env):
    client, _drive, hub, tmp_path = env
    listed = client.get("/api/skill-sources")
    assert assert_bound("GET /api/skill-sources", listed) == "SkillSourcesResponse"
    assert [row["id"] for row in listed.json()["sources"]] == ["builtin", "ouroboros", "ouroboros-community"]
    probe = client.post("/api/skill-sources/probe", json={"url": str(hub.bare)})
    assert assert_bound("POST /api/skill-sources/probe", probe)
    assert (probe.json()["kind"], probe.json()["owner"]) == ("hub", "m")
    folder = write_skill(tmp_path / "mine", "local_one").parent
    added = client.post("/api/skill-sources", json={"path": str(folder), "name": "Mine", "trust": "review"})
    assert assert_bound("POST /api/skill-sources", added) == "SkillSourceChangeResponse", added.json()
    assert added.json()["source"]["kind"] == "local"
    saved = json.loads((tmp_path / "settings.json").read_text())["OUROBOROS_SKILL_SOURCES"]
    assert [row["id"] for row in json.loads(saved)][-1] == "mine"
    changed = client.post("/api/skill-sources/ouroboros-community", json={"trust": "trusted", "confirmed": True})
    assert assert_bound("POST /api/skill-sources/{source_id}", changed)
    community = next(r for r in changed.json()["sources"] if r["id"] == "ouroboros-community")
    assert community["trust"] == "trusted" and community["confirmed"] is True
    removed = client.post("/api/skill-sources/mine/remove")
    assert assert_bound("POST /api/skill-sources/{source_id}/remove", removed)
    assert "mine" not in [row["id"] for row in removed.json()["sources"]]
    bad = client.post("/api/skill-sources", json={"url": "https://u:p@example.invalid/r", "name": "x", "trust": "review"})
    assert bad.status_code == 400 and assert_bound("POST /api/skill-sources", bad)
    refresh = client.post("/api/skill-sources/ouroboros/refresh")
    assert assert_bound("POST /api/skill-sources/{source_id}/refresh", refresh)


def test_a_row_a_build_supplied_keeps_its_managed_mark_through_an_edit(env, monkeypatch):
    client, _drive, hub, _tmp = env
    rows = hub.rows()
    rows[1]["managed"] = True
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(rows))
    listed = client.get("/api/skill-sources")
    assert assert_bound("GET /api/skill-sources", listed) == "SkillSourcesResponse"
    assert [row.get("managed") for row in listed.json()["sources"]] == [None, True, None]
    changed = client.post("/api/skill-sources/ouroboros", json={"trust": "review", "managed": False})
    assert assert_bound("POST /api/skill-sources/{source_id}", changed)
    row = changed.json()["source"]
    assert row["trust"] == "review" and row["managed"] is True, "the mark locks nothing and no edit clears it"


def test_removing_settings_folder_clears_path_in_the_same_write(env, monkeypatch):
    from ouroboros import config, skill_loader, skill_sources
    from ouroboros.gateway import owner_settings

    client, drive, _hub, tmp_path = env
    folder = write_skill(tmp_path / "private", "private_skill").parent
    rotated = write_skill(tmp_path / "rotated", "rotated_skill").parent
    extra = write_skill(tmp_path / "extra", "extra_skill").parent
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(folder))
    added = client.post("/api/skill-sources", json={"path": str(extra), "name": "Extra", "trust": "review"})
    assert added.status_code == 200
    renamed = client.post("/api/skill-sources/extra", json={"name": "Other skills"})
    assert renamed.status_code == 200 and renamed.json()["source"]["name"] == "Other skills"
    saved = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert skill_sources.FOLDER_SETTING not in saved and str(folder) not in saved[skill_sources.SOURCES_SETTING]
    monkeypatch.setenv(skill_sources.FOLDER_SETTING, str(rotated))
    assert skill_sources.source_by_id(skill_sources.load_sources(), skill_sources.LOCAL_ID)["path"] == str(rotated)
    snapshots = []
    original = owner_settings._owner_update_settings

    def write(*args, **kwargs):
        result = original(*args, **kwargs)
        snapshots.append(json.loads((tmp_path / "settings.json").read_text(encoding="utf-8")))
        return result

    monkeypatch.setattr(owner_settings, "_owner_update_settings", write)
    removed_extra = client.post("/api/skill-sources/extra/remove")
    assert removed_extra.status_code == 200
    assert os.environ[skill_sources.FOLDER_SETTING] == str(rotated)
    # Keep another folder present while removing the Settings-linked row.
    assert client.post("/api/skill-sources", json={"path": str(extra), "name": "Extra", "trust": "review"}).status_code == 200
    snapshots.clear()
    removed = client.post(f"/api/skill-sources/{skill_sources.LOCAL_ID}/remove")
    assert removed.status_code == 200, removed.text
    assert len(snapshots) == 1
    assert snapshots[0]["OUROBOROS_SKILLS_REPO_PATH"] == ""
    assert skill_sources.LOCAL_ID not in {row["id"] for row in json.loads(snapshots[0][skill_sources.SOURCES_SETTING])}
    assert os.environ["OUROBOROS_SKILLS_REPO_PATH"] == ""
    assert {s.name for s in skill_loader.discover_skills(drive)} == {"extra_skill"}
    # The saved document and the projected list agree after a reload; payloads stay in place.
    monkeypatch.setenv(skill_sources.FOLDER_SETTING, str(folder))
    assert config.load_settings()[skill_sources.FOLDER_SETTING] == ""
    assert skill_sources.source_by_id(skill_sources.load_sources(), skill_sources.LOCAL_ID) is None
    assert folder.is_dir() and rotated.is_dir() and extra.is_dir()


def test_renaming_my_folder_follows_next_launch_without_inheriting_trust(env, monkeypatch):
    from ouroboros import config, skill_loader, skill_sources

    client, drive, _hub, tmp_path = env
    first = write_skill(tmp_path / "first", "first_skill").parent
    second = write_skill(tmp_path / "second", "second_skill").parent
    folder, label, sources = (skill_sources.FOLDER_SETTING, skill_sources.FOLDER_NAME_SETTING, skill_sources.SOURCES_SETTING)
    url = "/api/skill-sources/my-folder"

    def listed():
        response = client.get("/api/skill-sources")
        assert assert_bound("GET /api/skill-sources", response) == "SkillSourcesResponse"
        return next(row for row in response.json()["sources"] if row["id"] == "my-folder")

    monkeypatch.setenv(folder, str(first))
    renamed = client.post(url, json={"name": "Working skills"})
    assert assert_bound("POST /api/skill-sources/{source_id}", renamed) == "SkillSourceChangeResponse"
    assert renamed.json()["source"]["name"] == "Working skills"
    saved = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert saved[label] == "Working skills" and folder not in saved and sources not in saved
    monkeypatch.setenv(folder, str(second))
    assert (listed()["name"], listed()["path"]) == ("Working skills", str(second))
    # Trust is another owner action, and the recorded origin does not pin the Settings path.
    monkeypatch.setenv(folder, str(first))
    trusted = client.post(url, json={"trust": "trusted", "confirmed": True})
    assert trusted.status_code == 200 and listed()["trust"] == "trusted"
    saved = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert folder not in saved
    bound = skill_sources.source_by_id(json.loads(saved[sources]), skill_sources.LOCAL_ID)
    assert (bound["path"], bound["trust"]) == (str(first.resolve()), "trusted")
    assert skill_sources.source_key(listed()) == skill_sources.source_key(bound)

    monkeypatch.setenv(folder, str(second))
    new = listed()
    assert (new["name"], new["path"], new["trust"]) == ("Working skills", str(second), "review")
    assert skill_sources.source_key(new) != skill_sources.source_key(bound)
    assert {s.name for s in skill_loader.discover_skills(drive)} == {"second_skill"}
    assert json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8")) == saved


def test_renaming_saved_my_folder_keeps_its_binding_until_explicit_removal(env, monkeypatch):
    from ouroboros import config, skill_sources

    client, _drive, hub, tmp_path = env
    # Seed a direct saved origin, even if the OS put tmp_path under a system symlink.
    held = write_skill(tmp_path / "saved", "saved_skill").parent.resolve()
    pending = write_skill(tmp_path / "launch", "launch_skill").parent
    folder, label, sources = (skill_sources.FOLDER_SETTING, skill_sources.FOLDER_NAME_SETTING, skill_sources.SOURCES_SETTING)
    row = {"id": "my-folder", "name": "Older name", "kind": "local", "path": str(held), "trust": "trusted", "confirmed": True}
    stored_rows = json.dumps([*hub.rows(), row])
    config.SETTINGS_PATH.write_text(json.dumps({folder: str(held), sources: stored_rows}), encoding="utf-8")
    monkeypatch.setenv(folder, str(pending))
    url = "/api/skill-sources/my-folder"
    renamed = client.post(url, json={"name": "New name"})
    assert renamed.status_code == 200, renamed.text
    updated = renamed.json()["source"]
    assert (updated["name"], updated["path"], updated["trust"]) == ("New name", str(held), "trusted")
    saved = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert (saved[folder], saved[sources], saved[label]) == (str(held), stored_rows, "New name")

    removed = client.post(url + "/remove")
    assert removed.status_code == 200 and "my-folder" not in {r["id"] for r in removed.json()["sources"]}
    saved = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert saved[folder] == saved[label] == "" and held.is_dir()
    monkeypatch.setenv(folder, str(pending))
    assert skill_sources.source_by_id(skill_sources.load_sources(), skill_sources.LOCAL_ID) is None


def test_my_folder_legacy_symlink_needs_explicit_trust_of_current_target(env, monkeypatch):
    from ouroboros import config, skill_sources

    client, _drive, hub, tmp_path = env
    first, second = (tmp_path.resolve() / name / "skills" for name in ("first", "second"))
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    link = tmp_path.resolve() / "current"
    try:
        link.symlink_to(first.parent, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    shown = str(link / "skills")  # the alias is an ancestor, not the selected folder's leaf
    folder, label, sources = (skill_sources.FOLDER_SETTING, skill_sources.FOLDER_NAME_SETTING, skill_sources.SOURCES_SETTING)
    monkeypatch.setenv(folder, shown)
    legacy = {"id": "my-folder", "name": "Saved label", "kind": "local", "path": shown,
              "trust": "trusted", "confirmed": True}
    stored_rows = json.dumps([*hub.rows(), legacy])
    config.SETTINGS_PATH.write_text(json.dumps({sources: stored_rows}), encoding="utf-8")
    url = "/api/skill-sources/my-folder"

    def listed():
        response = client.get("/api/skill-sources")
        assert assert_bound("GET /api/skill-sources", response) == "SkillSourcesResponse"
        return next(row for row in response.json()["sources"] if row["id"] == "my-folder")

    link.unlink()
    link.symlink_to(second.parent, target_is_directory=True)
    before = config.SETTINGS_PATH.read_bytes()
    assert listed()["trust"] == "review"
    assert config.SETTINGS_PATH.read_bytes() == before
    renamed = client.post(url, json={"name": "New label"})
    assert renamed.status_code == 200, renamed.text
    saved = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert saved[sources] == stored_rows and saved[label] == "New label" and folder not in saved

    trusted = client.post(url, json={"trust": "trusted", "confirmed": True})
    assert trusted.status_code == 200, trusted.text
    saved = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    bound = skill_sources.source_by_id(json.loads(saved[sources]), "my-folder")
    assert (bound["path"], bound["trust"]) == (str(second), "trusted") and folder not in saved
    row = listed()
    assert (row["name"], row["path"], row["trust"]) == ("New label", shown, "trusted")
    link.unlink()
    link.symlink_to(first.parent, target_is_directory=True)
    assert listed()["trust"] == "review"
    assert json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8")) == saved


@pytest.mark.skipif(os.name != "posix", reason="POSIX trailing-space folder names")
def test_my_folder_round_trips_exact_saved_origin_through_source_edits(env, monkeypatch):
    from ouroboros import config, skill_sources

    client, _drive, _hub, tmp_path = env
    root = tmp_path.resolve()
    chosen, other, link = (root / name for name in ("skills ", "skills", "current"))
    chosen.mkdir()
    other.mkdir()
    try:
        link.symlink_to(chosen, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    monkeypatch.setenv(skill_sources.FOLDER_SETTING, str(link))
    url = "/api/skill-sources/my-folder"

    def persisted():
        settings = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
        assert skill_sources.FOLDER_SETTING not in settings
        return skill_sources.source_by_id(json.loads(settings[skill_sources.SOURCES_SETTING]), skill_sources.LOCAL_ID)

    def listed():
        response = client.get("/api/skill-sources")
        assert response.status_code == 200, response.text
        return skill_sources.source_by_id(response.json()["sources"], skill_sources.LOCAL_ID)

    trusted = client.post(url, json={"trust": "trusted", "confirmed": True})
    assert trusted.status_code == 200, trusted.text
    saved = persisted()
    assert (saved["path"], saved["trust"]) == (str(chosen), "trusted")
    live = listed()
    assert (live["path"], live["trust"]) == (str(link), "trusted")
    key = skill_sources.source_key(saved)
    assert key and key == skill_sources.source_key(live)

    renamed = client.post(url, json={"name": "Work skills"})
    assert renamed.status_code == 200 and listed()["name"] == "Work skills"
    changed = client.post("/api/skill-sources/builtin", json={"name": "Built-in skills"})
    assert changed.status_code == 200, changed.text
    assert persisted() == saved

    link.unlink()
    link.symlink_to(other, target_is_directory=True)
    live = listed()
    assert live["trust"] == "review" and skill_sources.source_key(live) != key
    assert persisted() == saved


def test_my_folder_refuses_unavailable_trust_but_allows_withdrawal_and_removal(env, monkeypatch):
    from ouroboros import config, skill_sources

    client, _drive, hub, tmp_path = env
    folder = tmp_path.resolve() / "unavailable"
    monkeypatch.setenv(skill_sources.FOLDER_SETTING, str(folder))
    legacy = {"id": "my-folder", "name": "Saved label", "kind": "local", "path": str(folder),
              "trust": "trusted", "confirmed": True}
    sources = skill_sources.SOURCES_SETTING
    config.SETTINGS_PATH.write_text(json.dumps({sources: json.dumps([*hub.rows(), legacy])}), encoding="utf-8")
    before = config.SETTINGS_PATH.read_bytes()
    url = "/api/skill-sources/my-folder"
    listing = client.get("/api/skill-sources")
    assert listing.status_code == 200, listing.text
    assert next(row for row in listing.json()["sources"] if row["id"] == "my-folder")["trust"] == "review"
    refused = client.post(url, json={"trust": "trusted", "confirmed": True})
    assert refused.status_code == 400 and refused.json()["code"] == "invalid_source"
    assert "existing directory" in refused.json()["error"] and config.SETTINGS_PATH.read_bytes() == before
    withdrawn = client.post(url, json={"trust": "review", "confirmed": True})
    assert withdrawn.status_code == 200, withdrawn.text
    saved = json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))
    bound = skill_sources.source_by_id(json.loads(saved[sources]), "my-folder")
    assert bound == {**legacy, "trust": "review"}
    assert skill_sources.FOLDER_SETTING not in saved
    folder.mkdir()
    assert skill_sources.source_by_id(skill_sources.load_sources(), "my-folder")["trust"] == "review"
    folder.rmdir()
    removed = client.post(url + "/remove")
    assert removed.status_code == 200 and "my-folder" not in {row["id"] for row in removed.json()["sources"]}


@pytest.fixture
def saved(env, monkeypatch):
    """The list my human saved: built-ins reviewed, no Official, a field and a whole source a later version wrote."""
    from ouroboros import config, skill_sources

    client, drive, hub, _tmp = env
    monkeypatch.delenv(skill_sources.SOURCES_SETTING)
    builtin, _official, community = hub.rows()
    items = [{**builtin, "trust": "review"}, {**community, "auto_update": True},
             {"id": "bucket", "name": "Team bucket", "kind": "s3", "trust": "trusted", "url": "s3://team"}]

    def write(value):
        config.SETTINGS_PATH.write_text(json.dumps({skill_sources.SOURCES_SETTING: value}), encoding="utf-8")

    def stored():
        return json.loads(json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))[skill_sources.SOURCES_SETTING])

    write(json.dumps(items))
    return SimpleNamespace(client=client, drive=drive, items=items, write=write, stored=stored)


def test_a_source_this_version_cannot_use_costs_only_itself(saved):
    """The others work under the trust they were given; nothing my human did not save stands in for the one it cannot."""
    body = saved.client.get("/api/skill-sources").json()
    assert [(row["id"], row["trust"]) for row in body["sources"]] == [("builtin", "review"), ("ouroboros-community", "review")]
    assert body["materialized"] and "the others work" in body["problem"]
    [bucket] = body["unusable"]
    assert (bucket["saved_id"], bucket["name"]) == ("bucket", "Team bucket") and "unknown kind 's3'" in bucket["error"]
    assert {item["source_id"] for item in saved.client.get("/api/skill-catalog").json()["items"]} == {
        "builtin", "ouroboros-community"}, "no skill is offered from a source nobody saved"
    saved.write(json.dumps([*saved.items[:2], {**saved.items[0], "trust": "trusted"}]))  # which of the two was meant?
    body = saved.client.get("/api/skill-sources").json()
    assert [row["id"] for row in body["sources"]] == ["ouroboros-community"]
    assert ["appears twice" in row["error"] for row in body["unusable"]] == [True, True]
    saved.write(json.dumps([*saved.items[:2], {**saved.items[1], "id": "lab", "url": "https://[lab/skills"}]))
    body = saved.client.get("/api/skill-sources").json()
    assert [row["id"] for row in body["sources"]] == ["builtin", "ouroboros-community"]
    assert "address can't be read" in body["unusable"][0]["error"]


def _remove(saved, row):
    return saved.client.post(f"/api/skill-sources/{quote(row['id'], safe='')}/remove")


def test_removing_a_source_nobody_can_use_takes_out_that_one_and_no_other(saved):
    """Two rows of one id, and one that states none. The press takes the row it was made on; an old page never hits what
    was repaired, moved or left since."""
    from ouroboros.skill_builtin import builtin_trust

    reviewed, other = saved.items[0], {**saved.items[0], "name": "Mine", "trust": "trusted"}
    nameless, last = {"kind": "s3", "url": "s3://a"}, {"kind": "s3", "url": "s3://b"}
    saved.write(json.dumps([reviewed, nameless, other, last]))
    shown = saved.client.get("/api/skill-sources").json()["unusable"]
    assert [row["name"] for row in shown] == [reviewed["name"], "Source 2", "Mine", "Source 4"]
    assert _remove(saved, shown[1]).status_code == 200 and saved.stored() == [reviewed, other, last]
    left = _remove(saved, shown[2]).json()["sources"]
    assert saved.stored() == [reviewed, last] and [(row["id"], row["trust"]) for row in left] == [("builtin", "review")]
    assert builtin_trust() == "review", "the review my human asked for is not lost with its twin"
    for stale in shown[:3]:
        refused = _remove(saved, stale)
        assert refused.status_code == 400 and "changed since" in refused.json()["error"]
    assert saved.stored() == [reviewed, last]
    assert _remove(saved, shown[3]).status_code == 200 and saved.stored() == [reviewed]


def _rename(saved):
    assert saved.client.post("/api/skill-sources/builtin", json={"name": "Bundled"}).status_code == 200
    return 0, {"name": "Bundled"}


def _trust(saved):
    assert saved.client.post("/api/skill-sources/ouroboros-community", json={"trust": "trusted"}).status_code == 200
    return 1, {"trust": "trusted"}


def _setup(saved):
    from ouroboros.config import load_settings
    from ouroboros.skill_starter import onboarding_skill_choices

    choice = onboarding_skill_choices({"skill_source_trust": {"ouroboros-community": "trusted"}}, load_settings())
    saved.write(choice["OUROBOROS_SKILL_SOURCES"])
    return 1, {"trust": "trusted"}


def _tool(saved):
    from ouroboros.tools import skill_source_tools
    from ouroboros.tools.registry import ToolContext

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(skill_source_tools, "_is_cyber", lambda _ctx: True)
        said = skill_source_tools._handle_skill_sources(ToolContext(repo_dir=saved.drive, drive_root=saved.drive), action="trust",
                                                        source_id="ouroboros-community", trust="trusted")
    assert "unknown kind" in json.loads(said)["unusable"][0]["error"]
    return 1, {"trust": "trusted"}


@pytest.mark.parametrize("edit", [_rename, _trust, _setup, _tool])
def test_an_edit_of_one_source_writes_the_others_back_as_they_were_saved(saved, edit):
    """The page, setup and Ouroboros's own tool alike: a field or a source this version does not know is not lost."""
    index, change = edit(saved)
    expected = [dict(item) for item in saved.items]
    expected[index].update(change)
    assert saved.stored() == expected


def test_a_source_it_cannot_use_can_be_removed_and_its_id_is_not_given_to_another(saved, tmp_path):
    folder = write_skill(tmp_path / "bucket", "own_skill").parent
    taken = saved.client.post("/api/skill-sources", json={"path": str(folder), "name": "Bucket", "trust": "review"})
    assert taken.status_code == 400 and "choose another name" in taken.json()["error"] and saved.stored() == saved.items
    [bucket] = saved.client.get("/api/skill-sources").json()["unusable"]
    assert [_remove(saved, bucket).status_code for _ in range(2)] == [200, 400] and saved.stored() == saved.items[:2]


def test_connecting_the_public_hub_again_replaces_its_saved_row_nobody_could_use():
    """Its id is fixed, so no other name would help: the source connected now stands in that row's place."""
    from ouroboros import skill_sources as sources

    official, community = [row for row in sources.derived_sources({}) if row["kind"] == "hub"]
    settings = {sources.SOURCES_SETTING: json.dumps([{**official, "kind": "oci"}])}
    assert sources.load_sources(settings) == []
    _rows, text = sources.changed_sources(settings, lambda rows: sources.with_added_source(
        rows, kind="hub", url=official["url"], name="Ouroboros", trust="trusted")[0])
    assert [(row["id"], row["kind"]) for row in json.loads(text)] == [(official["id"], "hub"), (community["id"], "hub")]


def test_my_folder_is_renamed_while_its_disk_is_away(saved, tmp_path):
    from ouroboros import config, skill_sources as sources

    document = {sources.SOURCES_SETTING: json.dumps(saved.items), sources.FOLDER_SETTING: str(tmp_path / "unplugged")}
    config.SETTINGS_PATH.write_text(json.dumps(document), encoding="utf-8")
    assert saved.client.post(f"/api/skill-sources/{sources.LOCAL_ID}", json={"name": "Team"}).status_code == 200
    assert json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8")) == {**document, sources.FOLDER_NAME_SETTING: "Team"}


def test_a_removal_that_names_no_source_changes_nothing(env):
    """Nothing is saved yet: read as "no change", it wrote the default list as my human's own."""
    from ouroboros import config, skill_sources as sources

    with pytest.raises(sources.SkillSourceError, match="No source ''"):
        sources.change_sources(remove="")
    assert not config.SETTINGS_PATH.exists()


@pytest.mark.parametrize(("row", "trust"), [
    ({"id": "bucket", "kind": "s3"}, "trusted"),  # another source's fault says nothing of the built-in skills
    ({"id": "builtin", "kind": "s3", "trust": "trusted"}, "review"), ("no list", "review")])
def test_only_a_built_in_row_nobody_can_read_takes_the_built_in_trust_away(row, trust):
    from ouroboros import skill_sources as sources
    from ouroboros.skill_builtin import builtin_trust

    assert builtin_trust({sources.SOURCES_SETTING: "[{" if row == "no list" else json.dumps([row])}) == trust


def test_a_saved_value_that_is_no_list_connects_nothing_and_no_edit_replaces_it(saved, monkeypatch):
    from ouroboros import config

    # The default sources, back at the end, are on the network: reading their list must not fetch them here.
    monkeypatch.setattr("ouroboros.skill_source_catalog.refresh_in_background", lambda *_args: False)
    saved.write('[{"id": "team",')
    before = config.SETTINGS_PATH.read_bytes()
    body = saved.client.get("/api/skill-sources").json()
    assert body["sources"] == [] and body["materialized"] and "none of its sources is connected" in body["problem"]
    refused = saved.client.post("/api/skill-sources/builtin", json={"name": "Bundled"})
    assert (refused.status_code, refused.json()["error"]) == (400, body["problem"])
    assert config.SETTINGS_PATH.read_bytes() == before
    [whole] = body["unusable"]  # its one act takes the value out, and the default sources are back
    assert saved.client.post(f"/api/skill-sources/{quote(whole['id'], safe='')}/remove").status_code == 200
    body = saved.client.get("/api/skill-sources").json()
    assert not body["materialized"] and not body["problem"] and "builtin" in {row["id"] for row in body["sources"]}


def test_a_source_edit_never_undoes_one_that_landed_while_it_was_made(saved):
    from ouroboros import skill_sources
    from ouroboros.gateway.owner_settings import SettingsPreconditionFailed

    other = [{**saved.items[0], "trust": "trusted"}, *saved.items[1:]]

    def rename(rows):
        saved.write(json.dumps(other))  # another process's save, between this edit's read and its write
        return skill_sources.with_changed_source(rows, "ouroboros-community", name="Theirs")

    with pytest.raises(SettingsPreconditionFailed):
        skill_sources.change_sources(rename)
    assert saved.stored() == other


def test_catalog_search_and_detail(env):
    client, _drive, _hub, _tmp = env
    view = client.get("/api/skill-catalog")
    assert assert_bound("GET /api/skill-catalog", view) == "SkillCatalogResponse"
    ids = {item["id"] for item in view.json()["items"]}
    assert {"ouroboros/weather", "ouroboros-community/notes", "builtin/telegram"} <= ids
    found = client.get("/api/skill-catalog/search", params={"q": "weather"})
    assert assert_bound("GET /api/skill-catalog/search", found)
    assert [item["id"] for item in found.json()["items"]] == ["ouroboros/weather"]
    detail = client.get("/api/skill-catalog/item/ouroboros/weather")
    assert assert_bound("GET /api/skill-catalog/item/{source_id}/{name:path}", detail)
    assert "About it." in detail.json()["about"]
    missing = client.get("/api/skill-catalog/item/ouroboros/nope")
    assert missing.status_code == 404


# The words a card prints for an entry unrelated to its id (a hub title before and after a rename, a manifest titled
# otherwise or not at all), the title its widget declares, its id spelled with spaces, and neighbouring searches that
# must keep finding only what they named.
@pytest.mark.parametrize(("title", "manifest_title"), [("Account limits", ""), ("Claudexor Quotas", ""),
                                                       ("Account limits", "Quota board")])
def test_search_finds_an_entry_by_its_card_title_widget_title_or_spelled_id_and_the_detail_names_it_alike(
        env, title, manifest_title):
    from ouroboros.skill_source_catalog import refresh_source

    client, drive, hub, _tmp = env
    extra = (f"title: {manifest_title}\n" if manifest_title else "") + "ui_tab:\n  tab_id: quotas\n  title: Claudexor Quotas\n"
    hub.add_hosted("claudexor_quotas", "0.13.2", official=True, extra=extra)
    hub.entries["claudexor_quotas"].update(title=title, description="Shows what is left of each subscription.")
    # Three names that share no word: the id, the hub's title and the title its widget declares.
    hub.add_hosted("relay_post", extra="ui_tab:\n  tab_id: desk\n  title: Courier Desk\n")
    hub.entries["relay_post"].update(title="Messages for others", description="Hands notes on.")
    hub.commit("titled entries")
    assert not refresh_source(drive, hub.rows()[1]).get("error")
    listed = {item["name"]: item for item in client.get("/api/skill-catalog").json()["items"]}
    assert (listed["claudexor_quotas"]["title"], listed["claudexor_quotas"]["widget_title"]) == (title, "Claudexor Quotas")
    assert (listed["relay_post"]["title"], listed["relay_post"]["widget_title"]) == ("Messages for others", "Courier Desk")
    assert listed["weather"]["widget_title"] == "", "a skill without a widget declares no widget title"
    assert listed["claudexor_quotas"].get("search_names") == ([manifest_title] if manifest_title else None), \
        "the manifest's own title, which the card no longer prints, still names it"

    def found(query):
        answer = client.get("/api/skill-catalog/search", params={"q": query})
        assert assert_bound("GET /api/skill-catalog/search", answer)
        return [item["id"] for item in answer.json()["items"]]

    for query in (title, title.upper(), f"  {title.lower()}  ", "claudexor_quotas", "Claudexor Quotas",
                  "claudexor-quotas", "Claudexor - Quotas", "quotas claudexor", "subscription",
                  *([manifest_title] if manifest_title else [])):
        assert found(query) == ["ouroboros/claudexor_quotas"], query
    for query in ("Messages for others", "Courier Desk", "courier_desk", "relay post", "relay-post", "relay_post"):
        assert found(query) == ["ouroboros-community/relay_post"], query
    assert found("weather") == ["ouroboros/weather"] and found("limits weather") == [] and found("courier weather") == []
    assert found("notes card") == ["ouroboros-community/notes"], "words still match across name and description"
    assert found("-") == [], "a lone dash means itself: nothing here holds one, and it never finds everything"
    detail = client.get("/api/skill-catalog/item/ouroboros/claudexor_quotas")
    assert assert_bound("GET /api/skill-catalog/item/{source_id}/{name:path}", detail)
    shown = detail.json()["item"]
    assert shown["title"] == title, "the detail names the entry as its card does, not as its manifest does"
    keys = ("id", "name", "title", "widget_title", "search_names", "digest", "version", "official", "trust", "connects",
            "icon")
    assert {key: shown.get(key) for key in keys} == {key: listed["claudexor_quotas"].get(key) for key in keys}
    assert (shown["type"], shown["permissions"]) == ("instruction", []), "the release manifest's facts still join"


def _with_clawhub(hub, monkeypatch):
    rows = [*hub.rows(), {"id": "clawhub", "name": "ClawHub", "kind": "registry", "trust": "review", "confirmed": True}]
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(rows))


def _clawhub_summary(slug):
    from ouroboros.marketplace import clawhub

    return clawhub._summary_from_record({"name": slug, "summary": f"{slug} does things.", "stats": {"downloads": 9}})


def test_a_shared_registry_name_opens_by_author_and_alone_answers_with_its_authors(env, monkeypatch):
    client, _drive, hub, _tmp = env
    _with_clawhub(hub, monkeypatch)
    Registry("steipete/weather", "lfengwa2/weather").attach(monkeypatch)
    for path in ("steipete/weather", "steipete%2Fweather"):
        opened = client.get(f"/api/skill-catalog/item/clawhub/{path}")
        assert opened.status_code == 200 and opened.json()["item"]["registry_slug"] == "steipete/weather"
    asked = client.get("/api/skill-catalog/item/clawhub/weather")
    assert assert_bound("GET /api/skill-catalog/item/{source_id}/{name:path}", asked) == "ErrorResponse"
    assert asked.status_code == 409 and "on ClawHub: clawhub/steipete/weather, clawhub/lfengwa2/weather." in asked.json()["error"]
    asked = client.get("/api/marketplace/clawhub/info/weather")
    assert assert_bound("GET /api/marketplace/clawhub/info/{slug:path}", asked) == "ErrorResponse" and asked.status_code == 409


def test_a_named_registry_with_no_query_answers_one_page(env, monkeypatch):
    client, _drive, hub, _tmp = env
    from ouroboros.marketplace import clawhub

    _with_clawhub(hub, monkeypatch)
    asked = []

    def fake_search(query, **kwargs):
        asked.append((query, kwargs["sort"], kwargs["cursor"], kwargs["limit"]))
        return {"results": [_clawhub_summary("first"), _clawhub_summary("second")], "next_cursor": "page-2"}

    monkeypatch.setattr(clawhub, "search", fake_search)
    first = client.get("/api/skill-catalog/search", params={"q": "", "source": "clawhub"})
    assert assert_bound("GET /api/skill-catalog/search", first) == "SkillCatalogSearchResponse"
    assert [item["id"] for item in first.json()["items"]] == ["clawhub/first", "clawhub/second"]
    assert first.json()["next_cursor"] == "page-2"
    assert asked == [("", "popular", None, 24)], "popular by default, one bounded request"
    following = client.get("/api/skill-catalog/search", params={"source": "clawhub", "sort": "updated", "cursor": "page-2"})
    assert following.status_code == 200 and asked[-1] == ("", "updated", "page-2", 24)
    monkeypatch.setattr(clawhub, "search", lambda *_a, **_k: {"results": [_clawhub_summary("last")], "next_cursor": ""})
    last = client.get("/api/skill-catalog/search", params={"source": "clawhub", "cursor": "page-9"})
    assert assert_bound("GET /api/skill-catalog/search", last) and "next_cursor" not in last.json()


def test_a_registry_is_asked_only_when_named_or_searched(env, monkeypatch):
    client, _drive, hub, _tmp = env
    from ouroboros.marketplace import clawhub

    _with_clawhub(hub, monkeypatch)
    asked = []
    monkeypatch.setattr(clawhub, "search", lambda query, **kw: (asked.append(query), {"results": [], "next_cursor": ""})[1])
    for params in ({"q": ""}, {"q": "", "source": ""}, {"q": "", "source": "ouroboros"}, {"sort": "popular", "cursor": "x"}):
        assert client.get("/api/skill-catalog/search", params=params).status_code == 200
    assert asked == [], "All sources and a local source never wait on the registry"
    client.get("/api/skill-catalog/search", params={"q": "weather"})
    assert asked == ["weather"], "a text search is unchanged"


def test_a_registry_that_cannot_answer_is_not_an_empty_list(env, monkeypatch):
    client, _drive, hub, _tmp = env
    from ouroboros.marketplace import clawhub

    _with_clawhub(hub, monkeypatch)

    def refuse(*_a, **_k):
        raise clawhub.ClawHubClientError("HTTP 503 from registry")

    monkeypatch.setattr(clawhub, "search", refuse)
    answer = client.get("/api/skill-catalog/search", params={"source": "clawhub"})
    assert assert_bound("GET /api/skill-catalog/search", answer)
    assert answer.json() == {"items": [], "registry_error": "ClawHub: HTTP 503 from registry"}


def test_install_answers_the_job_at_once_and_refuses_a_taken_name(env, monkeypatch):
    client, drive, _hub, _tmp = env
    reviews = []
    monkeypatch.setattr("ouroboros.skill_source_install.start_review", lambda _d, name, **_k: reviews.append(name))
    answer = client.post("/api/skill-catalog/install", json={"id": "ouroboros-community/notes"})
    assert assert_bound("POST /api/skill-catalog/install", answer) == "SkillCatalogInstallResponse"
    body = answer.json()
    assert body["ok"] and body["job_id"].startswith("skill-job-") and body["basis"] == "review"
    assert _wait(lambda: read_install_record(drive, "notes") is not None)
    assert _wait(lambda: reviews == ["notes"])  # a review install starts its review after landing
    write_skill(drive / "skills" / "external", "weather")
    taken = client.post("/api/skill-catalog/install", json={"id": "ouroboros/weather"})
    assert taken.status_code == 409 and taken.json()["code"] == "name_taken"
    assert assert_bound("POST /api/skill-catalog/install", taken)
    unknown = client.post("/api/skill-catalog/install", json={"id": "nope/x"})
    assert unknown.status_code == 404 and assert_bound("POST /api/skill-catalog/install", unknown)


def test_update_keep_then_uninstall(env):
    client, drive, hub, _tmp = env
    from ouroboros.skill_source_catalog import refresh_source
    from ouroboros.skill_source_install import install_item

    rows = hub.rows()
    install_item(drive, "ouroboros-community/notes", rows=rows)
    digest = hub.add_hosted("notes", "2.0.0", category=["writing"])
    hub.commit()
    refresh_source(drive, rows[2])
    stale = client.post("/api/skills/notes/update", json={"mode": "replace", "digest": "3" * 64})
    assert stale.status_code == 409 and stale.json()["code"] == "candidate_changed"
    kept = client.post("/api/skills/notes/update", json={"mode": "keep", "digest": digest})
    assert assert_bound("POST /api/skills/{skill}/update", kept) and kept.json()["skipped"]["digest"] == digest
    assert read_install_record(drive, "notes")["skipped_release_digest"] == digest
    gone = client.post("/api/skills/notes/uninstall")
    assert assert_bound("POST /api/skills/{skill}/uninstall", gone) and gone.json()["ok"]
    again = client.post("/api/skills/notes/uninstall")
    assert again.status_code == 404 and assert_bound("POST /api/skills/{skill}/uninstall", again)


def test_an_uninstall_takes_only_the_copy_it_was_pressed_on_and_one_already_gone_is_no_failure(env):
    client, drive, hub, _tmp = env
    from ouroboros.skill_loader import find_skill
    from ouroboros.skill_source_install import install_item

    def uninstall(shown):
        answer = client.post("/api/skills/notes/uninstall", json={"expected_content_hash": shown})
        assert assert_bound("POST /api/skills/{skill}/uninstall", answer)
        return answer.status_code, answer.json().get("code", "")

    install_item(drive, "ouroboros-community/notes", rows=hub.rows())
    listing = client.get("/api/extensions").json()["skills"]
    shown = next(row for row in listing if row["name"] == "notes")["content_hash"]
    manifest = Path(find_skill(drive, "notes").skill_dir) / "SKILL.md"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\nAnother release.\n", encoding="utf-8")
    assert uninstall(shown) == (409, "local_changed")
    assert manifest.is_file(), "the copy that took the name since is not the one the person removed"
    current = find_skill(drive, "notes").content_hash
    assert uninstall(current) == (200, "") and not manifest.exists()
    assert uninstall(current) == (404, "not_installed"), "a second window learns that it is gone"
    jobs = [job for job in client.get("/api/skills/lifecycle-queue").json()["events"] if job["target"] == "notes"]
    assert [job["status"] for job in jobs[-3:]] == ["failed", "succeeded", "succeeded"], "gone is what was asked for"


def test_listing_rows_carry_install_facts_without_network(env, monkeypatch):
    client, drive, hub, _tmp = env
    from ouroboros import skill_source_git
    from ouroboros.skill_source_install import install_item

    install_item(drive, "ouroboros-community/notes", rows=hub.rows())
    monkeypatch.setattr(skill_source_git, "update_clone", lambda *a, **k: pytest.fail("the listing fetched"))
    listing = client.get("/api/extensions")
    assert assert_bound("GET /api/extensions", listing, closed=False) == "ExtensionsIndexResponse"
    row = next(r for r in listing.json()["skills"] if r["name"] == "notes")
    assert row["install"]["source"]["id"] == "ouroboros-community" and row["install"]["basis"] == "review"
    assert row["install"]["modified"] is False and row["category"] == ["writing"]
    assert row["catalog_id"] == "ouroboros-community/notes", "the detail sheet's address, as resolved for this row"


def test_starter_skills_for_onboarding(env):
    client, _drive, _hub, _tmp = env
    answer = client.get("/api/onboarding/starter-skills")
    assert assert_bound("GET /api/onboarding/starter-skills", answer) == "StarterSkillsResponse"
    groups = answer.json()["groups"]
    items = {item["id"]: item for group in groups for item in group["items"]}
    assert items["builtin/telegram"]["recommended"] and not items["builtin/unix_computer_use"]["recommended"]
    assert items["ouroboros/weather"]["recommended"] and items["ouroboros/weather"]["official"]
    assert "ouroboros-community/notes" not in items  # the offer is built-in and Official skills
    assert answer.json()["catalog_more"] == 1, "the read catalog's skills the step does not offer: notes"
    assert any(item["builtin"] for item in groups[0]["items"])
    assert {row["id"] for row in answer.json()["hub_rows"]} == {"ouroboros", "ouroboros-community"}


def test_retired_hub_routes_are_gone_and_the_receipt_clear_moved(env):
    client, drive, _hub, _tmp = env
    for path in ("/api/marketplace/ouroboroshub/catalog", "/api/marketplace/ouroboroshub/preview/notes"):
        assert client.get(path).status_code == 404
    assert client.post("/api/marketplace/ouroboroshub/install", json={"slug": "x"}).status_code == 404
    from ouroboros.marketplace.provenance import write_publication_record

    shown = {"slug": "demo", "version": "1", "content_hash": "a" * 64, "repository": "o/r", "pr_number": 3,
             "pr_url": "https://github.com/o/r/pull/3", "published_at": "2026-10-17T00:00:00Z"}
    write_publication_record(drive, "demo", shown)
    cleared = client.post("/api/skills/demo/publication/clear", json={"expected_published": shown})
    assert assert_bound("POST /api/skills/{skill}/publication/clear", cleared) and cleared.json()["publication_cleared"]


def test_publish_preflight_binds_the_destination_the_owner_chose(env, monkeypatch):
    client, drive, hub, _tmp = env
    rows = hub.rows() + [{"id": "mine", "name": "Mine", "kind": "git", "url": "https://github.com/alice/skills",
                          "ref": "main", "trust": "trusted", "confirmed": True}]
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(rows))
    write_skill(drive / "skills" / "external", "demo")
    chosen = client.post("/api/skills/demo/publish-preflight", json={"destination": {"source_id": "mine",
                                                                                     "mode": "entry"}})
    assert assert_bound("POST /api/skills/{skill}/publish-preflight", chosen) == "SkillPublishPreflightResponse"
    assert chosen.json()["repository"] == "alice/skills"
    unknown = client.post("/api/skills/demo/publish-preflight", json={"destination": {"source_id": "nope",
                                                                                      "mode": "entry"}})
    assert unknown.json()["state"] == "hard_block" and unknown.json()["reason_code"] == "destination_unknown"
    assert assert_bound("POST /api/skills/{skill}/publish-preflight", unknown)


def test_frozen_hub_installed_endpoint_includes_hub_records_and_legacy_bucket(env):
    from ouroboros.marketplace.provenance import write_provenance
    from ouroboros.skill_install_record import write_install_record
    from ouroboros.skill_source_install import install_item

    client, drive, hub, _tmp = env
    install_item(drive, "ouroboros-community/notes", rows=hub.rows())
    write_skill(drive / "skills" / "ouroboroshub", "legacy")
    write_skill(drive / "skills" / "external", "other_hub")
    write_install_record(drive, "other_hub", {"source": {"id": "elsewhere", "kind": "hub"},
                                             "entry": "other_hub", "basis": "review", "release": {"digest": "1" * 64}})
    write_skill(drive / "skills" / "external", "local")
    # Plain git installs share the historical hub bucket but have an explicit non-hub origin.
    for name, kind in (("plain_git", "git"), ("recorded_registry", "registry")):
        write_skill(drive / "skills" / "ouroboroshub", name)
        write_install_record(drive, name, {"source": {"id": name, "kind": kind}, "entry": name,
                                         "basis": "review", "release": {"digest": "2" * 64}})
    registry_dir = write_skill(drive / "skills" / "clawhub", "registry")
    (registry_dir / ".clawhub.json").write_text('{"source": "clawhub"}', encoding="utf-8")
    write_provenance(drive, "registry", {"source": "clawhub", "slug": "registry"})
    response = client.get("/api/marketplace/ouroboroshub/installed")
    assert response.status_code == 200
    assert assert_bound("GET /api/marketplace/ouroboroshub/installed", response) == "MarketplaceInstalledResponse"
    assert response.json()["count"] == 3
    assert {s["name"] for s in response.json()["skills"]} == {"notes", "legacy", "other_hub"}
    registry = client.get("/api/marketplace/clawhub/installed").json()["skills"][0]
    assert set(response.json()["skills"][0]) == set(registry) - {"provenance"}


def test_http_source_probe_exposes_the_encryption_warning(env, monkeypatch):
    client, _drive, _hub, _tmp = env
    monkeypatch.setattr("ouroboros.skill_source_git.fetch_tree",
                        lambda target, *_a: write_skill(target, "sample") and "c" * 40)
    response = client.post("/api/skill-sources/probe", json={"url": "http://git.example.invalid/team/skills"})
    assert response.status_code == 200
    assert assert_bound("POST /api/skill-sources/probe", response) == "SkillSourceProbeResponse"
    assert (response.json()["warning"], response.json()["commit"]) == ("not_encrypted", "c" * 40)


def test_update_without_review_is_owner_http_replace_only(env, monkeypatch):
    from ouroboros.skill_source_install import install_item

    client, drive, hub, _tmp = env
    reviews = []
    monkeypatch.setattr("ouroboros.skill_source_install.start_review", lambda *a, **k: reviews.append(a))
    install_item(drive, "ouroboros-community/notes", rows=hub.rows())
    for body in ({"mode": "keep", "skip_review": True}, {"mode": "merge", "skip_review": True},
                 {"mode": "replace", "skip_review": "false"}):
        assert client.post("/api/skills/notes/update", json=body).status_code == 400
    result = client.post("/api/skills/notes/update", json={"mode": "replace", "skip_review": True})
    assert result.status_code == 200 and assert_bound("POST /api/skills/{skill}/update", result)
    assert _wait(lambda: (read_install_record(drive, "notes") or {}).get("basis") == "owner_skip")
    assert not reviews


def test_probe_and_add_carry_a_revision_and_folder_and_the_list_offers_suggestions(env, monkeypatch):
    from tests._skill_source_fixtures import commit_all, git

    client, _drive, _hub, tmp_path = env
    work, bare = tmp_path / "team", tmp_path / "team.git"
    work.mkdir()
    git("init", "-q", cwd=work)
    write_skill(work / "pack", "gamma")
    commit_all(work, "first")
    git("checkout", "-q", "-b", "stable", cwd=work)
    write_skill(work / "pack", "delta")
    commit = commit_all(work, "stable")
    git("init", "-q", "--bare", str(bare), cwd=tmp_path)
    git("push", "-q", str(bare), "HEAD:refs/heads/stable", cwd=work)
    view = {"url": str(bare), "revision": "stable", "subfolder": "pack"}
    probe = client.post("/api/skill-sources/probe", json=view)
    assert assert_bound("POST /api/skill-sources/probe", probe) == "SkillSourceProbeResponse"
    assert probe.json()["commit"] == commit and sorted(probe.json()["found"]) == ["delta", "gamma"]
    missing = client.post("/api/skill-sources/probe", json={**view, "subfolder": "nowhere"}).json()
    assert missing["error"] == f"{bare} has no folder nowhere at stable."
    added = client.post("/api/skill-sources", json={**view, "name": "Team", "trust": "review"})
    assert assert_bound("POST /api/skill-sources", added) == "SkillSourceChangeResponse"
    assert {key: added.json()["source"].get(key) for key in ("ref", "path")} == {"ref": "stable", "path": "pack"}
    folder = client.post("/api/skill-sources", json={"path": str(work), "revision": "stable", "name": "W",
                                                     "trust": "review"})
    assert folder.status_code == 400 and folder.json()["code"] == "unreadable_source"
    listed = client.get("/api/skill-sources")
    assert assert_bound("GET /api/skill-sources", listed) == "SkillSourcesResponse"
    assert listed.json()["suggestions"] == []
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCE_SUGGESTIONS", json.dumps([
        {"name": "Team", "url": str(bare), "ref": "stable", "path": "pack"},
        {"name": "Team next", "url": str(bare), "ref": "next", "about": "Unreleased"}]))
    before = (tmp_path / "settings.json").read_text(encoding="utf-8")
    listed = client.get("/api/skill-sources")
    assert assert_bound("GET /api/skill-sources", listed) == "SkillSourcesResponse"
    assert [(s["name"], s["connected"]) for s in listed.json()["suggestions"]] == [("Team", True), ("Team next", False)]
    assert (tmp_path / "settings.json").read_text(encoding="utf-8") == before, "a suggestion connects nothing"


# --- The Skills page's browser fixtures, held to the published Python shapes ------------------
#
# The fixtures in web/tests/fixtures/skills_v4/ feed the Skills page's Node and Playwright
# tests (skills_page, skill_browse, skill_sources_view, onboarding_starter_skills and the
# Skills browser suites). They stand for real responses; this keeps them answering the shapes
# gateway/skill_source_contracts.py publishes, so a renamed or new required field cannot leave
# the fixtures stale while those UI tests stay green.

FIXTURES = Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures" / "skills_v4"


def _fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _assert_published(value, shape, where):
    """One browser fixture answers the published shape: declared types and required keys
    (``validate_ingress`` recurses into nested rows) and no key the shape does not declare."""
    errors = validate_ingress(value, shape)
    assert not errors, f"{where}: {errors}"
    declared = set(json_schema_for(shape)["properties"])
    assert set(value) <= declared, f"{where}: {sorted(set(value) - declared)} are not {shape.__name__} fields"


def test_browser_fixtures_answer_the_published_skill_source_shapes():
    sources = _fixture("skill_sources.json")
    _assert_published(sources, SkillSourcesResponse, "skill_sources.json")
    for row in sources["sources"]:
        _assert_published(row, SkillSourceRow, f"source {row['id']}")
    for suggestion in sources["suggestions"]:
        _assert_published(suggestion, SkillSourceSuggestion, f"suggestion {suggestion['name']}")

    for key, probe in _fixture("skill_source_probe.json").items():
        _assert_published(probe, SkillSourceProbeResponse, f"probe {key}")

    catalog = _fixture("skill_catalog.json")
    _assert_published(catalog, SkillCatalogResponse, "skill_catalog.json")
    for item in catalog["items"]:
        _assert_published(item, SkillCatalogItem, f"catalog item {item['id']}")
    for row in catalog["sources"]:
        _assert_published(row, SkillSourceRow, f"catalog source {row['id']}")

    search = _fixture("skill_catalog_search.json")
    _assert_published(search, SkillCatalogSearchResponse, "skill_catalog_search.json")
    for item in search["items"]:
        _assert_published(item, SkillCatalogItem, f"search item {item['id']}")
    assert any(item.get("registry_slug") for item in search["items"]), "the search fixture lost its registry hits"
    for item in search["items"]:
        if item.get("registry_slug"):
            assert item["installed"] is None, (
                f"the search joined registry hit {item['registry_slug']} with an install")

    detail = _fixture("skill_catalog_item.json")
    _assert_published(detail, SkillCatalogItemDetailResponse, "skill_catalog_item.json")
    _assert_published(detail["item"], SkillCatalogItem, "detail item")

    for key, answer in _fixture("skill_install.json").items():
        _assert_published(answer, SkillCatalogInstallResponse, f"install {key}")

    starter = _fixture("onboarding_starter_skills.json")
    # The starter fixture models an OLDER core: ``catalog_more`` is documented "absent from
    # older cores" on the contract, so exactly that one required key is missing from the
    # fixture and nothing else. Current cores keep requiring it — this build's own live route
    # is closed-checked against the same shape in test_starter_skills_for_onboarding above.
    assert validate_ingress(starter, StarterSkillsResponse) == ["catalog_more is required"]
    _assert_published({**starter, "catalog_more": None}, StarterSkillsResponse, "onboarding_starter_skills.json")
    for group in starter["groups"]:
        for item in group["items"]:
            _assert_published(item, StarterSkillItem, f"starter item {item['id']}")
    for row in starter["sources"]:
        _assert_published(row, SkillSourceRow, f"starter source {row['id']}")


def test_the_shape_check_refuses_an_unknown_and_a_missing_required_fixture_field():
    """The fixture check fails on both drift directions it exists to catch: a field the shape
    does not declare, and a required field the fixture lost."""
    row = _fixture("skill_sources.json")["sources"][0]

    with pytest.raises(AssertionError, match="are not SkillSourceRow fields"):
        _assert_published({**row, "managed_by": "x"}, SkillSourceRow, "row")
    with pytest.raises(AssertionError, match="trust is required"):
        _assert_published({key: value for key, value in row.items() if key != "trust"}, SkillSourceRow, "row")


def test_web_search_matches_when_to_use_pitch_and_compounds_and_clawhub_detail_route_works(env, monkeypatch):
    from ouroboros.marketplace import clawhub
    from ouroboros.skill_source_catalog import refresh_source

    client, drive, hub, _tmp = env
    hub.add_hosted("freshdesk", official=True, extra="when_to_use: Manage support tickets and helpdesk queues.\n")
    hub.entries["freshdesk"].update(title="Freshdesk", pitch="Customer support desk", connects=["Freshdesk"])
    hub.add_hosted("google-workspace", official=True, extra="when_to_use: Edit Docs and Drive spreadsheets.\n")
    hub.entries["google-workspace"].update(title="Google Workspace", pitch="Excel and Sheets bridge")
    hub.commit("discovery fields")
    assert not refresh_source(drive, hub.rows()[1]).get("error")

    def found(query):
        resp = client.get("/api/skill-catalog/search", params={"q": query})
        assert assert_bound("GET /api/skill-catalog/search", resp)
        return [item["id"] for item in resp.json()["items"]]

    assert found("support tickets") == ["ouroboros/freshdesk"]
    assert found("fresh desk") == ["ouroboros/freshdesk"]
    assert found("excel") == ["ouroboros/google-workspace"]
    assert found("googleworkspace") == ["ouroboros/google-workspace"]
    assert found("limits weather") == [], "Web search stays strict all-words when unrelated words combine"

    _with_clawhub(hub, monkeypatch)
    summary = clawhub._summary_from_record({
        "name": "freshdesk-cli", "displayName": "Freshdesk CLI", "summary": "Helpdesk helper.",
        "description": "Full ClawHub skill description.", "latestVersion": "2.1.0",
        "versions": ["2.0.0", "2.1.0"], "homepage": "https://example.test/freshdesk-cli",
        "readme": "# Freshdesk CLI\nRun tickets.\n",
    })
    monkeypatch.setattr(clawhub, "_detail_summary", lambda slug, **_k: (
        summary if slug == "freshdesk-cli" else (_ for _ in ()).throw(clawhub.ClawHubNotFoundError("gone"))
    ))
    detail = client.get("/api/skill-catalog/item/clawhub/freshdesk-cli")
    assert assert_bound("GET /api/skill-catalog/item/{source_id}/{name:path}", detail) == "SkillCatalogItemDetailResponse"
    body = detail.json()
    assert body["item"]["id"] == "clawhub/freshdesk-cli" and "Run tickets." in body["about"]
    assert body["links"] == {"homepage": "https://example.test/freshdesk-cli"}
    assert client.get("/api/skill-catalog/item/clawhub/absent-slug").status_code == 404
