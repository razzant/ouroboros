"""The one-time starter installer: default list, first-start classification, offline builtins, retries."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from ouroboros import skill_sources, skill_starter
from ouroboros.skill_install_record import read_install_record
from tests._shared import _finish_reset
from tests._skill_source_fixtures import HubFixture, builtin_repo, join_source_refreshes

# The installer's own tests run its real scheduling (sources are local fixtures); every other test
# finds the door closed (conftest `_starter_skills_stay_off`).
pytestmark = pytest.mark.starter_skills


@pytest.fixture
def setup(tmp_path, monkeypatch):
    drive = tmp_path / "data"
    (drive / "skills").mkdir(parents=True)
    monkeypatch.delenv("OUROBOROS_SKILLS_REPO_PATH", raising=False)
    hub = HubFixture(tmp_path / "remote")
    hub.add_hosted("duckduckgo", official=True, recommended=True, category=["city"])
    hub.add_hosted("weather", official=True, category=["city"])
    hub.add_hosted("notes", category=["writing"])
    hub.commit()
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(hub.rows()))
    monkeypatch.delenv("OUROBOROS_STARTER_SKILLS", raising=False)
    yield drive, hub, builtin_repo(tmp_path)
    join_source_refreshes()


def test_default_list_is_the_recommended_builtin_and_official_skills(setup):
    drive, hub, repo = setup
    from ouroboros.skill_source_catalog import refresh_source

    refresh_source(drive, hub.rows()[1])
    assert skill_starter.default_starter_ids(drive, repo_dir=repo) == ["builtin/telegram", "ouroboros/duckduckgo"]
    configured = {"OUROBOROS_STARTER_SKILLS": json.dumps(["ouroboros/weather"])}
    assert skill_starter.starter_ids(drive, configured, repo_dir=repo) == ["ouroboros/weather"]
    assert skill_starter.starter_ids(drive, {"OUROBOROS_STARTER_SKILLS": "not json"}, repo_dir=repo) == []


@pytest.mark.parametrize("value", [[], "[]"])
def test_explicit_empty_starter_list_installs_nothing(setup, value, monkeypatch):
    from ouroboros.config import settings_of_document

    drive, _hub, repo = setup
    settings = settings_of_document({"OUROBOROS_STARTER_SKILLS": value})
    monkeypatch.setattr("ouroboros.config.load_settings", lambda **_: settings)
    assert skill_starter.starter_ids(drive, settings, repo_dir=repo) == []
    monkeypatch.setattr("ouroboros.skill_source_catalog.refresh_source",
                        lambda *a, **k: pytest.fail("an empty list needs no fetch"))
    assert skill_starter.run_starter(drive, None, origin="first_start", repo_dir=repo)["requested"] == []


_BUNDLED_SOURCE = {"id": "builtin", "name": "Built in", "kind": "builtin", "trust": "trusted", "confirmed": True}
_BODY = Path(__file__).resolve().parents[1]
_VOICE_KEYS = {"builtin/gemini_live": "GEMINI_API_KEY", "builtin/grok_realtime": "XAI_API_KEY",
               "builtin/openai_realtime": "OPENAI_API_KEY"}


def test_first_setup_voice_ticks_use_only_the_bundled_providers_flat_keys(tmp_path, monkeypatch):
    settings = {"GEMINI_API_KEY": "fixture-gemini-key", "XAI_API_KEY": "  ",
                "OPENAI_COMPATIBLE_BASE_URL": "https://dedicated.example.invalid/v1",
                "OPENAI_COMPATIBLE_API_KEY": "fixture-dedicated-key",
                "OUROBOROS_CONNECTIONS": [{"kind": "openai", "name": "named", "api_key": "fixture-named-key"}]}
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: settings)

    def offer():
        reply = skill_starter.starter_groups(tmp_path, rows=[_BUNDLED_SOURCE], repo_dir=_BODY)
        assert "fixture-" not in json.dumps(reply), "an offer exposes presence, not settings values"
        return {item["id"]: item for group in reply["groups"] for item in group["items"]}

    items = offer()
    assert {slug: row["default_with_keys"] for slug, row in items.items() if "default_with_keys" in row} == {
        slug: {key: key == "GEMINI_API_KEY"} for slug, key in _VOICE_KEYS.items()}
    assert {slug for slug in _VOICE_KEYS if items[slug]["recommended"]} == {"builtin/gemini_live"}
    assert items["builtin/device_voice"]["recommended"] and items["builtin/live_conversation"]["recommended"]
    assert not items["builtin/browser_speech"]["recommended"]
    settings.update(OPENAI_API_KEY="fixture-openai-key", XAI_API_KEY="fixture-xai-key")
    assert all(offer()[slug]["recommended"] for slug in _VOICE_KEYS)
    settings["OPENAI_BASE_URL"] = "https://example.invalid/compatible"
    openai = offer()["builtin/openai_realtime"]
    assert openai["default_with_keys"] == {"OPENAI_API_KEY": False}
    assert not openai["recommended"], "even with a separate compatible address the legacy field is not OpenAI"
    settings.pop("OPENAI_COMPATIBLE_BASE_URL")
    assert not offer()["builtin/openai_realtime"]["recommended"], "a legacy address alone is not OpenAI"
    settings[skill_starter.STARTER_SETTING] = ["builtin/openai_realtime"]
    assert {slug for slug, row in offer().items() if row["recommended"]} == {"builtin/openai_realtime"}
    settings[skill_starter.STARTER_SETTING] = []
    assert not any(row["recommended"] or "default_with_keys" in row for row in offer().values())
    settings.pop(skill_starter.STARTER_SETTING)
    skill_starter.write_marker(tmp_path, state="upgrade")
    assert not any("default_with_keys" in row for row in offer().values())


def test_first_setup_voice_presence_counts_the_effective_operator_settings(tmp_path, monkeypatch):
    from ouroboros import config, settings_integrity

    operator = {"OPENAI_API_KEY": "fixture-operator-key",
                "OUROBOROS_SKILL_SOURCES": json.dumps([dict(_BUNDLED_SOURCE, id="distribution", managed=True)])}
    document = {"OPENAI_COMPATIBLE_BASE_URL": "https://dedicated.example.invalid/v1"}
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([_BUNDLED_SOURCE]))
    monkeypatch.setattr(settings_integrity, "skill_environ", lambda: operator)
    monkeypatch.setattr(config, "load_settings", lambda: config.settings_of_document(document))

    for legacy, present in [("", True), (" https://legacy.example.invalid/v1 ", False)]:
        operator["OPENAI_BASE_URL"] = legacy
        reply = skill_starter.starter_groups(tmp_path, repo_dir=_BODY)
        openai = next(item for group in reply["groups"] for item in group["items"]
                      if item["id"] == "distribution/openai_realtime")
        assert openai["builtin"] is True
        assert openai["default_with_keys"] == {"OPENAI_API_KEY": present}
        assert openai["recommended"] is present


def test_onboarding_fallback_selects_voice_after_save_once_and_keeps_an_explicit_choice(tmp_path, monkeypatch):
    from ouroboros import config, settings_integrity

    source = dict(_BUNDLED_SOURCE, id="distribution", managed=True)
    settings = {"OPENAI_API_KEY": "fixture-openai-key"}
    voice = {key.replace("builtin/", "distribution/", 1) for key in _VOICE_KEYS}
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([_BUNDLED_SOURCE]))
    monkeypatch.setattr(settings_integrity, "skill_environ", lambda: {"OUROBOROS_SKILL_SOURCES": json.dumps([source])})
    monkeypatch.setattr(config, "load_settings", lambda: config.settings_of_document(settings))
    monkeypatch.setattr(skill_starter, "_install_one", lambda *_: {"status": "installed"})

    def run(ids=None, *, where=tmp_path, origin="onboarding"):
        return set(skill_starter.run_starter(where, ids, origin=origin, repo_dir=_BODY)["requested"])

    first = run()
    assert first & voice == {"distribution/openai_realtime"}
    assert {"distribution/device_voice", "distribution/live_conversation"} <= first
    skill_starter.write_marker(tmp_path, state="pending")  # an earlier first-pass choice, before a hub retry
    settings.pop("OPENAI_API_KEY")
    assert run() == first, "the background retry does not reopen a settled built-in checkbox"
    assert run([], where=tmp_path / "cleared") == set()
    assert run(["distribution/gemini_live"], where=tmp_path / "manual") == {"distribution/gemini_live"}
    assert voice <= run(where=tmp_path / "headless", origin="first_start")


@pytest.mark.parametrize("turn_on", [False, True])
def test_build_selects_starter_first_enable(setup, monkeypatch, turn_on):
    from ouroboros.skill_loader import load_enabled

    drive, _hub, repo = setup
    monkeypatch.setenv("OUROBOROS_STARTER_SKILLS_TURN_ON", str(turn_on).lower())
    skill_starter.run_starter(drive, ["builtin/telegram"], origin="first_start", repo_dir=repo)
    assert read_install_record(drive, "telegram")["turn_on_when_ready"] is turn_on
    assert load_enabled(drive, "telegram") is turn_on


def test_offer_keeps_configured_id_visible_while_source_is_unavailable(setup, monkeypatch):
    drive, hub, repo = setup
    monkeypatch.setenv("OUROBOROS_STARTER_SKILLS", '["ouroboros-community/notes"]')
    monkeypatch.setattr("ouroboros.skill_source_catalog.snapshot_for", lambda *a, **kw: (None, {"state": "error"}))
    offer = skill_starter.starter_groups(drive, rows=hub.rows(), repo_dir=repo)
    items = [item for group in offer["groups"] for item in group["items"]]
    community = next(row for row in hub.rows() if row["id"] == "ouroboros-community")
    assert items == [{"id": "ouroboros-community/notes", "source_view": skill_sources.source_token(community),
                      "name": "notes", "title": "", "pitch": "", "needs": None, "mark": "",
                      "description": "Source details are not available yet.", "icon": {}, "official": False,
                      "builtin": False, "recommended": True, "needs_keys": []}]


def test_offer_carries_the_catalogs_own_words_for_people_and_falls_back_without_them(setup):
    """A ``builtin.json`` row and a hub entry may carry a title, a one-line pitch, the prerequisite in words and in a
    few (``mark``); a blank ``needs`` says the skill needs nothing, an absent one says nothing (the row then names the
    settings it reads). Without them the item keeps its name and description, as before."""
    from ouroboros.skill_source_catalog import refresh_source

    drive, hub, repo = setup
    index = json.loads((repo / "skills" / "builtin.json").read_text(encoding="utf-8"))
    index["skills"][0].update(title="Telegram", pitch="Chat from your phone", needs="Needs a Telegram bot token", mark="bot token")
    (repo / "skills" / "builtin.json").write_text(json.dumps(index), encoding="utf-8")
    hub.entries["duckduckgo"].update(title="Web search", pitch="Search the web, free", needs=" ")
    hub.commit()
    refresh_source(drive, hub.rows()[1])
    offer = skill_starter.starter_groups(drive, rows=hub.rows(), repo_dir=repo)
    items = {item["id"]: item for group in offer["groups"] for item in group["items"]}
    words = lambda item_id: tuple(items[item_id][key] for key in ("title", "pitch", "needs", "mark", "description"))
    assert words("builtin/telegram") == ("Telegram", "Chat from your phone", "Needs a Telegram bot token", "bot token", "Owner bridge")
    assert words("ouroboros/duckduckgo") == ("Web search", "Search the web, free", "", "", "duckduckgo card text")
    assert words("builtin/unix_computer_use") == ("", "", None, "", "Desktop tools")
    assert words("ouroboros/weather") == ("", "", None, "", "weather card text")


def test_offer_includes_configured_items_from_other_sources_in_their_category(setup, monkeypatch):
    from ouroboros.skill_source_catalog import refresh_source

    drive, hub, repo = setup
    row = {"id": "team", "name": "Team", "kind": "git", "url": str(hub.bare),
           "ref": "main", "trust": "review", "confirmed": True}
    rows = [*hub.rows(), row]
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(rows))
    monkeypatch.setenv("OUROBOROS_STARTER_SKILLS", '["team/notes", "ouroboros-community/notes"]')
    refresh_source(drive, row)
    groups = skill_starter.starter_groups(drive, rows=rows, repo_dir=repo)["groups"]
    writing = next(group for group in groups if group["category"] == "writing")
    assert {i["id"] for i in writing["items"]} == {"team/notes", "ouroboros-community/notes"}
    assert all(i["recommended"] for i in writing["items"])


def test_headless_installs_builtin_before_any_git_read(setup, monkeypatch):
    from ouroboros.skill_source_catalog import refresh_source

    drive, _hub, repo = setup
    calls = []
    def refresh(root, row, **kwargs):
        assert read_install_record(drive, "telegram") is not None
        calls.append(row["id"])
        return refresh_source(root, row, **kwargs)
    monkeypatch.setattr("ouroboros.skill_source_catalog.refresh_source", refresh)
    monkeypatch.setattr("ouroboros.skill_source_catalog.refresh_in_background",
                        lambda *a, **k: pytest.fail("no git read before the built-in starter"))
    marker = skill_starter.run_starter(drive, None, origin="first_start", repo_dir=repo)
    assert marker["state"] == "done" and calls
    assert marker["results"]["builtin/telegram"]["status"] == "installed"


def test_first_start_classification_separates_new_installs_from_upgrades(tmp_path):
    fresh, upgraded, onboarded = (tmp_path / name for name in ("fresh", "upgraded", "onboarded"))
    for root in (fresh, upgraded, onboarded):
        root.mkdir()
    (upgraded / "skills" / "native").mkdir(parents=True)
    (upgraded / "skills" / "native" / ".bootstrap-seed-complete").write_text("done")
    assert skill_starter.classify_first_start(fresh, {}) == "fresh"
    assert skill_starter.classify_first_start(upgraded, {}) == "upgrade"
    assert skill_starter.classify_first_start(onboarded, {"OUROBOROS_ONBOARDING_COMPLETED_AT": "x"}) == "upgrade"
    # The decision is durable: the seeding that follows cannot turn a new install into an "upgrade".
    (fresh / "skills" / "native").mkdir(parents=True)
    (fresh / "skills" / "native" / ".bootstrap-seed-complete").write_text("done")
    assert skill_starter.classify_first_start(fresh, {}) == "fresh"


@pytest.mark.parametrize("matches", [False, True], ids=["release-differs", "clean-release"])
def test_retained_hub_landing_requires_a_verified_match(tmp_path, monkeypatch, matches):
    from ouroboros import skill_source_install as installer

    source = tmp_path / "release"
    source.mkdir()
    (source / "SKILL.md").write_text("fixture instructions", encoding="utf-8")
    root = tmp_path / "profile"
    target = root / "skills" / installer.BUCKETS["hub"] / "example"
    target.mkdir(parents=True)
    record = {"starter_reset_id": "reset", "basis": "review"}
    plan = {"row": {"id": "sample", "kind": "hub", "name": "Sample"},
            "item": {"digest": "fixture-digest"}, "name": "example", "snapshot": {}, "retained": target}
    monkeypatch.setattr(installer, "entry_payload_dir", lambda *a, **kw: source)
    monkeypatch.setattr(installer, "tree_release_digest", lambda *a, **kw: "fixture-digest")
    monkeypatch.setattr(installer, "_matches_retained_release", lambda *a, **kw: matches)
    effects = []
    monkeypatch.setattr(installer, "_drop_retained_environment", lambda folder: effects.append(folder))

    def note_record(drive, name, value):
        effects.append((drive, name, value))
        return value

    monkeypatch.setattr(installer, "write_install_record", note_record)
    if matches:
        assert installer._land_release(root, plan, record, repo_dir=None, progress=None) == record
        assert effects == [target, (root, "example", record)]
    else:
        with pytest.raises(installer.SkillInstallError) as refused:
            installer._land_release(root, plan, record, repo_dir=None, progress=None)
        assert refused.value.code == "name_taken"
        assert effects == []


def _old_reset_receipt(root):
    from ouroboros.utils import atomic_write_json
    from supervisor import state_initialization as reset

    atomic_write_json(reset.witness_path(root), {
        "schema_version": 1, "initialization_id": "old-reset", "phase": "complete", "origin": "owner_reset",
        "reset_receipt": {"initialization_id": "old-reset", "deleted": [], "retained_logs": []}})
    assert reset.read_witness(root)[0] == "ok"


@pytest.mark.parametrize("ready,completed,outcome", [(False, False, "fresh"), (True, False, "scheduled"),
                                                     (True, True, "upgrade")])
def test_boot_dispatches_the_reset_offer_when_setup_will_be_skipped(tmp_path, monkeypatch, ready, completed, outcome):
    reset_id = _finish_reset(tmp_path)
    settings = {"OUROBOROS_ONBOARDING_COMPLETED_AT": "before-reset"} if completed else {}
    if completed:
        settings[skill_starter.RESET_SELECTION_SETTING] = json.dumps({"reset_id": "older", "ids": []})
    seeded = []
    scheduled = []
    monkeypatch.setattr("ouroboros.launcher_bootstrap.ensure_data_skills_seeded",
                        lambda: seeded.append(skill_starter.read_marker(tmp_path)["state"]))
    monkeypatch.setattr("ouroboros.skill_install_record.convert_legacy_records", lambda *_: None)
    monkeypatch.setattr("ouroboros.skill_source_install.settle_pending_updates_at_startup", lambda *_: None)
    monkeypatch.setattr("ouroboros.onboarding_connections.settle_later", lambda *_: None)
    monkeypatch.setattr(skill_starter, "schedule_starter",
                        lambda root, ids, *, origin, expected_reset_id, **kw: scheduled.append((ids, origin, expected_reset_id)))
    assert skill_starter.skills_startup(tmp_path, settings, provider_ready=ready) == outcome
    assert seeded == ["upgrade" if completed else "fresh"]
    marker = skill_starter.read_marker(tmp_path)
    assert marker["reset_id"] == reset_id
    assert skill_starter.starter_choice_open(tmp_path, settings) is (outcome == "fresh")
    if outcome == "scheduled":
        assert marker["state"] == "pending" and marker["resolve_default"] and not marker["reset_reselect"]
        assert scheduled == [(None, "first_start", reset_id)]
        # A stopped dispatch retries its own Reset's selected defaults in the ordinary worker.
        monkeypatch.setattr("ouroboros.settings_integrity.skill_settings", lambda *_a, **_k: {})
        monkeypatch.setattr("ouroboros.skill_sources.load_sources", lambda *_: [_BUNDLED_SOURCE])
        monkeypatch.setattr(skill_starter, "_offer", lambda *_a, **_k: [{"id": "builtin/example", "recommended": True}])
        monkeypatch.setattr(skill_starter, "_presented_defaults", lambda *_: [])
        calls = []
        monkeypatch.setattr(skill_starter, "_install_one", lambda _d, item, _r, _p, rid, _check:
                            calls.append((rid, item)) or {"status": "installed"})
        marker = skill_starter.run_starter(tmp_path, None, origin="first_start")
        assert marker["state"] == "done" and calls == [(reset_id, "builtin/example")]
    else:
        assert marker["state"] == outcome and not scheduled


@pytest.mark.parametrize("detailed", [True, False])
def test_an_older_builds_reset_receipt_alone_opens_no_offer(tmp_path, monkeypatch, detailed):
    """F5: a Reset made before offers were bound to it leaves no marker and no legacy stamp, only its receipt."""
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda *a, **k: pytest.fail("must not offer or schedule"))
    new = tmp_path / "new"
    new.mkdir()
    assert skill_starter.starter_choice_open(new, {})  # a brand-new root still gets its offer
    old = tmp_path / "old"
    old.mkdir()
    _old_reset_receipt(old)
    if not detailed:
        from ouroboros.utils import atomic_write_json
        from supervisor import state_initialization as reset

        _, witness = reset.read_witness(old)
        witness.pop("reset_receipt")
        atomic_write_json(reset.witness_path(old), witness)
        assert reset.reset_status(old)["status"] == "complete"
    assert not (old / "skills" / "native" / ".bootstrap-seed-complete").exists()
    assert not skill_starter.starter_choice_open(old, {})
    assert skill_starter.after_onboarding(old, ["builtin/telegram"]) == "upgrade"
    assert skill_starter.read_marker(old) == {}
    assert skill_starter.classify_first_start(old, {}) == "upgrade"
    assert skill_starter.classify_first_start(new, {}) == "fresh"


def test_startup_retries_the_choice_a_concurrent_finish_queued(tmp_path, monkeypatch):
    """F3: startup read `fresh`, then a Finish queued its list; the retry runs that list, never an earlier empty one."""
    native = tmp_path / "skills" / "native"
    native.mkdir(parents=True)
    (native / ".bootstrap-seed-complete").write_text("done", encoding="utf-8")
    reset_id = _finish_reset(tmp_path)
    chosen = ["builtin/telegram"]

    def concurrent_finish(drive, settings, repo_dir):
        skill_starter.write_marker(drive, state="pending", origin="onboarding", requested=chosen,
                                   resolve_default=False, reset_reselect=True, results={})
        return "pending"

    handed = []
    monkeypatch.setattr(skill_starter, "_queue_reset_selection", concurrent_finish)
    monkeypatch.setattr(skill_starter, "schedule_starter",
                        lambda _d, ids, *, origin, expected_reset_id, **_k: handed.append((ids, origin, expected_reset_id)))
    settings = {"OUROBOROS_ONBOARDING_COMPLETED_AT": "fixture"}
    assert skill_starter.at_startup(tmp_path, settings, provider_ready=True) == "retrying"
    assert handed == [(chosen, "onboarding", reset_id)]
    # A duplicate worker of any origin returns once the list settled, without touching it.
    skill_starter.write_marker(tmp_path, state="done", results={chosen[0]: {"status": "installed"}})
    settled = skill_starter.read_marker(tmp_path)
    assert settled["reset_id"] == reset_id
    for origin in ("retry", "onboarding", "first_start"):
        assert skill_starter.run_starter(tmp_path, [], origin=origin) == settled


@pytest.mark.parametrize("new_marker", [False, True], ids=["witness-changed", "marker-replaced"])
def test_a_waiting_starter_keeps_its_reset_identity(tmp_path, monkeypatch, new_marker):
    from ouroboros import skill_source_install

    item = "builtin/example"
    skill_starter.write_marker(tmp_path, state="pending", origin="onboarding", requested=[item], reset_id="first")
    confirmed = ["first"]
    monkeypatch.setattr(skill_starter, "_confirmed_reset_id", lambda _d, marker:
                        marker["reset_id"] if marker["reset_id"] == confirmed[0] else "")
    monkeypatch.setattr(skill_starter, "_presented_defaults", lambda *_: [])
    monkeypatch.setattr("ouroboros.settings_integrity.skill_settings", lambda *_a, **_k: {})
    monkeypatch.setattr("ouroboros.config.get_starter_skills_turn_on", lambda: False)
    monkeypatch.setattr("ouroboros.skill_sources.load_sources", lambda _s: [_BUNDLED_SOURCE])
    successor = {}

    def admit(_d, _kind, _item, runner, **kw):
        confirmed[0] = "second"
        if new_marker and not successor:
            successor.update(skill_starter.write_marker(tmp_path, state="fresh", reset_id="second", results={}))
        return runner()

    monkeypatch.setattr(skill_source_install, "run_in_lane", admit)
    monkeypatch.setattr(skill_source_install, "install_item", lambda *_a, **_k: pytest.fail("stale dispatch"))
    result = skill_starter.run_starter(tmp_path, [item], origin="retry")
    if new_marker:
        assert result == successor == skill_starter.read_marker(tmp_path)
    else:
        assert result["state"] == "pending" and result["results"][item]["code"] == "reset_changed"


@pytest.mark.parametrize("successor", [{}, {"reset_id": "second", "state": "pending"}])
def test_a_reset_worker_dispatched_before_cleanup_cannot_take_the_successor(tmp_path, monkeypatch, successor):
    if successor:
        skill_starter.write_marker(tmp_path, **successor)
    before = skill_starter.read_marker(tmp_path)
    monkeypatch.setattr("ouroboros.settings_integrity.skill_settings", lambda *_a, **_k: pytest.fail("stale dispatch"))
    assert skill_starter.run_starter(tmp_path, None, origin="first_start", expected_reset_id="first") == before
    assert skill_starter.read_marker(tmp_path) == before


def test_starter_reads_current_source_identity_and_trust_at_each_dispatch(tmp_path, monkeypatch):
    from ouroboros import skill_source_install

    selected = dict(_HUB_ROW, url="https://example.invalid/fixture")
    current = dict(selected)
    monkeypatch.setattr("ouroboros.settings_integrity.skill_settings", lambda *_a, **_k: {})
    reads = []
    monkeypatch.setattr("ouroboros.skill_sources.load_sources", lambda _s: reads.append(1) or [dict(current)])
    used = []
    monkeypatch.setattr(skill_source_install, "install_item", lambda _d, item, *, rows, **kw:
                        used.append((item, rows[0]["trust"])) or {"name": "fixture"})
    for item, trust in [("one", "trusted"), ("two", "review")]:
        current["trust"] = trust
        skill_starter._install_ticked(tmp_path, "ouroboros/" + item, [selected], None, False)
    current["url"] += "-other"
    with pytest.raises(skill_source_install.SkillInstallError) as changed:
        skill_starter._install_ticked(tmp_path, "ouroboros/three", [selected], None, False)
    assert changed.value.code == "source_unread" and len(reads) == 3
    assert used == [("ouroboros/one", "trusted"), ("ouroboros/two", "review")]


@pytest.mark.parametrize("origin", ["first_start", "onboarding"])
def test_default_retry_retires_only_unfinished_recommendations(tmp_path, monkeypatch, origin):
    from ouroboros import skill_source_catalog

    item = "ouroboros/calendar"
    entries = [{"name": "calendar", "digest": "fixture", "permissions": []}]
    snapshots = {tmp_path: entries}
    _stub_hub_snapshots(monkeypatch, snapshots)
    monkeypatch.setattr("ouroboros.settings_integrity.skill_settings", lambda *_a, **_k: {})
    monkeypatch.setattr("ouroboros.skill_sources.load_sources", lambda _s: [_HUB_ROW])
    monkeypatch.setattr(skill_starter, "_presented_defaults", lambda *_: [])
    refresh = {"error": "offline"}
    monkeypatch.setattr(skill_source_catalog, "refresh_source", lambda *_: refresh)
    calls = []
    monkeypatch.setattr(skill_starter, "_install_one", lambda _d, item, *_a:
                        calls.append(item) or {"status": "pending"})

    def run(ids=None):
        return skill_starter.run_starter(tmp_path, ids, origin=origin)

    pending = run()
    assert pending["requested"] == [] and pending["state"] == "pending" and not calls
    refresh.update(error="", commit="fixture")
    assert run()["results"][item]["status"] == "pending" and calls == [item]
    entries.clear()
    done = run()
    assert done["state"] == "done" and done["requested"] == [] and item not in done["results"]
    assert calls == [item]
    assert run([item])["requested"] == [item] and calls == [item, item]


def test_a_failed_refresh_never_admits_from_the_cached_snapshot(setup, monkeypatch):
    """F4: a release withdrawn after an earlier read stays out while the source cannot be read again."""
    from ouroboros.skill_source_catalog import read_snapshot, refresh_source

    drive, hub, repo = setup
    row = hub.rows()[1]
    refresh_source(drive, row)
    assert read_snapshot(drive, row) is not None  # an older snapshot is cached
    for meta in ({"error": "offline"}, {"busy": True}):
        monkeypatch.setattr("ouroboros.skill_source_catalog.refresh_source", lambda *_a, meta=meta, **_k: meta)
        marker = skill_starter.run_starter(drive, ["ouroboros/weather"], origin="first_start", repo_dir=repo)
        assert marker["state"] == "pending"
        assert marker["results"]["ouroboros/weather"]["code"] == "source_unread"
        assert read_install_record(drive, "weather") is None


def test_a_default_choice_reports_a_kept_sidecar_copy_as_not_adopted(setup, monkeypatch):
    """F9: on the no-choice path a converted sidecar copy is neither accepted nor switched, and the marker says so."""
    from hashlib import sha256
    from shutil import copytree

    from ouroboros.skill_loader import skill_state_dir_path

    drive, hub, repo = setup
    bucket = drive / "skills" / "ouroboroshub"
    seed = drive / "skills" / "native" / ".bootstrap-seed-complete"
    seed.parent.mkdir()
    seed.write_text("done", encoding="utf-8")
    folder = copytree(hub.work / "skills" / "duckduckgo", bucket / "duckduckgo")
    body = folder / "SKILL.md"
    (folder / ".ouroboroshub.json").write_text(json.dumps({
        "source": "ouroboroshub", "slug": "duckduckgo", "version": "1.0.0", "catalog_url": str(hub.bare),
        "files": [{"path": "SKILL.md", "sha256": sha256(body.read_bytes()).hexdigest()}]}), encoding="utf-8")
    _finish_reset(drive)
    assert skill_starter.classify_first_start(drive, {}) == "fresh"
    assert skill_starter.at_startup(drive, {}, provider_ready=False, repo_dir=repo) == "fresh"
    converted = read_install_record(drive, "duckduckgo")
    assert converted["converted_from"] == ".ouroboroshub.json"
    accepted = []
    monkeypatch.setattr("ouroboros.skill_source_install.accept_and_turn_on",
                        lambda _d, name, **_k: accepted.append(name) or {})
    monkeypatch.setattr("ouroboros.skill_source_install.start_review", lambda *a, **k: threading.Thread())
    committed = {"OUROBOROS_ONBOARDING_COMPLETED_AT": "fixture", skill_starter.RESET_SELECTION_SETTING:
                 skill_starter.reset_selection_for_completion(drive, {}, None)}
    assert skill_starter.after_onboarding(drive, None, repo_dir=repo, reset_settings=committed) == "scheduled"
    assert skill_starter.join_starters()
    marker = skill_starter.read_marker(drive)
    outcome = marker["results"]["ouroboros/duckduckgo"]
    assert (outcome["status"], outcome["code"], outcome["basis"]) == ("skipped", "retained_not_adopted",
                                                                      converted["basis"])
    assert read_install_record(drive, "duckduckgo") == converted
    assert "duckduckgo" not in accepted
    assert not (skill_state_dir_path(drive, "duckduckgo") / "enabled.json").exists()


@pytest.mark.parametrize("case", ["env", "env-link", "git-row"])
def test_explicit_adoption_tolerates_only_its_own_dependency_environment(setup, monkeypatch, case):
    """F2, F6, F16: what the dependency installer built inside a kept copy is no mismatch (and is rebuilt); a
    configured Git starter adopts like a Hub one."""
    from shutil import copytree

    from ouroboros.skill_source_catalog import refresh_source
    from ouroboros.skill_source_install import install_item

    drive, hub, repo = setup
    team = {"id": "team", "name": "Team", "kind": "git", "url": str(hub.bare), "ref": "main", "trust": "review",
            "confirmed": True}
    rows = [*hub.rows(), team]
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(rows))
    for row in rows:
        if row["kind"] in {"hub", "git"}:
            refresh_source(drive, row)
    item_id, name = ("team/notes", "notes") if case == "git-row" else ("ouroboros/weather", "weather")
    folder = copytree(hub.work / "skills" / name, drive / "skills" / "ouroboroshub" / name)
    files = {path: (path.stat().st_ino, path.read_bytes()) for path in folder.iterdir() if path.is_file()}
    if case != "git-row":
        modules = folder / ".ouroboros_env" / "node" / "node_modules"
        modules.mkdir(parents=True)
        (modules / "from-before-reset.txt").write_text("old build", encoding="utf-8")
        if case == "env-link":
            try:
                (folder / "node_modules").symlink_to(".ouroboros_env/node/node_modules", target_is_directory=True)
            except (NotImplementedError, OSError) as exc:
                pytest.skip(f"directory symlink unavailable: {exc}")
    accepted = []

    def accept(_d, skill, **_k):  # the dependency install, substituted: it builds a fresh environment
        accepted.append(skill)
        (folder / ".ouroboros_env").mkdir(exist_ok=True)
        (folder / ".ouroboros_env" / "rebuilt.txt").write_text("new build", encoding="utf-8")
        return {}

    monkeypatch.setattr("ouroboros.skill_source_install.accept_and_turn_on", accept)

    def adopt():
        return install_item(drive, item_id, actor="owner", rows=rows, repo_dir=repo, turn_on_when_ready=True,
                            starter_reset_id="reset-a", starter_adopt=True)

    result = adopt()
    record = read_install_record(drive, name)
    assert record["starter_reset_id"] == "reset-a" and record["source"]["id"] == item_id.split("/")[0]
    assert record["release"]["digest"] == result["digest"] and not result["replaced"]
    assert {path: (path.stat().st_ino, path.read_bytes()) for path in files} == files
    if case == "git-row":
        assert result.get("needs_review") and not accepted  # a review-trust row: the ordinary review follows
        return
    assert accepted == [name] and not (folder / "node_modules").is_symlink()
    assert sorted(p.name for p in (folder / ".ouroboros_env").iterdir()) == ["rebuilt.txt"]
    # A restart before the marker recorded this item: the same choice resumes, keeping what this adoption built.
    again = adopt()
    assert read_install_record(drive, name) == record and again["digest"] == result["digest"]
    assert (folder / ".ouroboros_env" / "rebuilt.txt").is_file()


def test_only_this_successful_reset_mints_a_new_offer(tmp_path, monkeypatch):
    from ouroboros.utils import atomic_write_json
    from supervisor import state_initialization as reset

    native = tmp_path / "skills" / "native"
    native.mkdir(parents=True)
    (native / ".bootstrap-seed-complete").write_text("done", encoding="utf-8")
    atomic_write_json(reset.witness_path(tmp_path), {
        "schema_version": 1, "initialization_id": "old-reset", "phase": "complete", "origin": "owner_reset",
        "reset_receipt": {"initialization_id": "old-reset", "deleted": [], "retained_logs": []}})
    assert reset.read_witness(tmp_path)[0] == "ok"
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda *a, **k: pytest.fail("must not offer or schedule"))
    assert not skill_starter.starter_choice_open(tmp_path, {})
    assert skill_starter.classify_first_start(tmp_path, {}) == "upgrade"

    reset_id = reset.request_runtime_reset(tmp_path, launch_protection=lambda: "local")
    skill_starter.write_marker(tmp_path, state="fresh", reset_id=reset_id)  # crash before publication of the receipt
    assert not skill_starter.starter_choice_open(tmp_path, {})
    assert skill_starter.classify_first_start(tmp_path, {}) == "upgrade"
    assert not skill_starter.reset_selection_for_completion(tmp_path, {}, ["builtin/telegram"])
    assert skill_starter.at_startup(tmp_path, {}, provider_ready=True) == "upgrade"


def test_upgrades_install_nothing_and_new_headless_installs_start(setup, monkeypatch):
    drive, _hub, repo = setup
    scheduled = []
    monkeypatch.setattr(skill_starter, "schedule_starter",
                        lambda d, ids, origin, repo_dir=None: scheduled.append((ids, origin)))
    skill_starter._write_marker(drive, state="upgrade")
    assert skill_starter.at_startup(drive, {}, provider_ready=True, repo_dir=repo) == "upgrade" and not scheduled
    skill_starter.marker_path(drive).unlink()
    skill_starter._write_marker(drive, state="fresh")
    assert skill_starter.at_startup(drive, {}, provider_ready=False, repo_dir=repo) == "fresh" and not scheduled
    assert skill_starter.at_startup(drive, {}, provider_ready=True, repo_dir=repo) == "scheduled"
    assert scheduled == [(None, "first_start")]


def test_run_installs_builtins_offline_and_retries_an_unread_hub_later(setup, monkeypatch):
    drive, hub, repo = setup
    rows = hub.rows()
    rows[1]["url"] = rows[2]["url"] = str(hub.root / "unreachable.git")
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(rows))
    monkeypatch.setattr("ouroboros.skill_source_install.start_review", lambda *a, **k: threading.Thread())
    marker = skill_starter.run_starter(drive, ["builtin/telegram", "ouroboros/duckduckgo"], origin="onboarding",
                                       repo_dir=repo)
    assert marker["state"] == "pending"
    assert marker["results"]["builtin/telegram"]["status"] == "installed"
    assert marker["results"]["ouroboros/duckduckgo"]["code"] == "source_unread"
    assert read_install_record(drive, "telegram")["source"]["id"] == "builtin"
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(hub.rows()))
    marker = skill_starter.run_starter(drive, marker["requested"], origin="retry", repo_dir=repo)
    assert marker["state"] == "done" and marker["results"]["ouroboros/duckduckgo"]["status"] == "installed"
    assert read_install_record(drive, "duckduckgo")["basis"] == "trusted"
    assert skill_starter.after_onboarding(drive, ["builtin/unix_computer_use"]) == "done"  # never runs twice


def test_a_ticked_skill_already_installed_that_nobody_switched_is_turned_on_like_a_new_one(setup, monkeypatch):
    """A Reset keeps the payloads: a ticked skill found already installed, with no enable choice recorded, takes the
    path a new install takes (its record asks to turn on when ready; the acceptance applies the install's own
    auto-grant, dependencies and turn-on). One somebody switched, or a build that asks no first enablement, does not."""
    from ouroboros.skill_loader import save_enabled, skill_state_dir_path

    drive, hub, repo = setup
    accepted, requested = [], []
    monkeypatch.setattr("ouroboros.skill_source_install.run_in_lane", lambda _d, _k, _i, job, **_kw: job())
    monkeypatch.setattr("ouroboros.skill_source_install.install_item",
                        lambda *a, **k: {"name": "telegram", "already_installed": True})
    monkeypatch.setattr("ouroboros.skill_source_install.accept_and_turn_on",
                        lambda _d, name, **k: accepted.append(name) or {"turn_on": "enabled"})
    monkeypatch.setattr("ouroboros.skill_install_record.update_install_record",
                        lambda _d, name, **changes: requested.append((name, changes)))
    assert skill_starter._install_one(drive, "builtin/telegram", hub.rows(), repo)["status"] == "installed"
    assert (accepted, requested) == (["telegram"], [("telegram", {"turn_on_when_ready": True})])
    save_enabled(drive, "telegram", False, actor="owner_ui")  # somebody switched it: that choice stands
    skill_starter._install_one(drive, "builtin/telegram", hub.rows(), repo)
    (skill_state_dir_path(drive, "telegram") / "enabled.json").unlink()
    monkeypatch.setattr("ouroboros.config.get_starter_skills_turn_on", lambda: False)  # the build asks no first turn-on
    skill_starter._install_one(drive, "builtin/telegram", hub.rows(), repo)
    assert accepted == ["telegram"] and len(requested) == 1


def test_review_items_start_their_review_and_an_empty_choice_finishes(setup, monkeypatch):
    drive, hub, repo = setup
    reviews = []
    monkeypatch.setattr("ouroboros.skill_source_install.start_review", lambda d, name, **k: reviews.append(name) or threading.Thread())
    marker = skill_starter.run_starter(drive, ["ouroboros-community/notes"], origin="onboarding", repo_dir=repo)
    assert marker["results"]["ouroboros-community/notes"]["basis"] == "review" and reviews == ["notes"]
    other = drive.parent / "other"
    other.mkdir()
    assert skill_starter.after_onboarding(other, []) == "done"
    assert skill_starter.read_marker(other)["requested"] == []


@pytest.mark.parametrize("state, open_", [("", True), ("fresh", True), ("done", False), ("running", False),
                                           ("pending", False), ("upgrade", False)])
def test_the_setup_choice_is_open_exactly_where_finish_honors_the_ticks(tmp_path, monkeypatch, state, open_):
    """The setup's Skills step is offered only where ``after_onboarding`` would install the ticks: a root whose starter
    list never ran. Asking writes nothing; the same root then honors (or ignores) a completed setup's choice."""
    scheduled = []
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda d, ids, origin, repo_dir=None: scheduled.append(ids))
    if state:
        skill_starter._write_marker(tmp_path, state=state)
    before = skill_starter.marker_path(tmp_path).read_bytes() if state else None
    assert skill_starter.starter_choice_open(tmp_path, {}) is open_
    assert (skill_starter.marker_path(tmp_path).read_bytes() if state else None) == before, "asking wrote the marker"
    assert not skill_starter.marker_path(tmp_path).exists() or state, "asking classified the root"
    outcome = skill_starter.after_onboarding(tmp_path, ["builtin/telegram"])
    assert (outcome == "scheduled" and scheduled == [["builtin/telegram"]]) is open_, outcome


def test_an_unclassified_root_with_an_earlier_life_offers_no_choice(tmp_path, monkeypatch):
    """Before startup classifies a root, the evidence ``classify_first_start`` reads decides; an unreadable marker
    offers nothing rather than ticks a completed setup would ignore."""
    assert skill_starter.starter_choice_open(tmp_path, {}) is True
    assert skill_starter.starter_choice_open(tmp_path, {"OUROBOROS_ONBOARDING_COMPLETED_AT": "2026-11-21T10:00:00Z"}) is False
    (tmp_path / "skills" / "native").mkdir(parents=True)
    (tmp_path / "skills" / "native" / ".bootstrap-seed-complete").write_text("done", encoding="utf-8")
    assert skill_starter.starter_choice_open(tmp_path, {}) is False
    monkeypatch.setattr(skill_starter, "strict_marker", lambda _root: (_ for _ in ()).throw(OSError("unreadable")))
    assert skill_starter.starter_choice_open(tmp_path / "other", {}) is False


def test_onboarding_choices_confirm_hub_rows_and_refuse_malformed_input(setup):
    _drive, hub, _repo = setup
    settings = {"OUROBOROS_SKILL_SOURCES": json.dumps(hub.rows())}
    out = skill_starter.onboarding_skill_choices({"skill_source_trust": {"ouroboros-community": "trusted"}}, settings)
    rows = {row["id"]: row for row in json.loads(out["OUROBOROS_SKILL_SOURCES"])}
    assert rows["ouroboros-community"]["trust"] == "trusted" and rows["ouroboros-community"]["confirmed"]
    assert skill_starter.onboarding_skill_choices({"starter_skills": ["a/b"]}, settings) == {}
    for bad in ({"starter_skills": [1]}, {"skill_source_trust": {"ouroboros": "maybe"}},
                {"skill_source_trust": {"missing": "review"}}, {"skill_source_trust": ["x"]}):
        with pytest.raises(ValueError):
            skill_starter.onboarding_skill_choices(bad, settings)


def test_startup_classifies_the_data_root_before_the_builtin_startup_work(tmp_path, monkeypatch):
    order = []
    monkeypatch.setattr("ouroboros.launcher_bootstrap.ensure_data_skills_seeded",
                        lambda: order.append(("builtins", skill_starter.read_marker(tmp_path).get("state"))))
    monkeypatch.setattr(skill_starter, "at_startup",
                        lambda _drive, _settings, provider_ready: order.append(("sources", provider_ready)) or "fresh")
    assert skill_starter.skills_startup(tmp_path, {}, provider_ready=True) == "fresh"
    assert order == [("builtins", "fresh"), ("sources", True)]


@pytest.mark.parametrize("fails", [False, True])
def test_scheduled_starters_have_a_bounded_joinable_owner(tmp_path, monkeypatch, fails):
    import threading

    entered, release, finished = (threading.Event() for _ in range(3))

    def run(*args, **kwargs):
        entered.set()
        assert release.wait(60)
        finished.set()
        if fails:
            raise RuntimeError("starter failed")

    monkeypatch.setattr(skill_starter, "run_starter", run)
    thread = skill_starter.schedule_starter(tmp_path, None, origin="onboarding")
    try:
        assert entered.wait(60)
        assert not skill_starter.join_starters(timeout=0)
        assert thread.is_alive() and not finished.is_set()
        release.set()
        assert skill_starter.join_starters(timeout=60)
        assert not thread.is_alive() and finished.is_set()
        assert skill_starter.join_starters(timeout=0)
    finally:
        release.set()
        thread.join(60)


def test_shared_test_finalizer_joins_onboarding_work(tmp_path, monkeypatch, request):
    import threading
    from contextlib import contextmanager
    from tests import conftest

    assert "_join_starter_threads" in request.fixturenames
    entered, release, finished = (threading.Event() for _ in range(3))

    def run(*args, **kwargs):
        entered.set()
        assert release.wait(60)
        finished.set()

    monkeypatch.setattr(skill_starter, "run_starter", run)
    finalizer = contextmanager(conftest._join_starter_threads.__wrapped__)
    thread = None
    try:
        with finalizer(monkeypatch, None):
            assert skill_starter.after_onboarding(tmp_path, None) == "scheduled"
            assert entered.wait(60)
            thread = next(t for t in threading.enumerate() if t.name == "starter-skills")
            original_join = thread.join

            def join(timeout=None):
                release.set()  # completion is possible only once the owner actually joins
                original_join(timeout)

            monkeypatch.setattr(thread, "join", join)
        assert finished.is_set() and not thread.is_alive()
    finally:
        release.set()
        if thread is not None:
            thread.join(60)


def test_shared_test_seam_keeps_the_starter_off_unless_a_test_opts_in(tmp_path, monkeypatch):
    """Outside ``starter_skills`` an onboarding completion (or a fresh boot) schedules nothing that
    runs, so no ordinary test clones the skill sources from GitHub; a marked test runs it for real."""
    import threading
    from contextlib import contextmanager
    from types import SimpleNamespace
    from tests import conftest

    ran = threading.Event()
    monkeypatch.setattr(skill_starter, "run_starter", lambda *_a, **_k: ran.set())
    seam = contextmanager(conftest._starter_skills_stay_off.__wrapped__)

    def marked(*marks):  # the fixture's ``request``: a node that carries exactly ``marks``
        return SimpleNamespace(node=SimpleNamespace(get_closest_marker=lambda name: name if name in marks else None))

    with pytest.MonkeyPatch.context() as patch, seam(marked(), patch):
        assert skill_starter.after_onboarding(tmp_path / "ordinary", None) == "scheduled"
        assert skill_starter.join_starters(timeout=60) and not ran.is_set()
    with pytest.MonkeyPatch.context() as patch, seam(marked("starter_skills"), patch):
        assert skill_starter.after_onboarding(tmp_path / "opted-in", None) == "scheduled"
        assert skill_starter.join_starters(timeout=60) and ran.is_set()


_HUB_ROW = {"id": "ouroboros", "name": "Official", "kind": "hub", "trust": "trusted", "part": "official",
            "url": "https://example.invalid/official", "confirmed": True}


def _voice_entry(name, keys):
    return {"name": name, "digest": f"fixture-{name}", "permissions": ["realtime_provider"], "needs_keys": keys}


def _stub_hub_snapshots(monkeypatch, snapshots):
    """Inert Official snapshots at the cache boundary; the built-in projection stays real."""
    from ouroboros import skill_source_catalog

    def read(drive, _row):
        entries = snapshots.get(drive)
        if entries is not None:
            return {"entries": entries,
                    "official": {e["name"]: {"digest": e["digest"], "recommended": True} for e in entries}}

    real = skill_source_catalog.snapshot_for

    def fake(drive, row, **kw):
        if row["kind"] != "hub":
            return real(drive, row, **kw)
        snapshot = read(drive, row)
        return snapshot, {"state": "ready" if snapshot is not None else "reading"}

    monkeypatch.setattr(skill_source_catalog, "snapshot_for", fake)
    monkeypatch.setattr(skill_source_catalog, "read_snapshot", read)


def test_official_hub_voice_default_is_gated_by_the_hosts_own_keys_only(tmp_path, monkeypatch):
    entries = [
        _voice_entry("gemini_live", ["GEMINI_API_KEY"]),
        _voice_entry("novel_voice", ["NOVEL_PROVIDER_KEY"]),
        _voice_entry("with_optional_setting", ["GEMINI_API_KEY", "VOICE_REGION"]),
        _voice_entry("with_two_providers", ["GEMINI_API_KEY", "XAI_API_KEY"]),
        _voice_entry("no_declared_keys", []),
        {"name": "calendar", "digest": "synthetic-c", "permissions": ["net"], "needs_keys": ["GEMINI_API_KEY"]},
    ]
    _stub_hub_snapshots(monkeypatch, {tmp_path: entries})

    class FixtureSettings(dict):
        def get(self, key, default=None):
            assert key not in {"NOVEL_PROVIDER_KEY", "VOICE_REGION"}, "an unsupported declaration adds no settings read"
            return super().get(key, default)

    settings = FixtureSettings(GEMINI_API_KEY="fixture-gemini-key", XAI_API_KEY="fixture-xai-key")
    monkeypatch.setattr("ouroboros.settings_integrity.skill_settings", lambda *_a, **_k: settings)

    def offer():
        reply = skill_starter.starter_groups(tmp_path, rows=[_BUNDLED_SOURCE, _HUB_ROW], repo_dir=_BODY)
        assert "fixture-" not in json.dumps(reply), "an offer exposes presence, not settings values"
        return {item["id"]: item for group in reply["groups"] for item in group["items"]}

    items = offer()
    assert items["ouroboros/gemini_live"]["default_with_keys"] == {"GEMINI_API_KEY": True}
    assert items["ouroboros/gemini_live"]["recommended"]
    for item in entries[1:-1]:
        row = items[f"ouroboros/{item['name']}"]
        assert row["default_with_keys"] == {} and not row["recommended"], row
    # The voice gate does not reach a non-voice skill even when it names a known key.
    assert "default_with_keys" not in items["ouroboros/calendar"] and items["ouroboros/calendar"]["recommended"]
    settings["GEMINI_API_KEY"] = ""
    items = offer()
    assert items["ouroboros/gemini_live"]["default_with_keys"] == {"GEMINI_API_KEY": False}
    assert not items["ouroboros/gemini_live"]["recommended"]
    settings[skill_starter.STARTER_SETTING] = []
    assert not any("default_with_keys" in item for item in offer().values()), "an explicit empty choice wins"


def test_onboarding_fallback_drops_keyless_official_hub_voice_but_headless_keeps_it(tmp_path, monkeypatch):
    from ouroboros import settings_integrity, skill_source_catalog

    snapshots = {}
    _stub_hub_snapshots(monkeypatch, snapshots)
    entries = [_voice_entry("openai_realtime", ["OPENAI_API_KEY"]), _voice_entry("gemini_live", ["GEMINI_API_KEY"]),
               _voice_entry("unconfirmed_voice", ["OPENAI_API_KEY", "VOICE_REGION"]),
               {"name": "fixture_calendar", "digest": "synthetic", "permissions": ["net"], "needs_keys": ["VOICE_REGION"]}]
    settings = {"OUROBOROS_SKILL_SOURCES": json.dumps([_BUNDLED_SOURCE, _HUB_ROW]),
                "OPENAI_API_KEY": "fixture-openai-key"}
    monkeypatch.setattr(settings_integrity, "skill_settings", lambda *_a, **_k: settings)
    openai, gemini, unconfirmed, calendar = (f"ouroboros/{e['name']}" for e in entries)
    attempted = []

    def refresh(drive, row):
        assert not any(item.startswith("ouroboros/") for root, item in attempted if root == drive) or drive in snapshots
        snapshots[drive] = list(entries)  # the first actual read, not a warm offer
        return {"commit": "fixture", "error": ""}  # update_clone's meta of a completed fetch

    def install(drive, item_id, *_):
        prior = (drive, item_id) in attempted
        attempted.append((drive, item_id))
        return {"status": "pending" if item_id == openai and drive == tmp_path and not prior else "installed"}

    monkeypatch.setattr(skill_source_catalog, "refresh_source", refresh)
    monkeypatch.setattr(skill_starter, "_install_one", install)

    def run(root=tmp_path, origin="onboarding", ids=None):
        return skill_starter.run_starter(root, ids, origin=origin, repo_dir=_BODY)

    assert skill_source_catalog.read_snapshot(tmp_path, _HUB_ROW) is None
    first = run()
    assert first["state"] == "pending"
    assert openai in first["requested"] and first["results"][openai]["status"] == "pending"
    assert calendar in first["requested"] and not {gemini, unconfirmed}.intersection(first["requested"])
    assert not {(tmp_path, gemini), (tmp_path, unconfirmed)}.intersection(attempted)

    # Existing ticks and unticks stay when effective settings change. A freshly read Hub row still gets a decision.
    settings.update(OPENAI_API_KEY="", GEMINI_API_KEY="fixture-gemini-key", XAI_API_KEY="fixture-xai-key")
    entries.append(_voice_entry("grok_realtime", ["XAI_API_KEY"]))
    second = run()
    assert second["state"] == "done" and second["results"][openai]["status"] == "installed"
    assert second["requested"] == [*first["requested"], "ouroboros/grok_realtime"]

    headless = run(tmp_path / "headless", "first_start")
    assert {openai, gemini, unconfirmed, calendar} <= set(headless["requested"])
    assert run(tmp_path / "manual", ids=[unconfirmed])["requested"] == [unconfirmed]
    settings[skill_starter.STARTER_SETTING] = [unconfirmed]
    assert run(tmp_path / "configured")["requested"] == [unconfirmed]


def _file_only_official_hub(root):
    """An Official hub folder as the catalog parses it: a hosted skill whose manifest is read, and a pointer entry
    whose manifest lies in an author repository nothing here fetches. Files only: no git, no network."""
    from tests._skill_source_fixtures import entry, write_skill

    hub = root / "hub"
    (hub / "entries").mkdir(parents=True)
    (hub / "hub.json").write_text(json.dumps({"schema_version": 2, "name": "Fixture", "maintainer": "m"}),
                                  encoding="utf-8")
    write_skill(hub / "skills", "hosted_calendar")
    entries = {"hosted_calendar": entry("hosted_calendar", "1" * 64),
               "author_hosted": entry("author_hosted", "2" * 64, source={
                   "kind": "git", "repo": "https://example.invalid/author/skill", "path": "", "commit": "3" * 40})}
    for name, value in entries.items():
        (hub / "entries" / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    (hub / "official.json").write_text(json.dumps({"schema_version": 1, "maintainer": "m", "endorsements": [
        {"name": name, "digest": value["digest"], "recommended": True} for name, value in entries.items()]}),
        encoding="utf-8")
    return hub


def test_unread_pointer_manifest_is_unknown_not_non_voice_and_only_the_owner_ticks_it(tmp_path, monkeypatch):
    """Onboarding leaves an Official release it cannot read to the owner; headless defaults and ticks are unchanged."""
    import copy

    from ouroboros import settings_integrity, skill_source_catalog as catalog, skill_source_git

    hub = _file_only_official_hub(tmp_path)
    row = {**_HUB_ROW, "url": "https://example.invalid/fixture-hub"}  # a row the settings reader accepts
    snapshot = catalog.parse_hub_tree(hub)
    assert not snapshot["problems"], snapshot["problems"]
    hosted_id, pointer_id = "ouroboros/hosted_calendar", "ouroboros/author_hosted"

    def items(shown):
        return {item["name"]: item for item in catalog.items_for(row, shown)}

    facts = {"type", "needs_keys", "permissions"}
    assert items(snapshot)["hosted_calendar"]["permissions"] == [], "a read manifest that declares nothing is known"
    assert not facts & set(items(snapshot)["author_hosted"]), "an unread one has no facts, not empty ones"
    older = copy.deepcopy(snapshot)  # a snapshot cached before this: a pointer stored empty lists it never read
    next(e for e in older["entries"] if e["name"] == "author_hosted").update(type="", needs_keys=[], permissions=[])
    assert not facts & set(items(older)["author_hosted"])

    def refuse(*_args, **_kwargs):
        pytest.fail("neither the offer nor the installer's defaults fetch a release")

    monkeypatch.setattr(catalog, "checkout_at_commit", refuse)
    monkeypatch.setattr(skill_source_git, "checkout_at_commit", refuse)
    snapshots = {}
    _stub_hub_snapshots(monkeypatch, snapshots)
    snapshots[tmp_path] = snapshot["entries"]
    monkeypatch.setattr(settings_integrity, "skill_settings",
                        lambda *_a, **_k: {"OUROBOROS_SKILL_SOURCES": json.dumps([_BUNDLED_SOURCE, row])})
    reply = skill_starter.starter_groups(tmp_path, rows=[_BUNDLED_SOURCE, row], repo_dir=_BODY)
    offer = {item["id"]: item for group in reply["groups"] for item in group["items"]}
    assert offer[hosted_id]["recommended"] and "default_with_keys" not in offer[hosted_id]
    assert not offer[pointer_id]["recommended"] and offer[pointer_id]["default_with_keys"] == {}

    monkeypatch.setattr(skill_starter, "_install_one", lambda *_args: {"status": "installed"})
    monkeypatch.setattr(catalog, "refresh_source", lambda drive, _row, **_kw: snapshots.update(
        {drive: snapshot["entries"]}) or {"commit": "fixture", "error": ""})  # a completed fetch's meta

    def run(name, ids, origin):
        return skill_starter.run_starter(tmp_path / name, ids, origin=origin, repo_dir=_BODY)["requested"]

    wizard = run("wizard", None, "onboarding")
    assert hosted_id in wizard and pointer_id not in wizard, "no default from facts the host does not hold"
    assert pointer_id in run("headless", None, "first_start"), "the headless default list is unchanged"
    assert run("manual", [pointer_id], "onboarding") == [pointer_id], "an explicit tick installs it"


@pytest.mark.parametrize("path", ["headless", "finish-without-choice"])
def test_a_kept_unchanged_builtin_lands_on_the_default_path(setup, monkeypatch, path):
    """W3-1 pin, with the real installer: after Reset a built-in kept exactly as bundled is the app's own copy, so
    the headless default and a Finish that never sent ``starter_skills`` install it under this Reset's choice;
    an edited one is left as it is (``name_taken``)."""
    from shutil import copytree
    from types import SimpleNamespace

    from ouroboros import skill_builtin

    drive, hub, repo = setup
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps(hub.rows()[:1]))  # the built-in source alone: no reads
    kept = {}
    for name in ("telegram", "unix_computer_use"):
        kept[name] = copytree(repo / "skills" / name, drive / "skills" / "native" / name)
        (kept[name] / ".seed-origin").write_text("seeded_from=skills\nsource=builtin\n", encoding="utf-8")
    (kept["unix_computer_use"] / "notes.txt").write_text("an owner's edit", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_STARTER_SKILLS", "")
    reset_id = _finish_reset(drive)
    assert skill_starter.classify_first_start(drive, {}) == "fresh"
    for name, folder in kept.items():
        skill = SimpleNamespace(location="native", name=name, skill_dir=folder,
                                manifest=SimpleNamespace(version="1.3.2" if name == "telegram" else "0.4.3"))
        assert skill_builtin.record_converted_builtin(drive, skill, [], seed_dir=repo / "skills")
    assert read_install_record(drive, "unix_computer_use")["modified"]
    accepted = []
    monkeypatch.setattr("ouroboros.skill_source_install.accept_and_turn_on",
                        lambda _d, name, **_k: accepted.append(name) or {})
    monkeypatch.setattr("ouroboros.skill_source_install.settle_pending_updates_at_startup", lambda *_: None)
    if path == "headless":
        assert skill_starter.at_startup(drive, {}, provider_ready=True, repo_dir=repo) == "scheduled"
    else:
        committed = {"OUROBOROS_ONBOARDING_COMPLETED_AT": "fixture", skill_starter.RESET_SELECTION_SETTING:
                     skill_starter.reset_selection_for_completion(drive, {}, None)}
        assert skill_starter.after_onboarding(drive, None, repo_dir=repo, reset_settings=committed) == "scheduled"
    assert skill_starter.join_starters()
    marker = skill_starter.read_marker(drive)
    assert marker["results"]["builtin/telegram"]["status"] == "installed", marker["results"]
    record = read_install_record(drive, "telegram")
    assert record["starter_reset_id"] == reset_id and record["basis"] == "trusted" and "converted_from" not in record
    assert accepted == ["telegram"] and (kept["telegram"] / ".seed-origin").is_file()
    # An explicit tick of the edited one is refused, its files and record kept.
    edited = read_install_record(drive, "unix_computer_use")
    skill_starter.update_marker(drive, lambda m: {"state": "running", "requested": ["builtin/unix_computer_use"]})
    outcome = skill_starter._install_one(drive, "builtin/unix_computer_use", hub.rows()[:1], repo, reset_id)
    assert (outcome["status"], outcome["code"]) == ("skipped", "name_taken")
    assert read_install_record(drive, "unix_computer_use") == edited and (kept["unix_computer_use"] / "notes.txt").is_file()


def test_a_finish_committed_first_wins_over_the_headless_default(tmp_path, monkeypatch):
    """W3-2: the headless claim reads the committed document under the settings writer; a Finish that committed its
    choice first is the one that runs, and a Finish later than the claim refuses its stale choice in its lock."""
    reset_id = _finish_reset(tmp_path)
    committed = {"OUROBOROS_ONBOARDING_COMPLETED_AT": "fixture",
                 skill_starter.RESET_SELECTION_SETTING: json.dumps({"reset_id": reset_id, "ids": []})}
    document = [committed]
    monkeypatch.setattr("ouroboros.config.load_settings_lock_held", lambda **_k: document[0])
    monkeypatch.setattr("ouroboros.skill_install_record.convert_legacy_records", lambda *_: None)
    monkeypatch.setattr("ouroboros.skill_source_install.settle_pending_updates_at_startup", lambda *_: None)
    monkeypatch.setattr("ouroboros.onboarding_connections.settle_later", lambda *_: None)
    scheduled = []
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda *a, **k: scheduled.append(k.get("origin")))
    assert skill_starter.at_startup(tmp_path, {}, provider_ready=True) == "done"  # the boot read predates Finish
    marker = skill_starter.read_marker(tmp_path)
    assert (marker["state"], marker["origin"], marker["reset_reselect"], scheduled) == ("done", "onboarding", True, [])

    other = tmp_path / "other"
    other.mkdir()
    reset_id = _finish_reset(other)
    document[0] = {}
    choice = json.dumps({"reset_id": reset_id, "ids": ["builtin/telegram"]})
    assert skill_starter.reset_claim_refusal(other, choice, {}) == ""  # the offer is still open
    assert skill_starter.at_startup(other, {}, provider_ready=True) == "scheduled" and scheduled == ["first_start"]
    assert skill_starter.reset_claim_refusal(other, choice, {})  # claimed: the late Finish writes nothing
    # W4-4: the owner's own ticks that found the offer claimed are refused too, never dropped; without ticks (the
    # refreshed wizard) the Finish goes ahead, and an ordinary first setup never meets this refusal.
    # W5-9: the check only reads; the same ticks are refused again on every Start, never accepted because an earlier
    # refusal was answered, and a fresh form without the step's field (the reloaded wizard) goes ahead.
    before = skill_starter.marker_path(other).read_bytes()
    assert skill_starter.reset_claim_refusal(other, "", {}, explicit=True) == skill_starter.CLAIMED_REFUSAL
    assert skill_starter.reset_claim_refusal(other, "", {}, explicit=True) == skill_starter.CLAIMED_REFUSAL
    assert skill_starter.reset_claim_refusal(other, choice, {}) == skill_starter.CLAIMED_REFUSAL
    assert skill_starter.marker_path(other).read_bytes() == before
    assert skill_starter.reset_claim_refusal(other, "", {}) == ""
    assert skill_starter.reset_claim_refusal(tmp_path / "ordinary", "", {}, explicit=True) == ""
    assert skill_starter.reset_claim_refusal(other, choice, {skill_starter.RESET_SELECTION_SETTING: choice}) == ""


def test_an_unreadable_policy_leaves_the_reset_choice_pending(tmp_path, monkeypatch):
    """W3-5: the settings that choose and dispatch are read strictly; an unreadable document decides nothing."""
    from ouroboros import settings_integrity, skill_source_install
    from ouroboros.settings_integrity import SettingsDocumentUnknown

    reset_id = _finish_reset(tmp_path)
    skill_starter.update_marker(tmp_path, lambda m: {"state": "pending", "origin": "onboarding", "results": {},
                                                     "requested": ["builtin/example"], "reset_reselect": True,
                                                     "resolve_default": False})

    def unreadable(*_a, strict=False, **_k):
        if strict:
            raise SettingsDocumentUnknown("fixture document is unreadable")
        return {}

    monkeypatch.setattr(settings_integrity, "skill_settings", unreadable)
    monkeypatch.setattr(skill_starter, "_install_one", lambda *a, **k: pytest.fail("nothing is installed from a guess"))
    marker = skill_starter.run_starter(tmp_path, None, origin="onboarding")
    assert marker["state"] == "pending" and marker["results"] == {} and marker["reset_id"] == reset_id
    monkeypatch.undo()
    monkeypatch.setattr(settings_integrity, "skill_settings", unreadable)
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _k, _i, job, **_kw: job())
    monkeypatch.setattr(skill_source_install, "install_item", lambda *a, **k: pytest.fail("no install"))
    skill_starter.update_marker(tmp_path, lambda m: {"state": "running"})
    outcome = skill_starter._install_one(tmp_path, "builtin/example", [_BUNDLED_SOURCE], None, reset_id)
    assert (outcome["status"], outcome["code"]) == ("pending", "source_unread")


def test_an_explicit_choice_keeps_the_source_view_it_was_made_in(setup, monkeypatch):
    """W3-12: Finish persists each ticked source's key and part; a retry installs only from that view, with the
    trust the current policy gives it."""
    from ouroboros import skill_source_install
    from ouroboros.skill_sources import source_key

    drive, hub, _repo = setup
    rows = hub.rows()
    reset_id = _finish_reset(drive)
    selection = json.loads(skill_starter.reset_selection_for_completion(
        drive, {}, ["ouroboros/duckduckgo"], settings={"OUROBOROS_SKILL_SOURCES": json.dumps(rows)},
        shown={"ouroboros/duckduckgo": skill_sources.source_token(rows[1])}))
    assert selection["sources"] == {"ouroboros": {"key": source_key(rows[1]), "part": "official"}}
    installs = []
    monkeypatch.setattr(skill_source_install, "run_in_lane", lambda _d, _k, _i, job, **_kw: job())
    monkeypatch.setattr(skill_source_install, "install_item", lambda *a, **k: installs.append(k) or {"name": "x"})
    skill_starter.update_marker(drive, lambda m: {"state": "running", "origin": "onboarding", "reset_reselect": True,
                                                  "requested": ["ouroboros/duckduckgo"],
                                                  "selected_sources": selection["sources"]})
    assert skill_starter._install_one(drive, "ouroboros/duckduckgo", rows, None, reset_id)["status"] == "installed"
    assert installs[0]["starter_adopt"] and installs[0]["rows"][1]["trust"] == rows[1]["trust"]
    skill_starter.update_marker(drive, lambda m: {"selected_sources": {"ouroboros": {"key": "another-view",
                                                                                     "part": "official"}}})
    outcome = skill_starter._install_one(drive, "ouroboros/duckduckgo", rows, None, reset_id)
    assert (outcome["status"], outcome["code"], len(installs)) == ("failed", "source_changed", 1)


def test_the_default_run_reads_only_rows_that_can_give_a_default_or_hold_a_choice(setup, monkeypatch):
    """W3-8: a default run refreshes the Official Hub part and rows with an outstanding choice, never every row."""
    from ouroboros import skill_source_catalog

    drive, hub, repo = setup
    team = {"id": "team", "name": "Team", "kind": "git", "url": str(hub.bare), "ref": "main", "trust": "review",
            "confirmed": True}
    monkeypatch.setenv("OUROBOROS_SKILL_SOURCES", json.dumps([*hub.rows(), team]))
    read = []
    monkeypatch.setattr(skill_source_catalog, "refresh_source", lambda _d, row, **_k: read.append(row["id"]) or None)
    monkeypatch.setattr(skill_starter, "_install_one", lambda *_a: {"status": "installed"})
    skill_starter.run_starter(drive, None, origin="first_start", repo_dir=repo)
    assert read == ["ouroboros"]
    read.clear()
    skill_starter.marker_path(drive).unlink()
    monkeypatch.setenv("OUROBOROS_STARTER_SKILLS", json.dumps(["team/notes"]))
    skill_starter.run_starter(drive, None, origin="first_start", repo_dir=repo)
    assert read == ["team"]


@pytest.mark.parametrize("damage", ["{cut short", "[]", "directory"])
def test_a_marker_that_stands_unread_is_never_replaced_or_reported_as_an_outcome(tmp_path, monkeypatch, damage):
    """Inert files: every shared writer and the start leave what stands there as it is; only true absence is a new
    root, and the owner's Reset mints its own marker over an empty one."""
    path = skill_starter.marker_path(tmp_path)
    path.parent.mkdir(parents=True)
    if damage == "directory":
        path.mkdir()
    else:
        path.write_text(damage, encoding="utf-8")
    monkeypatch.setattr("ouroboros.skill_install_record.convert_legacy_records", lambda *_: None)
    monkeypatch.setattr("ouroboros.skill_source_install.settle_pending_updates_at_startup", lambda *_: None)
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda *a, **k: pytest.fail("nothing is scheduled"))
    assert skill_starter.classify_first_start(tmp_path, {}) == "error"
    assert skill_starter.at_startup(tmp_path, {}, provider_ready=True) == "error"
    assert skill_starter.starter_choice_open(tmp_path, {}) is False
    for write in (lambda: skill_starter.write_marker(tmp_path, state="done"),
                  lambda: skill_starter.update_marker(tmp_path, lambda _m: {"state": "done"}),
                  lambda: skill_starter.after_onboarding(tmp_path, []),
                  lambda: skill_starter.after_onboarding(tmp_path, ["builtin/telegram"])):
        with pytest.raises(skill_starter.MarkerUnreadable):
            write()
    assert path.is_dir() if damage == "directory" else path.read_text(encoding="utf-8") == damage


def test_true_absence_and_an_explicit_reset_still_start_anew(tmp_path):
    assert skill_starter.classify_first_start(tmp_path / "clean", {}) == "fresh"
    root = tmp_path / "reset"
    root.mkdir()
    reset_id = _finish_reset(root)
    marker = skill_starter.read_marker(root)
    assert (marker["state"], marker["reset_id"]) == ("fresh", reset_id)
