"""Onboarding completion carries the starter skills and the two hub rows' trust in its one write; the setup offers
its Skills step only where that completion honors the ticks."""

from __future__ import annotations

import json

import pytest

from tests.test_onboarding_complete_endpoint import WIZARD_PAYLOAD, _stub_setup_read, onboarding  # noqa: F401  (fixture)
from tests.test_onboarding_consciousness_offer import _client, _tree


def test_starter_choices_and_hub_trust_join_the_one_completion_write(onboarding):  # noqa: F811
    trust = {"ouroboros": "trusted", "ouroboros-community": "review"}
    response = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD, "starter_skills": ["builtin/telegram", "ouroboros/duckduckgo"],
        "skill_source_trust": trust})
    assert response.status_code == 200, response.text
    rows = {row["id"]: row for row in json.loads(onboarding.saved()["OUROBOROS_SKILL_SOURCES"])}
    assert rows["ouroboros"]["confirmed"] is True and rows["ouroboros-community"]["confirmed"] is True
    assert rows["ouroboros-community"]["trust"] == "review" and rows["builtin"]["trust"] == "trusted"
    assert [ids for _drive, ids in onboarding.calls["starter"]] == [["builtin/telegram", "ouroboros/duckduckgo"]]


@pytest.mark.parametrize("body, handed", [({"starter_skills": []}, []), ({}, None)], ids=["all-cleared", "no-choice"])
def test_cleared_ticks_are_an_explicit_empty_choice_and_no_choice_keeps_the_defaults(onboarding, body, handed):  # noqa: F811
    """Untick all on the Skills step sends ``[]``: the installer is handed nothing to install. A page that offers no
    choice sends no field: the installer resolves the recommended list itself (``after_onboarding(root, None)``)."""
    response = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, **body})
    assert response.status_code == 200, response.text
    assert [ids for _drive, ids in onboarding.calls["starter"]] == [handed]


@pytest.mark.parametrize("choice", [["builtin/telegram"], [], None], ids=["selected", "cleared", "no-choice"])
def test_reset_recovers_the_first_committed_selection_even_without_the_handoff(onboarding, monkeypatch, choice):  # noqa: F811
    from ouroboros import skill_starter
    from ouroboros.gateway import onboarding as routes
    from tests._shared import _finish_reset

    drive = onboarding.settings_path.parent
    reset_id = _finish_reset(drive)
    handed = []
    # Use the real settings writer; suppress the effect that would follow it in the old process.
    monkeypatch.setattr(routes, "after_onboarding", lambda *_a, **_k: None)
    monkeypatch.setattr(skill_starter, "schedule_starter", lambda _d, ids, *, origin, **_k: handed.append((ids, origin)))
    assert skill_starter.starter_choice_open(drive, {})
    body = {} if choice is None else {"starter_skills": choice}
    completed = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, **body})
    assert completed.status_code == 200, completed.text
    saved = onboarding.saved()
    expected = {"reset_id": reset_id, "ids": choice}
    if choice:  # an explicit tick keeps the exact source view it was made in
        expected["sources"] = {"builtin": {"key": "builtin", "part": ""}}
    assert json.loads(saved[skill_starter.RESET_SELECTION_SETTING]) == expected
    assert not skill_starter.starter_choice_open(drive, saved)
    assert skill_starter.read_marker(drive)["state"] == "fresh" and not handed
    # A second settings save still cannot replace the already committed list.
    repeated = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, "starter_skills": ["builtin/ui_design"]})
    assert repeated.status_code == 200, repeated.text
    assert json.loads(onboarding.saved()[skill_starter.RESET_SELECTION_SETTING]) == expected
    outcome = skill_starter.at_startup(drive, onboarding.saved(), provider_ready=True)
    assert outcome == ("done" if choice == [] else "scheduled")
    assert handed == ([] if choice == [] else [(choice, "onboarding")])
    recorded = skill_starter.read_marker(drive)
    assert recorded["requested"] == (choice or []) and recorded["resolve_default"] is (choice is None)


@pytest.mark.parametrize("source", ["cleared", "projection-only", "operator"])
def test_start_uses_current_endpoint_metadata_like_the_bootstrap(onboarding, monkeypatch, source):  # noqa: F811
    """The legacy address affects the voice default; the keyless address exercises first-run eligibility too."""
    from ouroboros import config
    from ouroboros.gateway import models
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV

    fields = {"OPENAI_BASE_URL": "https://legacy.example.invalid/v1",
              "OPENAI_COMPATIBLE_BASE_URL": "https://dedicated.example.invalid/v1"}
    operator = source == "operator"
    if operator:
        monkeypatch.delenv(PROJECTED_SETTINGS_ENV, raising=False)
    else:
        projected = {}
        config.apply_settings_to_env(fields, environ=projected)
        monkeypatch.setenv(PROJECTED_SETTINGS_ENV, projected[PROJECTED_SETTINGS_ENV])
    for key, value in fields.items():
        monkeypatch.setenv(key, value)
    if source == "cleared":
        onboarding.settings_path.write_text(json.dumps(dict.fromkeys(fields, "")), encoding="utf-8")

    catalog_reads = []

    async def fixture_catalog(_client, provider_id, _label, _key, base_url, **_options):
        catalog_reads.append(base_url)
        return [models._build_model_catalog_entry(provider_id, "Fixture", "fixture-model", "Fixture model")]

    monkeypatch.setattr(models, "_fetch_openai_compatible_model_catalog", fixture_catalog)
    before = onboarding.saved()
    with _client(onboarding.settings_path.parent) as client:
        setup = client.get("/api/onboarding/bootstrap").json()
        state = setup["bootstrap"]["initialState"]
        catalog = client.post("/api/onboarding/model-catalog", params={"provider_id": "openai-compatible"},
                              json={"OPENAI_COMPATIBLE_BASE_URL": state["compatibleBaseUrl"]})
    assert setup["ready"] is operator
    assert state["legacyCompatibleBaseUrl"] == (fields["OPENAI_BASE_URL"] if operator else "")
    assert state["compatibleBaseUrl"] == (fields["OPENAI_COMPATIBLE_BASE_URL"] if operator else "")
    assert catalog.status_code == 200 and bool(catalog.json()["items"]) is operator
    assert catalog_reads == ([fields["OPENAI_COMPATIBLE_BASE_URL"]] if operator else [])

    # A local draft, no voice/key input, and no explicit starter list while the hub is unread.
    draft = {"LOCAL_MODEL_SOURCE": "/models/fixture.gguf", "LOCAL_ROUTING_MODE": "all",
             "OUROBOROS_MODEL": "fixture-main", "OPENAI_COMPATIBLE_BASE_URL": state["compatibleBaseUrl"]}
    assert onboarding.client.post("/api/onboarding/subagents/preview", json=draft).status_code == 200
    assert onboarding.saved() == before
    finished = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert finished.status_code == 200
    assert finished.json()["preset"]["reason"] == ("applied" if source == "projection-only" else "not_install_time")
    # The form chose the dedicated address. The unedited legacy address keeps following its launch source.
    saved = onboarding.saved()
    assert saved["OPENAI_COMPATIBLE_BASE_URL"] == state["compatibleBaseUrl"]
    assert {key: config.load_settings()[key] for key in fields} == (fields if operator else dict.fromkeys(fields, ""))
    if operator:
        assert "OPENAI_BASE_URL" not in saved
        monkeypatch.setenv("OPENAI_BASE_URL", "https://moved.example.invalid/v1")
        assert config.load_settings()["OPENAI_BASE_URL"] == "https://moved.example.invalid/v1"
    assert [ids for _drive, ids in onboarding.calls["starter"]] == [None]
    assert onboarding.calls["snapshot"] == 0


def test_untouched_starter_offer_and_saved_default_select_the_same_skills(onboarding, monkeypatch):  # noqa: F811
    from ouroboros import skill_source_catalog, skill_starter
    from ouroboros.gateway import onboarding as routes

    source = {"id": "distribution", "kind": "builtin", "trust": "review", "managed": True}
    voice = {"name": "fixture-voice", "digest": "synthetic", "needs_keys": ["OPENAI_API_KEY"],
             "permissions": ["realtime_provider"]}
    snapshot = {"entries": [voice], "official": {voice["name"]: {"digest": voice["digest"], "recommended": True}}}
    monkeypatch.setattr(skill_source_catalog, "snapshot_for", lambda *_a, **_kw: (snapshot, {"state": "ready"}))
    monkeypatch.setattr(skill_source_catalog, "refresh_source", lambda *_a, **_kw: pytest.fail("only a bundled source"))
    monkeypatch.setattr(skill_starter, "_install_one", lambda *_a: {"status": "installed"})
    monkeypatch.setattr(skill_starter, "schedule_starter", skill_starter.run_starter)
    monkeypatch.setattr(routes, "after_onboarding", skill_starter.after_onboarding)
    onboarding.settings_path.write_text(json.dumps({"OUROBOROS_SKILL_SOURCES": json.dumps([source]),
                                                    "OPENAI_API_KEY": "fixture-key-for-onboarding"}), encoding="utf-8")

    root = onboarding.settings_path.parent
    with _client(root) as client:
        shown = client.get("/api/onboarding/bootstrap").json()["bootstrap"]["initialState"]
        offer = client.get("/api/onboarding/starter-skills").json()
    [voice_item] = [item for group in offer["groups"] for item in group["items"]]
    assert voice_item["recommended"] and voice_item["default_with_keys"] == {"OPENAI_API_KEY": True}
    response = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, "OPENAI_API_KEY": shown["openaiKey"]})
    assert response.status_code == 200, response.text
    assert skill_starter.read_marker(root)["requested"] == [voice_item["id"]] == ["distribution/fixture-voice"]
    assert onboarding.saved()["OPENAI_API_KEY"] == "fixture-key-for-onboarding"


def _shown_views(ids):
    """The views the Skills step shows for these items over the default sources (synthetic: no source is read)."""
    from ouroboros.skill_sources import load_sources, source_by_id, source_token

    rows = load_sources({})
    return {item: source_token(source_by_id(rows, item.partition("/")[0])) for item in ids}


def test_ticks_whose_shown_source_changed_are_asked_again_and_nothing_is_saved(onboarding):  # noqa: F811
    """Finish sends the view each tick was shown from. Unchanged views save as before; a tick whose source is no longer
    the one shown (another view, a missing view) refuses the whole completion with exactly those items, nothing
    saved or started, so the page can ask for them again without losing the rest of the draft."""
    ids = ["builtin/telegram", "ouroboros/duckduckgo"]
    shown = _shown_views(ids)
    assert shown["builtin/telegram"] == "builtin|" and shown["ouroboros/duckduckgo"].endswith("|official")
    for moved, views in ((["ouroboros/duckduckgo"], {**shown, "ouroboros/duckduckgo": "git:another|official"}),
                         (["ouroboros/duckduckgo"], {"builtin/telegram": shown["builtin/telegram"]}),
                         (["builtin/telegram"], {**shown, "builtin/telegram": ""})):
        refused = onboarding.client.post("/api/onboarding/complete", json={
            **WIZARD_PAYLOAD, "starter_skills": ids, "starter_sources": views})
        assert refused.status_code == 409, refused.text
        body = refused.json()
        assert (body["code"], body["saved"], body["items"]) == ("starter_source_changed", False, moved)
        assert not onboarding.settings_path.exists() and "starter" not in onboarding.calls
    saved = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD, "starter_skills": ids, "starter_sources": shown})
    assert saved.status_code == 200, saved.text
    assert [ids_ for _drive, ids_ in onboarding.calls["starter"]] == [ids]


@pytest.mark.parametrize("page", ["current", "older"])
def test_a_reset_binds_the_shown_view_and_an_older_page_s_external_tick_is_never_reinterpreted(
        onboarding, monkeypatch, page):  # noqa: F811
    """After Reset a page that sent its views binds exactly them. An older page that sent none cannot say which source
    it showed: its built-in tick binds the one fixed built-in source, its Hub tick is bound unverified and settles as
    not installed automatically, never from whatever source holds that id later."""
    from ouroboros import skill_starter
    from ouroboros.gateway import onboarding as routes
    from ouroboros.skill_sources import load_sources
    from tests._shared import _finish_reset

    drive = onboarding.settings_path.parent
    _finish_reset(drive)
    monkeypatch.setattr(routes, "after_onboarding", lambda *_a, **_k: None)
    ids = ["builtin/telegram", "ouroboros/duckduckgo"]
    body = {"starter_skills": ids, **({"starter_sources": _shown_views(ids)} if page == "current" else {})}
    completed = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, **body})
    assert completed.status_code == 200, completed.text
    views = json.loads(onboarding.saved()[skill_starter.RESET_SELECTION_SETTING])["sources"]
    assert views["builtin"] == {"key": "builtin", "part": ""}
    assert views["ouroboros"].get("unverified", False) is (page == "older") and views["ouroboros"]["part"] == "official"
    refusal = skill_starter._identity_refusal(views, load_sources(onboarding.saved()), "ouroboros/duckduckgo")
    assert (refusal or {}).get("code") == ("source_unverified" if page == "older" else None)
    assert skill_starter._identity_refusal(views, load_sources(onboarding.saved()), "builtin/telegram") is None


@pytest.mark.parametrize("choices", [
    {"skill_source_trust": {"ouroboros": "always"}},
    {"skill_source_trust": {"no-such-source": "trusted"}},
    {"starter_skills": "builtin/telegram"},
    {"starter_skills": ["builtin/telegram"], "starter_sources": ["builtin|"]},
    {"starter_skills": ["builtin/telegram"], "starter_sources": {"builtin/telegram": 1}},
])
def test_malformed_starter_choices_save_nothing_and_start_nothing(onboarding, choices):  # noqa: F811
    response = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, **choices})
    assert response.status_code == 400, response.text
    assert not onboarding.settings_path.exists() and "starter" not in onboarding.calls


@pytest.mark.parametrize("state, offered", [("", True), ("fresh", True), ("done", False), ("pending", False),
                                             ("running", False), ("upgrade", False)])
def test_the_skills_step_is_offered_only_where_completion_honors_the_ticks(monkeypatch, tmp_path, state, offered):
    """A returning install (its starter list ran, or it upgraded) sees no Skills step, so no tick is shown that Finish
    would ignore; a new data root sees it between Consciousness and Review limits. Serving the page writes nothing."""
    from ouroboros.skill_starter import marker_path

    _stub_setup_read(monkeypatch, {})
    if state:
        marker_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        marker_path(tmp_path).write_text(json.dumps({"state": state}), encoding="utf-8")
    seeded = _tree(tmp_path)
    with _client(tmp_path) as client:
        bootstrap = client.get("/api/onboarding/bootstrap").json()["bootstrap"]
        page = client.get("/onboarding")
    assert ("skills" in bootstrap["stepOrder"]) is offered, bootstrap["stepOrder"]
    if offered:
        assert bootstrap["stepOrder"].index("skills") == bootstrap["stepOrder"].index("budget") - 1
    assert page.status_code == 200 and ('"skills"' in page.text.split('"stepOrder"', 1)[1].split("]", 1)[0]) is offered
    assert _tree(tmp_path) == seeded, "serving the step classified the root or wrote a marker"


@pytest.mark.parametrize("job", [None, "this", "other"])
def test_a_reset_landing_is_done_only_once_its_review_is_recorded(tmp_path, monkeypatch, job):
    """F8 (installer): the review owner's durable job for this exact release completes the item; else it stays pending.
    Only the review runner stands in: the real worker stays registered while it lives, and a checkpoint of this
    release completes the landing before that worker ends."""
    import threading

    from ouroboros import skill_starter
    from ouroboros.skill_lifecycle_queue import _review_deliveries, local_skill_reviews_settled
    from ouroboros.skill_review_runner import _write_review_job, review_job_state_path

    landed = {"name": "notes", "basis": "review", "needs_review": True, "digest": "sha256:this",
              "starter_reset_id": "reset-a"}
    monkeypatch.setattr(skill_starter, "_install_ticked", lambda *a, **k: dict(landed))
    monkeypatch.setattr("ouroboros.skill_source_install.run_in_lane", lambda _d, _kind, _item, run, **_k: run())
    release, started, workers = threading.Event(), [], []

    def review(_ctx, name, *, expected_update_digest, **_k):
        workers.append(threading.current_thread())
        started.append((name, expected_update_digest, workers[0] in _review_deliveries))
        if job:
            _write_review_job(review_job_state_path(tmp_path, name), {"status": "running", "skill": name,
                                                                      "job_id": "fixture", "content_hash": f"sha256:{job}"})
        if job == "this":
            assert release.wait(30)  # the worker lives on past the landing's handoff
        return {"job_id": "fixture"}  # a finished worker, including one that left no matching job

    monkeypatch.setattr("ouroboros.skill_review_runner.run_skill_review_lifecycle_blocking", review)
    try:
        outcome = skill_starter._install_one(tmp_path, "ouroboros-community/notes", [], None)
        registered = not local_skill_reviews_settled()
    finally:
        release.set()
    assert started == [("notes", "sha256:this", True)]
    if job == "this":
        assert outcome == {"status": "installed", "name": "notes", "basis": "review"} and registered
    else:
        assert (outcome["status"], outcome["code"]) == ("pending", "review_handoff") and not registered
    workers[0].join(30)
    assert not workers[0].is_alive() and local_skill_reviews_settled()


def test_handoff_checks_the_record_once_more_when_the_worker_finishes(tmp_path):
    from ouroboros.skill_review_runner import _write_review_job, review_job_state_path
    from ouroboros.skill_starter import _review_recorded

    class FinishingWorker:
        finished = False

        def is_alive(self):
            return not self.finished

        def join(self, timeout):
            assert 0 < timeout <= 0.25
            _write_review_job(review_job_state_path(tmp_path, "notes"), {"job_id": "fixture", "content_hash": "hash"})
            self.finished = True

    assert _review_recorded(tmp_path, "notes", "hash", FinishingWorker())


@pytest.mark.parametrize("switch, kind, turned", [
    ("none", "grant", "granted"), ("off-before-consent", "grant", "granted"), ("off-after-consent", "grant", ""),
    ("off-while-queued", "grant", ""), ("off-while-queued", "enable", ""), ("load-error-revert", "enable", "granted"),
])
def test_a_deferred_card_turn_on_respects_a_newer_off(tmp_path, monkeypatch, switch, kind, turned):
    """F7: an Off chosen after Finish stands at a later start, also one that lands while the card's job waits in the
    lifecycle lane (checked inside the job, before any grant or switch); an older Off or no switch is as before."""
    import time
    from types import SimpleNamespace

    from ouroboros import onboarding_connections, skill_lifecycle_actions
    from ouroboros.skill_loader import save_enabled, skill_state_dir_path
    from ouroboros.utils import utc_now_iso

    def off(actor="owner_ui"):
        time.sleep(0.01)  # distinct timestamps around the consent
        save_enabled(tmp_path, "telegram", False, actor=actor)

    skill = SimpleNamespace(name="telegram", load_error="", content_hash="fixture-hash", skill_dir=str(tmp_path))
    monkeypatch.setattr("ouroboros.config.get_auto_grant_enabled", lambda: True)
    monkeypatch.setattr("ouroboros.skill_loader.find_skill", lambda *a, **k: skill)
    monkeypatch.setattr(skill_lifecycle_actions, "find_skill", lambda *a, **k: skill)
    monkeypatch.setattr("ouroboros.skill_loader.grant_status_for_skill", lambda *a, **k: {
        "all_granted": False, "requested_keys": ["FIXTURE_TOKEN"] if kind == "grant" else [],
        "requested_permissions": []})
    applied, queued = [], []
    monkeypatch.setattr(skill_lifecycle_actions, "_grant", lambda *a, **k: applied.append("grant") or {
        "ok": True, "enabled": True})
    monkeypatch.setattr(skill_lifecycle_actions, "_toggle", lambda *a, **k: applied.append("enable") or {
        "ok": True, "enabled": True})

    def lane(*, runner, **_k):  # the lifecycle lane, inline; an owner's Off may land while the job waits
        queued.append(True)
        if switch == "off-while-queued":
            off()
        return runner()

    monkeypatch.setattr(skill_lifecycle_actions, "run_lifecycle_job_blocking", lane)
    monkeypatch.setattr("ouroboros.skill_grant_follow.allow_installation", lambda *_: "fixture-installation")
    chosen = {"skill": "telegram", "release": "fixture-hash", "installation": "fixture-installation",
              "skill_dir": str(tmp_path.resolve())}
    if switch == "off-before-consent":
        off()
    consent = utc_now_iso()
    if switch in {"off-after-consent", "load-error-revert"}:
        off("load_error_revert" if switch == "load-error-revert" else "owner_ui")
    assert onboarding_connections._turn_on(tmp_path, "telegram", consent, chosen) == turned
    assert applied == ([kind] if turned else [])
    assert queued == ([] if switch == "off-after-consent" else [True])  # an Off already recorded queues nothing
    if not turned:  # the newer Off is exactly as the owner left it, and nothing was granted
        choice = json.loads((skill_state_dir_path(tmp_path, "telegram") / "enabled.json").read_text(encoding="utf-8"))
        assert (choice["enabled"], choice["actor"]) == (False, "owner_ui")


@pytest.mark.parametrize("changed", ["release", "installation", "folder"])
def test_a_card_turn_on_acts_only_on_the_installation_it_was_bound_to(tmp_path, monkeypatch, changed):
    """W3-4: the chosen installation is checked again inside the lifecycle job that grants: a job that finds another
    release, installation or folder there grants and switches nothing, and the card waits for the next event."""
    from types import SimpleNamespace

    from ouroboros import onboarding_connections, skill_lifecycle_actions
    from ouroboros.utils import utc_now_iso

    skill = SimpleNamespace(name="telegram", load_error="", content_hash="fixture-hash", skill_dir=str(tmp_path))
    monkeypatch.setattr("ouroboros.config.get_auto_grant_enabled", lambda: True)
    monkeypatch.setattr("ouroboros.skill_loader.find_skill", lambda *a, **k: skill)
    monkeypatch.setattr(skill_lifecycle_actions, "find_skill", lambda *a, **k: skill)
    monkeypatch.setattr("ouroboros.skill_loader.grant_status_for_skill", lambda *a, **k: {
        "all_granted": False, "requested_keys": ["FIXTURE_TOKEN"], "requested_permissions": []})
    applied = []
    monkeypatch.setattr(skill_lifecycle_actions, "_grant", lambda *a, **k: applied.append("grant") or {
        "ok": True, "enabled": True})
    monkeypatch.setattr(skill_lifecycle_actions, "run_lifecycle_job_blocking", lambda *, runner, **_k: runner())
    monkeypatch.setattr("ouroboros.skill_grant_follow.allow_installation", lambda *_: "fixture-installation")
    chosen = {"skill": "telegram", "release": "fixture-hash", "installation": "fixture-installation",
              "skill_dir": str(tmp_path.resolve())}
    if changed == "release":
        skill.content_hash = "another-hash"
    elif changed == "installation":
        monkeypatch.setattr("ouroboros.skill_grant_follow.allow_installation", lambda *_: "another-installation")
    else:
        skill.skill_dir = str(tmp_path / "elsewhere")
    assert onboarding_connections._turn_on(tmp_path, "telegram", utc_now_iso(), chosen) == "wait"
    assert applied == []
    assert not skill_lifecycle_actions._is_installation(tmp_path, skill, chosen)
    assert not skill_lifecycle_actions._is_installation(tmp_path, skill, {**chosen, "installation": ""})


@pytest.mark.parametrize("kind", ["builtin", "registry"])
def test_a_retry_resumes_its_own_review_landing_for_every_kind(tmp_path, monkeypatch, kind):
    """F8 (built-in with review trust, a configured registry id): a retry of this Reset's choice finds the landing
    that choice wrote and resumes its review handoff; it lands nothing again, and another landing is not its own."""
    from ouroboros.skill_install_record import read_install_record, write_install_record
    from ouroboros.skill_review_runner import _write_review_job, review_job_state_path
    from ouroboros.skill_source_catalog import tree_release_digest
    from ouroboros.skill_source_install import install_item, plan_install
    from tests._skill_source_fixtures import builtin_repo, write_skill

    drive = tmp_path / "data"
    (drive / "skills").mkdir(parents=True)
    repo = builtin_repo(tmp_path)
    if kind == "builtin":
        rows = [{"id": "builtin", "name": "Built in", "kind": "builtin", "trust": "review", "confirmed": True}]
        item_id, name = "builtin/telegram", "telegram"
        first = install_item(drive, item_id, rows=rows, repo_dir=repo, starter_reset_id="reset-a")
        assert first["needs_review"] and read_install_record(drive, name)["starter_reset_id"] == "reset-a"
        ordinary = install_item(drive, item_id, rows=rows, repo_dir=repo)  # outside this choice: as before
        assert ordinary["already_installed"]
    else:  # a registry landing as this choice wrote it; a registry is never read here
        from ouroboros.marketplace.provenance import write_provenance

        rows = [{"id": "clawhub", "name": "ClawHub", "kind": "registry", "url": "http://127.0.0.1/first",
                 "trust": "review", "confirmed": True}]
        item_id, name = "clawhub/fixture-slug", "fixture_slug"
        folder = write_skill(drive / "skills" / "clawhub", name, "1.0.0", description="Fixture")
        write_install_record(drive, name, {
            "source": {"id": "clawhub", "kind": "registry", "name": "ClawHub"}, "entry": "fixture-slug",
            "release": {"version": "1.0.0", "digest": tree_release_digest(folder, bucket="clawhub")},
            "basis": "review", "installed_by": "owner", "turn_on_when_ready": True, "starter_reset_id": "reset-a"})
        write_provenance(drive, name, {"registry_url": rows[0]["url"]})
        retargeted = [{**rows[0], "url": "http://127.0.0.1/second"}]
        assert plan_install(drive, item_id, rows=retargeted, starter_reset_id="reset-a").get("own_landing") is None
        assert plan_install(drive, item_id, rows=rows, starter_reset_id="reset-b").get("own_landing") is None
    record = read_install_record(drive, name)
    monkeypatch.setattr("ouroboros.skill_source_install._land_release",
                        lambda *a, **k: pytest.fail("a resumed landing lands nothing"))
    monkeypatch.setattr("ouroboros.skill_source_install._install_registry",
                        lambda *a, **k: pytest.fail("a resumed landing lands nothing"))
    resumed = install_item(drive, item_id, rows=rows, repo_dir=repo, starter_reset_id="reset-a")
    assert (resumed["name"], resumed["needs_review"], resumed["digest"]) == (name, True, record["release"]["digest"])
    _write_review_job(review_job_state_path(drive, name), {"status": "running", "skill": name, "job_id": "fixture",
                                                           "content_hash": record["release"]["digest"]})
    again = install_item(drive, item_id, rows=rows, repo_dir=repo, starter_reset_id="reset-a")
    assert not again["needs_review"] and read_install_record(drive, name) == record
