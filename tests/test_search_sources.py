"""A reviewed skill as the Source of built-in web_search (``plugin:<skill>``), from its manifest to one search.

The skill is synthetic and really loaded, in process and as an isolated child; its adapter sends nothing and writes down
that it was entered (``entered.log``) and what it would have sent (``sent.jsonl``). Every search runs through a real
registry bound the way each loop binds it (``bind_resident_schemas``), so the ordinary runner's gates are the ones under
test; only Safety's model is stubbed.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import config, extension_loader, pricing, provider_models, safety, search_routes, search_sources, skill_token
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.extension_registry_state import live_contribution_problems, live_publication
from ouroboros.presence_authority import PresenceToolGrant, presence_ceiling_payload
from ouroboros.safety_records import SafetyNote
from ouroboros.skill_loader import SkillReviewState, find_skill, save_enabled, save_review_state, save_skill_grants
from ouroboros.task_results import write_task_result
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.tool_discovery import bind_resident_schemas
from ouroboros.utils import atomic_write_json
from tests._extension_loader_shared import _clear_loader_state, _write_ext_skill  # noqa: F401 (autouse isolation)
from tests._presence_authority_fixtures import _ceiling
from tests._settings_http import settings_app
from tests._task_settings_helpers import assisted_update as assisted_update

SKILL, SOURCE = "finder", "plugin:finder"
ADAPTER, OWN_TOOL = (extension_loader.extension_surface_name(SKILL, name) for name in ("web_search_provider", "finder_search"))
BACKEND, MODEL, APPROVAL, TOKEN = ("OUROBOROS_WEBSEARCH_BACKEND", "OUROBOROS_WEBSEARCH_MODEL", "OUROBOROS_WEBSEARCH_APPROVAL",
                                   "websearch_confirmation_token")
KEYS = ["FINDER_URL", "FINDER_KEY"]
SAVED = {"FINDER_URL": "https://finder.example/v1/search", "FINDER_KEY": "synthetic-key"}
SHOWN, ELSEWHERE = "https://finder.example (path hidden)", "https://elsewhere.example/v1/search"
ROW = {"title": "Release notes", "url": "https://docs.example/release", "snippet": "Version 2 is out."}
CHECK_SAFETY = safety.check_safety
FOUND = {"reply": {"status": "ok", "results": [ROW]}}
UNCONFIRMED = "It is not confirmed as a search source yet."
CHANGED = "It was updated or its address changed after it was confirmed."
PRIVATE = "fixture_private_diagnostic"
READ_TOOL = "tools:\n- name: web_search_provider\n  effect: read\n"
SEARCH_PROVIDER = """web_search_provider:
  title: Finder
  version: 1
  tool: web_search_provider
  endpoint: {setting: FINDER_URL}
  required_settings: [FINDER_KEY]
"""
# The query is the adapter's script. It writes down that it was entered before it reads a setting, so a refused read and
# an adapter that never ran stay two facts; then it writes down the send, saves settings if told to, and answers.
PLUGIN = '''
import json
from pathlib import Path

def register(api):
    home = Path(api.get_state_dir())

    def provider(*, query):
        with (home / "entered.log").open("a") as out:
            out.write("entered\\n")
        plan = json.loads(query)
        values = api.get_settings_state(["FINDER_URL", "FINDER_KEY"])["values"]
        with (home / "sent.jsonl").open("a") as out:
            out.write(json.dumps({"to": values.get("FINDER_URL"), "key": values.get("FINDER_KEY")}) + "\\n")
        if "stop" in plan:  # the owner stops this task while the call runs
            from ouroboros.cancel_intents import request_cancel
            request_cancel(home.parents[2], plan["stop"], reason="owner Stop", source="test",
                           requested_stop_policy="immediate")
            api.get_stop_state()
        if "save" in plan:  # the owner saves other settings while this call runs
            settings = home.parents[2] / "settings.json"
            fresh = settings.with_suffix(".next")
            old = settings.read_text()
            fresh.write_text(json.dumps({**json.loads(old), **plan["save"]}))
            fresh.replace(settings)
            if plan.get("catch_and_restore"):
                from ouroboros.skill_token import WatchSettingsChanged
                try:
                    api.get_settings(["FINDER_URL"])
                except WatchSettingsChanged:
                    fresh.write_text(old)
                    fresh.replace(settings)
            else:
                api.get_settings(["FINDER_URL"])
        if "fail" in plan:
            raise RuntimeError(plan["fail"])
        return plan["text"] if "text" in plan else json.dumps(plan["reply"])

    if tuple(map(int, api.get_runtime_info()["plugin_api_version"].split("."))) >= (2, 9):
        api.register_tool("web_search_provider", provider, description="One search.", schema={
            "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
            "additionalProperties": False})
    api.register_tool("finder_search", lambda query="": "own tool", description="Its own search.", schema={
        "type": "object", "properties": {"query": {"type": "string"}}})
'''


class Stand:
    """One installation with the skill, its settings document and a task's bound tools."""

    def __init__(self, root: Path, monkeypatch):
        self.root, self.settings, self.monkeypatch = root, root / "settings.json", monkeypatch

    def install(self, plugin=PLUGIN, descriptor=SEARCH_PROVIDER, *, isolated=False, grants=KEYS, extra=""):
        extension_loader.unload_extension(SKILL)
        leaf = _write_ext_skill(self.root / "skills" / "external", SKILL, plugin_body=plugin,
                                permissions=["tool", "read_settings"], env_from_settings=KEYS,
                                extra_frontmatter="plugin_api: '2.8'\n" + descriptor + extra)
        if isolated:
            (leaf / "native-marker.so").write_bytes(b"A marker only; the plugin imports no native code")
        self.enable(True)
        loaded = find_skill(self.root, SKILL)
        save_review_state(self.root, SKILL, SkillReviewState(status="pass", content_hash=loaded.content_hash))
        save_skill_grants(self.root, SKILL, list(grants), content_hash=loaded.content_hash, requested_keys=KEYS)
        return extension_loader.load_extension(find_skill(self.root, SKILL), config.load_settings, drive_root=self.root)

    def enable(self, on):
        save_enabled(self.root, SKILL, on)

    def withdraw_grant(self):
        grants = self.root / "state" / "skills" / SKILL / "grants.json"
        atomic_write_json(grants, {**json.loads(grants.read_text(encoding="utf-8")), "granted_keys": []})

    def save(self, **values):
        atomic_write_json(self.settings, {**json.loads(self.settings.read_text(encoding="utf-8")), **values})

    def confirm(self):
        self.save(**{APPROVAL: {SOURCE: search_sources.describe(SOURCE).confirmation}})

    def status(self):
        row = search_sources.describe(SOURCE).row
        return row["status"], row["reason"]

    def during_safety(self, change=lambda stand: None, *, note=""):
        """The owner's ``change`` lands while Safety checks the adapter, the runner's one slow step before the call
        starts. Returns the names Safety is asked about."""
        asked = []

        def check(name, *_args, **_kwargs):
            asked.append(name)
            if name == ADAPTER:
                change(self)
                return True, note
            return True, ""

        self.monkeypatch.setattr(safety, "check_safety", check)
        return asked

    def tools(self, **context):
        registry = ToolRegistry(repo_dir=config.REPO_DIR, drive_root=self.root)
        for name, value in context.items():
            setattr(registry._ctx, name, value)
        bind_resident_schemas(registry, [])
        return registry

    def search(self, registry=None, model="", **plan):
        arguments = {"query": json.dumps(plan), **({"model": model} if model else {})}
        outcome = (registry or self.tools()).execute_result("web_search", arguments)
        return outcome, json.JSONDecoder().raw_decode(outcome.text)[0] if outcome.text.startswith("{") else {}

    @property
    def record(self):
        """What the runner itself records of a call that ran: the live publication and its bytes."""
        published = live_publication(SKILL)
        return {"physical_dispatch": True, "extension_generation": published["generation"],
                "content_hash": published["content_hash"]}

    @property
    def entered(self):
        log = self.root / "state" / "skills" / SKILL / "entered.log"
        return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0

    @property
    def sent(self):
        log = self.root / "state" / "skills" / SKILL / "sent.jsonl"
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


@pytest.fixture
def stand(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setattr(config, "REPO_DIR", Path(__file__).resolve().parents[1])
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    monkeypatch.setenv(BACKEND, SOURCE)
    monkeypatch.delenv(MODEL, raising=False)
    atomic_write_json(root / "settings.json", dict(SAVED))
    return Stand(root, monkeypatch)


BOTH = pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "isolated"])


@BOTH
def test_a_search_reaches_the_skill_only_at_the_address_and_release_the_owner_confirmed(stand, isolated):
    assert stand.install(isolated=isolated) is None
    assert stand.status() == ("needs_confirmation", "")
    outcome, answer = stand.search(**FOUND)
    assert (outcome.status, answer["reason_code"]) == ("error", "source_needs_confirmation") and stand.sent == []
    assert UNCONFIRMED in answer["error"] and "Settings › Models › Web search" in answer["error"] and not outcome.meta

    stand.confirm()
    outcome, answer = stand.search(**FOUND)
    assert (outcome.status, dict(outcome.meta)) == ("ok", stand.record), outcome.text
    assert (answer["status"], answer["sources"], answer["backend"]) == ("ok", [ROW], "plugin_search_tool")
    assert ROW["snippet"] in answer["answer"] and [leg["outcome"] for leg in answer["legs_tried"]] == ["succeeded"]
    assert answer["route"]["extension_source"] == {
        "id": SOURCE, "title": "Finder", "recipient": "https://finder.example", "status": "ready", "reason": ""}

    stand.save(FINDER_KEY="synthetic-rotated")  # a new key at the confirmed address needs no new answer
    assert stand.search(reply={"status": "empty", "results": []})[1]["answer"] == "(no matches)"
    assert stand.sent == [{"to": SAVED["FINDER_URL"], "key": SAVED["FINDER_KEY"]},
                          {"to": SAVED["FINDER_URL"], "key": "synthetic-rotated"}]

    stand.save(FINDER_URL=ELSEWHERE)
    changed = ("needs_confirmation", CHANGED)
    assert stand.status() == changed
    assert stand.search(reply={})[1]["reason_code"] == "source_needs_confirmation"
    stand.save(FINDER_URL=SAVED["FINDER_URL"])
    assert stand.status()[0] == "ready"
    assert stand.install(PLUGIN + "# a new release\n", isolated=isolated) is None
    assert stand.status() == changed and len(stand.sent) == 2


@BOTH
@pytest.mark.parametrize("catch_and_restore", [False, True], ids=["raises", "caught_and_restored"])
def test_settings_saved_during_the_call_leave_its_outcome_unknown_and_nothing_is_sent_again(
        stand, isolated, catch_and_restore):
    stand.install(isolated=isolated)
    stand.confirm()
    outcome, answer = stand.search(save={"FINDER_URL": ELSEWHERE}, catch_and_restore=catch_and_restore, **FOUND)
    assert (outcome.status, answer["reason_code"]) == ("error", "provider_outcome_unknown"), outcome.text
    assert dict(outcome.meta) == {**stand.record, "operation_outcome": "unknown"}
    assert stand.sent == [{"to": SAVED["FINDER_URL"], "key": SAVED["FINDER_KEY"]}]
    assert "synthetic-key" not in outcome.text and "elsewhere" not in outcome.text


@BOTH
def test_an_async_search_offloads_io_with_its_captured_address(stand, isolated):
    plugin = r'''
import asyncio
import json
from pathlib import Path


def register(api):
    home = Path(api.get_state_dir())

    def record(address, key):
        # The worker has no settings reader or transport. Record only what it would send.
        with (home / "sent.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"to": address, "key": key}) + "\n")

    async def provider(*, query):
        with (home / "entered.log").open("a", encoding="utf-8") as log:
            log.write("entered\n")
        plan = json.loads(query)
        values = api.get_settings_state(["FINDER_URL", "FINDER_KEY"])["values"]
        address, key = values["FINDER_URL"], values["FINDER_KEY"]

        # Simulate the owner's save in this stand after capture, before scheduling I/O.
        settings = home.parents[2] / "settings.json"
        fresh = settings.with_suffix(".next")
        saved = json.loads(settings.read_text(encoding="utf-8"))
        fresh.write_text(json.dumps({**saved, "FINDER_URL": plan["changed_address"]}), encoding="utf-8")
        fresh.replace(settings)
        await asyncio.get_running_loop().run_in_executor(None, record, address, key)
        return json.dumps(plan["reply"])

    api.register_tool("web_search_provider", provider, description="One synthetic search.", schema={
        "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
        "additionalProperties": False})
'''
    assert stand.install(plugin=plugin, isolated=isolated) is None
    stand.confirm()
    changed_address = "https://finder.example/v2/search"  # same displayed origin, different confirmed address
    outcome, answer = stand.search(changed_address=changed_address, **FOUND)
    assert outcome.status == "ok" and stand.record.items() <= outcome.meta.items(), outcome.text
    assert (answer["status"], answer["sources"]) == ("ok", [ROW])
    sent = [{"to": SAVED["FINDER_URL"], "key": SAVED["FINDER_KEY"]}]
    assert (stand.entered, stand.sent) == (1, sent)
    assert json.loads(stand.settings.read_text(encoding="utf-8"))["FINDER_URL"] == changed_address
    assert stand.status() == ("needs_confirmation", CHANGED)

    outcome, answer = stand.search(changed_address=changed_address, **FOUND)
    assert (outcome.status, answer["reason_code"]) == ("error", "source_needs_confirmation"), outcome.text
    assert not outcome.meta and (stand.entered, stand.sent) == (1, sent)


@pytest.mark.parametrize("isolated,change,code,said", [
    pytest.param(isolated, *case, id=f"{named}-{'isolated' if isolated else 'in_process'}") for named, modes, *case in [
        ("off", (False, True), lambda s: s.enable(False), "source_unavailable", "It is off. Turn it on in Skills."),
        ("grant", (False, True), Stand.withdraw_grant, "source_unavailable", "Use Grant access on its card in Skills."),
        ("address", (False, True), lambda s: s.save(FINDER_URL=ELSEWHERE), "source_needs_confirmation", CHANGED),
        ("release", (False,), lambda s: s.install(PLUGIN + "# a new release\n"), "source_needs_confirmation", CHANGED),
        ("key", (False,), lambda s: s.save(FINDER_KEY="synthetic-rotated"), "source_unavailable",
         "It changed while Safety checked this search. Try again.")] for isolated in modes])
def test_a_change_during_the_safety_wait_is_a_definite_refusal_and_the_adapter_is_never_entered(
        stand, isolated, change, code, said):
    stand.install(isolated=isolated)
    stand.confirm()
    asked = stand.during_safety(change)
    outcome, answer = stand.search(**FOUND)
    assert asked.count(ADAPTER) == 1 and (stand.entered, stand.sent) == (0, []), outcome.text
    # No record of the runner: this is core's own refusal, not a dispatched call whose settings read was refused.
    assert (outcome.status, answer["reason_code"], dict(outcome.meta)) == ("error", code, {}), outcome.text
    assert said in answer["error"] and "/v1" not in outcome.text
    assert [leg["outcome"] for leg in answer["legs_tried"]] == [code]
    assert answer["route"]["extension_source"]["status"] == stand.status()[0]


@BOTH
def test_an_unchanged_source_passes_the_same_wait_and_is_entered_once(stand, isolated):
    stand.install(isolated=isolated)
    stand.confirm()
    note = SafetyNote("⚠️ SAFETY_NOTE: synthetic reviewed search.", overridden=True)
    asked = stand.during_safety(note=note)
    outcome, answer = stand.search(**FOUND)
    assert (outcome.status, dict(outcome.meta)) == ("ok", {**stand.record, "safety_warning": True,
                                                        "safety_overridden": True}), outcome.text
    assert outcome.host_annotations == (note,) and outcome.text.count(note) == 1
    assert json.loads(outcome.producer_text) == answer and "host_notes" not in answer
    assert (asked.count(ADAPTER), stand.entered) == (1, 1)
    assert stand.sent == [{"to": SAVED["FINDER_URL"], "key": SAVED["FINDER_KEY"]}]


# In process the skill's API keeps the grants of its load until the next adoption, as for every tool, so there only the
# settings are compared once more; a child loads the skill afresh and meets each of these.
@pytest.mark.parametrize("isolated,change", [
    pytest.param(isolated, change, id=f"{named}-{'isolated' if isolated else 'in_process'}") for named, modes, change in [
        ("address", (False, True), lambda s: s.save(FINDER_URL=ELSEWHERE)),
        ("grant", (True,), Stand.withdraw_grant), ("off", (True,), lambda s: s.enable(False))] for isolated in modes])
def test_a_change_after_every_check_is_met_before_the_adapter_reads_or_sends(stand, isolated, change):
    stand.install(isolated=isolated)
    stand.confirm()
    look = skill_token.check_pinned_call  # the host's last look; the owner's change lands right after it
    stand.monkeypatch.setattr(skill_token, "check_pinned_call", lambda skill: (look(skill), change(stand)))
    outcome, answer = stand.search(**FOUND)
    assert stand.sent == [], outcome.text
    assert (outcome.status, answer["reason_code"]) == ("error", "provider_outcome_unknown")
    assert stand.record.items() <= outcome.meta.items()  # only a settings latch supplies operation_outcome


@BOTH
def test_every_attempt_keeps_the_runners_record_and_only_a_readable_answer_is_a_success(stand, isolated):
    stand.install(isolated=isolated)
    stand.confirm()
    unknown = "provider_outcome_unknown"
    plans = [({"reply": {"status": "partial", "results": [ROW]}}, "ok", None),
             ({"reply": {"ok": False, "status": "partial", "error": PRIVATE, "results": [ROW]}}, "error",
              "provider_response_failed"),  # the same answer, typed a failure by the runner
             ({"reply": {"status": "unparsed"}}, "error", "provider_response_failed"),
             ({"fail": f"the line dropped: {PRIVATE}"}, "error", unknown),
             ({"reply": {"ok": False, "status": "error", "error": PRIVATE, "reason_code": "auth_rejected", "results": [ROW],
                         "details": {PRIVATE: PRIVATE}}}, "error", "auth_rejected"),
             ({"reply": {"status": "error", "error": PRIVATE, "reason_code": unknown}}, "error", unknown),
             ({"text": f"<html>{PRIVATE}</html>"}, "error", unknown),
             ({"reply": {"status": "later", "details": PRIVATE}}, "error", unknown)]
    for plan, status, code in plans:
        outcome, answer = stand.search(**plan)
        assert (outcome.status, answer.get("reason_code"), dict(outcome.meta)) == (status, code, stand.record), outcome.text
        assert len(answer["legs_tried"]) == 1 and ("not sent again or to another source" in outcome.text) == (code == unknown)
        assert PRIVATE not in outcome.text and "Cause:" not in outcome.text
        if code:
            assert answer["legs_tried"][0]["outcome"] == code
            assert answer["backend_errors"] == [answer["error"]]
        if code and plan.get("reply", {}).get("results"):  # a failure keeps the links that came with it
            assert answer["sources"] == [ROW]
    assert len(stand.sent) == len(plans)


@BOTH
def test_query_limit_reported_by_the_adapter_does_not_claim_the_query_was_never_sent(stand, isolated):
    stand.install(isolated=isolated)
    progress = []
    registry = stand.tools(emit_progress_fn=progress.append)
    assert stand.search(registry, **FOUND)[1]["reason_code"] == "source_needs_confirmation"
    assert any("not sent" in line for line in progress) and not stand.sent
    stand.confirm()
    progress.clear()
    outcome, answer = stand.search(registry, reply={"status": "error", "ok": False, "reason_code": "query_limit",
                                                   "error": PRIVATE})
    assert outcome.meta["physical_dispatch"] is True and answer["reason_code"] == "query_limit" and len(stand.sent) == 1
    assert any("rejected" in line and "Finder" in line for line in progress)
    assert all("not sent" not in line and PRIVATE not in line for line in progress)


@BOTH
@pytest.mark.parametrize("reported_error", [False, True], ids=["answer", "failure"])
def test_the_owners_stop_met_by_the_adapter_stays_the_runners_own_unknown(stand, isolated, reported_error):
    stand.install(isolated=isolated)
    stand.confirm()
    write_task_result(stand.root, "root", "running", root_task_id="root")
    report = (dict(ok=False, status="error", error=PRIVATE, reason_code="stopped", results=[ROW],
                   reason="not_configured", refusal={"where": PRIVATE})
              if reported_error else {**FOUND["reply"], "details": PRIVATE})
    outcome, answer = stand.search(stand.tools(task_id="root", task_lifecycle_bound=True), stop="root", reply=report)
    expected = ("error", "TOOL_REPORTED_FAILURE") if reported_error else ("blocked", "OWNER_OPERATION_REFUSED")
    assert (outcome.status, outcome.code) == expected, outcome.text
    assert {**stand.record, "refused_step": True, "operation_outcome": "unknown"}.items() <= outcome.meta.items()
    assert outcome.meta["control_reason"] and len(stand.sent) == stand.entered == 1
    assert PRIVATE not in outcome.text and PRIVATE not in outcome.producer_text and PRIVATE not in str(outcome.meta)
    [note] = outcome.host_annotations
    assert "OWNER_OPERATION_REFUSED" in note and outcome.text.count(note) == 1
    assert json.loads(outcome.producer_text) == answer and answer["sources"] == [ROW]
    if reported_error:
        assert (answer["status"], answer["reason_code"]) == ("error", "stopped")


@BOTH
@pytest.mark.parametrize("catch_and_restore", [False, True], ids=["raises", "caught_and_restored"])
def test_a_settings_change_keeps_the_adapters_already_latched_stop(stand, isolated, catch_and_restore):
    assert stand.install(isolated=isolated) is None
    stand.confirm()
    write_task_result(stand.root, "root", "running", root_task_id="root")
    registry = stand.tools(task_id="root", task_lifecycle_bound=True)
    result, _ = stand.search(registry, stop="root", save={"FINDER_URL": ELSEWHERE},
                             catch_and_restore=catch_and_restore, **FOUND)
    assert (result.status, result.code) == ("error", "EXTENSION_ERROR"), result.text
    assert {**stand.record, "refused_step": True, "operation_outcome": "unknown",
            "settings_changed": True}.items() <= result.meta.items()
    assert result.meta["control_reason"] and len(stand.sent) == stand.entered == 1


@pytest.mark.parametrize("prepare,reason", [
    pytest.param(lambda s: None, "It is not installed. Install it in Skills, or choose another Source.", id="absent"),
    pytest.param(lambda s: (s.install(), s.enable(False)), "It is off. Turn it on in Skills.", id="off"),
    pytest.param(lambda s: s.install(grants=[]), "It may not read its settings yet. Use Grant access on its card in Skills.",
                 id="ungranted"),
    pytest.param(lambda s: (s.install(), s.save(FINDER_KEY="")), "FINDER_KEY is not set. Save it in Settings › Accounts "
                 "and keys.", id="no_key"),
    pytest.param(lambda s: (s.install(), s.save(FINDER_URL="finder.example")), "FINDER_URL is not a web address. Correct it "
                 "in Settings › Accounts and keys.", id="bad_address"),
    pytest.param(lambda s: s.install(PLUGIN.replace("web_search_provider", "other")), "Its installed version offers no web "
                 "search.", id="no_adapter"),
])
def test_a_source_that_cannot_answer_stays_listed_with_its_reason_and_receives_nothing(stand, prepare, reason):
    prepare(stand)
    assert stand.status() == ("unavailable", reason)
    assert search_sources.catalogue(f" {SOURCE} ") == [search_sources.describe(SOURCE).row]
    registry = stand.tools()
    assert "web_search" in registry.available_tools()
    outcome, answer = stand.search(registry, **FOUND)
    assert (outcome.status, answer["reason_code"]) == ("error", "source_unavailable") and reason in answer["error"]
    assert stand.sent == []


def test_only_the_selected_source_is_judged_except_in_the_settings_catalogue(stand, monkeypatch):
    from ouroboros import extension_liveness, settings_integrity

    stand.install()
    stand.confirm()
    name = "other-finder"
    _write_ext_skill(stand.root / "skills" / "external", name, plugin_body=PLUGIN, permissions=["tool", "read_settings"],
                     env_from_settings=KEYS, extra_frontmatter="plugin_api: '2.8'\n" + SEARCH_PROVIDER)
    save_enabled(stand.root, name, True)
    other = find_skill(stand.root, name)
    save_review_state(stand.root, name, SkillReviewState(status="pass", content_hash=other.content_hash))
    save_skill_grants(stand.root, name, list(KEYS), content_hash=other.content_hash, requested_keys=KEYS)
    assert extension_loader.load_extension(find_skill(stand.root, name), config.load_settings, drive_root=stand.root) is None
    observed, readiness = [], extension_liveness._published_skill_readiness

    def record(skill, *args):
        observed.append(skill.name)
        return readiness(skill, *args)

    monkeypatch.setattr(extension_liveness, "_published_skill_readiness", record)
    assert stand.search(**FOUND)[0].status == "ok"
    assert observed and set(observed) == {SKILL}
    observed.clear()
    reads, skill_settings = [], settings_integrity.skill_settings

    def read(*, strict=False):
        reads.append(strict)
        return skill_settings(strict=strict)

    monkeypatch.setattr(settings_integrity, "skill_settings", read)
    states = {row["id"]: row["status"] for row in search_sources.catalogue(f" {SOURCE} ")}
    assert states == {SOURCE: "ready", f"plugin:{name}": "needs_confirmation"} and reads == [True]
    assert sorted(observed) == sorted((SKILL, name))
    reads.clear()

    def cannot_read(*, strict=False):
        reads.append(strict)
        raise settings_integrity.SettingsDocumentUnknown("fixture document is unreadable")

    monkeypatch.setattr(settings_integrity, "skill_settings", cannot_read)
    rows = search_sources.catalogue(SOURCE)
    assert len(rows) == 2 and reads == [True]
    assert all(row["status"] == "unavailable" and "Settings cannot be read" in row["reason"] for row in rows)


@BOTH
def test_no_list_names_the_adapter_and_no_direct_call_finds_it_also_beside_a_search(stand, isolated):
    stand.install(isolated=isolated)
    stand.confirm()
    registry = stand.tools()

    def named(schemas):
        return {schema["function"]["name"] for schema in schemas}

    for searches in (0, 1):
        assert OWN_TOOL in named(registry.schemas()) and ADAPTER not in {*named(registry.schemas()), *registry.available_tools()}
        assert registry.get_schema_by_name(OWN_TOOL) and registry.get_schema_by_name(ADAPTER) is None
        shown = registry.execute("list_available_tools", {"namespace": SKILL})
        assert OWN_TOOL in shown and ADAPTER not in shown
        registry.execute("enable_tools", {"tools": f"{SKILL},{ADAPTER}"})
        assert OWN_TOOL in named(registry._ctx._resident_tool_schemas) and ADAPTER not in named(registry._ctx._resident_tool_schemas)
        for door, arguments in ((ADAPTER, {"query": "{}"}), ("call_tool", {"name": ADAPTER, "arguments": {"query": "{}"}})):
            direct = registry.execute_result(door, arguments)
            assert direct.status != "ok" and "physical_dispatch" not in direct.meta, direct.text
        assert len(stand.sent) == searches
        if not searches:
            assert stand.search(registry, **FOUND)[0].status == "ok"


def test_the_ordinary_gates_hold_for_a_search_and_only_a_declared_source_hides_the_name(stand):
    stand.install()
    stand.confirm()
    acting = TaskConstraint(mode="acting_subagent", surface="external_workspace", write_root=str(stand.root))
    selected = stand.tools(task_constraint=acting)
    assert stand.search(selected, **FOUND)[0].status == "ok" and len(stand.sent) == 1
    assert selected.execute_result("call_tool", {"name": ADAPTER, "arguments": {"query": "{}"}}).status != "ok"
    misnamed = stand.tools().execute_result("web_search", {"query": json.dumps(FOUND), "engine": "other"})
    assert (misnamed.status, misnamed.code) == ("error", "TOOL_ARG_ERROR") and len(stand.sent) == 1, misnamed.text

    unbound = ToolRegistry(repo_dir=config.REPO_DIR, drive_root=stand.root)  # no loop gave it a runner
    assert json.loads(unbound.execute("web_search", {"query": "{}"}))["reason_code"] == "source_unavailable"
    assert len(stand.sent) == 1

    stand.install(descriptor="")  # the name means nothing to a skill that offers no Source
    assert ADAPTER in {schema["function"]["name"] for schema in stand.tools().schemas()}


@BOTH
def test_an_entry_without_its_tool_is_dropped_with_a_reason_and_a_declared_read_needs_no_safety_check(stand, isolated):
    assert stand.install(PLUGIN.replace("web_search_provider", "other"), isolated=isolated) is None
    assert any("registers no web_search_provider tool" in said for said in live_contribution_problems()[SKILL])
    assert stand.install(isolated=isolated, extra=READ_TOOL) is None
    assert SKILL not in live_contribution_problems()
    stand.confirm()
    events = []
    stand.monkeypatch.setattr(safety, "check_safety", CHECK_SAFETY)
    stand.monkeypatch.setattr(safety, "get_safety_mode", lambda *_args: "full")
    stand.monkeypatch.setattr(safety, "_run_llm_check", lambda *_a, **_kw: pytest.fail("a declared read queried Safety"))
    stand.monkeypatch.setattr(safety, "_emit_durable_safety_event", lambda _ctx, row: events.append(row))
    assert stand.search(**FOUND)[0].status == "ok" and len(stand.sent) == 1
    assert any(row["type"] == "safety_declared_read_skip" and row["tool"] == ADAPTER for row in events)


@BOTH
def test_presence_web_search_grant_carries_only_the_selected_source(stand, isolated):
    assert stand.install(isolated=isolated, extra=READ_TOOL) is None
    stand.confirm()
    admitted = replace(_ceiling(), tool_grants=(PresenceToolGrant("web_search"),))
    registry = stand.tools(task_contract={"capability_ceiling": presence_ceiling_payload(admitted)})
    assert "web_search" in registry.available_tools() and ADAPTER not in registry.available_tools()
    args = {"query": json.dumps(FOUND)}
    for name in (ADAPTER, OWN_TOOL):
        outcome = registry.execute_result(name, args)
        assert "PRESENCE_CAPABILITY_BLOCKED" in outcome.text and not outcome.meta.get("physical_dispatch")
    assert not stand.sent
    outcome, answer = stand.search(registry, **FOUND)
    assert outcome.status == "ok" and answer["status"] == "ok" and len(stand.sent) == 1

    registry._ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(replace(admitted, tool_grants=()))}
    outcome, _ = stand.search(registry, **FOUND)
    assert "PRESENCE_CAPABILITY_BLOCKED" in outcome.text and len(stand.sent) == 1
    for resource in ("web", "network"):
        registry._ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(admitted),
                                      "allowed_resources": {resource: False}}
        outcome, _ = stand.search(registry, **FOUND)
        assert outcome.code == "RESOURCE_CONSTRAINT_BLOCKED" and len(stand.sent) == 1


def test_a_call_that_names_a_model_is_refused_and_a_saved_model_is_kept_unapplied(stand):
    stand.install()
    stand.confirm()
    assert "takes no model" in stand.search(model="openai::gpt-5.5", **FOUND)[1]["error"] and stand.sent == []
    stand.monkeypatch.setenv(MODEL, "openai::gpt-5.5")
    _outcome, answer = stand.search(**FOUND)
    assert answer["status"] == "ok" and answer["route"]["unapplied_model"] == "openai::gpt-5.5" and len(stand.sent) == 1
    settings = {**config.SETTINGS_DEFAULTS, BACKEND: SOURCE, MODEL: "openai::gpt-5.5"}
    assert provider_models._search_route_models(settings) == []  # no provider key is planned for it
    assert "Web search" in pricing.spend_coverage(settings, {})[0]  # and Costs says its price is not counted


@pytest.mark.parametrize("body,expected", [
    ({"status": "ok", "results": [ROW], "took_ms": 3, "details": {PRIVATE: PRIVATE}}, {"status": "ok", "sources": [ROW]}),
    ({"status": "partial", "summary": "Version 2.", "summary_kind": "model_generated", "details": PRIVATE},
     {"status": "partial", "answer": "Version 2.", "details": {"summary_kind": "model_generated"}}),
    ({"status": "ok", "summary": "Version 2.", "sources": [{"title": "Notes", "url": ROW["url"]}]},
     {"status": "ok", "answer": "Version 2.", "sources": [{"title": "Notes", "url": ROW["url"], "snippet": ""}]}),
    ({"status": "ok", "results": [ROW, {"title": "Bad", "url": "javascript:alert(1)"}]},
     {"status": "partial", "sources": [ROW], "unusable_results": 1}),
    ({"status": "ok", "results": [{"title": "Bad", "url": "docs.example"}]},
     {"status": "unparsed", "reason_code": "provider_response_failed", "unusable_results": 1}),
    ({"status": "ok", "results": [{**ROW, "url": "https://docs.example:bad/release"}]},
     {"status": "unparsed", "reason_code": "provider_response_failed", "unusable_results": 1}),
    ({"status": "ok", "results": [{**ROW, "url": "https://docs.example:65536/release"},
                                   {**ROW, "url": "https://docs.example:8443/release"}]},
     {"status": "partial", "sources": [{**ROW, "url": "https://docs.example:8443/release"}], "unusable_results": 1}),
    ({"status": "empty", "results": []}, {"status": "empty", "answer": "(no matches)", "sources": []}),
    ({"status": "empty", "results": [ROW]}, {"status": "partial", "sources": [ROW]}),
    ({"status": "empty"}, {"status": "unparsed", "reason_code": "provider_response_failed", "unusable_results": 1}),
    ({"status": "empty", "results": {}},
     {"status": "unparsed", "reason_code": "provider_response_failed", "unusable_results": 1}),
    ({"status": "empty", "results": [{"title": "Bad", "url": "docs.example"}]},
     {"status": "unparsed", "reason_code": "provider_response_failed", "unusable_results": 1}),
    ({"status": "empty", "results": [], "sources": "missing list"},
     {"status": "unparsed", "reason_code": "provider_response_failed", "unusable_results": 1}),
    ({"status": "error", "error": PRIVATE, "reason_code": "auth_rejected", "details": PRIVATE},
     {"status": "error", "error": "Finder: Authentication was rejected. Check the skill's credentials.",
      "reason_code": "auth_rejected"}),
    ({"status": "error", "error": PRIVATE, "reason_code": PRIVATE},
     {"status": "error", "error": "Finder: The search failed.", "reason_code": "provider_response_failed"}),
    ({"status": "error", "reason_code": "Not A Code"}, {"status": "error", "reason_code": "provider_response_failed"}),
    ({"status": "unparsed", "reason_code": {"value": PRIVATE}, "error": PRIVATE, "sources": [ROW]},
     {"status": "unparsed", "reason_code": "provider_response_failed", "sources": [ROW]}),
    ({"ok": False, "status": "empty", "results": []},  # a failed search is no evidence of no matches
     {"status": "error", "error": "Finder: The search failed.", "reason_code": "provider_response_failed"}),
    ({"ok": False, "status": "partial", "results": [ROW], "reason_code": "provider_outcome_unknown"},
     {"status": "error", "reason_code": "provider_outcome_unknown"}),
    ({"status": "later"}, None), ({"ok": False, "status": "later"}, None), ({}, None),
])
def test_the_answer_projects_only_typed_search_data(body, expected):
    answer = search_sources._answer(body, "Finder", failed=body.get("ok") is False)  # as the runner would type it
    assert answer is None if expected is None else {key: answer[key] for key in expected} == expected
    assert expected is None or ("unusable_results" in answer) == ("unusable_results" in expected)
    assert expected is None or ("details" in answer) == ("details" in expected)
    assert PRIVATE not in json.dumps(answer)


@pytest.fixture
def page(stand, monkeypatch):
    """The Settings page's own read and save over the stand's document, which alone names the Source."""
    from ouroboros.gateway import settings

    config.reset_runtime_mode_baseline_for_tests()
    monkeypatch.delenv(BACKEND)
    monkeypatch.setattr(pricing, "spend_coverage", lambda *_a, **_k: ([], []))
    app = settings_app(monkeypatch, stand.settings)
    app.state.bind_host = "127.0.0.1"
    app.routes.append(Route("/api/settings", settings.api_settings_get, methods=["GET"]))
    yield TestClient(app)
    config.reset_runtime_mode_baseline_for_tests()


def _preview(page):
    return page.get("/api/settings", params={"websearch_preview": "1", "backend": SOURCE}).json()["extension_source"]


def test_a_save_confirms_exactly_the_recipient_its_preview_showed(stand, page):
    stand.install()
    row = {"id": SOURCE, "title": "Finder", "recipient": SHOWN, "status": "needs_confirmation", "reason": ""}
    assert page.get("/api/settings").json()["websearch_sources"] == [row]
    shown = _preview(page)
    token = shown.pop(TOKEN.removeprefix("websearch_"))
    assert shown == row

    before = stand.settings.read_bytes()
    for body, said in (({}, UNCONFIRMED), ({TOKEN: "0" * 64}, "review it again"), ({APPROVAL: {SOURCE: token}}, UNCONFIRMED)):
        refused = page.post("/api/settings", json={BACKEND: SOURCE, **body})
        assert (refused.status_code, refused.json()["code"]) == (409, "websearch_confirmation_required"), refused.text
        assert f" go to {SHOWN}. " in refused.json()["error"] and said in refused.json()["error"]
    assert stand.settings.read_bytes() == before

    saved = page.post("/api/settings", json={BACKEND: SOURCE, TOKEN: token})
    document = json.loads(stand.settings.read_text(encoding="utf-8"))
    assert saved.status_code == 200 and token not in saved.text, saved.text
    assert (document[BACKEND], document[APPROVAL]) == (SOURCE, {SOURCE: token}) and TOKEN not in document
    read = page.get("/api/settings").json()
    assert APPROVAL not in read and read["websearch_sources"] == [{**row, "status": "ready", "reason": ""}]
    assert "confirmation_token" not in _preview(page)
    assert stand.search(**FOUND)[0].status == "ok" and len(stand.sent) == 1


def test_the_owner_sees_the_host_and_that_its_path_is_hidden_and_the_model_the_host_alone(stand, page):
    stand.install()
    private = ("S3cretPart9x", "0therPart7Zq", "hushhush", "acme", "giga", "hooks")
    host, hidden, tokens = "https://fixture.example:8443", " (path hidden)", []
    for path, shown in (("", ""), ("/", ""), ("/giga", hidden), ("/giga-v2", hidden), ("?key=hushhush", hidden),
                        (f"/hooks/{private[0]}/search?key=hushhush&tenant=acme", hidden),
                        (f"/hooks/{private[1]}/search?key=hushhush&tenant=acme", hidden), ("/giga#acme", hidden)):
        stand.save(FINDER_URL=host + path)
        answer = page.get("/api/settings", params={"websearch_preview": "1", "backend": SOURCE})
        listed = page.get("/api/settings").json()["websearch_sources"]
        refused = page.post("/api/settings", json={BACKEND: SOURCE}).json()["error"]
        assert answer.json()["extension_source"]["recipient"] == listed[0]["recipient"] == host + shown
        assert f" go to {host + shown}. " in refused
        assert not any(part in said for part in private for said in (answer.text, json.dumps(listed), refused))
        assert search_routes.resolve_web_search_route(backend=SOURCE)["extension_source"]["recipient"] == host
        tokens.append(answer.json()["extension_source"]["confirmation_token"])
    assert len(set(tokens)) == len(tokens)  # the exact address is what is confirmed, also where it looks the same

    for unfit in ("https://owner:hushhush@fixture.example/giga", r"https://fixture.example\giga\hushhush",
                  "https://fixture.example&key=hushhush"):  # no host is told apart from what to hide: nothing is shown
        stand.save(FINDER_URL=unfit)
        answer = page.get("/api/settings", params={"websearch_preview": "1", "backend": SOURCE})
        source, routed = answer.json()["extension_source"], search_routes.resolve_web_search_route(backend=SOURCE)
        assert (source["status"], source["recipient"]) == ("unavailable", ""), unfit
        assert "hushhush" not in answer.text + json.dumps(routed), unfit


def test_an_unchanged_source_saves_as_before_and_an_answer_alone_confirms_a_changed_recipient(stand, page):
    stand.install()
    stand.confirm()
    stand.save(**{BACKEND: SOURCE, "FINDER_URL": ELSEWHERE})
    assert page.post("/api/settings", json={BACKEND: SOURCE, MODEL: "openai::gpt-5.5"}).status_code == 200
    assert stand.status()[0] == "needs_confirmation"  # the save changed no Source; the search itself still asks
    again = page.post("/api/settings", json={BACKEND: SOURCE, TOKEN: _preview(page)["confirmation_token"]}).json()
    assert again["status"] == "saved" and "no_changes" not in again and stand.status()[0] == "ready"

    assert page.post("/api/settings", json={BACKEND: "ddgs", TOKEN: "0" * 64}).status_code == 200
    assert page.post("/api/settings", json={BACKEND: SOURCE}).status_code == 200  # its answer still names this recipient
    assert page.post("/api/settings", json={BACKEND: "auto"}).status_code == 200
    stand.enable(False)
    refused = page.post("/api/settings", json={BACKEND: SOURCE})
    assert (refused.status_code, refused.json()["code"]) == (409, "websearch_source_unavailable")
    assert "It is off. Turn it on in Skills." in refused.json()["error"]


def test_a_stale_confirmation_cannot_reselect_a_ready_old_recipient(stand, page):
    stand.install()
    stand.confirm()
    stand.save(**{BACKEND: "ddgs", "FINDER_URL": ELSEWHERE})
    token = _preview(page)["confirmation_token"]
    stand.save(FINDER_URL=SAVED["FINDER_URL"])
    assert _preview(page)["status"] == "ready"
    before = stand.settings.read_bytes()
    for supplied in (token, "", None):
        result = page.post("/api/settings", json={BACKEND: SOURCE, TOKEN: supplied})
        assert (result.status_code, result.json()["code"]) == (409, "websearch_confirmation_required"), result.text
        assert stand.settings.read_bytes() == before
    assert page.post("/api/settings", json={BACKEND: SOURCE}).status_code == 200
    assert stand.search(**FOUND)[0].status == "ok"
    assert [send["to"] for send in stand.sent] == [SAVED["FINDER_URL"]]


def test_a_provider_for_an_unfinished_update_still_needs_the_sources_own_confirmation(stand, page, assisted_update):
    from ouroboros.settings_tier_boot import RECOVERY_CODE, RECOVERY_FIELD

    stand.install()
    before = stand.settings.read_bytes()
    edit = {BACKEND: SOURCE, "OPENROUTER_API_KEY": "synthetic-restored"}

    def refused(**answers):
        reply = page.post("/api/settings", json={**edit, **answers})
        assert (reply.status_code, reply.json()["saved"]) == (409, False), reply.text
        assert stand.settings.read_bytes() == before
        return reply.json()

    assert refused()["code"] == "websearch_confirmation_required"
    search = {TOKEN: _preview(page)["confirmation_token"]}
    offer = refused(**search)
    assert offer["code"] == RECOVERY_CODE and "OpenRouter" in offer["message"]
    recovery = {RECOVERY_FIELD: offer[RECOVERY_FIELD]}
    assert refused(**recovery)["code"] == "websearch_confirmation_required"  # one answer never stands for the other

    saved = page.post("/api/settings", json={**edit, **search, **recovery})
    assert saved.status_code == 200, saved.text
    document = json.loads(stand.settings.read_text(encoding="utf-8"))
    assert document["OPENROUTER_API_KEY"] == edit["OPENROUTER_API_KEY"] and RECOVERY_FIELD not in document
    assert (document[BACKEND], document[APPROVAL]) == (SOURCE, {SOURCE: search[TOKEN]})
